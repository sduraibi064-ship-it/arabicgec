"""Processor-time measurement of each inference method on QALB-2014 test.
usage: python timing.py RUNS_DIR CONFIG_JSON OUT_CSV
CONFIG_JSON maps method -> {"model": dir, "policy": [name, param], "temp": [...]}.
Sentences are sorted by length and processed in batches of BATCH sentences
(environment variable, default 32; BATCH=1 gives interactive one-sentence use).
Process CPU time (time.process_time) and wall time are recorded per batch with a
fixed number of intra-op threads; methods are interleaved in random order per
batch and repetition (REPS, default 7) and the median per batch is kept. If /sys/class/powercap/intel-rapl:0/energy_uj is readable, package
energy is also recorded (it was not available in our environment)."""
import os
import sys
import json
import time
import csv
import statistics
import torch
sys.path.insert(0, os.path.dirname(__file__))
import data as D
from evaluate import load_model, pol_keep, pol_max, pol_ent, pol_pat
from train import DATA

RAPL = "/sys/class/powercap/intel-rapl:0/energy_uj"


def rapl():
    try:
        return int(open(RAPL).read())
    except Exception:
        return None


def make_policy(name, prm):
    return {"full": lambda: None, "keep": lambda: pol_keep(prm), "max": lambda: pol_max(prm),
            "ent": lambda: pol_ent(prm), "pat": lambda: pol_pat(int(prm))}[name]()


def batches(enc, B):
    order = sorted(range(len(enc)), key=lambda i: len(enc[i][0]))
    out = []
    for j in range(0, len(order), B):
        ids = order[j:j + B]
        T = max(len(enc[i][0]) for i in ids)
        W = torch.zeros(len(ids), T, dtype=torch.long)
        C = torch.zeros(len(ids), T, D.MAXC, dtype=torch.long)
        M = torch.ones(len(ids), T, dtype=torch.bool)
        for b, i in enumerate(ids):
            n = len(enc[i][0])
            W[b, :n], C[b, :n], M[b, :n] = enc[i][0], enc[i][1], False
        out.append((ids, W, C, M))
    return out


@torch.no_grad()
def run_one(m, W, C, M, pol, use_ee):
    if use_ee:
        if hasattr(pol, "reset"):
            pol.reset()
        return m.early_exit_batch(W, C, M, pol)
    return m(W, C, M)


def main():
    """Interleaved protocol: all methods are loaded first; for every repetition and
    every batch the methods run in a fresh random order, so that drift of the
    machine (frequency, cache, co-tenants) affects all methods alike. The median
    over repetitions is kept per (method, batch). With NOISE_CTRL=1 the selected
    RC-EE configuration is timed twice under two names as a same-computation
    control."""
    import random
    cfg = json.load(open(sys.argv[2]))
    out = sys.argv[3]
    reps = int(os.environ.get("REPS", "7"))
    nth = int(os.environ.get("NTHREADS", "1"))
    B = int(os.environ.get("BATCH", "32"))
    torch.set_num_threads(nth)
    rng = random.Random(int(os.environ.get("ORDER_SEED", "0")))
    if os.environ.get("NOISE_CTRL") and "RC-EE (ours)" in cfg:
        cfg["RC-EE (ours), repeat"] = dict(cfg["RC-EE (ours)"])
    only = os.environ.get("ONLY")
    if only:
        cfg = {k: v for k, v in cfg.items() if k in only.split("|")}
    m2 = D.read_m2(f"{DATA}/{D.EVAL_SETS[os.environ.get('SET', 'qalb14_test')]}")
    M_ = {}
    for meth, c in cfg.items():
        m, V, kind, L = load_model(c["model"])
        if c.get("quant"):
            m = torch.ao.quantization.quantize_dynamic(m, {torch.nn.Linear}, dtype=torch.qint8)
        if c.get("temp"):
            m.temp = torch.tensor(c["temp"])
        enc = [V.enc_tokens(x["src"]) for x in m2]
        use_ee = kind == "multiexit"
        M_[meth] = (m, batches(enc, B), use_ee, make_policy(*c["policy"]) if use_ee else None, c.get("seed", 0))
    nb = len(next(iter(M_.values()))[1])
    for meth, (m, bl, use_ee, pol, _) in M_.items():  # warm-up
        for ids, W, C, M in bl[: max(2, 64 // B)]:
            run_one(m, W, C, M, pol, use_ee)
    per = {k: [[] for _ in range(nb)] for k in M_}
    wall = {k: [[] for _ in range(nb)] for k in M_}
    names = list(M_)
    for r in range(reps):
        for k in range(nb):
            rng.shuffle(names)
            for meth in names:
                m, bl, use_ee, pol, _ = M_[meth]
                ids, W, C, M = bl[k]
                t0, w0 = time.process_time(), time.perf_counter()
                run_one(m, W, C, M, pol, use_ee)
                per[meth][k].append(time.process_time() - t0)
                wall[meth][k].append(time.perf_counter() - w0)
        print("rep", r, "done", flush=True)
    rows = []
    for meth, (m, bl, use_ee, pol, seed) in M_.items():
        for k, (ids, W, C, M) in enumerate(bl):
            rows.append({"method": meth, "seed": seed, "batch": k, "batch_size": B, "n_sent": len(ids),
                         "n_tok": int((~M).sum()), "cpu_s": statistics.median(per[meth][k]),
                         "wall_s": statistics.median(wall[meth][k]), "threads": nth, "rapl_uj": ""})
    keys = ["method", "seed", "batch", "batch_size", "n_sent", "n_tok", "cpu_s", "wall_s", "threads", "rapl_uj"]
    with open(out, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=keys)
        wr.writeheader()
        for r in rows:
            wr.writerow(r)


if __name__ == "__main__":
    main()
