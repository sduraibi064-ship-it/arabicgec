"""Metrological timing campaign: same interleaved protocol as timing.py, but every
repetition is kept, three software clocks are read around each call, warm-up calls
are kept as a separate record, and the clocks' resolution is written alongside.

usage: python metro_timing.py CONFIG_JSON OUT_PREFIX
env:   BATCH (default 32), REPS (default 7), NTHREADS (1), ORDER_SEED (0),
       SUBSET (0 = all sentences; N = N sentences spread evenly over length),
       WARM (number of warm-up batches timed per method, default 4)
outputs: OUT_PREFIX_reps.csv, OUT_PREFIX_warm.csv, OUT_PREFIX_env.json
"""
import os
import sys
import json
import time
import csv
import random
import platform
import torch
sys.path.insert(0, os.path.dirname(__file__))
import data as D
from evaluate import load_model
from timing import make_policy, batches, run_one
from train import DATA


def clock_info():
    out = {}
    for c in ("process_time", "perf_counter", "thread_time", "monotonic"):
        i = time.get_clock_info(c)
        out[c] = {"implementation": i.implementation, "resolution": i.resolution,
                  "monotonic": i.monotonic, "adjustable": i.adjustable}
    # empirical tick: smallest non-zero difference between consecutive reads
    for name, f in (("process_time", time.process_time), ("perf_counter", time.perf_counter),
                    ("thread_time", time.thread_time)):
        d = []
        for _ in range(200000):
            a = f(); b = f()
            if b > a:
                d.append(b - a)
        out[name]["empirical_min_step"] = min(d) if d else None
    return out


def main():
    cfg = json.load(open(sys.argv[1]))
    pre = sys.argv[2]
    reps = int(os.environ.get("REPS", "7"))
    nth = int(os.environ.get("NTHREADS", "1"))
    B = int(os.environ.get("BATCH", "32"))
    sub = int(os.environ.get("SUBSET", "0"))
    nwarm = int(os.environ.get("WARM", "4"))
    torch.set_num_threads(nth)
    rng = random.Random(int(os.environ.get("ORDER_SEED", "0")))
    m2 = D.read_m2(f"{DATA}/{D.EVAL_SETS[os.environ.get('SET', 'qalb14_test')]}")
    sel = list(range(len(m2)))
    if sub:
        order = sorted(sel, key=lambda i: len(m2[i]["src"]))
        sel = [order[int(j * len(order) / sub)] for j in range(sub)]
    M_ = {}
    for meth, c in cfg.items():
        m, V, kind, L = load_model(c["model"])
        if c.get("quant"):
            m = torch.ao.quantization.quantize_dynamic(m, {torch.nn.Linear}, dtype=torch.qint8)
        if c.get("temp"):
            m.temp = torch.tensor(c["temp"])
        enc = [V.enc_tokens(m2[i]["src"]) for i in sel]
        use_ee = kind == "multiexit"
        M_[meth] = (m, batches(enc, B), use_ee, make_policy(*c["policy"]) if use_ee else None, c.get("seed", 0))
    names = list(M_)
    nb = len(M_[names[0]][1])
    seed = M_[names[0]][4]
    env = {"python": platform.python_version(), "torch": torch.__version__, "platform": platform.platform(),
           "cpu": next((l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")), ""),
           "ncpu": os.cpu_count(), "threads": nth, "batch": B, "reps": reps, "subset": sub, "n_batches": nb,
           "seed": seed, "clocks": clock_info(),
           "start_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}

    def timed(meth, k):
        m, bl, use_ee, pol, _ = M_[meth]
        ids, W, C, M = bl[k]
        p0, w0, t0 = time.process_time(), time.perf_counter(), time.thread_time()
        run_one(m, W, C, M, pol, use_ee)
        t1, w1, p1 = time.thread_time(), time.perf_counter(), time.process_time()
        return p1 - p0, w1 - w0, t1 - t0, len(ids), int((~M).sum())

    warm = []
    for meth in names:  # warm-up, recorded
        for k in range(min(nwarm, nb)):
            c, w, t, ns, nt = timed(meth, k)
            warm.append([meth, seed, k, B, ns, nt, c, w, t])
    rows = []
    for r in range(reps):
        for k in range(nb):
            rng.shuffle(names)
            for pos, meth in enumerate(names):
                c, w, t, ns, nt = timed(meth, k)
                rows.append([meth, seed, r, k, pos, B, ns, nt, c, w, t])
        print("rep", r, "done", time.strftime("%H:%M:%S"), flush=True)
    env["end_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    hdr = ["method", "seed", "rep", "batch", "order_pos", "batch_size", "n_sent", "n_tok", "cpu_s", "wall_s", "thread_s"]
    with open(pre + "_reps.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(hdr); w.writerows(rows)
    with open(pre + "_warm.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["method", "seed", "batch", "batch_size", "n_sent", "n_tok", "cpu_s", "wall_s", "thread_s"])
        w.writerows(warm)
    json.dump(env, open(pre + "_env.json", "w"), indent=1)


if __name__ == "__main__":
    main()
