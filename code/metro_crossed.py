"""Crossed seed x run timing design (separates model-instance and run effects).

One process run loads every (method, seed) pair of the selected methods, so that
all five model instances of a method are timed in the same run; repeating the run
R times in separate processes gives a crossed seed x run layout. Per batch and
repetition the (method, seed) pairs run in a fresh random order. Hypervisor steal
time and the process's own CPU accounting are read from /proc before and after.

usage: python metro_crossed.py OUT_PREFIX RUN_ID
env:   BATCH (32), REPS (3), METHODS ("|"-separated), CFG_DIR (results/metrology)
"""
import os
import sys
import json
import time
import csv
import random
import torch
sys.path.insert(0, os.path.dirname(__file__))
import data as D
from evaluate import load_model
from timing import make_policy, batches, run_one
from train import DATA


def proc_stat():
    with open("/proc/stat") as f:
        cpu = f.readline().split()[1:]
    keys = ["user", "nice", "system", "idle", "iowait", "irq", "softirq", "steal"]
    return {k: int(v) for k, v in zip(keys, cpu)}


def main():
    pre, run_id = sys.argv[1], int(sys.argv[2])
    B = int(os.environ.get("BATCH", "32"))
    reps = int(os.environ.get("REPS", "3"))
    methods = os.environ["METHODS"].split("|")
    cdir = os.environ.get("CFG_DIR", "results/metrology")
    torch.set_num_threads(1)
    rng = random.Random(1000 + run_id)
    m2 = D.read_m2(f"{DATA}/{D.EVAL_SETS['qalb14_test']}")
    M_ = {}
    for s in range(1, 6):
        cfg = json.load(open(f"{cdir}/cfg_s{s}.json"))
        for meth in methods:
            c = cfg[meth]
            m, V, kind, L = load_model(c["model"])
            if c.get("quant"):
                m = torch.ao.quantization.quantize_dynamic(m, {torch.nn.Linear}, dtype=torch.qint8)
            if c.get("temp"):
                m.temp = torch.tensor(c["temp"])
            enc = [V.enc_tokens(x["src"]) for x in m2]
            use_ee = kind == "multiexit"
            M_[(meth, s)] = (m, batches(enc, B), use_ee, make_policy(*c["policy"]) if use_ee else None)
    keys = list(M_)
    nb = len(M_[keys[0]][1])
    for k_ in keys:  # warm-up
        m, bl, use_ee, pol = M_[k_]
        for ids, W, C, M in bl[:2]:
            run_one(m, W, C, M, pol, use_ee)
    st0, t0 = proc_stat(), time.time()
    rows = []
    for r in range(reps):
        for k in range(nb):
            rng.shuffle(keys)
            for pos, (meth, s) in enumerate(keys):
                m, bl, use_ee, pol = M_[(meth, s)]
                ids, W, C, M = bl[k]
                p0, w0 = time.process_time(), time.perf_counter()
                run_one(m, W, C, M, pol, use_ee)
                w1, p1 = time.perf_counter(), time.process_time()
                rows.append([meth, s, run_id, r, k, pos, len(ids), int((~M).sum()), p1 - p0, w1 - w0])
        print("run", run_id, "rep", r, "done", time.strftime("%H:%M:%S"), flush=True)
    st1, t1 = proc_stat(), time.time()
    with open(f"{pre}_run{run_id}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "seed", "run", "rep", "batch", "order_pos", "n_sent", "n_tok", "cpu_s", "wall_s"])
        w.writerows(rows)
    d = {k: st1[k] - st0[k] for k in st0}
    tot = sum(d.values())
    json.dump({"run": run_id, "wall_s": t1 - t0, "jiffies": d, "steal_share": d["steal"] / tot if tot else None,
               "start": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t0))}, open(f"{pre}_run{run_id}_stat.json", "w"), indent=1)


if __name__ == "__main__":
    main()
