"""Predicted relative compute (Proposition 2) vs measured CPU-time ratio over
the exit-threshold grid. usage: python timing_sweep.py MODEL_DIR TEMPS_JSON OUT_CSV"""
import os
import sys
import json
import time
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(__file__))
import data as D
from evaluate import load_model, pol_keep, pol_max, LAM_EXIT
from train import DATA

D_MODEL, FF = 256, 1024


EMB = (21 * 2 + 22 * 3 + 23 * 4) * 64 * 32 + (192 + 192) * 256  # character CNN + projection per token


def macs(exit_layers, L, n_tags, full=False):
    """Multiply-accumulates for one sentence (Proposition 2): embedding; per
    executed layer, layer norm inputs, Q/K/V/O projections and attention for all
    tokens; feed-forward block and exit head for active tokens only. With
    full=True: plain full-depth inference with only the last head."""
    n = len(exit_layers)
    shared = 4 * D_MODEL ** 2 + 2 * n * D_MODEL
    if full:
        return n * EMB + L * n * (shared + 2 * D_MODEL * FF) + n * D_MODEL * n_tags
    tot = n * EMB
    for l in range(L):
        a = int((exit_layers >= l).sum())
        if a == 0:
            break
        tot += n * shared + a * (2 * D_MODEL * FF + D_MODEL * n_tags)
    return tot


def main():
    from timing import batches
    torch.set_num_threads(1)
    B = int(os.environ.get("BATCH", "32"))
    m, V, kind, L = load_model(sys.argv[1])
    m.temp = torch.tensor(json.load(open(sys.argv[2])))
    m2 = D.read_m2(f"{DATA}/{D.EVAL_SETS['qalb14_test']}")
    enc = [V.enc_tokens(x["src"]) for x in m2]
    nt = len(V.tags)
    bl = batches(enc, B)

    def kap(pol):
        ks = []
        for ids, W, C, M in bl:
            if hasattr(pol, "reset"):
                pol.reset()
            _, ex, _ = m.early_exit_batch(W, C, M, pol)
            for b, i in enumerate(ids):
                e = ex[b, : len(enc[i][0])].numpy()
                ks.append(macs(e, L, nt) / macs(e, L, nt, full=True))
        return float(np.mean(ks))

    def paired(pol, reps=int(os.environ.get('SWEEP_REPS', '3'))):
        """Interleave the configuration and plain full depth batch by batch."""
        tc = [0.0] * reps
        tf = [0.0] * reps
        for r in range(reps):
            for k, (ids, W, C, M) in enumerate(bl):
                order = [0, 1] if (r + k) % 2 == 0 else [1, 0]
                for o in order:
                    t0 = time.process_time()
                    if o == 0:
                        if hasattr(pol, "reset"):
                            pol.reset()
                        m.early_exit_batch(W, C, M, pol)
                        tc[r] += time.process_time() - t0
                    else:
                        m.early_exit_batch(W, C, M, None)  # full depth, last head only (as deployed)
                        tf[r] += time.process_time() - t0
        return float(np.median(tc)), float(np.median(tf))

    for ids, W, C, M in bl[:4]:
        m.early_exit_batch(W, C, M, None)
    rows = ["score,lam,kappa,cpu_s,rel_cpu"]
    tfs = []
    for name, pol in (("keep", pol_keep), ("max", pol_max)):
        for lam in LAM_EXIT:
            p_ = pol(lam)
            t, tf = paired(p_)
            tfs.append(tf)
            rows.append(f"{name},{lam},{kap(p_):.5f},{t:.4f},{t / tf:.5f}")
            print(rows[-1], flush=True)
    tf = float(np.median(tfs))
    rows.append(f"full,1.0,1.0,{tf:.4f},1.0")
    open(sys.argv[3], "w").write("\n".join(rows) + "\n")


if __name__ == "__main__":
    main()
