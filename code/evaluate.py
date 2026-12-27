"""Per-model evaluation: temperature fitting, full-depth per-exit statistics,
and real token-level early-exit runs for every policy/threshold.
usage: python evaluate.py MODEL_DIR"""
import os
import sys
import time
import pickle
import numpy as np
import torch
import torch.nn.functional as F
sys.path.insert(0, os.path.dirname(__file__))
import data as D
import tags as T
from model import Encoder
from train import load_train, DATA

LAM_EXIT = [0.80, 0.85, 0.90, 0.93, 0.95, 0.97, 0.98, 0.99, 0.995, 0.999]
ENT_TAU = [0.02, 0.05, 0.1, 0.2, 0.4, 0.8]
PATIENCE = [1, 2, 3]
ALL_SETS = list(D.EVAL_SETS)
CORE_SETS = ["qalb14_dev", "qalb14_test"]


def load_model(mdir):
    base = os.path.basename(mdir.rstrip("/"))
    kind, L = base.split("_")[0], int(base.split("_")[1][1:])
    V = D.Vocab.load(os.path.join(os.path.dirname(mdir.rstrip("/")), "vocab.json"))
    m = Encoder(len(V.words), len(V.chars), len(V.tags), L=L, kind=kind)
    sd = torch.load(f"{mdir}/model.pt", map_location="cpu")
    m.load_state_dict(sd, strict=False)
    m.eval()
    return m, V, kind, L


def ece(conf, correct, bins=15):
    conf, correct = np.asarray(conf), np.asarray(correct, float)
    e, edges = 0.0, np.linspace(0, 1, bins + 1)
    for a, b in zip(edges[:-1], edges[1:]):
        s = (conf > a) & (conf <= b)
        if s.any():
            e += s.mean() * abs(conf[s].mean() - correct[s].mean())
    return float(e)


def fit_temperature(m, hold):
    logits = [[] for _ in m.heads]
    ys = []
    with torch.no_grad():
        for b in D.make_batches(hold, 6000, shuffle=False):
            W, C, Y, M = D.collate(hold, b)
            outs = m(W, C, M)
            keep = Y != -100
            for i, o in enumerate(outs):
                logits[i].append(o[keep])
            ys.append(Y[keep])
    y = torch.cat(ys)
    temps, info = [], []
    grid = torch.arange(0.5, 3.01, 0.02)
    for i, lst in enumerate(logits):
        lg = torch.cat(lst)
        nll = torch.stack([F.cross_entropy(lg / t, y) for t in grid])
        t = float(grid[nll.argmin()])
        temps.append(t)
        p1 = torch.softmax(lg, -1)
        pt = torch.softmax(lg / t, -1)
        corr = (p1.argmax(-1) == y).numpy()
        info.append({"layer": i, "T": t, "nll_T1": float(nll[25]), "nll_T": float(nll.min()),
                     "ece_T1": ece(p1.max(-1).values.numpy(), corr),
                     "ece_T": ece(pt.max(-1).values.numpy(), corr),
                     "acc": float(corr.mean())})
    m.temp = torch.tensor(temps)
    return info


def summarise(probs):
    """probs: (T,V) -> c, best non-keep id, its prob, argmax."""
    c = probs[:, 0]
    nk = probs[:, 1:].max(-1)
    return (c.numpy().astype(np.float32), (nk.indices + 1).numpy().astype(np.int16),
            nk.values.numpy().astype(np.float32), probs.argmax(-1).numpy().astype(np.int16))


def pol_keep(lam):
    return lambda i, p, a: torch.maximum(p[:, 0], 1 - p[:, 0]) >= lam


def pol_max(lam):
    return lambda i, p, a: p.max(-1).values >= lam


def pol_ent(tau):
    def f(i, p, a):
        ent = -(p * torch.log(p.clamp_min(1e-12))).sum(-1)
        return ent <= tau
    return f


def pol_pat(P):
    state = {}

    def f(i, p, a):
        am = p.argmax(-1)
        out = torch.zeros(len(a), dtype=torch.bool)
        for k, (tok, t) in enumerate(zip(a.tolist(), am.tolist())):
            prev, cnt = state.get(tok, (-1, 0))
            cnt = cnt + 1 if t == prev else 0
            state[tok] = (t, cnt)
            out[k] = cnt >= P
        return out
    f.reset = state.clear
    return f


def ee_run(m, enc, policy):
    rec = {"exit": [], "c": [], "nk": [], "nkp": [], "am": [], "work": []}
    for w, c in enc:
        if hasattr(policy, "reset"):
            policy.reset()
        fp, el, work = m.early_exit_forward(w[None], c[None], policy)
        cc, nk, nkp, am = summarise(fp)
        rec["exit"].append(el.numpy().astype(np.int8))
        rec["c"].append(cc); rec["nk"].append(nk); rec["nkp"].append(nkp); rec["am"].append(am)
        rec["work"].append(work)
    return rec


def supplement(mdir):
    """Add max-prob exit runs on the shift sets to an existing eval.pkl."""
    m, V, kind, L = load_model(mdir)
    E = pickle.load(open(f"{mdir}/eval.pkl", "rb"))
    m.temp = torch.tensor([t["T"] for t in E["temp_info"]])
    for s in ALL_SETS:
        if ("max", LAM_EXIT[0]) in E["sets"][s]:
            continue
        m2 = D.read_m2(f"{DATA}/{D.EVAL_SETS[s]}")
        enc = [V.enc_tokens(x["src"]) for x in m2]
        for lam in LAM_EXIT:
            E["sets"][s][("max", lam)] = ee_run(m, enc, pol_max(lam))
        print("supplemented", s, flush=True)
    pickle.dump(E, open(f"{mdir}/eval.pkl", "wb"))


def main():
    mdir = sys.argv[1]
    if len(sys.argv) > 2 and sys.argv[2] == "--supplement":
        torch.set_num_threads(int(os.environ.get("NTHREADS", "1")))
        return supplement(mdir)
    torch.set_num_threads(int(os.environ.get("NTHREADS", "1")))
    m, V, kind, L = load_model(mdir)
    _, _, hold = load_train(os.path.join(os.path.dirname(mdir.rstrip("/")), "vocab.json"))
    out = {"kind": kind, "L": L, "temp_info": fit_temperature(m, hold), "sets": {}}
    for s in ALL_SETS:
        m2 = D.read_m2(f"{DATA}/{D.EVAL_SETS[s]}")
        enc = [V.enc_tokens(x["src"]) for x in m2]
        rs = {}
        t0 = time.time()
        full = {"c": [], "nk": [], "nkp": [], "am": []}
        for w, c in enc:
            ps = m.all_exit_probs(w[None], c[None])
            sm = [summarise(p) for p in ps]
            for k, key in enumerate(["c", "nk", "nkp", "am"]):
                full[key].append(np.stack([x[k] for x in sm], 1))
        rs["full"] = full
        if kind == "multiexit":
            for lam in LAM_EXIT:
                rs[("keep", lam)] = ee_run(m, enc, pol_keep(lam))
                rs[("max", lam)] = ee_run(m, enc, pol_max(lam))
            if s in CORE_SETS:
                for tau in ENT_TAU:
                    rs[("ent", tau)] = ee_run(m, enc, pol_ent(tau))
                for P in PATIENCE:
                    rs[("pat", P)] = ee_run(m, enc, pol_pat(P))
                saved = m.temp.clone()
                m.temp = torch.ones_like(saved)
                for lam in LAM_EXIT:
                    rs[("keep_T1", lam)] = ee_run(m, enc, pol_keep(lam))
                m.temp = saved
        out["sets"][s] = rs
        print(s, len(enc), f"{time.time()-t0:.0f}s", flush=True)
    pickle.dump(out, open(f"{mdir}/eval.pkl", "wb"))


if __name__ == "__main__":
    main()
