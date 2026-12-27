"""Turn per-seed eval.pkl files into the results ledger (CSV files).
usage: python analyze.py RUNS_DIR OUT_DIR"""
import os
import sys
import glob
import json
import pickle
import random
import itertools
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import data as D
import scoring as S
import riskcontrol as RC
from train import DATA
from evaluate import LAM_EXIT, ENT_TAU, PATIENCE

LAM_EDIT = [round(x, 2) for x in np.arange(0.30, 0.96, 0.05)]
ALPHA_OC, ALPHA_C = 0.015, 0.030
DELTA = float(os.environ.get('DELTA', '0.10'))  # per-candidate error probability
VALID_ALPHAS = [(0.0075, 0.02), (0.010, 0.02), (0.015, 0.02), (0.015, 0.03), (0.020, 0.03)]
D_MODEL, FF = 256, 1024

RUNS, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
V = D.Vocab.load(f"{RUNS}/vocab.json")
M2 = {s: D.read_m2(f"{DATA}/{p}") for s, p in D.EVAL_SETS.items()}
_memo = {}


def counts(s, k, ids):
    key = (s, k, ids.tobytes())
    r = _memo.get(key)
    if r is None:
        toks = M2[s][k]["src"]
        tg = [V.tags[i] for i in ids]
        r = S.sentence_counts(toks, tg, M2[s][k])
        _memo[key] = r
    return r


def gate(c, nk, lam):
    return np.where(1 - c >= lam, nk, 0).astype(np.int16)


def bias_dec(c, nkp, nk, b, mprob):
    d = np.where(c + b >= nkp, 0, nk).astype(np.int16)
    if (1 - c).max(initial=0) < mprob:
        d[:] = 0
    return d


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


def static_cost(s, kind, L):
    """Relative compute of a static model (Proposition 2 counting) vs the 6-layer full-depth tagger."""
    nt = len(V.tags)
    r = []
    for x in M2[s]:
        n = len(x["src"])
        c = macs(np.zeros(n, dtype=int), L, nt, full=True)
        if kind == "hybrid":  # BiGRU (3 gates, input d, hidden d/2, two directions) + sigmoid fusion gate
            h = D_MODEL // 2
            c += n * (2 * 3 * (D_MODEL * h + h * h) + 2 * D_MODEL * D_MODEL)
        r.append(c / macs(np.zeros(n, dtype=int), 6, nt, full=True))
    return float(np.mean(r))


def cost_of(run, L):
    """Mean per-sentence MAC ratio C/C_full (Proposition 2)."""
    nt = len(V.tags)
    return float(np.mean([macs(e, L, nt) / macs(e, L, nt, full=True) for e in run["exit"]]))


def agg(s, decs):
    """decs: list of per-sentence tag-id arrays -> metrics + per-sentence losses."""
    tp = fp = fn = fe = gk = 0
    l_oc = []
    for k, ids in enumerate(decs):
        r = counts(s, k, ids)
        tp += r["tp"]; fp += r["fp"]; fn += r["fn"]; fe += r["fe"]; gk += r["gkeep"]
        l_oc.append(min(1.0, r["fe"] / max(1, r["n"])))
    p, rc, f = S.prf(tp, fp, fn)
    return {"P": p, "R": rc, "F05": f, "OCR": fe / max(1, gk), "fe": fe}, np.array(l_oc)


def disagree(decs, ref):
    return np.array([float((a != b).mean()) if len(a) else 0.0 for a, b in zip(decs, ref)])


def seed_dirs(kind, L):
    return sorted(d for d in glob.glob(f"{RUNS}/{kind}_L{L}_s*") if os.path.exists(f"{d}/eval.pkl"))


def load(d):
    return pickle.load(open(f"{d}/eval.pkl", "rb"))


def main():
    rows_main, rows_grid, rows_valid, rows_sens, rows_layers, rows_exit, rows_temp = [], [], [], [], [], [], []
    rows_abl, rows_shift, rows_pr, rows_cat = [], [], [], []
    selected = {}
    persent = []
    meths_log = {}
    for d in seed_dirs("multiexit", 6):
        seed = int(d.split("_s")[-1])
        E = load(d)
        L = E["L"]
        for ti in E["temp_info"]:
            rows_temp.append({"seed": seed, **ti})
        SE = E["sets"]

        def full_run(s):
            return {"exit": [np.full(x.shape[0], L - 1, dtype=np.int8) for x in SE[s]["full"]["c"]]}
        # ---------- configuration grid on every set ----------
        grid = {}
        for s, rs in SE.items():
            full_c = [x[:, -1] for x in rs["full"]["c"]]
            full_nk = [x[:, -1] for x in rs["full"]["nk"]]
            full_nkp = [x[:, -1] for x in rs["full"]["nkp"]]
            full_am = [x[:, -1] for x in rs["full"]["am"]]
            nfull = sum(len(x) for x in full_c)
            for le in LAM_EDIT:
                ref = [gate(c, nk, le) for c, nk in zip(full_c, full_nk)]
                met, loc = agg(s, ref)
                grid[(s, "keep", 1.0, le)] = (met, loc, np.zeros(len(ref)), 1.0, ref, None)
                for lx in LAM_EXIT:
                    run = rs[("keep", lx)]
                    dec = [gate(c, nk, le) for c, nk in zip(run["c"], run["nk"])]
                    met, loc = agg(s, dec)
                    cost = cost_of(run, L)
                    grid[(s, "keep", lx, le)] = (met, loc, disagree(dec, ref), cost, dec, run)
                    if ("max", lx) in rs:
                        r2 = rs[("max", lx)]
                        d2 = [gate(c, nk, le) for c, nk in zip(r2["c"], r2["nk"])]
                        m2_, l2 = agg(s, d2)
                        grid[(s, "max", lx, le)] = (m2_, l2, disagree(d2, ref), cost_of(r2, L), d2, r2)
                    if ("keep_T1", lx) in rs:
                        r3 = rs[("keep_T1", lx)]
                        d3 = [gate(c, nk, le) for c, nk in zip(r3["c"], r3["nk"])]
                        m3, l3 = agg(s, d3)
                        grid[(s, "keepT1", lx, le)] = (m3, l3, disagree(d3, ref), cost_of(r3, L), d3, r3)
            # argmax (no gating) variants
            met, loc = agg(s, full_am)
            grid[(s, "full_argmax")] = (met, loc, np.zeros(len(full_am)), 1.0, full_am, None)
            for key in list(rs.keys()):
                if isinstance(key, tuple) and key[0] in ("ent", "pat", "max", "keep"):
                    run = rs[key]
                    met, loc = agg(s, run["am"])
                    grid[(s, key[0] + "_argmax", key[1])] = (met, loc, disagree(run["am"], full_am),
                                                             cost_of(run, L), run["am"], run)
            # GECToR-style keep bias / min error prob (full depth)
            for b in np.arange(0, 0.51, 0.05):
                for mp in np.arange(0, 0.71, 0.1):
                    dec = [bias_dec(c, nkp, nk, b, mp) for c, nkp, nk in zip(full_c, full_nkp, full_nk)]
                    met, loc = agg(s, dec)
                    grid[(s, "bias", round(b, 2), round(mp, 2))] = (met, loc, np.zeros(len(dec)), 1.0, dec, None)
        for k, v in grid.items():
            if k[0] in ("qalb14_dev", "qalb14_test"):
                rows_grid.append({"seed": seed, "set": k[0], "method": k[1], "p1": k[2] if len(k) > 2 else "",
                                  "p2": k[3] if len(k) > 3 else "", **v[0], "cost": v[3],
                                  "risk_oc": float(v[1].mean()), "risk_c": float(v[2].mean())})
        # ---------- LTT selection on the dev set ----------
        def select(family, alphas, risks=("oc", "c"), n_idx=None, delta=DELTA, method="ltt", sets="qalb14_dev"):
            fams = ("keep", "max") if family == "both" else (family,)
            cfgs = [k for k in grid if k[0] == sets and k[1] in fams and len(k) == 4]
            if family == "keep":
                cfgs = [k for k in cfgs]
            losses, cost = {}, {}
            for k in cfgs:
                loc, lc = grid[k][1], grid[k][2]
                if n_idx is not None:
                    loc, lc = loc[n_idx], lc[n_idx]
                ls = []
                for r in risks:
                    ls.append(loc if r == "oc" else lc)
                losses[k] = ls
                cost[k] = grid[k][3]
            score = {k: grid[k][0]["F05"] for k in cfgs}
            if method == "ltt":
                sel, valid, pv = RC.ltt_select(cfgs, losses, cost, alphas, delta, paths=make_paths(cfgs), score=score)
            elif method == "bonf":
                sel, valid, pv = RC.ltt_select(cfgs, losses, cost, alphas, delta, paths=None, score=score)
            else:
                sel, valid = RC.empirical_select(cfgs, losses, cost, alphas, score=score)
            return sel, len(valid)

        sel, nvalid = select("both", (ALPHA_OC, ALPHA_C))
        selected[seed] = sel
        def test_of(sel_key, s):
            return (s,) + sel_key[1:]
        record = lambda name, key, s: rows_main.append({"seed": seed, "set": s, "method": name,
                                                       "p1": key[2] if len(key) > 2 else "", "p2": key[3] if len(key) > 3 else "",
                                                       **grid[key][0], "cost": grid[key][3],
                                                       "risk_oc": float(grid[key][1].mean()), "risk_c": float(grid[key][2].mean())})
        # baselines tuned on dev
        def best_dev(pred):
            cand = [k for k in grid if k[0] == "qalb14_dev" and pred(k)]
            return max(cand, key=lambda k: grid[k][0]["F05"])
        full_dev_f = grid[("qalb14_dev", "full_argmax")][0]["F05"]
        bias_k = best_dev(lambda k: k[1] == "bias")
        def fastest_within(fam, tol=0.01):
            cand = [k for k in grid if k[0] == "qalb14_dev" and k[1] == fam]
            ok = [k for k in cand if grid[k][0]["F05"] >= full_dev_f - tol]
            return min(ok, key=lambda k: grid[k][3]) if ok else max(cand, key=lambda k: grid[k][3])
        ent_k = fastest_within("ent_argmax")
        pat_k = fastest_within("pat_argmax")
        # CALM-style: max-prob exit, argmax decisions, LTT on consistency only
        calm_cfgs = [k for k in grid if k[0] == "qalb14_dev" and k[1] == "max_argmax"]
        sel_calm, _, _ = RC.ltt_select(calm_cfgs, {k: [grid[k][2]] for k in calm_cfgs},
                                       {k: grid[k][3] for k in calm_cfgs}, (ALPHA_C,), DELTA,
                                       paths=[sorted(calm_cfgs, key=lambda k: -k[2])],
                                       score={k: grid[k][0]["F05"] for k in calm_cfgs})
        # ablations
        abl = {
            "RC-EE (full)": sel,
            "w/o early exit": select_noexit(grid, ALPHA_OC),
            "w/o edit gating": ltt_argmax_keep(grid, ALPHA_C),
            "keep-score exit only": select("keep", (ALPHA_OC, ALPHA_C))[0],
            "keep-score exit, T=1": select("keepT1", (ALPHA_OC, ALPHA_C))[0],
            "max-prob exit only": select("max", (ALPHA_OC, ALPHA_C))[0],
            "Bonferroni over grid": select("both", (ALPHA_OC, ALPHA_C), method="bonf")[0],
            "w/o statistical correction": select("both", (ALPHA_OC, ALPHA_C), method="emp")[0],
        }
        meths = {"Full-depth tagger": ("full_argmax",), "Keep-bias tagger": bias_k[1:],
                 "Entropy exit": ent_k[1:], "Patience exit": pat_k[1:],
                 "CALM-style exit": sel_calm[1:] if sel_calm else None, "RC-EE (ours)": sel[1:] if sel else None}
        for s in D.EVAL_SETS:
            for name, kk in meths.items():
                if kk is None:
                    continue
                key = (s,) + tuple(kk)
                if key in grid:
                    record(name, key, s)
                    if s == "qalb14_test":
                        per = [counts(s, k, ids) for k, ids in enumerate(grid[key][4])]
                        persent.append({"seed": seed, "method": name, "tp": [r["tp"] for r in per],
                                        "fp": [r["fp"] for r in per], "fn": [r["fn"] for r in per],
                                        "fe": [r["fe"] for r in per], "gkeep": [r["gkeep"] for r in per]})
            for name, kk in abl.items():
                if kk is None:
                    rows_abl.append({"seed": seed, "set": s, "variant": name, "feasible": 0})
                    continue
                key = (s,) + tuple(kk[1:])
                if key in grid:
                    rows_abl.append({"seed": seed, "set": s, "variant": name, "feasible": 1, "p1": kk[2],
                                     "p2": kk[3] if len(kk) > 3 else "", **grid[key][0], "cost": grid[key][3],
                                     "risk_oc": float(grid[key][1].mean()), "risk_c": float(grid[key][2].mean())})
        # ---------- exit-layer distributions and MACs for selected config ----------
        if sel:
            for s in D.EVAL_SETS:
                run = grid[(s,) + sel[1:]][5] or full_run(s)
                ex = np.concatenate(run["exit"])
                for l in range(L):
                    rows_exit.append({"seed": seed, "set": s, "layer": l + 1, "frac": float((ex == l).mean())})
                fdec = grid[(s,) + sel[1:]][4]
                mac_ee = np.mean([macs(e, L, len(V.tags)) for e in run["exit"]])
                mac_full = np.mean([macs(e, L, len(V.tags), full=True) for e in run["exit"]])
                rows_cat.append({"seed": seed, "set": s, "mac_ee": mac_ee, "mac_full": mac_full})
            # exit layer by gold token category on qalb14_test
            s = "qalb14_test"
            run = grid[(s,) + sel[1:]][5] or full_run(s)
            for k, ex in enumerate(run["exit"]):
                m2s = M2[s][k]
                gm, gi = D.gold_change_sets(m2s)
                for i, e in enumerate(ex):
                    tok = m2s["src"][i]
                    cat = "erroneous" if i in gm else ("punct" if not any(ch.isalnum() for ch in tok) else "correct word")
                    rows_layers.append((seed, cat, int(e) + 1))
        if not os.environ.get('SKIP_HEAVY'):  # sensitivity and validity studies (slow)
            # ---------- sensitivity: alpha, delta, n ----------
            for a_oc in [0.0075, 0.010, 0.0125, 0.015, 0.0175, 0.020, 0.025, 0.030]:
                for a_c in [0.02, 0.03, 0.05]:
                    sk, nv = select("both", (a_oc, a_c))
                    for s in ("qalb14_dev", "qalb14_test"):
                        if sk:
                            g = grid[(s,) + sk[1:]]
                            rows_sens.append({"seed": seed, "kind": "alpha", "a_oc": a_oc, "a_c": a_c, "delta": DELTA, "n": 1017,
                                              "set": s, "feasible": 1, "lam_exit": sk[2], "lam_edit": sk[3], **g[0],
                                              "cost": g[3], "risk_oc": float(g[1].mean()), "risk_c": float(g[2].mean())})
                        else:
                            rows_sens.append({"seed": seed, "kind": "alpha", "a_oc": a_oc, "a_c": a_c, "delta": DELTA,
                                              "n": 1017, "set": s, "feasible": 0})
            for dl in [0.01, 0.05, 0.1, 0.2]:
                for n in [100, 250, 500, 750, 1017]:
                    rng = random.Random(seed * 7 + n)
                    for rep in range(20 if n < 1017 else 1):
                        idx = np.array(sorted(rng.sample(range(1017), n)))
                        sk, nv = select("both", (ALPHA_OC, ALPHA_C), n_idx=idx, delta=dl)
                        s = "qalb14_test"
                        if sk:
                            g = grid[(s,) + sk[1:]]
                            rows_sens.append({"seed": seed, "kind": "delta_n", "a_oc": ALPHA_OC, "a_c": ALPHA_C, "delta": dl,
                                              "n": n, "rep": rep, "set": s, "feasible": 1, "lam_exit": sk[2], "lam_edit": sk[3],
                                              **g[0], "cost": g[3], "risk_oc": float(g[1].mean()), "risk_c": float(g[2].mean())})
                        else:
                            rows_sens.append({"seed": seed, "kind": "delta_n", "delta": dl, "n": n, "rep": rep, "set": s, "feasible": 0})
            # ---------- validity: random exchangeable splits of QALB-14 dev+test ----------
            cfgs = [("keep", lx, le) for lx in LAM_EXIT + [1.0] for le in LAM_EDIT] + \
                   [("max", lx, le) for lx in LAM_EXIT for le in LAM_EDIT]
            pool = {}
            for c in cfgs:
                a = grid[("qalb14_dev",) + c]
                b = grid[("qalb14_test",) + c]
                fa, fb = a[0]["F05"], b[0]["F05"]
                pool[c] = (np.concatenate([a[1], b[1]]), np.concatenate([a[2], b[2]]),
                           np.concatenate([np.full(len(a[1]), a[3]), np.full(len(b[1]), b[3])]))
            N = len(pool[cfgs[0]][0])
            rng = np.random.default_rng(seed)
            vpaths = make_paths([("x",) + c for c in cfgs])
            vpaths = [[c[1:] for c in p] for p in vpaths]
            for rep in range(200):
                perm = rng.permutation(N)
                ci, ti = perm[: N // 2], perm[N // 2:]
                losses = {c: [pool[c][0][ci], pool[c][1][ci]] for c in cfgs}
                cost = {c: float(pool[c][2][ci].mean()) for c in cfgs}
                for a_oc, a_c in VALID_ALPHAS:
                    for meth in ("ltt", "emp"):
                        if meth == "ltt":
                            sk, _, _ = RC.ltt_select(cfgs, losses, cost, (a_oc, a_c), DELTA, paths=vpaths)
                        else:
                            sk, _ = RC.empirical_select(cfgs, losses, cost, (a_oc, a_c))
                        if sk is None:
                            rows_valid.append({"seed": seed, "rep": rep, "method": meth, "a_oc": a_oc, "a_c": a_c, "feasible": 0, "n_cal": len(ci)})
                            continue
                        roc, rcn = float(pool[sk][0][ti].mean()), float(pool[sk][1][ti].mean())
                        rows_valid.append({"seed": seed, "rep": rep, "method": meth, "a_oc": a_oc, "a_c": a_c, "feasible": 1,
                                           "n_cal": len(ci), "score": sk[0], "lam_exit": sk[1], "lam_edit": sk[2],
                                           "cost": cost[sk], "test_risk_oc": roc,
                                           "test_risk_c": rcn, "violate": int(roc > a_oc or rcn > a_c)})
                # smaller calibration sets drawn from the calibration half (default levels)
                for n_cal in (50, 100, 250, 500):
                    cs = rng.choice(ci, size=n_cal, replace=False)
                    l2 = {c: [pool[c][0][cs], pool[c][1][cs]] for c in cfgs}
                    c2 = {c: float(pool[c][2][cs].mean()) for c in cfgs}
                    for meth in ("ltt", "emp"):
                        if meth == "ltt":
                            sk, _, _ = RC.ltt_select(cfgs, l2, c2, (ALPHA_OC, ALPHA_C), DELTA, paths=vpaths)
                        else:
                            sk, _ = RC.empirical_select(cfgs, l2, c2, (ALPHA_OC, ALPHA_C))
                        if sk is None:
                            rows_valid.append({"seed": seed, "rep": rep, "method": meth, "a_oc": ALPHA_OC, "a_c": ALPHA_C,
                                               "n_cal": n_cal, "feasible": 0})
                            continue
                        roc, rcn = float(pool[sk][0][ti].mean()), float(pool[sk][1][ti].mean())
                        rows_valid.append({"seed": seed, "rep": rep, "method": meth, "a_oc": ALPHA_OC, "a_c": ALPHA_C,
                                           "feasible": 1, "n_cal": n_cal, "score": sk[0], "lam_exit": sk[1], "lam_edit": sk[2],
                                           "cost": c2[sk], "test_risk_oc": roc, "test_risk_c": rcn,
                                           "violate": int(roc > ALPHA_OC or rcn > ALPHA_C)})
        # ---------- precision/recall trade-off over lam_edit (full depth) vs keep bias ----------
        for le in LAM_EDIT:
            g = grid[("qalb14_test", "keep", 1.0, le)][0]
            rows_pr.append({"seed": seed, "family": "edit gate", "param": le, **g})
            if sel:
                g2 = grid[("qalb14_test", sel[1], sel[2], le)][0]
                rows_pr.append({"seed": seed, "family": "edit gate + exit", "param": le, **g2})
        for b in np.arange(0, 0.51, 0.05):
            g = grid[("qalb14_test", "bias", round(b, 2), 0.0)][0]
            rows_pr.append({"seed": seed, "family": "keep bias", "param": round(b, 2), **g})
        # official M2 on test sets for the main methods
        for name, kk in meths.items():
            if kk is None:
                continue
            for s in D.EVAL_SETS:
                key = (s,) + tuple(kk)
                if key not in grid:
                    continue
                hyp = [" ".join(S.T.apply_tags(M2[s][k]["src"], [V.tags[i] for i in ids]).split())
                       for k, ids in enumerate(grid[key][4])]
                p, r, f = S.official_m2(hyp, f"{DATA}/{D.EVAL_SETS[s]}") if not os.environ.get("NO_M2") else (None, None, None)
                for row in rows_main:
                    if row["seed"] == seed and row["set"] == s and row["method"] == name:
                        row.update({"M2_P": p, "M2_R": r, "M2_F05": f})
        meths_log[seed] = {k: (list(v) if v else None) for k, v in meths.items()}
        meths_log[seed]["ablation"] = {k: (list(v) if v else None) for k, v in abl.items()}
        meths_log[seed]["n_valid"] = nvalid
        print("seed", seed, "selected", sel, "valid", nvalid, flush=True)
        _memo.clear()
    # ---------- RC-EE on a right-sized (3-layer) multi-exit encoder ----------
    for d in seed_dirs("multiexit", 3):
        seed = int(d.split("_s")[-1])
        E = load(d)
        L3 = E["L"]
        SE = E["sets"]
        nt = len(V.tags)
        g3 = {}
        for s, rs in SE.items():
            fc = [x[:, -1] for x in rs["full"]["c"]]
            fnk = [x[:, -1] for x in rs["full"]["nk"]]
            fam_ = [x[:, -1] for x in rs["full"]["am"]]
            c_full = float(np.mean([macs(np.zeros(len(x), dtype=int), L3, nt, full=True) /
                                    macs(np.zeros(len(x), dtype=int), 6, nt, full=True) for x in fc]))
            met, loc = agg(s, fam_)
            g3[(s, "full_argmax")] = (met, loc, np.zeros(len(fam_)), c_full, fam_)
            for le in LAM_EDIT:
                ref = [gate(c, nk, le) for c, nk in zip(fc, fnk)]
                met, loc = agg(s, ref)
                g3[(s, "keep", 1.0, le)] = (met, loc, np.zeros(len(ref)), c_full, ref)
                for fam in ("keep", "max"):
                    for lx in LAM_EXIT:
                        run = rs[(fam, lx)]
                        dec = [gate(c, nk, le) for c, nk in zip(run["c"], run["nk"])]
                        met, loc = agg(s, dec)
                        cst = float(np.mean([macs(e, L3, nt) / macs(np.zeros(len(e), dtype=int), 6, nt, full=True)
                                             for e in run["exit"]]))
                        g3[(s, fam, lx, le)] = (met, loc, disagree(dec, ref), cst, dec)
        cf = [k for k in g3 if k[0] == "qalb14_dev" and len(k) == 4]
        sel3, _, _ = RC.ltt_select(cf, {k: [g3[k][1], g3[k][2]] for k in cf}, {k: g3[k][3] for k in cf},
                                   (ALPHA_OC, ALPHA_C), DELTA, paths=make_paths(cf), score={k: g3[k][0]["F05"] for k in cf})
        meths_log.setdefault(f"L3_{seed}", {})["RC-EE (3-layer encoder)"] = list(sel3) if sel3 else None
        for s in D.EVAL_SETS:
            for name, kk in [("Multi-exit 3-layer, full depth", ("full_argmax",)),
                             ("RC-EE (3-layer encoder)", sel3[1:] if sel3 else None)]:
                if kk is None:
                    continue
                key = (s,) + tuple(kk)
                met, loc, lc, cst, dec = g3[key]
                hyp = [" ".join(S.T.apply_tags(M2[s][k]["src"], [V.tags[i] for i in ids]).split()) for k, ids in enumerate(dec)]
                p, r, f = S.official_m2(hyp, f"{DATA}/{D.EVAL_SETS[s]}") if not os.environ.get("NO_M2") else (None, None, None)
                rows_main.append({"seed": seed, "set": s, "method": name, "p1": kk[1] if len(kk) > 1 else "",
                                  "p2": kk[2] if len(kk) > 2 else "", **met, "cost": cst, "risk_oc": float(loc.mean()),
                                  "risk_c": float(lc.mean()), "M2_P": p, "M2_R": r, "M2_F05": f})
                if s == "qalb14_test":
                    per = [counts(s, k, ids) for k, ids in enumerate(dec)]
                    persent.append({"seed": seed, "method": name, "tp": [x["tp"] for x in per], "fp": [x["fp"] for x in per],
                                    "fn": [x["fn"] for x in per], "fe": [x["fe"] for x in per], "gkeep": [x["gkeep"] for x in per]})
        print("seed", seed, "3-layer selected", sel3, flush=True)
        _memo.clear()
    # ---------- single-head models (shallow, hybrid, single L6) ----------
    for kind, L, name in [("single", 3, "Shallow tagger (3 layers)"), ("hybrid", 3, "Transformer-BiGRU fusion (3+GRU)"),
                          ("single", 6, "Single-exit tagger (6 layers)")]:
        for d in seed_dirs(kind, L):
            if not os.path.exists(f"{d}/eval.pkl"):
                continue
            seed = int(d.split("_s")[-1])
            E = load(d)
            # certified gate on the static model: Learn-then-Test over lambda_e on the dev set (over-correction only)
            dv = E["sets"]["qalb14_dev"]["full"]
            gl, gf = {}, {}
            for le in LAM_EDIT:
                dec = [gate(c[:, -1], nk[:, -1], le) for c, nk in zip(dv["c"], dv["nk"])]
                met, loc = agg("qalb14_dev", dec)
                gl[le], gf[le] = [loc], met["F05"]
            gsel, _, _ = RC.ltt_select(LAM_EDIT, gl, {le: 1.0 for le in LAM_EDIT}, (ALPHA_OC,), DELTA,
                                       paths=[sorted(LAM_EDIT, reverse=True)], score=gf)
            bbest, bf = None, -1.0
            for b in np.arange(0, 0.51, 0.05):
                for mp in np.arange(0, 0.71, 0.1):
                    dec = [bias_dec(c[:, -1], p_[:, -1], nk[:, -1], b, mp) for c, p_, nk in zip(dv["c"], dv["nkp"], dv["nk"])]
                    fb = agg("qalb14_dev", dec)[0]["F05"]
                    if fb > bf:
                        bbest, bf = (round(b, 2), round(mp, 2)), fb
            for s in D.EVAL_SETS:
                fb_ = E["sets"][s]["full"]
                dec = [bias_dec(c[:, -1], p_[:, -1], nk[:, -1], *bbest) for c, p_, nk in zip(fb_["c"], fb_["nkp"], fb_["nk"])]
                met, loc = agg(s, dec)
                row = {"seed": seed, "set": s, "method": name + " + keep bias", "p1": bbest[0], "p2": bbest[1], **met,
                       "cost": static_cost(s, kind, L), "risk_oc": float(loc.mean()), "risk_c": float("nan")}
                hyp = [" ".join(S.T.apply_tags(M2[s][k]["src"], [V.tags[i] for i in ids]).split()) for k, ids in enumerate(dec)]
                row["M2_P"], row["M2_R"], row["M2_F05"] = S.official_m2(hyp, f"{DATA}/{D.EVAL_SETS[s]}") if not os.environ.get("NO_M2") else (None, None, None)
                rows_main.append(row)
                if s == "qalb14_test":
                    per = [counts(s, k, ids) for k, ids in enumerate(dec)]
                    persent.append({"seed": seed, "method": name + " + keep bias", "tp": [x["tp"] for x in per], "fp": [x["fp"] for x in per],
                                    "fn": [x["fn"] for x in per], "fe": [x["fe"] for x in per], "gkeep": [x["gkeep"] for x in per]})
            for s in D.EVAL_SETS:
                if gsel is not None:
                    f = E["sets"][s]["full"]
                    dec = [gate(c[:, -1], nk[:, -1], gsel) for c, nk in zip(f["c"], f["nk"])]
                    met, loc = agg(s, dec)
                    row = {"seed": seed, "set": s, "method": name + " + certified gate", "p1": gsel, "p2": "", **met,
                           "cost": static_cost(s, kind, L), "risk_oc": float(loc.mean()), "risk_c": float("nan")}
                    hyp = [" ".join(S.T.apply_tags(M2[s][k]["src"], [V.tags[i] for i in ids]).split()) for k, ids in enumerate(dec)]
                    row["M2_P"], row["M2_R"], row["M2_F05"] = S.official_m2(hyp, f"{DATA}/{D.EVAL_SETS[s]}") if not os.environ.get("NO_M2") else (None, None, None)
                    rows_main.append(row)
                    if s == "qalb14_test":
                        per = [counts(s, k, ids) for k, ids in enumerate(dec)]
                        persent.append({"seed": seed, "method": name + " + certified gate", "tp": [x["tp"] for x in per], "fp": [x["fp"] for x in per],
                                        "fn": [x["fn"] for x in per], "fe": [x["fe"] for x in per], "gkeep": [x["gkeep"] for x in per]})
                am = [x[:, -1] for x in E["sets"][s]["full"]["am"]]
                met, loc = agg(s, am)
                row = {"seed": seed, "set": s, "method": name, "p1": "", "p2": "", **met, "cost": static_cost(s, kind, L),
                       "risk_oc": float(loc.mean()), "risk_c": float("nan")}
                hyp = [" ".join(S.T.apply_tags(M2[s][k]["src"], [V.tags[i] for i in ids]).split()) for k, ids in enumerate(am)]
                row["M2_P"], row["M2_R"], row["M2_F05"] = S.official_m2(hyp, f"{DATA}/{D.EVAL_SETS[s]}") if not os.environ.get("NO_M2") else (None, None, None)
                rows_main.append(row)
            _memo.clear()
    import csv
    def dump(name, rows):
        if not rows:
            return
        keys = sorted({k for r in rows for k in r})
        with open(f"{OUT}/{name}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            for r in rows:
                w.writerow(r)
    dump("main_results", rows_main)
    dump("grid", rows_grid)
    dump("validity", rows_valid)
    dump("sensitivity", rows_sens)
    dump("exit_hist", rows_exit)
    dump("temperature", rows_temp)
    dump("ablation", rows_abl)
    dump("pr_tradeoff", rows_pr)
    dump("macs", rows_cat)
    dump("exit_by_category", [{"seed": a, "category": b, "exit_layer": c} for a, b, c in rows_layers])
    json.dump({str(k): v for k, v in selected.items()}, open(f"{OUT}/selected.json", "w"), default=str)
    json.dump(persent, open(f"{OUT}/per_sentence_test.json", "w"))
    json.dump(meths_log, open(f"{OUT}/baseline_choices.json", "w"), indent=1, default=str)


def make_paths(cfgs):
    """One fixed-sequence path per edit threshold, exit threshold descending."""
    by = {}
    for k in cfgs:
        by.setdefault((k[1], k[3]), []).append(k)
    return [sorted(v, key=lambda k: -k[2]) for _, v in sorted(by.items())]


def select_noexit(grid, a_oc):
    cfgs = [k for k in grid if k[0] == "qalb14_dev" and k[1] == "keep" and k[2] == 1.0]
    sel, _, _ = RC.ltt_select(cfgs, {k: [grid[k][1]] for k in cfgs}, {k: grid[k][3] for k in cfgs}, (a_oc,), DELTA,
                              paths=[sorted(cfgs, key=lambda k: -k[3])], score={k: grid[k][0]["F05"] for k in cfgs})
    return sel


def ltt_argmax_keep(grid, a_c):
    cfgs = [k for k in grid if k[0] == "qalb14_dev" and k[1] == "keep_argmax"]
    sel, _, _ = RC.ltt_select(cfgs, {k: [grid[k][2]] for k in cfgs}, {k: grid[k][3] for k in cfgs}, (a_c,), DELTA,
                              paths=[sorted(cfgs, key=lambda k: -k[2])], score={k: grid[k][0]["F05"] for k in cfgs})
    return sel


if __name__ == "__main__":
    main()
