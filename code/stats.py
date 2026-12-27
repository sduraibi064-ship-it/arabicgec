"""Significance tests. usage: python stats.py RESULTS_DIR
Paired bootstrap over test sentences (per seed) for F0.5 and OCR differences
between RC-EE and each baseline; Wilcoxon signed-rank over sentences for CPU
time; Holm correction; Cliff's delta for CPU time."""
import sys
import json
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

RES = sys.argv[1]
per = json.load(open(f"{RES}/per_sentence_test.json"))
B = 10000


def f05(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 1.0
    r = tp / (tp + fn) if tp + fn else 1.0
    return 1.25 * p * r / (0.25 * p + r) if p + r else 0.0


def holm(ps):
    order = np.argsort(ps)
    m = len(ps)
    adj = np.empty(m)
    run = 0
    for k, i in enumerate(order):
        run = max(run, (m - k) * ps[i])
        adj[i] = min(1.0, run)
    return adj


def cliffs(a, b):
    """Paired dominance effect size for matched batches: P(a_i > b_i) - P(a_i < b_i),
    in [-1, 1] (the matched-pairs analogue of Cliff's delta)."""
    a, b = np.asarray(a), np.asarray(b)
    return float((a > b).mean() - (a < b).mean())


out, rows = {}, []
by = {}
for r in per:
    by.setdefault(r["seed"], {})[r["method"]] = {k: np.array(r[k]) for k in ("tp", "fp", "fn", "fe", "gkeep")}
rng = np.random.default_rng(0)
for seed, M in by.items():
    if "RC-EE (ours)" not in M:
        continue
    o = M["RC-EE (ours)"]
    n = len(o["tp"])
    idx = rng.integers(0, n, size=(B, n))
    for meth, b in M.items():
        if meth == "RC-EE (ours)":
            continue
        d_obs = f05(o["tp"].sum(), o["fp"].sum(), o["fn"].sum()) - f05(b["tp"].sum(), b["fp"].sum(), b["fn"].sum())
        oc_o, oc_b = o["fe"].sum() / o["gkeep"].sum(), b["fe"].sum() / b["gkeep"].sum()
        def F_(x):
            tp, fp, fn = x["tp"][idx].sum(1), x["fp"][idx].sum(1), x["fn"][idx].sum(1)
            p_ = np.where(tp + fp > 0, tp / np.maximum(tp + fp, 1), 1.0)
            r_ = np.where(tp + fn > 0, tp / np.maximum(tp + fn, 1), 1.0)
            return np.where(p_ + r_ > 0, 1.25 * p_ * r_ / np.maximum(0.25 * p_ + r_, 1e-12), 0.0)
        dF = F_(o) - F_(b)
        dO = o["fe"][idx].sum(1) / o["gkeep"][idx].sum(1) - b["fe"][idx].sum(1) / b["gkeep"][idx].sum(1)
        pF = min(1.0, 2 * min((dF <= 0).mean(), (dF >= 0).mean()) + 1 / B)
        pO = min(1.0, 2 * min((dO <= 0).mean(), (dO >= 0).mean()) + 1 / B)
        rows.append({"seed": seed, "baseline": meth, "dF05": d_obs, "p_F05": pF, "dOCR": oc_o - oc_b, "p_OCR": pO})
S = pd.DataFrame(rows)
if len(S):
    # Holm correction across the five seeds of each comparison
    S["p_F05_holm"] = S.groupby("baseline").p_F05.transform(lambda x: holm(x.values))
    S["p_OCR_holm"] = S.groupby("baseline").p_OCR.transform(lambda x: holm(x.values))
    S.to_csv(f"{RES}/stats_bootstrap.csv", index=False)
    full = S[S.baseline == "Full-depth tagger"]
    out["PvalOCRFull"] = float(full.p_OCR_holm.max())
    out["SeedsOCRLower"] = int((full.dOCR < 0).sum())
    out["PvalFFullMax"] = float(full.p_F05_holm.max())
# CPU time
try:
    tim = pd.read_csv(f"{RES}/timing.csv")
    t = tim[(tim.threads == 1) & (tim.batch_size > 1)]
    trow = []
    for seed, g in t.groupby("seed"):
        piv = g.pivot_table(index="batch", columns="method", values="cpu_s")
        if "RC-EE (ours)" not in piv:
            continue
        for meth in piv.columns:
            if meth == "RC-EE (ours)":
                continue
            a, b = piv["RC-EE (ours)"].values, piv[meth].values
            st = wilcoxon(a, b)
            trow.append({"seed": seed, "baseline": meth, "median_diff_ms": float(np.median(a - b) * 1000),
                         "p": float(st.pvalue), "cliffs_delta": float(cliffs(a, b))})
    T = pd.DataFrame(trow)
    if len(T):
        T["p_holm"] = T.groupby("baseline").p.transform(lambda x: holm(x.values))  # across the five seeds of each comparison
        T.to_csv(f"{RES}/stats_cpu.csv", index=False)
        f = T[T.baseline == "Full-depth tagger"]
        out["PvalCPUFull"] = float(f.p_holm.max())
        out["CliffCPUFull"] = float(f.cliffs_delta.mean())
        out["NBatches"] = int(t.batch.nunique())
    # right-sizing comparison: RC-EE on the 3-layer encoder vs the static 3-layer tagger,
    # batched (over batches) and single-sentence (over sentences), Holm over seeds
    for tag, tt in [("Batch", tim[(tim.threads == 1) & (tim.batch_size > 1)]),
                    ("Single", tim[(tim.threads == 1) & (tim.batch_size == 1)])]:
        rr = []
        for seed, g in tt.groupby("seed"):
            piv = g.pivot_table(index="batch", columns="method", values="cpu_s")
            a3, s3 = "RC-EE (3-layer encoder)", "Shallow tagger (3 layers)"
            if a3 not in piv or s3 not in piv:
                continue
            a, b = piv[a3].values, piv[s3].values
            rr.append({"seed": seed, "setting": tag, "rel_change_pct": float((a.sum() / b.sum() - 1) * 100),
                       "p": float(wilcoxon(a, b).pvalue), "cliffs_delta": float(cliffs(a, b))})
        R3 = pd.DataFrame(rr)
        if len(R3):
            R3["p_holm"] = holm(R3.p.values)
            R3.to_csv(f"{RES}/stats_cpu_three_{tag}.csv", index=False)
            out[f"PvalThreeVsShallow{tag}"] = float(R3.p_holm.max())
            out[f"SeedsThreeFaster{tag}"] = int((R3.rel_change_pct < 0).sum())
            out[f"SeedsThreeFasterSig{tag}"] = int(((R3.rel_change_pct < 0) & (R3.p_holm < 0.05)).sum())
            out[f"SeedsThreeSlowerSig{tag}"] = int(((R3.rel_change_pct > 0) & (R3.p_holm < 0.05)).sum())
            out[f"CliffThreeVsShallow{tag}"] = float(R3.cliffs_delta.mean())
except FileNotFoundError:
    pass
# hierarchical bootstrap (seeds, then batches/sentences within seed) of the pooled CPU-time ratio
def hboot(tt, a_m, b_m, B=2000, rng=np.random.default_rng(0)):
    per = []
    for seed, g in tt.groupby("seed"):
        piv = g.pivot_table(index="batch", columns="method", values="cpu_s")
        if a_m in piv and b_m in piv:
            per.append((piv[a_m].values, piv[b_m].values))
    obs = sum(a.sum() for a, _ in per) / sum(b.sum() for _, b in per) - 1
    rs = []
    for _ in range(B):
        sa = sb = 0.0
        for k in rng.integers(0, len(per), len(per)):
            a, b = per[k]
            ii = rng.integers(0, len(a), len(a))
            sa += a[ii].sum(); sb += b[ii].sum()
        rs.append(sa / sb - 1)
    lo, hi = np.percentile(rs, [2.5, 97.5])
    return 100 * obs, 100 * lo, 100 * hi
try:
    for tag, tt in [("Batch", tim[(tim.threads == 1) & (tim.batch_size > 1)]),
                    ("Single", tim[(tim.threads == 1) & (tim.batch_size == 1)])]:
        for nm, a_m, b_m in [("SixVsFull", "RC-EE (ours)", "Full-depth tagger"),
                             ("ThreeVsShallow", "RC-EE (3-layer encoder)", "Shallow tagger (3 layers)"),
                             ("Noise", "RC-EE (ours), repeat", "RC-EE (ours)")]:
            o_, l_, h_ = hboot(tt, a_m, b_m)
            out[f"HB{nm}{tag}"], out[f"HB{nm}{tag}Lo"], out[f"HB{nm}{tag}Hi"] = o_, l_, h_
except NameError:
    pass
# hierarchical bootstrap (seeds, then sentences) of quality differences between paired systems;
# F0.5 here is the exact-match edit-level score computed from per-sentence counts
def hq(a_m, b_m, Bq=2000, rng=np.random.default_rng(1)):
    pairs = [(M[a_m], M[b_m]) for M in by.values() if a_m in M and b_m in M]
    if not pairs:
        return None
    def stat(sel):
        A = {k: sum(p[0][k][ii].sum() for p, ii in sel) for k in ("tp", "fp", "fn", "fe", "gkeep")}
        Bb = {k: sum(p[1][k][ii].sum() for p, ii in sel) for k in ("tp", "fp", "fn", "fe", "gkeep")}
        return (100 * (f05(A["tp"], A["fp"], A["fn"]) - f05(Bb["tp"], Bb["fp"], Bb["fn"])),
                100 * (A["fe"] / A["gkeep"] - Bb["fe"] / Bb["gkeep"]))
    obs = stat([(p, np.arange(len(p[0]["tp"]))) for p in pairs])
    rs = []
    for _ in range(Bq):
        sel = []
        for k in rng.integers(0, len(pairs), len(pairs)):
            p = pairs[k]
            sel.append((p, rng.integers(0, len(p[0]["tp"]), len(p[0]["tp"]))))
        rs.append(stat(sel))
    rs = np.array(rs)
    return obs, np.percentile(rs, [2.5, 97.5], axis=0)
for nm, a_m, b_m in [("ShallowGateVsBias", "Shallow tagger (3 layers) + certified gate", "Shallow tagger (3 layers) + keep bias"),
                     ("ShallowGateVsArgmax", "Shallow tagger (3 layers) + certified gate", "Shallow tagger (3 layers)"),
                     ("HybridGateVsBias", "Transformer-BiGRU fusion (3+GRU) + certified gate", "Transformer-BiGRU fusion (3+GRU) + keep bias"),
                     ("HybridGateVsArgmax", "Transformer-BiGRU fusion (3+GRU) + certified gate", "Transformer-BiGRU fusion (3+GRU)"),
                     ("OursVsBias", "RC-EE (ours)", "Keep-bias tagger"), ("OursVsFull", "RC-EE (ours)", "Full-depth tagger")]:
    r_ = hq(a_m, b_m)
    if r_ is None:
        continue
    (dF, dO), ci = r_
    out[f"HQ{nm}F"], out[f"HQ{nm}FLo"], out[f"HQ{nm}FHi"] = float(dF), float(ci[0, 0]), float(ci[1, 0])
    out[f"HQ{nm}O"], out[f"HQ{nm}OLo"], out[f"HQ{nm}OHi"] = float(dO), float(ci[0, 1]), float(ci[1, 1])
json.dump(out, open(f"{RES}/stats.json", "w"), indent=1)
print(out)
