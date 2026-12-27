"""Uncertainty evaluation of inference processor time (GUM / GUM-S1 / ISO 5725 terms).

Measurand Y(m, b, h): mean process CPU time per sentence of method m on the
QALB-2014 test input (b = 32: all 968 sentences in length-sorted batches of 32;
b = 1: a fixed 300-sentence subset spread evenly over length), single intra-op
thread, host h. Per seed s the measured value is
    Y_s = sum_k median_r cpu(s, r, k) / N
(median over the repetitions r of batch k), the estimator of the original protocol.

Components
  Type A  between-seed (model instance and run): u_A = sd(Y_s) / sqrt(S), nu = S-1
          repeatability within seed (ISO 5725): s_r from per-repetition totals
  Type B  clock quantisation: rectangular, half-width q/2 per reading, two
          readings per call (q = empirical minimum step of the clock)
          residual warm-up bias: rectangular, half-width = |rel. difference of
          repetition 0 vs repetitions 1..R-1| x Y
  Reproducibility across hosts: two hosts, s_H from |Y_A - Y_B|

Ratios R = Y_a / Y_b (savings) are evaluated by Monte Carlo (JCGM 101):
per-seed ratios give the Type A part (scaled-shifted t, nu = S-1); the warm-up
terms enter as independent rectangular factors; 10^6 trials; probabilistically
symmetric 95 % coverage interval.

usage: python metro_analysis.py RESULTS_DIR      (writes RESULTS_DIR/metrology/*.csv, *.json)
"""
import os
import sys
import json
import glob
import numpy as np
import pandas as pd
from scipy import stats

RES = sys.argv[1]
MET = f"{RES}/metrology"
S = [1, 2, 3, 4, 5]
RNG = np.random.default_rng(20261226)
NMC = 1_000_000

COMPARISONS = [
    ("EE6", "RC-EE (ours)", "Full-depth tagger", "six-layer early exit vs its full depth"),
    ("EE3", "RC-EE (3-layer encoder)", "Multi-exit 3-layer, full depth", "three-layer early exit vs its full depth"),
    ("EE3vsShallow", "RC-EE (3-layer encoder)", "Shallow tagger (3 layers)", "three-layer early exit vs single-head three-layer tagger"),
    ("Int8", "Shallow tagger (3 layers), int8", "Shallow tagger (3 layers)", "int8 vs fp32 three-layer tagger"),
    ("RightSize", "Shallow tagger (3 layers)", "Full-depth tagger", "three-layer vs six-layer tagger"),
    ("Hybrid", "Transformer-BiGRU fusion (3+GRU)", "Shallow tagger (3 layers)", "Transformer-BiGRU vs three-layer tagger"),
    ("Null", "RC-EE (ours), repeat", "RC-EE (ours)", "same configuration timed twice (null control)"),
]


def load_new(b):
    reps = pd.concat([pd.read_csv(f"{MET}/b{b}_s{s}_reps.csv") for s in S])
    env = {s: json.load(open(f"{MET}/b{b}_s{s}_env.json")) for s in S}
    return reps, env


def per_seed(reps, col="cpu_s"):
    """Y_s per (method, seed): sum over batches of the median over repetitions / N."""
    med = reps.groupby(["method", "seed", "batch"]).agg(t=(col, "median"), n=("n_sent", "first")).reset_index()
    y = med.groupby(["method", "seed"]).agg(t=("t", "sum"), n=("n", "sum")).reset_index()
    y["Y"] = y.t / y.n
    return y[["method", "seed", "Y"]]


def per_rep_totals(reps, col="cpu_s"):
    t = reps.groupby(["method", "seed", "rep"]).agg(t=(col, "sum"), n=("n_sent", "sum")).reset_index()
    t["Tv"] = t.t / t.n
    return t


def warm_bias(reps):
    """relative difference of repetition 0 against the mean of repetitions 1..R-1, per method (pooled over seeds)."""
    t = per_rep_totals(reps)
    out = {}
    for m, g in t.groupby("method"):
        r0 = g[g.rep == 0].Tv.mean()
        rr = g[g.rep > 0].Tv.mean()
        out[m] = abs(r0 / rr - 1)
    return out


def budget(reps, env, b):
    y = per_seed(reps)
    tot = per_rep_totals(reps)
    wb = warm_bias(reps)
    q = np.median([env[s]["clocks"]["process_time"]["empirical_min_step"] for s in S])
    rows = []
    for m, g in y.groupby("method"):
        Y = g.Y.mean()
        uA = g.Y.std(ddof=1) / np.sqrt(len(g))
        # ISO 5725 one-way components from per-repetition totals
        tg = tot[tot.method == m]
        R = tg.rep.nunique()
        ms_w = tg.groupby("seed").Tv.var(ddof=1).mean()
        ms_b = R * tg.groupby("seed").Tv.mean().var(ddof=1)
        s_r = np.sqrt(ms_w)
        s_L = np.sqrt(max(0.0, (ms_b - ms_w) / R))
        nb = reps[(reps.method == m) & (reps.seed == 1) & (reps.rep == 0)].shape[0]
        N = reps[(reps.method == m) & (reps.seed == 1) & (reps.rep == 0)].n_sent.sum()
        u_res = np.sqrt(nb) * (q / np.sqrt(6)) / N  # two readings per call, rectangular q/2 each
        u_warm = wb[m] * Y / np.sqrt(3)
        uc = np.sqrt(uA ** 2 + u_res ** 2 + u_warm ** 2)
        nu_eff = uc ** 4 / (uA ** 4 / (len(g) - 1))  # Type B with infinite dof
        k95 = stats.t.ppf(0.975, nu_eff)
        s_inst = g.Y.std(ddof=1)
        pred = stats.t.ppf(0.975, len(g) - 1) * s_inst * np.sqrt(1 + 1 / len(g))
        rows.append({"batch_size": b, "method": m, "Y_ms": 1e3 * Y, "pred95_ms": 1e3 * pred, "pred95_rel_pct": 100 * pred / Y, "uA_ms": 1e3 * uA, "u_res_ms": 1e3 * u_res,
                     "u_warm_ms": 1e3 * u_warm, "uc_ms": 1e3 * uc, "uc_rel_pct": 100 * uc / Y,
                     "nu_eff": nu_eff, "k95": k95, "U95_ms": 1e3 * k95 * uc, "U_k2_ms": 2e3 * uc,
                     "s_r_ms": 1e3 * s_r, "s_L_ms": 1e3 * s_L, "s_R_ms": 1e3 * np.sqrt(s_r ** 2 + s_L ** 2),
                     "warm_rel_pct": 100 * wb[m], "clock_step_s": q, "n_batches": nb, "N": int(N)})
    return pd.DataFrame(rows), y, wb


def mc_ratio(y, wb, a, bname, h=0.0):
    ya = y[y.method == a].set_index("seed").Y
    yb = y[y.method == bname].set_index("seed").Y
    r = (ya / yb).dropna()
    n = len(r)
    rbar, sr = r.mean(), r.std(ddof=1)
    draw = rbar + sr / np.sqrt(n) * RNG.standard_t(n - 1, NMC)
    fa = 1 + RNG.uniform(-wb[a], wb[a], NMC)
    fb = 1 + RNG.uniform(-wb[bname], wb[bname], NMC)
    fh = 1 + RNG.uniform(-h, h, NMC) if h > 0 else 1.0  # labelling offset of the harness (null controls)
    R = draw * fa / fb * fh
    lo, hi = np.quantile(R, [0.025, 0.975])
    G = rbar + sr / np.sqrt(n) * np.random.default_rng(7).standard_normal(NMC)
    GW = G * fa / fb
    glo, ghi = np.quantile(G, [0.025, 0.975]); gwlo, gwhi = np.quantile(GW, [0.025, 0.975])
    return {"gauss_lo": float(glo), "gauss_hi": float(ghi), "gauss_w_lo": float(gwlo), "gauss_w_hi": float(gwhi),
            "R": float(np.mean(R)), "u": float(np.std(R)), "lo": float(lo), "hi": float(hi),
            "saving_pct": 100 * (1 - float(np.mean(R))), "saving_lo": 100 * (1 - hi), "saving_hi": 100 * (1 - lo),
            "resolved": bool(hi < 1 or lo > 1), "per_seed": [float(v) for v in r.values],
            "gum_R": float(rbar), "gum_u": float(np.sqrt(sr ** 2 / n + (rbar ** 2) * (wb[a] ** 2 + wb[bname] ** 2) / 3))}


def bland_altman(reps, b):
    out = []
    for other in ("wall_s", "thread_s"):
        d = 100 * (reps[other] - reps.cpu_s) / ((reps[other] + reps.cpu_s) / 2)
        out.append({"batch_size": b, "pair": f"{other} - cpu_s", "n": len(d), "bias_pct": d.mean(), "sd_pct": d.std(ddof=1),
                    "loa_lo_pct": d.mean() - 1.96 * d.std(ddof=1), "loa_hi_pct": d.mean() + 1.96 * d.std(ddof=1),
                    "median_pct": d.median(), "p99_abs_pct": np.quantile(np.abs(d), 0.99)})
    return out


def old_host(b):
    """host A (original runs): per-batch medians already stored."""
    if b == 32:
        old = pd.concat([pd.read_csv(f"{RES}/timing_s{s}.csv") for s in S])
    else:
        old = pd.concat([pd.read_csv(f"{RES}/timing_b1_s{s}.csv") for s in S])
    return old


def main():
    out = {}
    allbud, alls, ba, cmp_rows, host_rows = [], {}, [], [], []
    for b in (32, 1):
        reps, env = load_new(b)
        bud, y, wb = budget(reps, env, b)
        allbud.append(bud)
        alls[b] = (y, wb)
        ba += bland_altman(reps, b)
        ys = y.set_index(["method", "seed"]).Y
        offs = [(ys["RC-EE (ours), repeat"] / ys["RC-EE (ours)"]).mean() - 1, (ys["CALM-style exit"] / ys["RC-EE (ours)"]).mean() - 1]
        h = float(np.mean(np.abs(offs)))
        out[f"harness_offset_b{b}"] = h
        for key, a, c, lab in COMPARISONS:
            res = mc_ratio(y, wb, a, c, h=h)
            cmp_rows.append({"batch_size": b, "key": key, "a": a, "b": c, "label": lab, **{k: v for k, v in res.items() if k != "per_seed"},
                             "per_seed": ";".join(f"{v:.4f}" for v in res["per_seed"])})
        # host comparison: same estimator on host A
        old = old_host(b)
        if b == 1:  # restrict host A to the 300-sentence subset of host B
            subset = sorted(set(int(j * 968 / 300) for j in range(300)))
            old = old[old.batch.isin(subset)]
        ya = old.groupby(["method", "seed"]).apply(lambda g: g.cpu_s.sum() / g.n_sent.sum(), include_groups=False).rename("Y").reset_index()
        # host A kept the median of REPS_A repetitions per batch (7 in batches, 3 for single sentences);
        # compare with host B through the same estimator: the median of its first REPS_A repetitions
        reps_a = 7 if b == 32 else 3
        yc = per_seed(reps[reps.rep < reps_a]) if reps_a < reps.rep.nunique() else y
        for m in sorted(set(ya.method) & set(y.method)):
            A = ya[ya.method == m].Y
            B = yc[yc.method == m].Y
            uA_A = A.std(ddof=1) / np.sqrt(len(A))
            UA = stats.t.ppf(0.975, len(A) - 1) * uA_A
            UB = bud[bud.method == m].U95_ms.iloc[0] / 1e3 * B.mean() / bud[bud.method == m].Y_ms.iloc[0] * 1e3
            En = (A.mean() - B.mean()) / np.sqrt(UA ** 2 + UB ** 2)
            host_rows.append({"batch_size": b, "method": m, "Y_hostA_ms": 1e3 * A.mean(), "U_hostA_ms": 1e3 * UA,
                              "Y_hostB_ms": 1e3 * B.mean(), "U_hostB_ms": 1e3 * UB, "En": En,
                              "rel_diff_pct": 100 * (A.mean() / B.mean() - 1),
                              "s_host_ms": 1e3 * abs(A.mean() - B.mean()) / np.sqrt(2), "reps_compared": reps_a,
                              "rel_diff_7rep_pct": 100 * (A.mean() / y[y.method == m].Y.mean() - 1)})
        for key, a, c, lab in COMPARISONS:
            if key == "Null" and b == 1 and "RC-EE (ours), repeat" not in set(ya.method):
                continue
            ra = (ya[ya.method == a].set_index("seed").Y / ya[ya.method == c].set_index("seed").Y).dropna()
            rb = (yc[yc.method == a].set_index("seed").Y / yc[yc.method == c].set_index("seed").Y).dropna()
            if len(ra) < 2:
                continue
            Ua = stats.t.ppf(0.975, len(ra) - 1) * ra.std(ddof=1) / np.sqrt(len(ra))
            Ub = stats.t.ppf(0.975, len(rb) - 1) * rb.std(ddof=1) / np.sqrt(len(rb))
            host_rows.append({"batch_size": b, "method": f"ratio:{key}", "Y_hostA_ms": ra.mean(), "U_hostA_ms": Ua,
                              "Y_hostB_ms": rb.mean(), "U_hostB_ms": Ub,
                              "En": (ra.mean() - rb.mean()) / np.sqrt(Ua ** 2 + Ub ** 2),
                              "rel_diff_pct": 100 * (ra.mean() / rb.mean() - 1), "s_host_ms": abs(ra.mean() - rb.mean()) / np.sqrt(2)})
    bud = pd.concat(allbud, ignore_index=True)
    # between-session component (host B). Session 1: main campaign; session 2: crossed runs 1-4;
    # session 3: crossed runs 5-6 and single sentences for seeds 1-2 (results/metrology/session3).
    def _xmean(files):
        xr = pd.concat([pd.read_csv(f) for f in files])
        tx = xr.groupby(["method", "seed", "run", "rep"]).agg(t=("cpu_s", "sum"), n=("n_sent", "sum")).reset_index()
        return (tx.t / tx.n).groupby(tx.method).mean()
    reps32, _ = load_new(32)
    s1 = per_rep_totals(reps32).groupby("method").Tv.mean()
    f2 = sorted(glob.glob(f"{MET}/crossed/b32_run*.csv"))
    f3 = sorted(glob.glob(f"{MET}/session3/b32_run*.csv"))
    sess_rows = []
    if f2:
        s2 = _xmean(f2)
        d12 = (s2 / s1.reindex(s2.index) - 1).abs()
        s3 = _xmean(f3) if f3 else None
        for m in s2.index:
            row = {"method": m, "s1_ms": 1e3 * s1[m], "s2_ms": 1e3 * s2[m], "d12_pct": 100 * d12[m]}
            if s3 is not None and m in s3.index:
                row["s3_ms"] = 1e3 * s3[m]
                row["d13_pct"] = 100 * (s3[m] / s1[m] - 1)
                v = np.array([s1[m], s2[m], s3[m]])
                row["s_sess_rel"] = v.std(ddof=1) / v.mean()
            sess_rows.append(row)
        sess = pd.DataFrame(sess_rows).set_index("method")
        for i, x in bud.iterrows():
            if x.batch_size != 32:
                continue
            m = x.method
            # (a) two-session budget, rectangular half-width |d12|: kept for the out-of-sample test
            d = sess.d12_pct.get(m, sess.d12_pct.max()) / 100
            us2 = d * x.Y_ms / np.sqrt(3)
            uc2 = np.sqrt(x.uc_ms ** 2 + us2 ** 2)
            k2 = stats.t.ppf(0.975, uc2 ** 4 / (x.uA_ms ** 4 / 4))
            bud.loc[i, "U_2sess_ms"] = k2 * uc2
            bud.loc[i, "sess_observed"] = m in sess.index
            # (b) final budget: rectangular, half-width = largest relative difference between any two sessions
            if "s3_ms" in sess:
                dp = sess[["s1_ms", "s2_ms", "s3_ms"]].apply(lambda v: v.max() / v.min() - 1, axis=1)
                dd = dp.get(m, dp.max())
            else:
                dd = d
            us = dd * x.Y_ms / np.sqrt(3)
            uct = np.sqrt(x.uc_ms ** 2 + us ** 2)
            nu = uct ** 4 / (x.uA_ms ** 4 / 4)
            kt = stats.t.ppf(0.975, nu)
            bud.loc[i, "u_sess_ms"] = us
            bud.loc[i, "uc_tot_ms"] = uct
            bud.loc[i, "nu_tot"] = nu
            bud.loc[i, "k_tot"] = kt
            bud.loc[i, "U_tot_ms"] = kt * uct
            bud.loc[i, "d_sess_pct"] = 100 * dd
        sess.to_csv(f"{MET}/sessions_b32.csv")
    # single sentences: session 1 (main) vs session 3, seeds 1-2, same median-based estimator
    f3s = sorted(glob.glob(f"{MET}/session3/b1_s*_reps.csv"))
    if f3s:
        r3 = pd.concat([pd.read_csv(f) for f in f3s])
        y3 = per_seed(r3).set_index(["method", "seed"]).Y
        reps1, _ = load_new(1)
        y1 = per_seed(reps1[reps1.seed.isin(r3.seed.unique())]).set_index(["method", "seed"]).Y
        dS = (y3 / y1.reindex(y3.index)).groupby(level=0).mean() - 1
        dS.rename("d13_pct").mul(100).to_frame().to_csv(f"{MET}/sessions_b1.csv")
        for i, x in bud.iterrows():
            if x.batch_size != 1 or x.method not in dS.index:
                continue
            us = abs(dS[x.method]) * x.Y_ms / np.sqrt(3)
            uct = np.sqrt(x.uc_ms ** 2 + us ** 2)
            nu = uct ** 4 / (x.uA_ms ** 4 / 4)
            kt = stats.t.ppf(0.975, nu)
            bud.loc[i, "sess_observed"] = True
            bud.loc[i, "d_sess_pct"] = 100 * abs(dS[x.method])
            bud.loc[i, "u_sess_ms"] = us
            bud.loc[i, "uc_tot_ms"] = uct
            bud.loc[i, "nu_tot"] = nu
            bud.loc[i, "k_tot"] = kt
            bud.loc[i, "U_tot_ms"] = kt * uct
    bud.to_csv(f"{MET}/uncertainty_budget.csv", index=False)
    pd.DataFrame(cmp_rows).to_csv(f"{MET}/ratios_mc.csv", index=False)
    # minimum detectable effect of a paired t-test on the per-seed ratios (alpha = 0.05 two-sided, power 0.8)
    mde = []
    for r in cmp_rows:
        v = np.array([float(x) for x in r["per_seed"].split(";")])
        n = len(v); sd = v.std(ddof=1)
        mde.append({"batch_size": r["batch_size"], "key": r["key"], "n_seeds": n, "sd_ratio": sd,
                    "MDE_pct": 100 * (stats.t.ppf(0.975, n - 1) + stats.t.ppf(0.8, n - 1)) * sd / np.sqrt(n),
                    "observed_saving_pct": r["saving_pct"], "resolved": r["resolved"]})
    pd.DataFrame(mde).to_csv(f"{MET}/power_mde.csv", index=False)
    r32, _ = load_new(32)
    y0 = r32[r32.rep == 0].groupby(["method", "seed"]).cpu_s.sum()
    yr = r32[r32.rep > 0].groupby(["method", "seed", "batch"]).cpu_s.median().groupby(["method", "seed"]).sum()
    wr = []
    for key, a_, c_, lab in COMPARISONS:
        if a_ in y0.index.get_level_values(0) and c_ in y0.index.get_level_values(0):
            e = 100 * ((y0[a_] / y0[c_]) / (yr[a_] / yr[c_]) - 1)
            wr.append({"key": key, "mean_pct": e.mean(), "min_pct": e.min(), "max_pct": e.max()})
    pd.DataFrame(wr).to_csv(f"{MET}/warm_ratio.csv", index=False)
    json.dump(out, open(f"{MET}/harness_offset.json", "w"), indent=1)
    pd.DataFrame(ba).to_csv(f"{MET}/bland_altman.csv", index=False)
    pd.DataFrame(host_rows).to_csv(f"{MET}/host_reproducibility.csv", index=False)
    # repetition-level spread per method: relative deviation of every repetition from its batch median
    rows = []
    for b in (32, 1):
        reps, _ = load_new(b)
        med = reps.groupby(["method", "seed", "batch"]).cpu_s.transform("median")
        reps = reps.assign(dev=100 * (reps.cpu_s / med - 1))
        for m, g in reps.groupby("method"):
            q = np.quantile(g.dev, [0.05, 0.25, 0.5, 0.75, 0.95])
            agg = g.groupby(["seed", "batch"]).cpu_s.agg(["mean", "median"]).groupby("seed").sum()
            mm = 100 * (agg["mean"] / agg["median"] - 1)
            rows.append({"batch_size": b, "method": m, "q05": q[0], "q25": q[1], "q50": q[2], "q75": q[3], "q95": q[4],
                         "mad_pct": np.median(np.abs(g.dev)), "mean_vs_median_pct": float(mm.mean()),
                         "mean_vs_median_max_pct": float(mm.max())})
    pd.DataFrame(rows).to_csv(f"{MET}/rep_spread.csv", index=False)
    pd.set_option("display.width", 250)
    print(bud.round(4).to_string(index=False))
    print(pd.DataFrame(cmp_rows).drop(columns=["per_seed"]).round(4).to_string(index=False))
    print(pd.DataFrame(ba).round(3).to_string(index=False))
    print(pd.DataFrame(host_rows).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
