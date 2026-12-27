"""Variance components of the crossed seed x run campaign (balanced two-way random-effects ANOVA
with replication: seed, run, seed x run, repetition). Measured value per (seed, run, rep):
T = sum_k cpu(k) / N for a method; components from expected mean squares.
usage: python metro_crossed_analysis.py RESULTS_DIR
"""
import sys, glob, json
import numpy as np
import pandas as pd

RES = sys.argv[1]
d = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{RES}/metrology/crossed/b32_run*.csv"))])
stat = [json.load(open(f)) for f in sorted(glob.glob(f"{RES}/metrology/crossed/b32_run*_stat.json"))]


def components(T):
    """T: array [S, R, n] -> dict of variance components (ANOVA estimates, truncated at 0)."""
    S, R, n = T.shape
    g = T.mean()
    ms = T.mean(axis=(1, 2)); mr = T.mean(axis=(0, 2)); msr = T.mean(axis=2)
    SSs = R * n * ((ms - g) ** 2).sum(); SSr = S * n * ((mr - g) ** 2).sum()
    SSsr = n * ((msr - ms[:, None] - mr[None, :] + g) ** 2).sum(); SSe = ((T - msr[:, :, None]) ** 2).sum()
    MSs, MSr = SSs / (S - 1), SSr / (R - 1); MSsr = SSsr / ((S - 1) * (R - 1)); MSe = SSe / (S * R * (n - 1))
    v_e = MSe; v_sr = max(0, (MSsr - MSe) / n); v_s = max(0, (MSs - MSsr) / (R * n)); v_r = max(0, (MSr - MSsr) / (S * n))
    return {"mean": g, "var_seed": v_s, "var_run": v_r, "var_seed_run": v_sr, "var_rep": v_e,
            "MS_seed": MSs, "MS_run": MSr, "MS_sxr": MSsr, "MS_rep": MSe}


tot = d.groupby(["method", "seed", "run", "rep"]).agg(t=("cpu_s", "sum"), n=("n_sent", "sum")).reset_index()
tot["T"] = tot.t / tot.n
rows = []
for m, g in tot.groupby("method"):
    S, R, n = g.seed.nunique(), g.run.nunique(), g.rep.nunique()
    T = g.sort_values(["seed", "run", "rep"]).T.values if False else g.sort_values(["seed", "run", "rep"])["T"].values.reshape(S, R, n)
    c = components(T)
    tv = c["var_seed"] + c["var_run"] + c["var_seed_run"] + c["var_rep"]
    from scipy import stats as _st2
    up = (S - 1) * c["MS_seed"] / _st2.chi2.ppf(0.05, S - 1) / (R * n)
    rows.append({"method": m, "mean_ms": 1e3 * c["mean"], "sd_seed_up95_pct": 100 * np.sqrt(up) / c["mean"], **{f"sd_{k[4:]}_pct": 100 * np.sqrt(c[k]) / c["mean"] for k in ("var_seed", "var_run", "var_seed_run", "var_rep")},
                 **{f"share_{k[4:]}": c[k] / tv if tv else np.nan for k in ("var_seed", "var_run", "var_seed_run", "var_rep")}})
out = pd.DataFrame(rows)
# ratios per (seed, run, rep) against a reference method
pairs = [("RC-EE (ours)", "Full-depth tagger", "EE6"), ("RC-EE (3-layer encoder)", "Shallow tagger (3 layers)", "EE3vsShallow"),
         ("RC-EE (3-layer encoder)", "Multi-exit 3-layer, full depth", "EE3"), ("Shallow tagger (3 layers), int8", "Shallow tagger (3 layers)", "Int8"),
         ("Shallow tagger (3 layers)", "Full-depth tagger", "RightSize")]
piv = tot.pivot_table(index=["seed", "run", "rep"], columns="method", values="T")
rrows = []
for a, b, key in pairs:
    q = (piv[a] / piv[b]).reset_index().rename(columns={0: "Q"}).sort_values(["seed", "run", "rep"])
    S, R, n = q.seed.nunique(), q.run.nunique(), q.rep.nunique()
    c = components(q.iloc[:, -1].values.reshape(S, R, n))
    tv = c["var_seed"] + c["var_run"] + c["var_seed_run"] + c["var_rep"]
    # uncertainty of the mean ratio from seed and run means (two-way random model): var(mean) ~ MS_seed/(R n S) + MS_run/(S n R) - MS_sxr/(S R n)
    var_mean = max((c["MS_seed"] + c["MS_run"] - c["MS_sxr"]) / (S * R * n), c["MS_sxr"] / (S * R * n))
    from scipy import stats as _st
    tq = _st.t.ppf(0.975, min(S, R) - 1)  # conservative degrees of freedom
    rrows.append({"key": key, "Q": c["mean"], "u_Q": np.sqrt(var_mean), "nu": min(S, R) - 1,
                  "Q_lo": c["mean"] - tq * np.sqrt(var_mean), "Q_hi": c["mean"] + tq * np.sqrt(var_mean), **{f"sd_{k[4:]}_pct": 100 * np.sqrt(c[k]) / c["mean"] for k in ("var_seed", "var_run", "var_seed_run", "var_rep")},
                  **{f"share_{k[4:]}": c[k] / tv if tv else np.nan for k in ("var_seed", "var_run", "var_seed_run", "var_rep")}})
rout = pd.DataFrame(rrows)
def _busy(j):
    return sum(j[k] for k in ("user", "nice", "system", "irq", "softirq", "steal"))
st = pd.DataFrame([{"run": s["run"], "steal_share_pct": 100 * s["steal_share"],
                    "steal_busy_pct": 100 * s["jiffies"]["steal"] / _busy(s["jiffies"]), "wall_min": s["wall_s"] / 60} for s in stat])
out.to_csv(f"{RES}/metrology/crossed_components.csv", index=False)
rout.to_csv(f"{RES}/metrology/crossed_ratio_components.csv", index=False)
st.to_csv(f"{RES}/metrology/crossed_steal.csv", index=False)
pd.set_option("display.width", 250)
print(out.round(3).to_string(index=False)); print(rout.round(4).to_string(index=False)); print(st.round(3).to_string(index=False))
