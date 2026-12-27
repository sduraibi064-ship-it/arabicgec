"""Conformity-assessment reading of the certified gate (JCGM 106:2012 terms).

The measured property is the over-correction rate R_oc of a configuration; the
tolerance limit is alpha_oc. The decision rule accepts a configuration when its
Hoeffding-Bentkus p-value on m calibration sentences is <= delta' (the per-test
level). Its acceptance limit A(m) is the largest empirical rate that is still
accepted, so g(m) = alpha - A(m) is the guard band of the rule. From the 1,000
exchangeable splits in results/validity.csv we estimate the realised consumer's
risk (an accepted configuration whose test rate exceeds the tolerance) and the
rate of 'no decision' (no configuration accepted, fallback to no edits), each
with a Clopper-Pearson interval kept for reference only: the splits overlap, so the paper reports the frequency without it.

usage: python metro_conformity.py RESULTS_DIR OUT_DIR
"""
import os
import sys
import json
import numpy as np
import pandas as pd
from scipy.stats import beta
sys.path.insert(0, os.path.dirname(__file__))
from riskcontrol import hb_pvalue


def cp(k, n, a=0.05):
    lo = 0.0 if k == 0 else beta.ppf(a / 2, k, n - k + 1)
    hi = 1.0 if k == n else beta.ppf(1 - a / 2, k + 1, n - k)
    return lo, hi


def acceptance_limit(m, alpha, level):
    """Largest empirical mean r (on a 1/(m*50) grid) with HB p-value <= level."""
    grid = np.linspace(0, alpha, 2001)
    ok = [r for r in grid if hb_pvalue(np.full(m, r), alpha) <= level]
    return max(ok) if ok else np.nan


def main():
    res, out = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    v = pd.read_csv(f"{res}/validity.csv")
    # rows of infeasible runs at full calibration size were logged without n_cal: they used the calibration half
    full = int(v.n_cal.max())
    v["n_cal"] = v.n_cal.fillna(full)
    rows = []
    for (meth, a_oc, a_c, n), g in v.groupby(["method", "a_oc", "a_c", "n_cal"], dropna=False):
        N = len(g)
        acc = g[g.feasible == 1]
        k = int(acc.violate.sum())
        lo, hi = cp(k, N)
        nd = int((g.feasible == 0).sum())
        rows.append({"method": meth, "a_oc": a_oc, "a_c": a_c, "n_cal": n, "splits": N,
                     "accepted": len(acc), "no_decision": nd, "no_decision_rate": nd / N,
                     "violations": k, "consumer_risk": k / N, "consumer_risk_lo": lo, "consumer_risk_hi": hi,
                     "cond_violation": (k / len(acc)) if len(acc) else np.nan,
                     "mean_test_oc": acc.test_risk_oc.mean() if len(acc) else np.nan})
    tab = pd.DataFrame(rows)
    tab.to_csv(f"{out}/conformity_splits.csv", index=False)
    # acceptance limit and guard band of the decision rule vs calibration size
    J, M, delta = 28, 5, 0.10
    gb = []
    for alpha in (0.0075, 0.010, 0.015, 0.020):
        for m in (50, 100, 150, 200, 250, 300, 400, 500, 600, 750, 900, 1000, 1250, 1500, 2000, 2500, 3000, 4000, 5000):
            for name, level in (("static", delta), ("static_deploy", delta / M), ("ee", delta / J), ("ee_deploy", delta / (M * J))):
                A = acceptance_limit(m, alpha, level)
                gb.append({"alpha": alpha, "m": m, "rule": name, "level": level, "acceptance_limit": A,
                           "guard_band": alpha - A if A == A else np.nan,
                           "guard_band_rel": (alpha - A) / alpha if A == A else np.nan})
    pd.DataFrame(gb).to_csv(f"{out}/guard_band.csv", index=False)
    print(tab[(tab.a_oc == 0.015) & (tab.a_c == 0.03)].to_string(index=False))
    g = pd.DataFrame(gb)
    print(g[g.alpha == 0.015].to_string(index=False))


if __name__ == "__main__":
    main()
