"""Learn-then-Test threshold selection (Angelopoulos et al., Ann. Appl. Stat. 2025)
with Hoeffding-Bentkus p-values.

Family-wise error control over the grid uses fixed-sequence testing along
pre-specified paths (one path per edit threshold, exit threshold ordered from
the most conservative value, 1 = no exit, downwards), with a Bonferroni split
of delta across the paths. A plain Bonferroni correction over the whole grid is
kept as an ablation.

Guarantee (under exchangeability of calibration and test sentences):
  P( R_oc(lam_hat) <= a_oc  and  R_c(lam_hat) <= a_c ) >= 1 - delta.
"""
import os
import numpy as np
from scipy.stats import binom

# p-value family: "hb" (Hoeffding-Bentkus, default) or "wsr" (Waudby-Smith--Ramdas
# betting p-value, variance-adaptive; Angelopoulos et al., Ann. Appl. Stat. 2025, Sec. 3)
PVALUE = os.environ.get("PVALUE", "hb")


def _h1(a, b):
    a = np.clip(a, 1e-12, 1 - 1e-12)
    return a * np.log(a / b) + (1 - a) * np.log((1 - a) / (1 - b))


def hb_pvalue(losses, alpha):
    """Hoeffding-Bentkus p-value for H0: E[loss] > alpha (losses in [0,1])."""
    n = len(losses)
    r = float(np.mean(losses))
    p_h = np.exp(-n * _h1(min(r, alpha), alpha))
    p_b = np.e * binom.cdf(np.ceil(n * r), n, alpha)
    return float(min(1.0, p_h, p_b))


def wsr_pvalue(losses, alpha, delta=0.1, seed=0):
    """Betting (WSR) p-value for H0: E[loss] >= alpha, losses in [0,1].
    K_i = prod_{j<=i} (1 - nu_j (L_j - alpha)) is a nonnegative supermartingale
    under H0, so p = 1 / max_i K_i is valid by Ville's inequality. The bets nu_j
    are predictable (use only L_1..L_{j-1}); the order of the calibration sample
    is a fixed random permutation."""
    L = np.asarray(losses, dtype=float)
    n = len(L)
    L = L[np.random.default_rng(seed).permutation(n)]
    mu = (0.5 + np.cumsum(L)) / (1 + np.arange(1, n + 1))
    sig2 = (0.25 + np.cumsum((L - mu) ** 2)) / (1 + np.arange(1, n + 1))
    sig2_prev = np.concatenate([[0.25], sig2[:-1]])
    nu = np.minimum(1.0, np.sqrt(2 * np.log(1 / delta) / (n * sig2_prev)))
    logK = np.cumsum(np.log1p(-nu * (L - alpha)))
    return float(min(1.0, np.exp(-logK.max())))


_DELTA = [0.1]


def pvalues(configs, losses, alphas):
    if PVALUE == "wsr":
        return {c: max(wsr_pvalue(l, a, _DELTA[0]) for l, a in zip(losses[c], alphas)) for c in configs}
    return {c: max(hb_pvalue(l, a) for l, a in zip(losses[c], alphas)) for c in configs}


def ltt_select(configs, losses, cost, alphas, delta, paths=None, score=None):
    """configs: list of configs; losses: cfg -> list of per-sentence loss arrays
    (one per controlled risk); cost: cfg -> mean calibration cost; paths: list of
    ordered config lists for fixed-sequence testing (None = Bonferroni over the
    grid); score: cfg -> calibration quality used to break cost ties.
    Returns (selected cfg or None, valid cfgs, p-values)."""
    _DELTA[0] = delta / (len(paths) if paths else max(1, len(configs)))  # bet size tuned to the per-test level
    pv = pvalues(configs, losses, alphas)
    valid = []
    if paths is None:
        thr = delta / len(configs)
        valid = [c for c in configs if pv[c] <= thr]
    else:
        thr = delta / len(paths)
        for path in paths:
            for c in path:
                if pv[c] <= thr:
                    valid.append(c)
                else:
                    break
    if not valid:
        return None, valid, pv
    sc = score or {}
    sel = min(valid, key=lambda c: (round(cost[c], 6), -sc.get(c, 0.0), str(c)))
    return sel, valid, pv


def empirical_select(configs, losses, cost, alphas, score=None):
    """Ablation without statistical correction: empirical risk <= alpha."""
    valid = [c for c in configs if all(np.mean(l) <= a for l, a in zip(losses[c], alphas))]
    if not valid:
        return None, valid
    sc = score or {}
    return min(valid, key=lambda c: (round(cost[c], 6), -sc.get(c, 0.0), str(c))), valid
