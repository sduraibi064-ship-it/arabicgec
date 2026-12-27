"""Stage 4 (certify-then-select): among certified candidates, deploy the one with the lowest
measured processor time per sentence whose calibration (QALB-2014 dev) M2 F0.5 is within eps
points of the best certified candidate. Run per seed and per batching mode.
usage: python select_deploy.py RESULTS_DIR [CERT_DIR]
CERT_DIR holds main_results.csv of the certification run (default RESULTS_DIR; use the run
with DELTA = 0.1/|M| = 0.02 (five candidates) so that the deployed candidate is covered at delta = 0.1 by the union
bound). Timing comes from RESULTS_DIR/timing_dev.csv (unlabelled dev input) if present."""
import os
import sys
import pandas as pd

RES = sys.argv[1]
CERT = sys.argv[2] if len(sys.argv) > 2 else RES
mr = pd.read_csv(f"{CERT}/main_results.csv")
tfile = f"{RES}/timing_dev.csv" if os.path.exists(f"{RES}/timing_dev.csv") else f"{RES}/timing.csv"
print("certification:", CERT, "timing:", tfile)
qf = f"{RES}/quant_results.csv"
if os.path.exists(qf):  # int8 candidate, certified at the same per-candidate level (delta = 0.1/|M| = 0.02)
    q = pd.read_csv(qf)
    q = q[(q.model == "Shallow-3 int8") & (q.variant == "gate") & (q.delta == float(os.environ.get("CAND_DELTA", "0.02"))) & (q.feasible == 1)].copy()
    q["method"] = "Shallow tagger (3 layers), int8 + certified gate"
    mr = pd.concat([mr, q[["seed", "set", "method", "M2_F05", "OCR", "risk_oc"]]], ignore_index=True)
tim = pd.read_csv(tfile)
CAND = {  # certified candidate -> timing entry of the network it runs
    "RC-EE (ours)": "RC-EE (ours)",
    "RC-EE (3-layer encoder)": "RC-EE (3-layer encoder)",
    "Shallow tagger (3 layers) + certified gate": "Shallow tagger (3 layers)",
    "Transformer-BiGRU fusion (3+GRU) + certified gate": "Transformer-BiGRU fusion (3+GRU)",
    "Shallow tagger (3 layers), int8 + certified gate": "Shallow tagger (3 layers), int8",
}
SHORT = {"RC-EE (ours)": "RC-EE-6", "RC-EE (3-layer encoder)": "RC-EE-3",
         "Shallow tagger (3 layers) + certified gate": "Shallow-3 + gate",
         "Transformer-BiGRU fusion (3+GRU) + certified gate": "Trf-BiGRU + gate",
         "Shallow tagger (3 layers), int8 + certified gate": "Shallow-3 int8 + gate"}
EPS = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0]
rows = []
for seed in sorted(mr.seed.unique()):
    dev = mr[(mr.set == "qalb14_dev") & (mr.seed == seed)].set_index("method")
    test = mr[(mr.set == "qalb14_test") & (mr.seed == seed)].set_index("method")
    for mode, bs in [("batched", tim.batch_size > 1), ("single", tim.batch_size == 1)]:
        t = tim[bs & (tim.seed == seed) & (tim.threads == 1)]
        ms = t.groupby("method").apply(lambda g: 1000 * g.cpu_s.sum() / g.n_sent.sum())
        cands = [c for c in CAND if c in dev.index]  # rows exist only for feasible (certified) configurations
        fbest = max(dev.loc[c, "M2_F05"] for c in cands) * 100
        for eps in EPS:
            ok = [c for c in cands if dev.loc[c, "M2_F05"] * 100 >= fbest - eps]
            sel = min(ok, key=lambda c: ms[CAND[c]])
            rows.append({"seed": seed, "mode": mode, "eps": eps, "selected": SHORT[sel],
                         "ms": ms[CAND[sel]], "test_F05": test.loc[sel, "M2_F05"] * 100,
                         "test_OCR": test.loc[sel, "OCR"] * 100,
                         "test_risk_oc": test.loc[sel, "risk_oc"] * 100})
S = pd.DataFrame(rows)
S.to_csv(f"{RES}/selection.csv", index=False)
print(S.groupby(["mode", "eps"]).selected.agg(lambda x: x.value_counts().to_dict()).to_string())
