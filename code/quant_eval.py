"""Static-compression baseline: dynamic int8 quantisation (torch.ao.quantization.quantize_dynamic,
nn.Linear weights to qint8, activations quantised on the fly) of the single-head three-layer
tagger, with the certified gate re-selected on the QALB-2014 development set exactly as for the
fp32 model (Learn-then-Test over lambda_e, over-correction risk only), then scored with the
official M2 scorer on QALB-2014 test and timed against the fp32 model with the interleaved
protocol (batches of 32, and single sentences).
usage: python quant_eval.py RUNS_DIR OUT_DIR"""
import os
import sys
import time
import random
import pickle
import statistics
import numpy as np
import pandas as pd
import torch
sys.path.insert(0, os.path.dirname(__file__))
import data as D
import scoring as S
import riskcontrol as RC
from train import DATA
from evaluate import load_model, summarise
from timing import batches

LAM_EDIT = [round(x, 2) for x in np.arange(0.30, 0.96, 0.05)]
ALPHA_OC = 0.015
DELTAS = [float(x) for x in os.environ.get("QDELTAS", "0.10,0.02").split(",")]
RUNS, OUT = sys.argv[1], sys.argv[2]
REPS_B, REPS_1 = int(os.environ.get("REPS", "7")), int(os.environ.get("REPS1", "3"))
torch.set_num_threads(1)
V = D.Vocab.load(f"{RUNS}/vocab.json")
M2 = {s: D.read_m2(f"{DATA}/{D.EVAL_SETS[s]}") for s in ("qalb14_dev", "qalb14_test")}


def probs_full(m, s):
    out = []
    with torch.no_grad():
        for x in M2[s]:
            w, c = V.enc_tokens(x["src"])
            out.append(summarise(m.all_exit_probs(w[None], c[None])[-1]))
    return out


def gate(c, nk, lam):
    return np.where(1 - c >= lam, nk, 0).astype(np.int16)


def agg(s, decs):
    tp = fp = fn = fe = gk = 0
    loss = []
    for k, ids in enumerate(decs):
        r = S.sentence_counts(M2[s][k]["src"], [V.tags[i] for i in ids], M2[s][k])
        tp += r["tp"]; fp += r["fp"]; fn += r["fn"]; fe += r["fe"]; gk += r["gkeep"]
        loss.append(min(1.0, r["fe"] / max(1, r["n"])))
    p, rc, f = S.prf(tp, fp, fn)
    return {"P": p, "R": rc, "F05": f, "OCR": fe / max(1, gk)}, np.array(loss)


def hyps(s, decs):
    return [" ".join(S.T.apply_tags(M2[s][k]["src"], [V.tags[i] for i in ids]).split()) for k, ids in enumerate(decs)]


rows, trows = [], []
for d in sorted(d for d in os.listdir(RUNS) if d.startswith("single_L3_s")):
    seed = int(d.split("_s")[-1])
    mdir = f"{RUNS}/{d}"
    E = pickle.load(open(f"{mdir}/eval.pkl", "rb"))
    temps = [t["T"] for t in E["temp_info"]]
    m32, _, _, _ = load_model(mdir)
    m32.temp = torch.tensor(temps)
    m8 = torch.ao.quantization.quantize_dynamic(load_model(mdir)[0], {torch.nn.Linear}, dtype=torch.qint8)
    m8.temp = torch.tensor(temps)
    for name, m in (("Shallow-3 fp32", m32), ("Shallow-3 int8", m8)):
        P = {s: probs_full(m, s) for s in M2}
        dv = P["qalb14_dev"]
        gl, gf = {}, {}
        for le in LAM_EDIT:
            met, loss = agg("qalb14_dev", [gate(c, nk, le) for c, nk, _, _ in dv])
            gl[le], gf[le] = [loss], met["F05"]
        for delta in DELTAS:
            sel, _, _ = RC.ltt_select(LAM_EDIT, gl, {le: 1.0 for le in LAM_EDIT}, (ALPHA_OC,), delta,
                                      paths=[sorted(LAM_EDIT, reverse=True)], score=gf)
            if sel is not None:
                ddec = [gate(c, nk, sel) for c, nk, _, _ in dv]
                pdv, rdv, fdv = S.official_m2(hyps("qalb14_dev", ddec), f"{DATA}/{D.EVAL_SETS['qalb14_dev']}")
                rows.append({"seed": seed, "model": name, "variant": "gate", "set": "qalb14_dev", "delta": delta,
                             "feasible": 1, "lam_edit": sel, "M2_P": pdv, "M2_R": rdv, "M2_F05": fdv})
            for variant, lam in (("arg-max", None), ("gate", sel)):
                if variant == "gate" and lam is None:
                    rows.append({"seed": seed, "model": name, "variant": variant, "delta": delta, "feasible": 0})
                    continue
                decs = [(am if lam is None else gate(c, nk, lam)).astype(np.int16) for c, nk, _, am in P["qalb14_test"]]
                met, loss = agg("qalb14_test", decs)
                p, r, f = S.official_m2(hyps("qalb14_test", decs), f"{DATA}/{D.EVAL_SETS['qalb14_test']}")
                rows.append({"seed": seed, "model": name, "variant": variant, "set": "qalb14_test", "delta": delta, "feasible": 1,
                             "lam_edit": lam, "M2_P": p, "M2_R": r, "M2_F05": f, "OCR": met["OCR"],
                             "risk_oc": float(loss.mean())})
        print(seed, name, "scored", flush=True)
    if os.environ.get("NO_TIME"):
        continue
    # interleaved timing fp32 vs int8 on QALB-2014 test
    enc = [V.enc_tokens(x["src"]) for x in M2["qalb14_test"]]
    rng = random.Random(seed)
    for B, reps in ((32, REPS_B), (1, REPS_1)):
        bl = batches(enc, B)
        mods = {"Shallow-3 fp32": m32, "Shallow-3 int8": m8}
        with torch.no_grad():
            for mm in mods.values():
                for _, W, C, M in bl[:4]:
                    mm(W, C, M)
            per = {k: [[] for _ in bl] for k in mods}
            for _ in range(reps):
                for k, (_, W, C, M) in enumerate(bl):
                    order = list(mods)
                    rng.shuffle(order)
                    for nm in order:
                        t0 = time.process_time()
                        mods[nm](W, C, M)
                        per[nm][k].append(time.process_time() - t0)
        for nm in mods:
            for k, (ids, W, C, M) in enumerate(bl):
                trows.append({"seed": seed, "model": nm, "batch_size": B, "batch": k, "n_sent": len(ids),
                              "cpu_s": statistics.median(per[nm][k])})
    print(seed, "timed", flush=True)
os.makedirs(OUT, exist_ok=True)
pd.DataFrame(rows).to_csv(f"{OUT}/quant_results.csv", index=False)
if trows:
    pd.DataFrame(trows).to_csv(f"{OUT}/quant_timing.csv", index=False)
print(pd.DataFrame(rows).groupby(["set", "model", "variant", "delta"])[["M2_F05"]].mean())
