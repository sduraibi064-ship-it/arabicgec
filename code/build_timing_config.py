"""Writes per-seed timing configurations from the analysis choices.
usage: python build_timing_config.py RUNS_DIR RESULTS_DIR"""
import os, sys, json, glob, pickle
RUNS, RES = sys.argv[1], sys.argv[2]
ch = json.load(open(f"{RES}/baseline_choices.json"))
for seed, c in ch.items():
    if seed.startswith("L3_"):
        continue
    d = f"{RUNS}/multiexit_L6_s{seed}"
    temps = [t["T"] for t in pickle.load(open(f"{d}/eval.pkl", "rb"))["temp_info"]]
    cfg = {"Full-depth tagger": {"model": d, "policy": ["full", None], "temp": temps, "seed": int(seed)}}
    def pol(k):
        fam, prm = k[0], float(k[1])
        fam = fam.replace("_argmax", "")
        if fam == "pat":
            prm = int(prm)
        return [fam, prm]
    for name in ["Entropy exit", "Patience exit", "CALM-style exit", "RC-EE (ours)"]:
        k = c.get(name)
        if k:
            if k[1] == 1.0 and k[0] == "keep":
                cfg[name] = {"model": d, "policy": ["full", None], "temp": temps, "seed": int(seed)}
            else:
                cfg[name] = {"model": d, "policy": pol(k), "temp": temps, "seed": int(seed)}
    for name, pat in [("Shallow tagger (3 layers)", "single_L3"), ("Transformer-BiGRU fusion (3+GRU)", "hybrid_L3"),
                      ("Single-exit tagger (6 layers)", "single_L6")]:
        md = f"{RUNS}/{pat}_s{seed}"
        if os.path.exists(f"{md}/model.pt"):
            cfg[name] = {"model": md, "policy": ["full", None], "seed": int(seed)}
            if pat == "single_L3":  # static-compression baseline: dynamic int8 quantisation of the same tagger
                cfg["Shallow tagger (3 layers), int8"] = {"model": md, "policy": ["full", None], "seed": int(seed), "quant": True}
    d3 = f"{RUNS}/multiexit_L3_s{seed}"
    k3 = ch.get(f"L3_{seed}", {}).get("RC-EE (3-layer encoder)")
    if os.path.exists(f"{d3}/eval.pkl"):
        t3 = [t["T"] for t in pickle.load(open(f"{d3}/eval.pkl", "rb"))["temp_info"]]
        cfg["Multi-exit 3-layer, full depth"] = {"model": d3, "policy": ["full", None], "temp": t3, "seed": int(seed)}
        if k3:
            cfg["RC-EE (3-layer encoder)"] = {"model": d3, "policy": (["full", None] if float(k3[2]) == 1.0 else [k3[1], float(k3[2])]),
                                              "temp": t3, "seed": int(seed)}
    json.dump(cfg, open(f"{RES}/timing_cfg_s{seed}.json", "w"), indent=1)
    print(seed, list(cfg))
