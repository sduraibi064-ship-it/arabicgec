#!/usr/bin/env bash
# usage: run_metrology.sh RUNS_DIR RESULTS_DIR  (run on an otherwise idle machine; needs RESULTS_DIR/timing_cfg_s*.json
# from run_timing.sh). Stores every repetition of every timed call with three clocks, then evaluates the uncertainty.
set -euo pipefail
R=$1; OUT=$2; M=$OUT/metrology; mkdir -p $M/crossed; cd "$(dirname "$0")/.."
for s in 1 2 3 4 5; do
  python3 - $OUT/timing_cfg_s$s.json $M/cfg_s$s.json <<'PY'
import json, sys
c = json.load(open(sys.argv[1])); c["RC-EE (ours), repeat"] = dict(c["RC-EE (ours)"])  # null control
json.dump(c, open(sys.argv[2], "w"), indent=1)
PY
  NTHREADS=1 REPS=7 BATCH=32 SUBSET=0   ORDER_SEED=$s python3 code/metro_timing.py $M/cfg_s$s.json $M/b32_s$s
  NTHREADS=1 REPS=7 BATCH=1  SUBSET=300 ORDER_SEED=$s python3 code/metro_timing.py $M/cfg_s$s.json $M/b1_s$s
done
METHODS="Full-depth tagger|RC-EE (ours)|Multi-exit 3-layer, full depth|RC-EE (3-layer encoder)|Shallow tagger (3 layers)|Shallow tagger (3 layers), int8"
for r in 1 2 3 4; do CFG_DIR=$M METHODS="$METHODS" NTHREADS=1 REPS=3 BATCH=32 python3 code/metro_crossed.py $M/crossed/b32_run$r $r; done
python3 code/metro_analysis.py $OUT
python3 code/metro_conformity.py $OUT $M
python3 code/metro_crossed_analysis.py $OUT
