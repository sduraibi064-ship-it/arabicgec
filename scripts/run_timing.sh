#!/usr/bin/env bash
# usage: run_timing.sh RUNS_DIR RESULTS_DIR  (run on an otherwise idle machine)
# Interleaved protocol (timing.py): methods run in random order per batch and repetition;
# "RC-EE (ours), repeat" times the selected configuration twice as a noise control.
set -euo pipefail
R=$1; OUT=$2; cd "$(dirname "$0")/../code"
python3 build_timing_config.py $R $OUT
rm -f $OUT/timing_s*.csv $OUT/timing_b1_s*.csv $OUT/timingdev_*.csv
CAND="RC-EE (ours)|RC-EE (3-layer encoder)|Shallow tagger (3 layers)|Transformer-BiGRU fusion (3+GRU)|Shallow tagger (3 layers), int8"
for c in $OUT/timing_cfg_s*.json; do s=$(basename $c .json | sed 's/timing_cfg_s//')
  NOISE_CTRL=1 NTHREADS=1 REPS=7 BATCH=32 ORDER_SEED=$s python3 timing.py $R $c $OUT/timing_s$s.csv
  NOISE_CTRL=1 NTHREADS=1 REPS=3 BATCH=1 ORDER_SEED=$s python3 timing.py $R $c $OUT/timing_b1_s$s.csv
  # Stage-4 timing sample: unlabelled QALB-2014 development input, candidates only
  SET=qalb14_dev ONLY="$CAND" NTHREADS=1 REPS=5 BATCH=32 ORDER_SEED=$s python3 timing.py $R $c $OUT/timingdev_s$s.csv
  SET=qalb14_dev ONLY="$CAND" NTHREADS=1 REPS=3 BATCH=1 ORDER_SEED=$s python3 timing.py $R $c $OUT/timingdev_b1_s$s.csv
done
python3 - "$OUT" <<'PY'
import sys, glob, pandas as pd
o = sys.argv[1]
pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{o}/timing_s*.csv")) + sorted(glob.glob(f"{o}/timing_b1_s*.csv"))]).to_csv(f"{o}/timing.csv", index=False)
pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{o}/timingdev_*.csv"))]).to_csv(f"{o}/timing_dev.csv", index=False)
PY
python3 -c "import pickle,json,sys; E=pickle.load(open('$R/multiexit_L6_s1/eval.pkl','rb')); json.dump([t['T'] for t in E['temp_info']], open('$OUT/temps_s1.json','w'))"
NTHREADS=1 python3 timing_sweep.py $R/multiexit_L6_s1 $OUT/temps_s1.json $OUT/timing_sweep.csv
