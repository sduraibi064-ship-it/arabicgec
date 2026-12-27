#!/usr/bin/env bash
# Full reproduction: train (25 models), evaluate, time and analyse; results go to $OUT.
set -euo pipefail
export GEC_DATA=${GEC_DATA:-$HOME/gec_data} M2SCORER=${M2DIR:-$HOME/m2py3}/m2scorer.py
R=${RUNS:-$PWD/runs}; OUT=${OUT:-$PWD/results}; mkdir -p "$R" "$OUT"
for s in 1 2 3 4 5; do python3 code/train.py multiexit 6 $s $R/multiexit_L6_s$s 5; done
for s in 1 2 3 4 5; do python3 code/train.py multiexit 3 $s $R/multiexit_L3_s$s 5; done
for s in 1 2 3 4 5; do python3 code/train.py single 3 $s $R/single_L3_s$s 5; done
for s in 1 2 3 4 5; do python3 code/train.py hybrid 3 $s $R/hybrid_L3_s$s 5; done
for s in 1 2 3 4 5; do python3 code/train.py single 6 $s $R/single_L6_s$s 5; done
for d in $R/*_s*/; do NTHREADS=1 python3 code/evaluate.py $d; done
python3 code/analyze.py $R $OUT                                  # Hoeffding-Bentkus p-values, delta = 0.1
DELTA=0.02 SKIP_HEAVY=1 python3 code/analyze.py $R $OUT/delta_over_M    # per-candidate level delta/|M| = 0.1/5 for stage 4
PVALUE=wsr SKIP_HEAVY=1 python3 code/analyze.py $R $OUT/wsr && cp $OUT/wsr/main_results.csv $OUT/main_results_wsr.csv
QDELTAS=0.1,0.02 NO_TIME=1 python3 code/quant_eval.py $R $OUT                     # int8 baseline: gate certification and M2 scores
python3 code/meta.py $R $OUT
bash scripts/run_timing.sh $R $OUT
python3 code/stats.py $OUT
python3 code/select_deploy.py $OUT $OUT/delta_over_M
bash scripts/run_metrology.sh $R $OUT                    # timing campaign and its uncertainty analysis
