#!/bin/bash
# Evaluate a policy or a classical method on consecutive seeds, in parallel single-core processes, and merge the parts
# into results/evals format (OUT.trajectory.csv.gz, OUT.episodes.csv).
#
#   scripts/evaluate.sh OUT CONFIG EPISODES FIRST_SEED STEPS PARTS [vista eval arguments]
#   e.g. scripts/evaluate.sh runs/R1920-vista phase3_vista 48 42 3600 12 --checkpoint m.pt --set env.num_rso=1920
#
# CPUS (optional): first core to pin the parts to, one core each.
set -e
OUT=$1; CFG=$2; EPISODES=$3; SEED=$4; STEPS=$5; PARTS=$6; shift 6
PER=$(( (EPISODES + PARTS - 1) / PARTS ))
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=
for j in $(seq 0 $((PARTS - 1))); do
  N=$(( EPISODES - j * PER < PER ? EPISODES - j * PER : PER )); [ $N -le 0 ] && continue
  mkdir -p $OUT.parts; PIN=${CPUS:+taskset -c $((CPUS + j))}
  $PIN python -m vista eval $CFG --episodes $N --seed $((SEED + j * PER)) --steps $STEPS --output $OUT.parts/$j "$@" \
    > $OUT.parts/$j.log 2>&1 &
done
wait
python - "$OUT" <<'PY'
import glob, sys
import pandas as pd
out = sys.argv[1]
parts = sorted(glob.glob(f'{out}.parts/*/'))
pd.concat([pd.read_csv(f'{p}trajectory.csv') for p in parts]).sort_values(['seed', 'step']).to_csv(
    f'{out}.trajectory.csv.gz', index=False, compression={'method': 'gzip', 'mtime': 0})
pd.concat([pd.read_csv(f'{p}episodes.csv') for p in parts]).sort_values('seed').to_csv(f'{out}.episodes.csv', index=False)
PY
echo "$OUT: $(tail -n +2 $OUT.episodes.csv | wc -l) episodes"
