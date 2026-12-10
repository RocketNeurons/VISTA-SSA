#!/bin/bash
# Phase II training starts: states of the rollout planner every 180 steps (15 min) over 16 episodes (seeds 70000+),
# so the PPO environments start spread over the 12-hour episode instead of all at hour 0.
#   scripts/snapshots.sh OUT_DIR [CONFIG]       then: SNAPSHOTS=OUT_DIR scripts/experiment.sh configs/phase2_vista.ini ...
set -e
OUT=$1; CFG=${2:-configs/phase2_vista.ini}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=
for j in $(seq 0 15); do
  python -m vista eval $CFG --classical rollout --episodes 1 --seed $((70000 + j)) --steps 8640 \
    --snapshot-every 180 --output $OUT/$j > /dev/null 2>&1 &
done
wait
mkdir -p $OUT && for j in $(seq 0 15); do mv $OUT/$j/snapshots.npy $OUT/rollout_$j.npy; rm -r $OUT/$j; done
ls $OUT/*.npy | wc -l
