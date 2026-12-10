#!/bin/bash
# One training seed of one experiment, the route of every model in the paper:
#   imitation of the classical teacher (DAgger) -> PPO from the last imitation model -> model choice -> evaluation.
#
#   scripts/experiment.sh CONFIG SEED OUT [--set section.key=value ...]
#   e.g. scripts/experiment.sh configs/phase3_vista.ini 0 runs/p3_1920_s0 --set env.num_rso=1920
#
# Phase I and II keep the checkpoint that is best on the tuning seeds, Phase III keeps the last model. Phase II
# training starts from mid-episode states of the rollout planner (scripts/snapshots.sh, folder in SNAPSHOTS).
# PARTS (default 12): parallel evaluation processes. CPUS: optional first core to pin them to.
set -e
CFG=$1; SEED=$2; OUT=$3; shift 3
SET=("$@")
PARTS=${PARTS:-12}
case $(basename $CFG) in
  phase1_*) STEPS=4000; TUNE=(48 62000); TEST=(100 30000); KEEP=best ;;
  phase2_*) STEPS=8640; TUNE=(16 62000); TEST=(48 52000); KEEP=best
            SET+=(--set "env.start_snapshots=${SNAPSHOTS:?set SNAPSHOTS to the folder from scripts/snapshots.sh}") ;;
  *)        STEPS=3600; TUNE=(48 62000); TEST=(48 42); KEEP=last ;;
esac
mkdir -p $OUT
python -m vista imitate $CFG --out $OUT/imitation --seed $SEED "${SET[@]}" > $OUT/imitation.log 2>&1
python -m vista train $CFG --checkpoint $OUT/imitation/model_imitation_05.pt \
  --set train.seed=$((42 + SEED)) --set vec.seed=$((42 + SEED)) --set train.data_dir=$OUT/ppo "${SET[@]}" > $OUT/ppo.log 2>&1

if [ $KEEP = last ]; then
  MODEL=$(ls $OUT/ppo/*.pt | head -1)
else   # every saved checkpoint on the tuning seeds, keep the lowest time-averaged uncertainty
  for f in $OUT/ppo/*/model_*.pt; do
    scripts/evaluate.sh $OUT/tune/$(basename $f .pt) $CFG ${TUNE[0]} ${TUNE[1]} $STEPS $PARTS --checkpoint $f "${SET[@]}"
  done
  BEST=$(python tools/compare.py --best $OUT/tune/*.trajectory.csv.gz)
  MODEL=$(ls $OUT/ppo/*/$BEST.pt)
fi
cp $MODEL $OUT/model.pt
scripts/evaluate.sh $OUT/test $CFG ${TEST[0]} ${TEST[1]} $STEPS $PARTS --checkpoint $OUT/model.pt "${SET[@]}"
[ $KEEP = last ] && scripts/evaluate.sh $OUT/tune $CFG ${TUNE[0]} ${TUNE[1]} $STEPS $PARTS --checkpoint $OUT/model.pt "${SET[@]}"
echo "model $OUT/model.pt (from $MODEL), evaluation $OUT/test"
