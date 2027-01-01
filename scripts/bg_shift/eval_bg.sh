#!/bin/bash
# Planning eval (official pusht_l2 protocol: 50 tasks, goal offset 75) with test backgrounds.
# usage: BANKS=<dir> MODEL=pusht_hjepa_l2|pusht_hjepa_l2_bg bash scripts/bg_shift/eval_bg.sh SEED white|same|diff
#   white: unchanged frames; same: obs and goal share one test image; diff: goal gets another image.
set -e
s=$1; cond=$2; M=${MODEL:-pusht_hjepa_l2}
if [ "$cond" != white ]; then export HJEPA_BG=${BANKS:?set BANKS}/bg_bank_test.pt HJEPA_BG_COND=$cond; fi
cd "$(dirname "$0")/../../h_jepa"
python eval.py --config-name pusht_l2 seed=$s output.dir=eval_l2_$cond \
  policy="$HJEPA_HOME/ckpts/pusht/$M/seed$s/${M}_object.ckpt"
cat "$HJEPA_HOME/ckpts/pusht/$M/seed$s/eval_l2_$cond/metrics.yaml" | grep success_rate
