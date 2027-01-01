#!/bin/bash
# Train H-JEPA L2 on PushT with background-swap augmentation.
# usage: BANKS=<dir with bg_bank_train.pt> bash scripts/bg_shift/train_bg.sh SEED [extra hydra overrides]
# Needs HJEPA_HOME (data + ckpts) as in the main README. Output model name: pusht_hjepa_l2_bg.
set -e
s=$1; shift
export HJEPA_TRAIN_BG=${BANKS:?set BANKS}/bg_bank_train.pt
export HJEPA_BG_MIXRAMP=${HJEPA_BG_MIXRAMP:-13292}   # one epoch at batch 128
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$(dirname "$0")/../../h_jepa"
# keys_to_load / block_ori overrides: our copy of the training h5 has no block_ori column.
# final_probing_decoding_eval disabled to save time; planning eval at the end still runs.
python main_hjepa.py --config-name pusht_hjepa_l2 seed=$s output_model_name=pusht_hjepa_l2_bg \
  'data.dataset.keys_to_load=[pixels,action,proprio,state,agent_xy,block_xy,agent_vel]' \
  '~data.dataset.keys_to_merge.block_ori' final_probing_decoding_eval.enabled=false "$@"
