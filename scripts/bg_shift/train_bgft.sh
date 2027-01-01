#!/bin/bash
# Fine-tune the released PushT H-JEPA L2 model with background swap (warm start).
# usage: BANKS=<dir with bg_bank_train.pt> INIT_ROOT=<dir with seed<S>/pusht_hjepa_l2_object.ckpt> bash scripts/bg_shift/train_bgft.sh SEED
# 3 epochs at the config learning rates; backgrounds ramp 0 -> 1 over epoch 1; gradient norm clipped to 0.3
# per level (config: 1.0 over all parameters). Output model name: pusht_hjepa_l2_bgft.
set -e
s=$1; shift
export HJEPA_INIT=${INIT_ROOT:?set INIT_ROOT}/seed$s/pusht_hjepa_l2_object.ckpt
export HJEPA_TRAIN_BG=${BANKS:?set BANKS}/bg_bank_train.pt
export HJEPA_BG_MIXRAMP=${HJEPA_BG_MIXRAMP:-13292}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$(dirname "$0")/../../h_jepa"
python main_hjepa.py --config-name pusht_hjepa_l2 seed=$s output_model_name=pusht_hjepa_l2_bgft \
  'data.dataset.keys_to_load=[pixels,action,proprio,state,agent_xy,block_xy,agent_vel]' \
  '~data.dataset.keys_to_merge.block_ori' final_probing_decoding_eval.enabled=false \
  trainer.max_epochs=3 +grad_clip_per_level=true trainer.gradient_clip_val=0.3 "$@"
