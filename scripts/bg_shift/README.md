# Background shift test for H-JEPA (PushT, 2-level model)

Question: if only the background changes at test time (same task, same physics), does H-JEPA still plan?

## What this adds
| file | what |
|---|---|
| `stable_worldmodel/policy.py`, `h_jepa/planning_eval.py` | test-time background paste, off unless `HJEPA_BG` is set |
| `h_jepa/main_hjepa.py` | training-time background swap, off unless `HJEPA_TRAIN_BG` is set; warm start from saved weights with `HJEPA_INIT` |
| `scripts/bg_shift/make_bg_banks.py` | builds the train / test background banks from CIFAR-10 (disjoint splits) |
| `scripts/bg_shift/train_bg.sh`, `train_bgft.sh`, `eval_bg.sh`, `probe.py` | training from scratch, fine-tuning the released model, planning eval, linear probe |

With none of the new environment variables set, training and evaluation are unchanged.

Background paste: every pixel that is white (>= 245 on all channels) takes the pixel of a bank image.
Test conditions: **same** = observation and goal share one test image; **diff** = the goal gets another test image.
Training: one random train image per frame, redrawn every step; the share of clips with backgrounds rises
from 0 to 1 over the first epoch (13,292 steps), then stays at 1.

## Results (official `pusht_l2` eval: 50 tasks per seed, goal offset 75, budget 90 steps)
Success rate (%), seeds 42 / 43 / 44, mean ± standard error over seeds. Runs were done at 3cae9e3 on one A100 80GB
(torch 2.7.1) with a `gc.collect()` every 20 steps to work around the memory growth fixed in #18; that changes no computation.
On the current main, without it, memory held between steps stays flat at 0.68 GiB with backgrounds on.
Re-running the seed-42 fine-tuned model's different-background eval on the current main gave 46 (50 before);
48 of the 50 tasks had the same outcome.

| model | white | same background | different backgrounds |
|---|---|---|---|
| released checkpoints (`pusht_hjepa_l2`, HF `jepa-world-models/h-jepa`) | 44 / 46 / 42 = 44.0 ± 1.2 | 0 / 0 / 0 | 0 / 0 / 0 |
| + background swap (`pusht_hjepa_l2_bg`) | 32 / 16 / 32 = 26.7 ± 5.3 | 34 / 16 / 22 = 24.0 ± 5.3 | 38 / 28 / 36 = 34.0 ± 3.1 |
| released model + 3 epochs background swap, per-level grad clip 0.3 (`pusht_hjepa_l2_bgft`) | 54 / 54 / 40 = 49.3 ± 4.7 | 58 / 34 / 38 = 43.3 ± 7.4 | 50 / 44 / 40 = 44.7 ± 2.9 |
| same, config clip 1.0 (not kept) | 58 / 54 / 0 | 58 / 50 / 0 | 50 / 34 / 0 |
| same, config clip 1.0, LR / 5 (not kept) | 48 / 36 / 36 = 40.0 ± 4.0 | 34 / 46 / 26 = 35.3 ± 5.8 | 54 / 50 / 32 = 45.3 ± 6.8 |
| control: released model + 3 epochs, no backgrounds | 46 / - / - | - | - |

Paper: 45.3 ± 1.3 (white). White for the background-swap models comes from the planning eval that runs
at the end of training, on the same 50 tasks. With the config clip (1.0 over all parameters), seed 44
diverged (level-1 prediction loss 0.013 -> 0.73). LR / 5 avoids that but scores lower. Clipping each level to 0.3
keeps all 3 seeds stable, with the lowest final validation prediction loss of all runs (0.014-0.017).

Linear probe (`probe.py`: ridge, 2000 train / 1000 test frames; R², agent xy / block xy):

| model | white → white | white → test bg | encoding shift / gap between two frames |
|---|---|---|---|
| released checkpoints (3 seeds) | ~0.95 / ~0.96 | -0.22 to -0.74 / -0.04 to -0.16 | ~16 / 19.6 |
| + background swap (3 seeds) | 0.94-0.95 / 0.89-0.93 | 0.94-0.95 / 0.89-0.93 | 0.5-0.75 / 19.6 |

## What we can say
- The released checkpoints fail completely when the background changes: 0 of 150 tasks per condition.
  The encoder loses object positions (probe R² near or below 0).
- Background swap during training makes the encoder background-invariant on all 3 seeds and
  brings planning under new backgrounds from 0 to 24-34%.
- Trained from scratch, it costs success on white frames (44.0 -> 26.7), with large seed variation (seed 43: 16).
- Fine-tuning the released model instead (`train_bgft.sh`) does better on all three conditions:
  49.3 white (not below 44.0), 43.3 same, 44.7 different. Extra training alone does not explain it
  (control without backgrounds: 46 on seed 42).
- Tried and dropped (seed 42, code not included): the same background for a whole clip (0 / 0 / 0, the model learns a shortcut);
  an extra loss pulling white and background encodings together (12 / 4 / 12, hurts prediction).
- One-step prediction error and the object position / angle held in the encoding are about equal across
  all models, so they do not explain the white-frame drop; multi-step rollout and the level-2 planner are not measured.
- With 50 tasks per seed, one seed's success rate has a standard error of about ±7 points.

## How to run
```bash
python scripts/bg_shift/make_bg_banks.py $BANKS                     # CIFAR-10 download
BANKS=$BANKS bash scripts/bg_shift/train_bg.sh 42                    # ~10 h on one A100
BANKS=$BANKS MODEL=pusht_hjepa_l2_bg bash scripts/bg_shift/eval_bg.sh 42 diff
BANKS=$BANKS INIT_ROOT=$HJEPA_HOME/ckpts/pusht/pusht_hjepa_l2 bash scripts/bg_shift/train_bgft.sh 42   # ~3.5 h
BANKS=$BANKS MODEL=pusht_hjepa_l2_bgft bash scripts/bg_shift/eval_bg.sh 42 diff
python scripts/bg_shift/probe.py $HJEPA_HOME/ckpts/pusht/pusht_hjepa_l2_bg/seed42/pusht_hjepa_l2_bg_object.ckpt <pusht train h5> $BANKS
```
