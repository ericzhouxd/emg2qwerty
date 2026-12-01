# Experiment 07: CNN+RNN hybrid, TDS conv ×2 → BiGRU 2×224 + LayerNorm (TDS-sized)

**Status:** completed. Best val CER is **22.82%**, within ~1 point of the TDS baseline (21.80%) and far ahead of the same-sized pure BiGRU (run 06: 36.77%).
**Run dir:** `logs/2026-11-30/07-26-46/` (git-ignored, local only)
**Stdout log:** [`tds2-bigru2x224-ln-40epochs.log`](tds2-bigru2x224-ln-40epochs.log)
**Code:** tag `exp07-tds2-bigru2x224-ln` = commit `d5095a8` (`TDSGRUCTCModule` in `emg2qwerty/lightning.py`; clean tree at launch)
**Launch:** [`../run_06_07.sh`](../run_06_07.sh), started automatically after run 06 ([`../run_06_07.out`](../run_06_07.out))
**Hardware:** 1× NVIDIA L4, about 32 min (07:26 to 07:58, 2026-11-30)
**Pre-check:** [`../06-bigru2x360-ln/memorization/RESULTS.md`](../06-bigru2x360-ln/memorization/RESULTS.md) (exact memorization only by step 1000, the slowest of the passing models)

## Command

```
python -m emg2qwerty.train model=gru_ctc trainer.max_epochs=40 +trainer.limit_test_batches=0 \
  +module.input_norm=true optimizer.lr=3e-3 +trainer.gradient_clip_val=1.0 \
  +module.num_layers=2 +module.bidirectional=true module.hidden_size=224 \
  module._target_=emg2qwerty.lightning.TDSGRUCTCModule +module.block_channels=[24,24] +module.kernel_width=32
```

## Model (5.10M params; TDS 5.29M)

| Stage | Params |
|---|---|
| SpectrogramNorm + rotation-invariant MLP (as in TDS / GRU models) | 0.41M |
| 2 TDS conv blocks, kernel 32 (63-frame ≈ 0.5 s receptive field; T 622 → 560) | 2.41M |
| LayerNorm → BiGRU, 2 layers × 224 per direction | 2.24M |
| Linear → 99 classes | 0.04M |

The training recipe is identical to runs 02–06 (lr 3e-3, clip 1.0, 40 epochs, seed 1501).

## Checkpoints

| File | Epoch | Step | val/CER | SHA-256 |
|---|---|---|---|---|
| `checkpoints/epoch=37-step=4560.ckpt` (best by val/CER) | 37 | 4560 | 22.818 | `47ca28869673862bdfeeefde9889abc9320c2b0a5f57fb3044f1fd2b09424297` |
| `checkpoints/last.ckpt` | 39 | 4800 | 23.15 | `bb0eedea0acdc563425b14d6b5fb7515393627a0172f474bbe65b7e743fdb6fc` |

61 MB each.

## Validation results (best checkpoint)

`IER` = missed keys and `DER` = extra keys.

| Metric | Value |
|---|---|
| val/loss | 0.7194 |
| val/CER | **22.82** |
| missed keys (val/IER) | 4.56 |
| wrong keys (val/SER) | 15.42 |
| extra keys (val/DER) | 2.84 |
| test | not run |

Per-epoch numbers: [`val_metrics_per_epoch.csv`](val_metrics_per_epoch.csv).

## Error breakdown: the hypothesis behind this run

The prediction was that conv blocks fix *which key* (TDS's strength) and the BiGRU fixes *whether a key* (the BiGRU's strength).

| Model | Params | CER | Missed (whether) | Wrong (which) | Extra |
|---|---|---|---|---|---|
| TDS baseline | 5.29M | 21.80 | 6.03 | **14.16** | 1.62 |
| BiGRU 1×256 (run 04) | 2.03M | 33.54 | 10.52 | 19.38 | 3.63 |
| BiGRU 2×360 (run 06) | 5.26M | 36.77 | 11.81 | 21.87 | 3.10 |
| **TDS×2 → BiGRU 2×224 (run 07)** | 5.10M | **22.82** | **4.56** | 15.42 | 2.84 |

TDS missed/extra confirmed by the teammate as `val/IER`/`val/DER` (same convention as this repo).

- **Missed keys: the hybrid beats every model**, including TDS (4.6 vs 6.0*). That's the BiGRU's long context.
- **Wrong keys: the hybrid is close to TDS** (15.4 vs 14.2) and far below any pure GRU (19–25). That's the conv blocks.
- **Extra keys remain higher than TDS** (2.8 vs 1.6*), like all the bidirectional models. This is the main place where it loses to TDS.

So the prediction largely holds: each component reduces the error type it was expected to reduce.

## Observations

- **The conv front end is worth 14 points at equal size** (run 06 → run 07: 36.8 → 22.8).
- **It trains steadily at lr 3e-3.** Run 06 stalled at the same LR. Here val CER falls every few epochs through the peak-LR stretch (42.2 at ep 10, 34.2 at ep 14, 30.0 at ep 20). The TDS blocks' internal LayerNorm and residual paths probably make the recurrent part easier to optimize.
- **The memorization pre-check was misleading about final quality.** The hybrid was the *slowest* passing model to memorize one batch, yet it generalizes best. Memorization tests check whether a model *can* be trained, not how well it will do.
- **It still doesn't overfit.** Final train CER is 23.7% (with augmentation) vs val 23.2%, and val CER was still improving at epoch 37.

## Caveats

- **Not real-time capable** (bidirectional GRU). A unidirectional hybrid would be the real-time version (not yet run).
- **One seed each for run 07 and TDS.** The 1.0-point gap to TDS is smaller than the ±2–4-point epoch-to-epoch swings seen in these runs, so "comparable to TDS" is supported, while "better or worse than TDS" is not.
- It uses lr 3e-3 + clipping, while TDS used lr 1e-3 without clipping. The recipe differs; parameter count is matched.
