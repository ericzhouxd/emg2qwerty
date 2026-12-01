# Experiment 08: BiGRU 2×360 + LayerNorm (TDS-sized), peak lr **1e-3**, grad clip 1.0

**Status:** completed. Best val CER is **17.12%**, the best of all runs. It beats the TDS baseline (21.80%), the hybrid (run 07: 22.82%), and the identical model at lr 3e-3 (run 06: 36.77%).
**Run dir:** `logs/2026-11-30/07-58-39/` (git-ignored, local only)
**Stdout log:** [`bigru2x360-ln-lr1e-3-40epochs.log`](bigru2x360-ln-lr1e-3-40epochs.log)
**Code:** tag `exp08-bigru2x360-ln-lr1e-3` = commit `e476e78` (model code identical to `d5095a8`; clean tree at launch)
**Launch:** [`../run_08.sh`](../run_08.sh) in tmux session `run08`, waited for run 07 to finish ([`../run_08.out`](../run_08.out))
**Hardware:** 1× NVIDIA L4, about 30 min (07:58 to 08:28, 2026-11-30)

## Command

```
python -m emg2qwerty.train model=gru_ctc trainer.max_epochs=40 +trainer.limit_test_batches=0 \
  +module.input_norm=true optimizer.lr=1e-3 +trainer.gradient_clip_val=1.0 \
  +module.num_layers=2 +module.bidirectional=true module.hidden_size=360
```

## The only difference from run 06

| Setting | Run 06 | Run 08 |
|---|---|---|
| Peak LR | 3e-3 | **1e-3** (the repo / TDS default) |
| Model, params, clip, schedule shape, seed | BiGRU 2×360 + LN, 5.26M, 1.0, same | same |

## Checkpoints

| File | Epoch | Step | val/CER | SHA-256 |
|---|---|---|---|---|
| `checkpoints/epoch=38-step=4680.ckpt` (best by val/CER) | 38 | 4680 | 17.125 | `4eb10fdc0a236912b6e9bc9882cf4def9c1fd860c98714c8a3f4e265cfa9fb31` |
| `checkpoints/last.ckpt` | 39 | 4800 | 17.30 | `88f621c8ea53496b5da9526b88d194173819a1a0c90aa0cc96ec99974cd6731d` |

63 MB each.

## Validation results (best checkpoint)

`IER` = missed keys and `DER` = extra keys.

| Metric | Value |
|---|---|
| val/loss | 0.5578 |
| val/CER | **17.12** |
| missed keys (val/IER) | 3.94 |
| wrong keys (val/SER) | 11.12 |
| extra keys (val/DER) | 2.06 |
| test | not run |

Per-epoch numbers: [`val_metrics_per_epoch.csv`](val_metrics_per_epoch.csv).

## Comparison

| Model | Params | Peak LR | CER | Missed | Wrong | Extra |
|---|---|---|---|---|---|---|
| TDS baseline | 5.29M | 1e-3 | 21.80 | 6.03 | 14.16 | 1.62 |
| BiGRU 2×360 (run 06) | 5.26M | 3e-3 | 36.77 | 11.81 | 21.87 | 3.10 |
| TDS×2 → BiGRU 2×224 (run 07) | 5.10M | 3e-3 | 22.82 | 4.56 | 15.42 | 2.84 |
| **BiGRU 2×360 (run 08)** | 5.26M | **1e-3** | **17.12** | **3.94** | **11.12** | 2.06 |

TDS missed/extra confirmed by the teammate as `val/IER`/`val/DER` (same convention as this repo).

## Observations

- **The LR was the problem in run 06, not the size.** Dividing the peak LR by 3 takes the same model from 36.8 to 17.1. The stall in run 06 at peak LR does not occur here: val CER falls steadily (37.6 at ep 10, 28.0 at ep 16, 21.0 at ep 25, 18.8 at ep 30).
- **The result isn't one lucky epoch.** Val CER is at or below 18.0 for each of the last 8 epochs (32–39).
- **It beats TDS on missed and wrong keys** (3.9 vs 6.0*, 11.1 vs 14.2). Extra keys are about equal (2.1 vs 1.6*).
- **It still escapes the blank plateau fast at lr 1e-3** (val CER < 90 at epoch 5). LayerNorm, clipping and size together are enough. Contrast run 01 (small, no LayerNorm, lr 1e-3), which never escaped.
- **First sign of overfitting.** Final train CER is 11.8% (with augmentation) vs val 17.3%, a 5.5-point gap. The earlier runs had train ≈ val. Regularization (dropout between GRU layers, already supported via `module.dropout`) becomes relevant now.

## What this changes in earlier conclusions

- **The lr 3e-3 recipe doesn't transfer to large models.** It was picked by memorization on the 1.22M GRU. The best LR depends on model size, so runs 04–07 should be read as "at lr 3e-3".
- **The run 07 hybrid was probably LR-limited too.** It used lr 3e-3. Whether the conv front end still helps at lr 1e-3 is open (candidate follow-up: the hybrid at lr 1e-3).
- **The run 06 README's conclusion ("LR-limited, not capacity-limited") is confirmed.**

## Caveats

- **One seed.** The 4.7-point margin over TDS is larger than the epoch-to-epoch noise seen late in training (~0.5 points here), but seed-to-seed variance hasn't been measured. Confirm with ≥1 more seed before claiming "beats TDS".
- **Not real-time capable** (bidirectional); TDS has ~100 ms of lookahead. A large part of the advantage may come from future context.
- The recipe differs from TDS's in clipping (1.0 vs none) and LayerNorm. LR and parameter count now match.
