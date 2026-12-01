# Recurrent-model experiments: summary (subject 89335547, val split only)

All runs: 40 epochs, seed 1501, batch 32, 4 s windows, default augmentation, linear warmup (10 ep)
+ cosine LR schedule, greedy CTC decoding, 1× L4. **Test results: see [10-final-eval/README.md](10-final-eval/README.md).** Final model: run 08 + beam/LM decoding, **test CER 7.46** (greedy 16.19; TDS greedy 24.01).
Metric naming: in this repo `IER` = **missed** keys and `DER` = **extra** keys.

| Run | Model | LN | Peak LR | Clip | Params | Val CER < 90 from | Best val CER | Missed | Wrong | Extra | Real-time capable |
|---|---|---|---|---|---|---|---|---|---|---|---|
| [01](01-gru/README.md) | GRU 1×256 | – | 1e-3 | – | 1.22M | never | 99.71 | 99.69 | 0.02 | 0.00 | yes |
| [03](03-gru-noln/README.md) | GRU 1×256 | – | 3e-3 | 1.0 | 1.22M | ep 21 | 67.57 | 58.04 | 9.22 | 0.31 | yes |
| [02](02-gru-ln/README.md) | GRU 1×256 | ✓ | 3e-3 | 1.0 | 1.22M | ep 14 | 50.22 | 29.24 | 19.96 | 1.02 | yes |
| [05](05-gru2-ln/README.md) | GRU 2×256 | ✓ | 3e-3 | 1.0 | 1.62M | ep 11 | 42.18 | 14.24 | 24.99 | 2.95 | yes |
| [06](06-bigru2x360-ln/README.md) | BiGRU 2×360 | ✓ | 3e-3 | 1.0 | 5.26M | ep 5 | 36.77 | 11.81 | 21.87 | 3.10 | no |
| [04](04-bigru-ln/README.md) | BiGRU 1×256 | ✓ | 3e-3 | 1.0 | 2.03M | ep 7 | 33.54 | 10.52 | 19.38 | 3.63 | no |
| [07](07-tds2-bigru2x224-ln/README.md) | TDS×2 → BiGRU 2×224 | ✓ | 3e-3 | 1.0 | 5.10M | ep 7 | 22.82 | 4.56 | 15.42 | 2.84 | no |
| TDS baseline (teammate) | TDS conv ×4 | – | 1e-3 | – | 5.29M | – | 21.80 | 6.03 | 14.16 | 1.62 | ~100 ms lookahead |
| [08](08-bigru2x360-ln-lr1e-3/README.md) | **BiGRU 2×360** | ✓ | **1e-3** | 1.0 | 5.26M | ep 5 | **17.12** | **3.94** | **11.12** | 2.06 | no |
| [09](09-tds2-bigru2x224-ln-lr1e-3/README.md) | **TDS×2 → BiGRU 2×224** | ✓ | **1e-3** | 1.0 | 5.10M | ep 6 | **17.01** | 2.57 | 12.25 | 2.19 | no |

TDS missed/extra confirmed by the teammate as `val/IER`/`val/DER` (same convention as this repo).

## Findings so far

1. **The default GRU collapses to blank** (run 01). The data pipeline is not at fault: TDS memorizes a fixed batch in 300 steps while the GRU barely does ([01-gru/memorization_test.md](01-gru/memorization_test.md)). Observed cause: slow escape from the CTC blank plateau. The GRU input gates saturate on unnormalized features, and the fixed cosine schedule decays the LR before the escape.
2. **The optimization fixes are additive.** lr 3e-3 + clipping (99.7 → 67.6) and input LayerNorm (→ 50.2). Each makes the model escape earlier, which leaves more high-LR epochs to improve.
3. **Recurrent depth and bidirectionality help** (run 05: −8, run 04: −16.7 vs run 02), mostly by cutting missed keys.
4. **The best LR depends on model size.** lr 3e-3 was picked by memorization on the 1.22M GRU. On the TDS-sized BiGRU it stalls training (run 06: 36.8). The same model at lr 1e-3 (TDS's default) reaches **17.1 (run 08), the best of all runs, 4.7 below TDS**. Runs 04–07 are therefore "at lr 3e-3" results.
5. **The conv front end mainly helped trainability, not final accuracy.** At lr 3e-3 the hybrid beat the same-sized pure BiGRU by 14 points (run 07: 22.8 vs run 06: 36.8). At lr 1e-3 the two tie (run 09: 17.01 vs run 08: 17.12; mean over epochs 32–39: 17.55 vs 17.41). The hybrid learns faster mid-training and has fewer missed keys (2.6 vs 3.9), but more wrong keys (12.3 vs 11.1).
6. **Memorization speed ≠ final quality.** The hybrid was the slowest passing model on the one-batch test, but at the time it generalized best.
7. **The best model starts to overfit** (run 08: train 11.8 vs val 17.3). Earlier models had train ≈ val. Run 09 overfits more (9.5 vs 17.3). Dropout is now worth testing.

8. **Held-out test confirms the val conclusions for bidirectional models** (run 08 greedy: val 17.12, test 16.19 vs TDS 24.01). Unidirectional GRUs degrade sharply on whole-session test decoding (run 02: val 50, test 81).
9. **Beam search + character LM roughly halves CER** (run 08 test: 16.19 → 7.46), mainly by fixing wrong keys.

## Open caveats

- A single seed per configuration. Val CER moves ±2–5 points between epochs at high LR, so gaps under ~3 points (e.g. run 07 vs TDS) aren't resolved. Run 08's 4.7-point lead over TDS also needs a second seed.
- Faster-escaping models get more effective training under the fixed schedule, so "better architecture" and "trains faster" are partly confounded.
- The bidirectional models (04, 06, 07, 08) can't decode in real time. Runs 02–07 used lr 3e-3 + clip. Run 08 matches TDS's lr 1e-3 but adds clipping and LayerNorm.
- LM decoding was applied only to runs 08/09. Compare it with TDS only if TDS is LM-decoded too.
