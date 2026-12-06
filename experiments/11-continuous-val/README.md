# Experiment 11: run 08 BiGRU, validation decoded continuously

**Evaluation only.** No training and no model selection. Nothing under `emg2qwerty/` or `config/` was changed.
This experiment scores the run 08 BiGRU under the validation protocols from
[`../validation_audits/README.md`](../validation_audits/README.md), so it can be compared with the
teammate's Conformer and BiLSTM audits.

- **Checkpoint:** `logs/2026-11-30/07-58-39/checkpoints/epoch=38-step=4680.ckpt` (run 08, `model=gru_ctc`, selected on val/CER 17.12 before testing)
- **Script:** [`eval_continuous.py`](eval_continuous.py). It builds each condition with the repo's own `WindowedEMGDataset` and the val transform (ToTensor + LogSpectrogram), then runs the same steps as `CTCModule._step`: forward pass, emission lengths, `decoder.decode_batch`, and `Levenshtein.editops`, as in `CharacterErrorRates`. It also keeps raw counts, so reference lengths can be reported. Conditions (a) and (e) reproduce the recorded `trainer.validate` and `trainer.test` numbers exactly, which checks this loop against the Lightning path.
- **Hardware:** 1× NVIDIA L4. Each greedy condition takes about 30 s, most of it loading.

Metric names: IER = **missed**, SER = **wrong**, DER = **extra**. All values are % of reference characters.

## Results (greedy unless noted)

| Cond. | Protocol (audit name) | Input | Ref chars | CER | Missed | Wrong | Extra | Conformer | BiLSTM |
|---|---|---|---|---|---|---|---|---|---|
| (a) | 212 × 4 s windows, padding [1800, 200], batch 32 (**windows**) | val | 4,514 | **17.12** | 3.94 | 11.12 | 2.06 | 30.64 | 17.48 |
| (b) | whole session, exactly as test (padding 0, batch 1) (**full**) | val | 4,524 | **15.30** | 2.85 | 10.99 | 1.46 | 18.19 | 16.05 |
| (c) | first 212 × 8000 samples decoded as one sequence (**matched**) | val | 4,514 | **15.26** | 2.86 | 10.97 | 1.44 | 18.23 | 16.02 |
| (d) | 212 independent 4 s windows, padding [0, 0] (**unpadded**) | val | 4,514 | **36.11** | 26.50 | 8.91 | 0.71 | 25.70 | n/a |
| (e) | whole test session (sanity check) | test | 4,627 | **16.19** | 2.72 | 11.63 | 1.84 | n/a | n/a |
| (b) beam | as (b), `decoder=ctc_beam` (6-gram char LM) | val | 4,524 | **7.82** | 1.86 | 5.39 | 0.57 | n/a | n/a |

Conformer and BiLSTM numbers come from [`../validation_audits/results.csv`](../validation_audits/results.csv), CPU replay. The Conformer (a) value is its GPU archive number.
Raw edit counts are in [`results.csv`](results.csv). Missed, wrong and extra edits are counted as follows:
(a) 178 / 502 / 93 = 773 edits; (b) 129 / 497 / 66 = 692; (c) 129 / 495 / 65 = 689; (d) 1196 / 402 / 32 = 1630; (e) 126 / 538 / 85 = 749.

Checks:
- (a) reproduces the recorded val CER 17.12 (missed 3.94, wrong 11.12, extra 2.06) exactly, with a difference below 0.01.
- (e) reproduces the recorded test CER 16.19 exactly.
- The reference counts (4,514 / 4,524) match the audit's.

## Reading the results

- **Continuous decoding helps the BiGRU.** CER falls from 17.12 to 15.30, 1.8 points. The BiLSTM gains 1.4 points (17.48 → 16.05) and the Conformer 12.4 points (30.64 → 18.19). Most of the BiGRU's gain is fewer missed keys (3.94 → 2.85) and fewer extra keys (2.06 → 1.46). Wrong keys barely change (11.12 → 10.99). This is consistent with errors at window boundaries, though this run does not locate the errors. Under the continuous protocol the BiGRU is the best of the three: 15.30 vs 16.05 (BiLSTM) and 18.19 (Conformer).
- **The trailing partial window barely matters.** (b) and (c) differ by 3 edits on 10 extra reference characters (15.30 vs 15.26).
- **Context padding is critical for the BiGRU.** Without the 0.9 s / 0.1 s context, CER jumps to 36.11. Nearly all of the increase is missed keys (26.5%): with no left context the recurrent state starts cold, and keys near window edges are not emitted. The Conformer loses less in this condition (25.70).
- **Beam + LM:** continuous validation with `ctc_beam` gives 7.82 (84 / 244 / 26 = 354 edits). The same decoder on standard windows gave 11.23 ([`../10-final-eval/run08_ctc_beam_val.log`](../10-final-eval/run08_ctc_beam_val.log)), and on the whole test session 7.46.
- Validation (b) at 15.30 and test (e) at 16.19 are produced by the identical protocol, so the val→test gap under that protocol is 0.9 points.

## Commands

Run from the repo root:

```bash
cd ~/emg2qwerty/experiments/11-continuous-val
PY=~/miniforge3/envs/emg2qwerty/bin/python
for c in a b c d e; do
  PYTHONPATH=~/emg2qwerty $PY eval_continuous.py $c > logs/${c}_ctc_greedy.log 2>&1
done
PYTHONPATH=~/emg2qwerty $PY eval_continuous.py b --decoder ctc_beam > logs/b_ctc_beam.log 2>&1   # about 20 min, CPU beam search
```

Each run appends one row to `results.csv` and prints it as JSON on the last line of its log.
For (c) no wrapper was needed: `WindowedEMGDataset(window_length=212*8000, padding=(0, 0))` has exactly one item, starting at offset 0. Its labels cover that same span.
