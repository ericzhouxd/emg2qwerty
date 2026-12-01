# Experiment 10: final evaluation

Evaluates saved checkpoints only (no training) with [`eval.sh`](eval.sh) (`train=False`). Each command's
console output is in `run<NN>_<decoder>_<split>.log`, and start/end times are in `progress.out`.

## Selection rule (fixed 2026-11-30 ~09:30, before any test-set evaluation)

1. **Candidates:** run 08 (BiGRU 2×360 + LN, lr 1e-3) and run 09 (TDS×2 → BiGRU 2×224 + LN, lr 1e-3),
   each with greedy decoding and with beam search + 6-gram character LM (`decoder=ctc_beam`, repo defaults:
   beam 50, LM weight 2.0, insertion bonus 2.0). No decoder parameters are tuned.
2. **Final model and decoder = the candidate with the lowest val CER** (best checkpoint of each run).
   If two candidates are within 0.1 CER on val, prefer greedy (simpler).
3. **The test set is evaluated once per reported configuration**, after step 2:
   - the final model + decoder, plus the other finalist with the same decoder (as a robustness check);
   - greedy test CER for every run 01–09 best checkpoint, for the comparison table.
   Test numbers are reported but **not used to change the selection**, and no further models are
   trained after the test evaluation.
4. **Comparison with TDS:** greedy vs greedy (TDS: val 21.80, test 24.01, teammate's report).
   If the final pick uses LM decoding, its greedy numbers are reported alongside, and the LM gain is
   presented as a decoding effect, not an architecture effect.

## Results

### Step 2: selection on val (best checkpoint of each run)

| Candidate | Val CER | Missed | Wrong | Extra |
|---|---|---|---|---|
| **Run 08 + beam/LM** | **11.23** | 2.75 | 6.05 | 2.44 |
| Run 09 + beam/LM | 11.50 | 2.37 | 6.40 | 2.72 |
| Run 09 greedy | 17.01 | 2.57 | 12.25 | 2.19 |
| Run 08 greedy | 17.12 | 3.94 | 11.12 | 2.06 |

**Final model: run 08 (BiGRU 2×360 + LN, lr 1e-3) with beam search + 6-gram char LM.** This was committed in `10fbf57` before any test run.

### Step 3: test set (evaluated once per configuration, 2026-11-30 09:44–10:08)

`IER` = missed keys and `DER` = extra keys. Test sessions are decoded whole (no windowing), as in the repo and the TDS baseline.

| Run | Model | Decoder | Val CER | **Test CER** | Missed | Wrong | Extra |
|---|---|---|---|---|---|---|---|
| **08 (final)** | BiGRU 2×360, lr 1e-3 | beam + LM | 11.23 | **7.46** | 1.97 | 4.97 | 0.52 |
| 09 | TDS×2 → BiGRU 2×224, lr 1e-3 | beam + LM | 11.50 | 9.51 | 2.12 | 6.48 | 0.91 |
| 08 | BiGRU 2×360, lr 1e-3 | greedy | 17.12 | **16.19** | 2.72 | 11.63 | 1.84 |
| 09 | TDS×2 → BiGRU 2×224, lr 1e-3 | greedy | 17.01 | 17.85 | 2.20 | 13.88 | 1.77 |
| 07 | TDS×2 → BiGRU 2×224, lr 3e-3 | greedy | 22.82 | 24.90 | 1.84 | 19.19 | 3.87 |
| 04 | BiGRU 1×256 | greedy | 33.54 | 34.84 | 6.27 | 25.44 | 3.13 |
| 06 | BiGRU 2×360, lr 3e-3 | greedy | 36.77 | 36.81 | 5.55 | 26.84 | 4.41 |
| 05 | GRU 2×256 | greedy | 42.18 | 49.02 | 30.54 | 18.26 | 0.22 |
| 03 | GRU 1×256, no LN | greedy | 67.57 | 73.29 | 68.90 | 4.39 | 0.00 |
| 02 | GRU 1×256 + LN | greedy | 50.22 | 81.13 | 78.86 | 2.27 | 0.00 |
| 01 | GRU 1×256, defaults | greedy | 99.71 | 100.00 | 100.00 | 0.00 | 0.00 |
| TDS (teammate) | TDS conv ×4 | greedy | 21.80 | 24.01 | 5.10 | 16.90 | 2.01 |

TDS missed/extra: confirmed by the teammate as `test/IER`/`test/DER` (same convention as this repo).

### Observations

- **Architecture (greedy vs greedy):** the final BiGRU reaches 16.19 test CER vs TDS's 24.01, 7.8 points lower. Val showed 4.7 (17.12 vs 21.80), so the lead holds on held-out data.
- **Decoding:** beam + LM roughly halves the test CER (16.19 → 7.46), almost entirely by cutting wrong keys (11.63 → 4.97) and extra keys (1.84 → 0.52). This is a decoding effect on top of the model. Compare it with TDS only if TDS is LM-decoded as well.
- **Run 08 vs run 09 on test:** run 08 is ahead with both decoders (16.19 vs 17.85, 7.46 vs 9.51), consistent with run 08's slightly better late-epoch val average.
- **Unidirectional GRUs degrade on test; bidirectional models don't.** Test/val CER: runs 02 (81 vs 50), 03 (73 vs 68) and 05 (49 vs 42) are all worse on test, mostly through *missed* keys. The bidirectional runs 04/06/08 are within ±1.3 points. Validation uses 4 s windows (as in training), but test feeds the **whole session as one sequence**. A hypothesis, not tested here: a forward-only GRU's hidden state drifts over sequences far longer than the 4 s windows it was trained on, while the backward pass gives bidirectional models a second, independent view of each frame.
- **Ranking agreement:** apart from the unidirectional runs, the test ranking matches the val ranking.

### Caveats

- One seed per configuration. The test set is a single session.
- The LM decoder uses repo defaults (beam 50, LM weight 2.0, insertion bonus 2.0) and was not tuned.
- The bidirectional models can't decode in real time.
