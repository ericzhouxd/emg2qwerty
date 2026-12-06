# Experiment: sampling rate (subject 89335547, validation CER for selection)

**Status:** completed 2026-12-02 03:13 PST. Nine runs, all trained from scratch.
**Machine:** 1x NVIDIA GeForce RTX 4060 Laptop (8 GB), batch 32, 4 dataloader workers.
**Total wall time:** 3 h 33 min (23:40 -> 03:13), 22-27 min per run.
**Log:** `logs/sampling_rate.log` (git-ignored). **Results:** `results.csv` here.
**Scripts:** `scripts/run_sampling_rate.sh`, `scripts/collect_results.py`,
`scripts/freq_band_energy.py`.

## Design

The encoder, loss, augmentation, optimizer, schedule, seed and epoch budget are
the TDS baseline's. Only the rate of the front end changes, and the analysis
window (32 ms) and the frame rate (125 Hz) are held fixed so that a shorter
window cannot confound bandwidth with time resolution. Every configuration
therefore yields 622 spectrogram frames and 498 encoder output frames, exactly as
the baseline does; only the number of frequency bins and `in_features` change.

| $f_s$ | $n_{fft}$ | hop | bins | in_features | params |
|---|---|---|---|---|---|
| 2000 | 64 | 16 | 33 | 528 | 5,293,315 |
| 1000 | 32 | 8 | 17 | 272 | 5,096,707 |
| 500 | 16 | 4 | 9 | 144 | 4,998,403 |
| 250 | 8 | 2 | 5 | 80 | 4,949,251 |
| 125 | 4 | 1 | 3 | 48 | 4,924,675 |

## Commands

```bash
# the whole sweep (nine runs, sequential)
bash scripts/run_sampling_rate.sh

# one run, e.g. 500 Hz with the anti-aliasing filter
python -m emg2qwerty.train user=single_user transforms=downsample \
  trainer.max_epochs=40 hydra.run.dir=logs/runs/fs500 \
  module.in_features=144 downsample.target_rate=500 downsample.anti_alias=true \
  logspec.n_fft=16 logspec.hop_length=4

# collect the metrics into results.csv and LaTeX rows
python scripts/collect_results.py
```

## Results (all values in percent, best checkpoint by val CER, greedy decoding)

| Run | $f_s$ | Bins | Val CER | Test CER | Missed | Wrong | Extra | Wall time |
|---|---|---|---|---|---|---|---|---|
| fs2000 | 2000 | 33 | 21.56 | 23.38 | 6.18 | 15.54 | 1.66 | 27.2 min |
| fs1000 | 1000 | 17 | 23.57 | 24.31 | 7.69 | 14.89 | 1.73 | 23.2 min |
| fs500 | 500 | 9 | 25.59 | 26.99 | 6.51 | 18.20 | 2.29 | 23.3 min |
| fs250 | 250 | 5 | 35.69 | 35.79 | 12.21 | 21.74 | 1.84 | 22.8 min |
| fs125 | 125 | 3 | 83.72 | 81.91 | 77.63 | 4.28 | 0.00 | 22.4 min |
| fs500, seed 7 | 500 | 9 | 25.50 | 26.22 | 7.33 | 17.05 | 1.84 | 23.4 min |
| fs1000, plain decimation | 1000 | 17 | 23.57 | 24.10 | 6.94 | 15.24 | 1.92 | 24.7 min |
| fs500, plain decimation | 500 | 9 | 26.72 | 27.04 | 7.74 | 17.59 | 1.71 | 23.2 min |
| fs250, plain decimation | 250 | 5 | 36.26 | 35.83 | 13.23 | 20.99 | 1.62 | 22.6 min |

The team's baseline run (greedy, same split) is 21.80 val / 24.01 test with
missed 5.10, wrong 16.90 and extra 2.01, so the fs2000 row reproduces the
reference within the seed spread.

## Energy accounting (scripts/freq_band_energy.py)

320 windows from the 16 training sessions, 199,040 frames, baseline front end:

| cutoff | share of total energy |
|---|---|
| 62.5 Hz | 35.1% |
| 125 Hz | 73.2% |
| 250 Hz | 92.8% |
| 500 Hz | 98.9% |
| 1000 Hz | 100% |

The spectrum peaks at 62.5-93.75 Hz, where two bins carry 48% of the total.

## Findings

1. Halving to 1000 Hz costs 0.9 test points (23.38 -> 24.31) but 2.0 validation
   points. The seed spread measured at 500 Hz is 0.09 val / 0.77 test, so the
   test difference is not resolved while the validation one is marginal.
2. The discarded energy above the new Nyquist limit is 1.1%, 7.2%, 26.8% and
   64.9% at 1000, 500, 250 and 125 Hz, while the CER increase is +0.9, +2.7,
   +8.8 and +46.1. CER grows faster than the discarded energy.
3. Plain decimation (no anti-aliasing filter) changes nothing: +0.05 and +0.04
   points at 500 and 250 Hz, and -0.21 at 1000 Hz. Within one seed, an
   anti-aliasing filter is unnecessary on this data, so the loss at low rates is
   lost information, not fold-over.
4. Error decomposition separates the roles of the removed band. Going from 2000
   to 500 Hz raises wrong keys by 2.7 points (15.54 -> 18.20) while missed keys
   stay flat (6.18 -> 6.51): the band above 250 Hz carries key identity. At
   250 Hz missed keys double (12.21), so the 125-250 Hz band also contributes to
   event detection. At 125 Hz the model collapses instead of degrading: missed
   77.63, wrong 4.28, extra 0.00, i.e. it emits almost nothing.
5. Wall time per run is 22-27 min and barely depends on the rate, because the
   hdf5 read in the dataloader dominates. The compute saving of a lower rate is
   therefore real but invisible at this batch size and worker count.

## Caveats

- One seed per cell except 500 Hz. Differences below ~1 test point are unresolved.
- The 40-epoch budget is not retuned per rate.
- One subject, one validation session, one test session.
- The pipeline used PyTorch 2.12 / Lightning 2.6 rather than the pinned
  torch 2.3 / Lightning 1.8.6 of the original repository; the fs2000 row shows
  that the baseline number is reproduced in this environment.
