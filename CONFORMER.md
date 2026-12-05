# Single-subject Conformer experiment

Extract the overlay in a clean checkout of ericzhouxd/emg2qwerty at
dd7345fd86bb836d0ca7402fa35bff9a6e1b2f2d. Use its PyTorch and torchaudio
environment, all 18 HDF5 files from the course split, and the real KenLM
binary in models/lm (download via Git LFS if it is a pointer).
Run from the checkout root. Replace /path/to/data with the HDF5 directory.

```bash
python -m scripts.run_conformer smoke --data /path/to/data --out runs/smoke
python -m scripts.run_conformer train --data /path/to/data --out runs/train
BEST=$(python -c "import json; print(json.load(open('runs/train/run.json'))['best_checkpoint'])")
python -m scripts.run_conformer validate --checkpoint "$BEST" --data /path/to/data --out runs/validation
```

After locking the model and decoding settings on validation, run:

```bash
python -m scripts.run_conformer test --checkpoint "$BEST" --data /path/to/data --out runs/test
```

The smoke run checks two training and two validation batches. Training uses
40 epochs, retains the minimum greedy validation CER checkpoint, and leaves
test evaluation for the separate test command. If training is interrupted,
use the train command with a fresh output directory and pass last.ckpt via
--checkpoint. Keep the original best checkpoint and compare its validation
score if resuming into a new directory.

Archive run.json, config.yaml, beam.yaml, history/version_0/metrics.csv,
the selected checkpoint, and validation/test results.csv. The CSV logger
records epoch and step numbers for learning curves. Use the two results
files for the decoder table. Rates use the reference character count as
denominator; the fork computes edit operations from prediction to target
(IER = missed, SER = wrong, DER = extra).
