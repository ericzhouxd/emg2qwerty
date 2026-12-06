# Validation audits for subject 89335547

These are post-selection diagnostics for the epoch-39 Conformer and BiLSTM. See [results.csv](results.csv) for the data behind the report. The original checkpoint selection and held-out test results are unchanged by the replay.

## Inputs

Use the original validation HDF5 recording (Unix session identifier 1622862148) and the selected epoch-39, step-4800 checkpoint from **each** run. Both checkpoint files have the same basename. Keep them in separate folders. The checkpoints and recording are external inputs. Oscar's local archives are named `conformer-backup` and `bilstm-final-sYg5YCDh`. For an exact replay, obtain those original checkpoints from Oscar. Training instructions are in [CONFORMER.md](../../CONFORMER.md) and [BILSTM.md](../../BILSTM.md). A fresh training run may produce different weights.

| Input | SHA-256 |
| --- | --- |
| Conformer checkpoint | 842d29c0fee566fc5541191c1bbc33b8dbe628077fdd17532f9ad9594db1268d |
| BiLSTM checkpoint | 3d92925e0fc40559cb8fed7bdbd49c06ea6725cef08c3129a2890a18bddc9fb5 |
| Validation session | d964ab9c7b265b9cb3ccee03cb5aa26a2558cbc3ccfe1d5e9c94536637e301b2 |

## Commands

Run in Bash from the repository root with Python 3.13, NumPy 2.1.2, SciPy 1.14.1 and Node.js 24. Paths below assume the two archive directories and the course data directory are at the repository root. Adjust their locations as needed.

```bash
set -eu
python -m pip install numpy==2.1.2 scipy==1.14.1
A=experiments/validation_audits
VAL=$(printf '%s' data/*1622862148*.hdf5)
C='conformer-backup/train/checkpoints/epoch=39-step=4800.ckpt'
L='bilstm-final-sYg5YCDh/train/checkpoints/epoch=39-step=4800.ckpt'
export OPENBLAS_NUM_THREADS=1

for mode in windows unpadded matched full; do
    python "$A/replay.py" conformer "$mode" --checkpoint "$C" --session "$VAL"
done
for mode in windows matched full; do
    python "$A/replay.py" bilstm "$mode" --checkpoint "$L" --session "$VAL"
done

work=$(mktemp -d)
python "$A/replay.py" conformer beam-input --checkpoint "$C" --session "$VAL" --beam-output "$work/frames.bin"
node "$A/beam_replay.cjs" "$work/frames.bin"
```

## Reading the results

- **windows** scores 212 independent four-second targets with up to 0.9 s of preceding and 0.1 s of following EMG. **unpadded** uses the same targets and resets with zero added context.
- **matched** decodes the same 4,514 reference characters continuously. **full** includes the trailing partial window for 4,524 characters. Both preserve the Conformer's internal chunking.
- CER is 100 times the total Levenshtein edits divided by the total number of reference characters. On continuous Conformer input, several optimal alignments can have the same edit distance. The replay minimizes and maximizes extra keys among alignments at that distance.
- The Node output lists edit counts in the order greedy, prefix beam alone, prefix beam with the insertion bonus alone. Both beams use width 50 and the top ten labels per frame. The bonus is 2.0 per net character. Neither replay beam uses an LM. The full 6-gram LM comparison is from the separately archived [decoder evaluation](../conformer_decoder_results.csv).
- The independent CPU replay differs from the archived Conformer GPU greedy validation run by one edit (1,382 versus 1,383). The BiLSTM reproduces the archived 789 edits. Small floating-point differences can change an argmax at a near tie.
- The CPU reader is specific to these three files. It verifies their hashes before using the original HDF5 layout and checkpoint tensor records. No GPU, retraining, or KenLM installation is needed for the CPU controls.
