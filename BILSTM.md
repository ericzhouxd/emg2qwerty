# BiLSTM-CTC on subject 89335547

The two-layer bidirectional LSTM uses 304 hidden units per direction, a layer-normalized 768-feature input and a 608-feature readout. The model has 5,302,979 trainable parameters. Training ran for 40 epochs with seed 1501 and took 34.4 minutes on an NVIDIA L4.

From the repository root, activate the course environment (recorded versions: Python 3.10.13, PyTorch 2.3.0 and Lightning 1.8.6). Place the prescribed single-user HDF5 files in data/ and fetch the real KenLM binary in models/lm/. Each stage requires a fresh output directory.

```bash
export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
export OMP_NUM_THREADS=1
RUN=$(mktemp -d)
python -m scripts.run_bilstm train --data data --workers 2 --out "$RUN/train"
BEST=$(python -c 'import json,sys;print(json.load(open(sys.argv[1]))["best_checkpoint"])' "$RUN/train/run.json")
python -m scripts.run_bilstm validate --data data --workers 2 --checkpoint "$BEST" --out "$RUN/validation"
python -m scripts.run_bilstm test --data data --workers 2 --checkpoint "$BEST" --out "$RUN/test"
```

The selected checkpoint (epoch 39, step 4800) has SHA-256 3d92925e0fc40559cb8fed7bdbd49c06ea6725cef08c3129a2890a18bddc9fb5. Both evaluations used that checkpoint. With greedy decoding, validation and test CER were 17.48% and 18.09%. With beam search and the 6-gram LM, they were 11.48% and 8.54%. See [per-decoder results](experiments/bilstm_decoder_results.csv) for the full-precision error breakdown and [epoch history](experiments/bilstm_epoch_cer.csv) for the 40 training and validation CER pairs. All rates are percentages of reference characters.
