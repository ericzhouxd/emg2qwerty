#!/usr/bin/env bash
# Sampling-rate sweep for the C147A final project (Xingyang Wang).
# Every run: TDS baseline encoder, 40 epochs, seed 1501, batch 32,
# 4 s windows, identical augmentation. Only the rate of the front end changes.
set -u

PY=/home/wangxy/miniconda3/envs/ml/bin/python
cd "$(dirname "$0")/.." || exit 1

run() {
  name=$1
  shift
  rm -rf "logs/runs/$name"
  echo "=================== $name ==================="
  date
  $PY -m emg2qwerty.train \
    user=single_user \
    transforms=downsample \
    trainer.max_epochs=40 \
    hydra.run.dir="logs/runs/$name" \
    "$@"
  date
}

# 2000 Hz is the baseline itself (33 bins, 528 features)
run fs2000        module.in_features=528 downsample.target_rate=2000 downsample.anti_alias=true  logspec.n_fft=64 logspec.hop_length=16
run fs1000        module.in_features=272 downsample.target_rate=1000 downsample.anti_alias=true  logspec.n_fft=32 logspec.hop_length=8
run fs500         module.in_features=144 downsample.target_rate=500  downsample.anti_alias=true  logspec.n_fft=16 logspec.hop_length=4
run fs250         module.in_features=80  downsample.target_rate=250  downsample.anti_alias=true  logspec.n_fft=8  logspec.hop_length=2
run fs125         module.in_features=48  downsample.target_rate=125  downsample.anti_alias=true  logspec.n_fft=4  logspec.hop_length=1

# Naive decimation, no anti-aliasing filter: same rates, fold-over kept
run fs1000_naive  module.in_features=272 downsample.target_rate=1000 downsample.anti_alias=false logspec.n_fft=32 logspec.hop_length=8
run fs500_naive   module.in_features=144 downsample.target_rate=500  downsample.anti_alias=false logspec.n_fft=16 logspec.hop_length=4
run fs250_naive   module.in_features=80  downsample.target_rate=250  downsample.anti_alias=false logspec.n_fft=8  logspec.hop_length=2

# Second seed on the point where the curve is expected to bend
run fs500_seed2   module.in_features=144 downsample.target_rate=500  downsample.anti_alias=true  logspec.n_fft=16 logspec.hop_length=4 seed=7

echo "=================== all runs finished ==================="
date
