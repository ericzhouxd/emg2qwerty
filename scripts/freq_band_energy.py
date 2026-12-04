"""Average log-spectrogram energy per 31.25 Hz band on the training split.

Uses the same front end as the baseline (n_fft=64, hop=16 at 2 kHz) so that
band k covers k * 31.25 Hz. Writes a CSV to experiments/00-freq-band-energy.

Usage (from the repo root):
    python scripts/freq_band_energy.py
"""

import csv
from pathlib import Path

import numpy as np
import torch
import yaml

from emg2qwerty.data import EMGSessionData
from emg2qwerty.transforms import LogSpectrogram, ToTensor

REPO = Path(__file__).resolve().parents[1]
OUT = REPO.parent / "experiments" / "00-freq-band-energy"
WINDOW = 10000
N_PER_SESSION = 20
FS = 2000
N_FFT = 64
HOP = 16


def main() -> None:
    cfg = yaml.safe_load((REPO / "config" / "user" / "single_user.yaml").read_text())
    sessions = [s["session"] for s in cfg["dataset"]["train"]]
    root = REPO / "data"

    to_tensor = ToTensor()
    logspec = LogSpectrogram(n_fft=N_FFT, hop_length=HOP)

    power_sum = np.zeros(N_FFT // 2 + 1, dtype=np.float64)
    n_frames = 0
    n_windows = 0
    total_samples = 0

    for name in sessions:
        session_path = root / f"{name}.hdf5"
        session = EMGSessionData(session_path)
        length = len(session)
        total_samples += length
        starts = np.linspace(0, length - WINDOW, N_PER_SESSION).astype(int)
        for start in starts:
            window = session[int(start) : int(start) + WINDOW]
            spec = logspec(to_tensor(window))  # (622, 2, 16, 33) log10 power
            power = torch.pow(10.0, spec)  # back to power
            power_sum += power.sum(dim=(0, 1, 2)).double().numpy()
            n_frames += spec.shape[0]
            n_windows += 1
        print(f"{name[:24]}  windows {n_windows}  frames {n_frames}")

    mean_power = power_sum / max(n_frames, 1)
    freqs = np.arange(len(mean_power)) * (FS / N_FFT)
    db = 10.0 * np.log10(mean_power + 1e-12)
    share = mean_power / mean_power.sum()
    cumulative = np.cumsum(share)

    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "bands.csv").open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            ["bin", "center_hz", "mean_power", "power_db", "share", "cumulative_share"]
        )
        for k in range(len(mean_power)):
            writer.writerow(
                [k, f"{freqs[k]:.2f}", f"{mean_power[k]:.6e}", f"{db[k]:.3f}",
                 f"{share[k]:.6f}", f"{cumulative[k]:.6f}"]
            )

    print()
    print("bin  center_hz   power_dB   share   cumulative")
    for k in range(len(mean_power)):
        print(f"{k:3d}  {freqs[k]:8.2f}  {db[k]:8.2f}  {share[k]:6.4f}  {cumulative[k]:6.4f}")

    print()
    for cutoff in (1000, 500, 250, 125, 62.5):
        below = cumulative[freqs <= cutoff]
        print(f"energy below {cutoff:6.1f} Hz: {100 * below[-1]:5.1f} %")
    print()
    print(f"windows {n_windows}, frames {n_frames}, samples {total_samples:,}")
    print("wrote", OUT / "bands.csv")


if __name__ == "__main__":
    main()
