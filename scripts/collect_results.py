"""Collect the final val/test metrics of every sampling-rate run.

Reads logs/sampling_rate.log, which is written by scripts/run_sampling_rate.sh,
and writes experiments/01-sampling-rate/results.csv plus the LaTeX rows for the
two tables in Xingyang.tex.

Usage (from the repo root):
    python scripts/collect_results.py
"""

import csv
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
LOG = REPO / "logs" / "sampling_rate.log"
OUT = REPO.parent / "experiments" / "01-sampling-rate"

RUNS = [
    # name, fs, bins, in_features, params, naive
    ("fs2000", 2000, 33, 528, 5293315, False),
    ("fs1000", 1000, 17, 272, 5096707, False),
    ("fs500", 500, 9, 144, 4998403, False),
    ("fs250", 250, 5, 80, 4949251, False),
    ("fs125", 125, 3, 48, 4924675, False),
    ("fs1000_naive", 1000, 17, 272, 5096707, True),
    ("fs500_naive", 500, 9, 144, 4998403, True),
    ("fs250_naive", 250, 5, 80, 4949251, True),
    ("fs500_seed2", 500, 9, 144, 4998403, False),
]

KEYS = {"val/CER": "val_cer", "val/IER": "val_missed", "val/SER": "val_wrong",
        "val/DER": "val_extra", "test/CER": "test_cer", "test/IER": "test_missed",
        "test/SER": "test_wrong", "test/DER": "test_extra"}


def split_blocks(text: str) -> dict[str, str]:
    blocks: dict[str, str] = {}
    current = None
    buffer: list[str] = []
    for line in text.splitlines():
        match = re.match(r"^=+ (\S+) =+$", line.strip())
        if match:
            if current:
                blocks[current] = "\n".join(buffer)
            current = match.group(1)
            buffer = []
        elif current:
            buffer.append(line)
    if current:
        blocks[current] = "\n".join(buffer)
    return blocks


def parse_block(block: str) -> dict[str, float]:
    # The last printed dict holds the post-training validate/test numbers.
    tail = block[block.rfind("'val_metrics'"):]
    out: dict[str, float] = {}
    for key, field in KEYS.items():
        matches = re.findall(r"'" + re.escape(key) + r"':\s*([0-9.eE+-]+)", tail)
        if matches:
            out[field] = float(matches[-1])
    return out


def main() -> None:
    text = LOG.read_text(errors="ignore").replace("\r", "\n")
    blocks = split_blocks(text)

    rows = []
    for name, fs, bins, in_features, params, naive in RUNS:
        if name not in blocks:
            continue
        metrics = parse_block(blocks[name])
        if "val_cer" not in metrics:
            continue
        row = dict(run=name, fs=fs, bins=bins, in_features=in_features,
                   params=params, naive=naive, **metrics)
        rows.append(row)

    OUT.mkdir(parents=True, exist_ok=True)
    fields = ["run", "fs", "bins", "in_features", "params", "naive",
              "val_cer", "val_missed", "val_wrong", "val_extra",
              "test_cer", "test_missed", "test_wrong", "test_extra"]
    with (OUT / "results.csv").open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    print(f"{'run':<14}{'fs':>6}{'bins':>6}{'val':>8}{'test':>8}{'miss':>8}{'wrong':>8}{'extra':>8}")
    for row in rows:
        print(f"{row['run']:<14}{row['fs']:>6}{row['bins']:>6}"
              f"{row.get('val_cer', float('nan')):>8.2f}{row.get('test_cer', float('nan')):>8.2f}"
              f"{row.get('test_missed', float('nan')):>8.2f}{row.get('test_wrong', float('nan')):>8.2f}"
              f"{row.get('test_extra', float('nan')):>8.2f}")

    print()
    print("LaTeX rows (Table: rate sweep):")
    for row in rows:
        print(f"    {row['run'].replace('_', '-')} & {row['fs']} & {row['bins']} & "
              f"{row.get('val_cer', 0):.2f} & {row.get('test_cer', 0):.2f} & "
              f"{row.get('test_missed', 0):.2f} & {row.get('test_wrong', 0):.2f} \\\\")
    print("wrote", OUT / "results.csv")


if __name__ == "__main__":
    main()
