import argparse
import csv
import json
import os
import subprocess
import sys
from pathlib import Path


def main():
    root = Path(__file__).resolve().parents[1]
    os.chdir(root)
    folder = Path(sys.argv[1]).resolve()
    folder.mkdir(parents=True, exist_ok=False)
    candidates = []
    for variant in ['dilated', 'control']:
        train = folder / variant / 'train'
        val = folder / variant / 'validation'
        command = [sys.executable, '-m', 'scripts.tcn_stage', '--variant', variant, '--data', 'data']
        for stage, out in [('smoke', folder / variant / 'smoke'), ('train', train)]:
            subprocess.run(command + [stage, '--out', str(out)], check=True)
        checkpoint = json.loads((train / 'run.json').read_text())['best_checkpoint']
        subprocess.run(command + ['validate', '--out', str(val), '--checkpoint', checkpoint], check=True)
        with (val / 'results.csv').open() as f:
            for row in csv.DictReader(f):
                candidates.append(dict(variant=variant, checkpoint=checkpoint, decoder=row['decoder'], validation_CER=float(row['CER_pct'])))
    best = min(candidates, key=lambda row: row['validation_CER'])
    (folder / 'selection.json').write_text(json.dumps(dict(winner=best, candidates=candidates), indent=2))
    subprocess.run([sys.executable, '-m', 'scripts.tcn_stage', 'test', '--variant', best['variant'], '--test-decoder', best['decoder'], '--data', 'data', '--out', str(folder / 'test'), '--checkpoint', best['checkpoint']], check=True)


if __name__ == '__main__':
    main()
