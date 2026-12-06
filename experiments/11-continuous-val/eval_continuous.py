"""Evaluation only (no training): score the run 08 BiGRU checkpoint under several
validation decoding protocols. Nothing under emg2qwerty/ or config/ is changed.

Each condition builds a WindowedEMGDataset with the repo's own class and runs the
same steps as CTCModule._step (forward, emission lengths, decoder.decode_batch,
CharacterErrorRates.update), with raw edit counts kept so reference lengths can be
reported. Conditions a and e reproduce the recorded trainer.validate/trainer.test
numbers, which checks this loop against the Lightning path.

Usage: eval_continuous.py <condition> [--decoder ctc_greedy|ctc_beam]
  a  validation, standard windows (8000, padding [1800, 200], batch 32)  -> "windows"
  b  validation session decoded whole, as test is (padding 0, batch 1)   -> "full"
  c  first 212*8000 raw samples of validation, decoded whole             -> "matched"
  d  validation, independent 8000-sample windows, padding [0, 0]         -> "unpadded"
  e  test session decoded whole (sanity check)
"""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import Levenshtein
import torch
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from torch.utils.data import DataLoader

from emg2qwerty import transforms
from emg2qwerty.data import LabelData, WindowedEMGDataset

REPO = Path(__file__).resolve().parents[2]
CKPT = REPO / "logs/2026-11-30/07-58-39/checkpoints/epoch=38-step=4680.ckpt"
W = 8000

p = argparse.ArgumentParser()
p.add_argument("condition", choices=list("abcde"))
p.add_argument("--decoder", default="ctc_greedy", choices=["ctc_greedy", "ctc_beam"])
args = p.parse_args()

with initialize_config_dir(config_dir=str(REPO / "config"), version_base=None):
    cfg = compose("base", overrides=["model=gru_ctc", f"decoder={args.decoder}",
                                     f"dataset.root={REPO / 'data'}"]
                 # ctc_beam's lm_path uses ${hydra:runtime.cwd}, unset under compose()
                 + ([f"decoder.lm_path={REPO / 'models/lm/wikitext-103-6gram-charlm.bin'}"]
                    if args.decoder == "ctc_beam" else []))

module_cls = instantiate(cfg.module, optimizer=cfg.optimizer, lr_scheduler=cfg.lr_scheduler,
                         decoder=cfg.decoder, _recursive_=False).__class__
module = module_cls.load_from_checkpoint(str(CKPT), optimizer=cfg.optimizer,
                                         lr_scheduler=cfg.lr_scheduler, decoder=cfg.decoder)
module = module.cuda().eval()
tf = transforms.Compose([instantiate(c) for c in cfg.transforms.val])

def session(split):
    (s,) = [d["session"] for d in cfg.dataset[split]]
    return Path(cfg.dataset.root) / f"{s}.hdf5"

c = args.condition
split = "test" if c == "e" else "val"
path = session(split)
if c == "a":
    ds = WindowedEMGDataset(path, window_length=cfg.datamodule.window_length,
                            padding=tuple(cfg.datamodule.padding), transform=tf)
    bs = cfg.batch_size
    assert (cfg.datamodule.window_length, list(cfg.datamodule.padding)) == (W, [1800, 200])
elif c in "be":
    ds = WindowedEMGDataset(path, window_length=None, padding=(0, 0), transform=tf); bs = 1
elif c == "c":
    # One window covering exactly the 212 complete 4 s windows; labels cover the same span.
    ds = WindowedEMGDataset(path, window_length=212 * W, padding=(0, 0), transform=tf); bs = 1
    assert len(ds) == 1
else:
    ds = WindowedEMGDataset(path, window_length=W, padding=(0, 0), transform=tf); bs = cfg.batch_size

dl = DataLoader(ds, batch_size=bs, shuffle=False, num_workers=cfg.num_workers,
                collate_fn=WindowedEMGDataset.collate)
n = Counter()
with torch.no_grad():
    for batch in dl:
        inputs = batch["inputs"].cuda()
        emissions = module(inputs)
        emission_lengths = batch["input_lengths"] - (inputs.shape[0] - emissions.shape[0])
        preds = module.decoder.decode_batch(emissions=emissions.cpu().numpy(),
                                            emission_lengths=emission_lengths.numpy())
        targets, tl = batch["targets"].numpy(), batch["target_lengths"].numpy()
        for i in range(len(tl)):
            tgt = LabelData.from_labels(targets[: tl[i], i])
            ops = Counter(op for op, _, _ in Levenshtein.editops(preds[i].text, tgt.text))
            n.update(missed=ops["insert"], extra=ops["delete"], wrong=ops["replace"],
                     ref=len(tgt), pred=len(preds[i].text), segments=1)

pct = lambda k: 100 * n[k] / n["ref"]
row = dict(condition=c, split=split, decoder=args.decoder, segments=n["segments"],
           input_samples=len(ds) * ds.window_length if c != "a" else None,
           ref_chars=n["ref"], pred_chars=n["pred"],
           edits=n["missed"] + n["wrong"] + n["extra"], missed=n["missed"], wrong=n["wrong"],
           extra=n["extra"], CER=round(pct("missed") + pct("wrong") + pct("extra"), 4),
           missed_pct=round(pct("missed"), 4), wrong_pct=round(pct("wrong"), 4),
           extra_pct=round(pct("extra"), 4))
print(json.dumps(row))
out = Path(__file__).parent / "results.csv"
new = not out.exists()
with out.open("a", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(row))
    if new:
        w.writeheader()
    w.writerow(row)
