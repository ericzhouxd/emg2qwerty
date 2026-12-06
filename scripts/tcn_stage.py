"""Run from Eric's checkout with python -m scripts.run_conformer."""

import argparse
import csv
import hashlib
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import pytorch_lightning as pl
import torch
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from omegaconf import OmegaConf
from pytorch_lightning.callbacks import LearningRateMonitor, ModelCheckpoint
from pytorch_lightning.loggers import CSVLogger

from emg2qwerty.transforms import Compose


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["smoke", "train", "validate", "test"])
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--variant", choices=["dilated", "control"], required=True)
    parser.add_argument("--test-decoder", choices=["greedy", "beam_lm"])
    args = parser.parse_args()
    if args.stage in {"validate", "test"} and not args.checkpoint:
        parser.error("Evaluation needs the selected --checkpoint.")
    if args.workers < 1:
        parser.error("The repository dataloader uses persistent workers and needs at least one.")
    root = Path(__file__).resolve().parents[1]
    with initialize_config_dir(version_base=None, config_dir=str(root / "config")):
        cfg = compose(config_name="base", overrides=[
            f"model=tcn_{args.variant}", "trainer.max_epochs=40", "optimizer.lr=0.001",
            "decoder=ctc_greedy", "user=single_user", "+trainer.gradient_clip_val=1.0",
        ])
        beam = compose(config_name="base", overrides=["decoder=ctc_beam"]).decoder
    beam.lm_path = str(root / "models/lm/wikitext-103-6gram-charlm.bin")
    cfg.dataset.root = str(args.data.resolve())
    cfg.trainer.default_root_dir = str(args.out.resolve())
    cfg.num_workers = args.workers
    cfg.callbacks[1].dirpath = str(args.out.resolve() / "checkpoints")
    pl.seed_everything(cfg.seed, workers=True)
    datasets = {}
    for split in ("train", "val", "test"):
        sessions = [args.data.resolve() / (row.session + ".hdf5") for row in cfg.dataset[split]]
        for path in sessions:
            if not path.is_file():
                raise FileNotFoundError(path)
        datasets[f"{split}_sessions"] = sessions
        datasets[f"{split}_transform"] = Compose([instantiate(t) for t in cfg.transforms[split]])
    data = instantiate(cfg.datamodule, **datasets, batch_size=cfg.batch_size,
                       num_workers=args.workers, _convert_="object")
    model = instantiate(cfg.module, optimizer=cfg.optimizer, lr_scheduler=cfg.lr_scheduler,
                        decoder=cfg.decoder, _recursive_=False)
    if args.checkpoint and args.stage in {"validate", "test"}:
        model = type(model).load_from_checkpoint(str(args.checkpoint), map_location="cpu")
    # Each invocation owns a distinct directory, so interrupted runs retain evidence.
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    checkpoint = ModelCheckpoint(dirpath=str(out / "checkpoints"), monitor="val/CER",
                                 mode="min", save_last=True, filename="{epoch}-{step}")
    smoke = args.stage == "smoke"
    trainer = pl.Trainer(
        accelerator="gpu", devices=1, max_epochs=1 if smoke else 40,
        gradient_clip_val=1.0, callbacks=[checkpoint, LearningRateMonitor()],
        limit_train_batches=2 if smoke else 1.0, limit_val_batches=2 if smoke else 1.0,
        logger=CSVLogger(str(out), name="history", version=0),
    )
    OmegaConf.save(cfg, out / "config.yaml", resolve=True)
    OmegaConf.save(beam, out / "beam.yaml", resolve=True)
    manifest = dict(stage=args.stage, command=sys.argv, python=platform.python_version(),
                    torch=torch.__version__, lightning=pl.__version__, gpu=torch.cuda.get_device_name(),
                    parameters=sum(p.numel() for p in model.parameters()),
                    git_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root,
                                                       text=True).strip(),
                    source_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in
                                   [Path(__file__), root / "emg2qwerty/tcn_ctc.py"]})
    if args.checkpoint:
        manifest["input_checkpoint"] = str(args.checkpoint.resolve())
        manifest["checkpoint_sha256"] = hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
    manifest_path = out / "run.json"
    manifest_path.write_text(json.dumps(manifest, indent=2))
    start = time.monotonic()
    if args.stage in {"train", "smoke"}:
        trainer.fit(model, datamodule=data, ckpt_path=str(args.checkpoint) if args.checkpoint else None)
        manifest.update(best_checkpoint=checkpoint.best_model_path,
                        best_greedy_validation_CER=checkpoint.best_model_score.item())
    else:
        evaluate = trainer.validate if args.stage == "validate" else trainer.test
        split = "val" if args.stage == "validate" else "test"
        with (out / "results.csv").open("x", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["split", "decoder", "CER_pct", "missed_pct", "wrong_pct", "extra_pct"])
            for name, decoder in [("greedy", cfg.decoder), ("beam_lm", beam)]:
                if args.stage == "test" and args.test_decoder and name != args.test_decoder:
                    continue
                model.decoder = instantiate(decoder)
                scores = evaluate(model, datamodule=data)[0]
                writer.writerow([split, name] + [scores[f"{split}/{metric}"] for metric in
                                                 ("CER", "IER", "SER", "DER")])
                f.flush()
    manifest["wall_seconds"] = time.monotonic() - start
    manifest_path.write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
