import argparse
import json
import os
import shutil
from pathlib import Path

import pytorch_lightning as pl
from omegaconf import OmegaConf
from pytorch_lightning.callbacks import (
    LearningRateMonitor,
    ModelCheckpoint,
    ModelSummary,
)
from pytorch_lightning.loggers import TensorBoardLogger

from src.runtime import (
    ROOT,
    DataModule,
    build_model,
    load_config,
    load_weights,
    output_directory,
    resolve_path,
)


class ArchiveRun(pl.Callback):
    def __init__(self, config, directory):
        self.config = config
        self.directory = directory

    def on_fit_start(self, trainer, pl_module):
        if trainer.is_global_zero:
            (self.directory / "config.json").write_text(
                json.dumps(OmegaConf.to_container(self.config, resolve=True), indent=2)
                + "\n"
            )
            shutil.copytree(
                ROOT / "src",
                self.directory / "src",
                ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
            )
            shutil.copy2(ROOT / "train.py", self.directory / "train.py")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path)
    parser.add_argument("--limit-train-batches", type=int)
    parser.add_argument("--limit-val-batches", type=int)
    parser.add_argument("--fast-dev-run", action="store_true")
    args, overrides = parser.parse_known_args()
    config = load_config(overrides, args.config)
    pl.seed_everything(int(config.seed), workers=True)
    directory = (
        Path(os.environ["DI2Q_TRAIN_OUTPUT"])
        if os.environ.get("DI2Q_TRAIN_OUTPUT")
        else output_directory(config, "fit")
    )
    os.environ["DI2Q_TRAIN_OUTPUT"] = str(directory)
    model = build_model(config)
    if config.pretrained_weights:
        load_weights(model, resolve_path(config.pretrained_weights), config.dataset)
    if config.checkpoint:
        import torch

        resume = torch.load(
            resolve_path(config.checkpoint), map_location="cpu", weights_only=False
        )
        if "optimizer_states" not in resume:
            raise ValueError(
                "Use pretrained_weights to initialize from the packaged weights"
            )
        if resume.get("hyper_parameters", {}).get("dataset") != config.dataset:
            raise ValueError(
                "Resume checkpoint dataset does not match the selected dataset"
            )
    checkpoint = ModelCheckpoint(
        dirpath=directory / "ckpt",
        filename="{epoch}",
        monitor=config.monitor,
        mode="min",
        save_top_k=int(config.save_top_k),
        save_last=True,
    )
    options = {}
    if args.limit_train_batches is not None:
        options["limit_train_batches"] = args.limit_train_batches
    if args.limit_val_batches is not None:
        options["limit_val_batches"] = args.limit_val_batches
    trainer = pl.Trainer(
        accelerator="gpu",
        devices=int(config.gpus),
        strategy="ddp_find_unused_parameters_false" if int(config.gpus) > 1 else "auto",
        max_epochs=int(config.epochs),
        precision=config.precision,
        accumulate_grad_batches=int(config.accumulate_grad_batches),
        gradient_clip_val=float(config.gradient_clip_val),
        gradient_clip_algorithm="norm",
        sync_batchnorm=bool(config.sync_bn),
        fast_dev_run=args.fast_dev_run,
        logger=TensorBoardLogger(save_dir=directory, name="logs"),
        callbacks=[
            ArchiveRun(config, directory),
            checkpoint,
            ModelSummary(max_depth=1),
            LearningRateMonitor(logging_interval="epoch"),
        ],
        **options
    )
    trainer.fit(
        model,
        datamodule=DataModule(config),
        ckpt_path=str(resolve_path(config.checkpoint)) if config.checkpoint else None,
    )
    if trainer.is_global_zero:
        (directory / "selection.json").write_text(
            json.dumps(
                {
                    "monitor": config.monitor,
                    "best_checkpoint": checkpoint.best_model_path,
                    "best_score": float(checkpoint.best_model_score)
                    if checkpoint.best_model_score is not None
                    else None,
                    "last_checkpoint": checkpoint.last_model_path,
                },
                indent=2,
            )
            + "\n"
        )


if __name__ == "__main__":
    main()
