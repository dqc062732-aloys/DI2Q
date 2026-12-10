"""Run validation or export test predictions; local test GT scoring is separate."""

import argparse
import json
from pathlib import Path

import pytorch_lightning as pl
from omegaconf import OmegaConf

from src.runtime import (
    DataModule,
    build_model,
    checkpoint_path,
    load_config,
    load_weights,
    output_directory,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path)
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--limit-batches", type=int)
    args, overrides = parser.parse_known_args()
    config = load_config(overrides, args.config)
    pl.seed_everything(int(config.seed), workers=True)
    directory = output_directory(config, args.split)
    model = build_model(config)
    path = checkpoint_path(config)
    load_weights(model, path, config.dataset)
    model.submission_dir = str(directory / "submission")
    (directory / "config.json").write_text(
        json.dumps(OmegaConf.to_container(config, resolve=True), indent=2) + "\n"
    )
    options = {}
    if args.limit_batches is not None:
        options[
            "limit_val_batches" if args.split == "val" else "limit_test_batches"
        ] = args.limit_batches
    trainer = pl.Trainer(
        accelerator="gpu",
        devices=[args.device],
        precision=config.precision,
        logger=False,
        enable_checkpointing=False,
        **options
    )
    datamodule = DataModule(config)
    if args.split == "val":
        result = trainer.validate(model, datamodule=datamodule)
    else:
        result = trainer.test(model, datamodule=datamodule)
    (directory / "results.json").write_text(
        json.dumps(
            {
                "dataset": config.dataset,
                "split": args.split,
                "checkpoint": str(path),
                "results": result,
                "submission_directory": model.submission_dir
                if args.split == "test"
                else None,
            },
            indent=2,
        )
        + "\n"
    )
    print(directory)


if __name__ == "__main__":
    main()
