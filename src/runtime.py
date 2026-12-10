from datetime import datetime
from pathlib import Path

import torch
from omegaconf import OmegaConf
from pytorch_lightning import LightningDataModule
from torch.utils.data import DataLoader

from src.datamodule.av1_dataset import Av1Dataset, collate_fn as collate_av1
from src.datamodule.av2_dataset import Av2Dataset, collate_fn as collate_av2
from src.model.trainer_forecast import ContextTrainer, Trainer

ROOT = Path(__file__).resolve().parents[1]
PROFILES = {
    "av1": {
        "data_root": "/nvme2/dqc/DeMo_2interact_av1/data/DeMo_processed_av1",
        "history": 20,
        "origins": [20],
        "future": 30,
        "epochs": 60,
        "checkpoint": "av1.ckpt",
    },
    "av2": {
        "data_root": "/nvme2/dqc/DeMo_2interact_tt_hcm_num3/data/DeMo_processed",
        "history": 30,
        "origins": [30, 40, 50],
        "future": 60,
        "epochs": 60,
        "grad_frames": 3,
        "checkpoint": "av2sireal.ckpt",
    },
    "av2multi": {
        "data_root": "/nvme2/dqc/DeMo_2interact_tt_hcm_num3/data/DeMo_processed",
        "history": 30,
        "origins": [30, 40, 50],
        "future": 60,
        "epochs": 80,
        "grad_frames": 2,
        "checkpoint": "av2multi.ckpt",
    },
}


def resolve_path(value):
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (ROOT / path).resolve()


def load_config(overrides=(), path=None):
    config = OmegaConf.merge(
        OmegaConf.load(path or ROOT / "config.yaml"),
        OmegaConf.from_dotlist(list(overrides)),
    )
    config.dataset = str(config.dataset).lower()
    if config.dataset not in PROFILES:
        raise ValueError("dataset must be av1, av2 or av2multi")
    profile = PROFILES[config.dataset]
    config.data_root = str(resolve_path(config.data_root or profile["data_root"]))
    config.epochs = int(config.epochs or profile["epochs"])
    if config.epochs <= int(config.warmup_epochs):
        raise ValueError("epochs must exceed warmup_epochs")
    if int(config.model.hcm_depth) < 1 or int(config.model.bmf_motifs) < 1:
        raise ValueError("HCM depth and BMF motif count must be positive")
    return config


def build_model(config):
    profile = PROFILES[config.dataset]
    streaming = len(profile["origins"]) > 1
    model = {
        "type": "ContextForecast" if streaming else "ModelForecast",
        "embed_dim": int(config.model.embed_dim),
        "future_steps": profile["future"],
        "num_heads": int(config.model.num_heads),
        "mlp_ratio": float(config.model.mlp_ratio),
        "qkv_bias": bool(config.model.qkv_bias),
        "drop_path": float(config.model.drop_path),
        "use_true_interaction": True,
        "use_pseudo_interaction": True,
        "pseudo_interaction_depth": int(config.model.hcm_depth),
        "num_interaction_queries": int(config.model.bmf_motifs),
    }
    cls = ContextTrainer if streaming else Trainer
    options = {"num_grad_frame": profile["grad_frames"]} if streaming else {}
    return cls(
        model=model,
        dataset=config.dataset,
        lr=float(config.lr),
        warmup_epochs=int(config.warmup_epochs),
        epochs=int(config.epochs),
        weight_decay=float(config.weight_decay),
        **options,
    )


def checkpoint_path(config):
    path = (
        resolve_path(config.checkpoint)
        if config.checkpoint
        else ROOT / "ckpt" / PROFILES[config.dataset]["checkpoint"]
    )
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def load_weights(model, path, dataset):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    model_config = checkpoint.get("hyper_parameters", {}).get("model", {})
    original_stream = (
        model_config.get("use_stream_encoder") is True
        and model_config.get("use_stream_decoder") is True
        and model_config.get("future_steps") == 60
    )
    tag = checkpoint.get(
        "dataset", checkpoint.get("hyper_parameters", {}).get("dataset")
    )
    if tag is None and dataset == "av2" and original_stream:
        tag = "av2"
    if tag != dataset:
        raise ValueError(f"Checkpoint dataset {tag!r} does not match {dataset!r}")
    if isinstance(model, ContextTrainer) and not (
        original_stream or model_config.get("type") == "ContextForecast"
    ):
        raise ValueError(
            "Checkpoint architecture is incompatible with the selected model; "
            "use ckpt/av2sireal.ckpt for dataset=av2"
        )
    state = {}
    for name, tensor in checkpoint["state_dict"].items():
        mapped = name.replace("net.stream_loc.", "net.context_loc.", 1)
        if mapped in state:
            raise ValueError(f"Duplicate checkpoint parameter after mapping: {mapped}")
        state[mapped] = tensor
    model.load_state_dict(state, strict=True)
    return checkpoint


def output_directory(config, action):
    directory = (
        resolve_path(config.output_dir)
        / config.dataset
        / f"{datetime.now().strftime('%Y%m%d-%H%M%S-%f')}_{action}"
    )
    directory.mkdir(parents=True, exist_ok=False)
    return directory


class DataModule(LightningDataModule):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.datasets = {}
        self.collate_fn = collate_av1 if config.dataset == "av1" else collate_av2

    def setup(self, stage=None):
        splits = {
            None: ["train", "val", "test"],
            "fit": ["train", "val"],
            "validate": ["val"],
            "test": ["test"],
            "predict": ["test"],
        }[stage]
        profile = PROFILES[self.config.dataset]
        for split in splits:
            if split in self.datasets:
                continue
            cls = Av1Dataset if self.config.dataset == "av1" else Av2Dataset
            self.datasets[split] = cls(
                data_root=Path(self.config.data_root),
                split=split,
                num_historical_steps=profile["history"],
                sequence_origins=profile["origins"],
                radius=150.0,
                train_mode="focal_and_scored"
                if self.config.dataset == "av2multi"
                else "only_focal",
            )

    def loader(self, split):
        return DataLoader(
            self.datasets[split],
            batch_size=int(self.config.batch_size),
            shuffle=split == "train",
            num_workers=int(self.config.num_workers),
            pin_memory=True,
            collate_fn=self.collate_fn,
            drop_last=split == "train" and self.config.dataset == "av1",
        )

    def train_dataloader(self):
        return self.loader("train")

    def val_dataloader(self):
        return self.loader("val")

    def test_dataloader(self):
        return self.loader("test")
