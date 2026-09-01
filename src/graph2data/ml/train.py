"""Training entry point for Graph2Data mode2."""

from __future__ import annotations

import argparse
from pathlib import Path

import lightning as L
import torch
from lightning.pytorch.callbacks import LearningRateMonitor, ModelCheckpoint
from lightning.pytorch.loggers import TensorBoardLogger

from .config import Module2Config, Module2DataConfig, Module2ModelConfig, Module2TrainConfig
from .data import Module2DataModule
from .module2 import Module2LightningModule


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Graph2Data mode2 on synthetic benchmark cases.")
    parser.add_argument("--data_root", default="benchmarks/module2")
    parser.add_argument("--run_dir", default="runs/module2/default")
    parser.add_argument("--variants", nargs="*", default=None)
    parser.add_argument("--samples_per_variant", type=int, default=12)
    parser.add_argument("--image_size", type=int, default=384)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--base_channels", type=int, default=32)
    parser.add_argument("--embedding_dim", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    if torch.cuda.is_available():
        torch.set_float32_matmul_precision("high")
    config = Module2Config(
        data=Module2DataConfig(
            data_root=args.data_root,
            variants=tuple(args.variants) if args.variants else Module2DataConfig().variants,
            samples_per_variant=args.samples_per_variant,
            image_size=args.image_size,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            random_seed=args.seed,
        ),
        model=Module2ModelConfig(
            base_channels=args.base_channels,
            embedding_dim=args.embedding_dim,
        ),
        train=Module2TrainConfig(
            run_dir=str(run_dir),
            experiment_name=run_dir.name,
            max_epochs=args.epochs,
            learning_rate=args.lr,
            weight_decay=args.weight_decay,
            random_seed=args.seed,
        ),
    )
    config.save(run_dir / "config.json")

    L.seed_everything(config.train.random_seed, workers=True)
    datamodule = Module2DataModule(config.data)
    model = Module2LightningModule(config.model, config.train)

    checkpoint = ModelCheckpoint(
        dirpath=run_dir / "checkpoints",
        filename="mode2-{epoch:02d}-{val_loss:.4f}",
        monitor="val/loss",
        mode="min",
        save_top_k=2,
        save_last=True,
    )
    logger = TensorBoardLogger(save_dir=str(run_dir / "tb"), name="", version="")
    trainer = L.Trainer(
        accelerator=config.train.accelerator,
        devices=config.train.devices,
        precision=config.train.precision,
        max_epochs=config.train.max_epochs,
        deterministic=config.train.deterministic,
        default_root_dir=str(run_dir),
        log_every_n_steps=max(1, min(config.train.log_every_n_steps, args.samples_per_variant)),
        callbacks=[checkpoint, LearningRateMonitor(logging_interval="epoch")],
        logger=logger,
    )
    trainer.fit(model=model, datamodule=datamodule)


if __name__ == "__main__":
    main()
