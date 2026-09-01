"""Shared configuration for Graph2Data mode2 training."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class Module2DataConfig:
    data_root: str = "benchmarks/module2"
    variants: tuple[str, ...] = (
        "basic_curves",
        "crossing_curves",
        "line_marker_curves",
        "same_color_line_marker_curves",
        "same_gray_line_marker_curves",
        "crossing_same_gray_line_marker_curves",
        "same_color_marker_curves",
        "same_gray_linestyle_curves",
    )
    samples_per_variant: int = 12
    image_size: int = 384
    val_fraction: float = 0.2
    batch_size: int = 4
    num_workers: int = 0
    random_seed: int = 42
    regenerate: bool = False
    heatmap_threshold: float = 0.5
    min_curve_pixels: int = 24
    max_instances: int = 8


@dataclass
class Module2ModelConfig:
    in_channels: int = 3
    base_channels: int = 32
    embedding_dim: int = 8
    heatmap_pos_weight: float = 8.0
    heatmap_weight: float = 1.0
    embedding_weight: float = 0.35
    delta_var: float = 0.5
    delta_dist: float = 1.5
    embedding_reg_weight: float = 0.001
    max_points_per_instance: int = 256


@dataclass
class Module2TrainConfig:
    run_dir: str = "runs/module2/default"
    experiment_name: str = "default"
    max_epochs: int = 20
    learning_rate: float = 0.001
    weight_decay: float = 0.0001
    precision: str = "16-mixed"
    accelerator: str = "auto"
    devices: int | str = 1
    log_every_n_steps: int = 10
    deterministic: bool = True
    random_seed: int = 42


@dataclass
class Module2Config:
    data: Module2DataConfig = field(default_factory=Module2DataConfig)
    model: Module2ModelConfig = field(default_factory=Module2ModelConfig)
    train: Module2TrainConfig = field(default_factory=Module2TrainConfig)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, ensure_ascii=False, indent=2)
        return target
