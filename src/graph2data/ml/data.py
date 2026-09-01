"""Synthetic dataset and datamodule for Graph2Data mode2."""

from __future__ import annotations

import json
import random
from dataclasses import replace
from pathlib import Path
from typing import Iterable, Sequence

import albumentations as A
import cv2
import lightning as L
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from ..synthetic import SyntheticConfig, generate_benchmark
from .config import Module2DataConfig


def _variant_config(variant: str, seed: int) -> SyntheticConfig:
    base = SyntheticConfig(seed=seed, n_curves=6, palette="basic", legend_inside=False)
    if variant == "basic_curves":
        return base
    if variant == "crossing_curves":
        return replace(base, crossing_curves=True)
    if variant == "line_marker_curves":
        return replace(base, n_curves=4, line_marker_curves=True)
    if variant == "same_color_line_marker_curves":
        return replace(base, n_curves=4, line_marker_curves=True, same_color_line_marker_curves=True)
    if variant == "same_gray_line_marker_curves":
        return replace(base, n_curves=4, line_marker_curves=True, same_gray_line_marker_curves=True)
    if variant == "crossing_same_gray_line_marker_curves":
        return replace(base, n_curves=4, crossing_curves=True, line_marker_curves=True, same_gray_line_marker_curves=True)
    if variant == "same_color_marker_curves":
        return replace(base, n_curves=4, same_color_marker_curves=True, legend_inside=True)
    if variant == "same_gray_linestyle_curves":
        return replace(base, n_curves=6, same_gray_linestyle_curves=True, legend_inside=True)
    raise ValueError(f"unsupported mode2 variant: {variant}")


def ensure_mode2_cases(config: Module2DataConfig) -> list[Path]:
    root = Path(config.data_root)
    root.mkdir(parents=True, exist_ok=True)
    manifests: list[Path] = []
    for variant_index, variant in enumerate(config.variants):
        for offset in range(config.samples_per_variant):
            seed = config.random_seed + (variant_index * 1000) + offset
            case_name = f"{variant}_{seed:05d}"
            case_dir = root / case_name
            manifest_path = case_dir / "manifest.json"
            if config.regenerate or not manifest_path.is_file():
                generate_benchmark(str(root), case_name, _variant_config(variant, seed))
            manifests.append(manifest_path)
    return manifests


def ensure_module2_cases(config: Module2DataConfig) -> list[Path]:
    return ensure_mode2_cases(config)


def split_manifests(manifests: Sequence[Path], val_fraction: float, random_seed: int) -> tuple[list[Path], list[Path]]:
    ordered = list(sorted(manifests))
    rng = random.Random(random_seed)
    rng.shuffle(ordered)
    if not ordered:
        return [], []
    val_count = max(1, int(round(len(ordered) * val_fraction))) if len(ordered) > 1 else 0
    val_paths = ordered[:val_count]
    train_paths = ordered[val_count:] or ordered
    return train_paths, val_paths


def load_case_plot(
    manifest_path: str | Path,
    image_size: int,
    augment: bool = False,
) -> dict[str, torch.Tensor | str | int]:
    manifest_file = Path(manifest_path)
    with manifest_file.open("r", encoding="utf-8") as f:
        manifest = json.load(f)

    case_dir = manifest_file.parent
    with open(manifest["truth_axes_path"], "r", encoding="utf-8") as f:
        axes = json.load(f)
    with open(manifest["truth_curves_path"], "r", encoding="utf-8") as f:
        truth_curves = json.load(f)["curves"]

    image_bgr = cv2.imread(manifest["image_path"], cv2.IMREAD_COLOR)
    if image_bgr is None:
        raise FileNotFoundError(f"failed to read image: {manifest['image_path']}")
    x0, y0, x1, y1 = _plot_bbox(axes)
    crop_bgr = image_bgr[y0:y1, x0:x1]
    if crop_bgr.size == 0:
        raise ValueError(f"empty plot crop for case: {case_dir}")
    resized_image = cv2.resize(crop_bgr, (image_size, image_size), interpolation=cv2.INTER_CUBIC)

    curve_masks = []
    for curve in truth_curves:
        mask_path = case_dir / curve["mask_path"]
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise FileNotFoundError(f"failed to read mask: {mask_path}")
        mask_crop = mask[y0:y1, x0:x1]
        mask_resized = cv2.resize(mask_crop, (image_size, image_size), interpolation=cv2.INTER_NEAREST)
        curve_masks.append((mask_resized > 0).astype(np.uint8))

    if augment:
        transform = _augment_transform(image_size)
        transformed = transform(image=resized_image, masks=curve_masks)
        resized_image = transformed["image"]
        curve_masks = transformed["masks"]

    image_rgb = cv2.cvtColor(resized_image, cv2.COLOR_BGR2RGB)
    image_tensor = torch.from_numpy(image_rgb).permute(2, 0, 1).float() / 255.0
    heatmap, instance_map, valid_mask = _targets_from_curve_masks(curve_masks)

    return {
        "image": image_tensor,
        "heatmap": torch.from_numpy(heatmap).unsqueeze(0).float(),
        "instance_map": torch.from_numpy(instance_map).long(),
        "valid_mask": torch.from_numpy(valid_mask).bool(),
        "curve_count": int(len(curve_masks)),
        "case_name": manifest_file.parent.name,
    }


def load_case_tensor(
    manifest_path: str | Path,
    image_size: int,
    augment: bool = False,
) -> dict[str, torch.Tensor | str | int]:
    return load_case_plot(manifest_path, image_size=image_size, augment=augment)


class Module2SyntheticDataset(Dataset):
    def __init__(self, manifest_paths: Sequence[Path], image_size: int, augment: bool = False):
        self.manifest_paths = list(sorted(manifest_paths))
        self.image_size = int(image_size)
        self.augment = bool(augment)

    def __len__(self) -> int:
        return len(self.manifest_paths)

    def __getitem__(self, index: int):
        return load_case_plot(self.manifest_paths[index], self.image_size, augment=self.augment)


class Module2DataModule(L.LightningDataModule):
    def __init__(self, config: Module2DataConfig):
        super().__init__()
        self.config = config
        self.train_dataset: Module2SyntheticDataset | None = None
        self.val_dataset: Module2SyntheticDataset | None = None

    def prepare_data(self) -> None:
        ensure_mode2_cases(self.config)

    def setup(self, stage: str | None = None) -> None:
        manifests = ensure_mode2_cases(self.config)
        train_paths, val_paths = split_manifests(manifests, self.config.val_fraction, self.config.random_seed)
        if stage in (None, "fit"):
            self.train_dataset = Module2SyntheticDataset(train_paths, self.config.image_size, augment=True)
            self.val_dataset = Module2SyntheticDataset(val_paths, self.config.image_size, augment=False)

    def train_dataloader(self) -> DataLoader:
        if self.train_dataset is None:
            raise RuntimeError("train dataset not initialized")
        return DataLoader(
            self.train_dataset,
            batch_size=self.config.batch_size,
            shuffle=True,
            num_workers=self.config.num_workers,
            pin_memory=True,
        )

    def val_dataloader(self) -> DataLoader:
        if self.val_dataset is None:
            raise RuntimeError("val dataset not initialized")
        return DataLoader(
            self.val_dataset,
            batch_size=self.config.batch_size,
            shuffle=False,
            num_workers=self.config.num_workers,
            pin_memory=True,
        )


def _plot_bbox(axes: dict) -> tuple[int, int, int, int]:
    plot = axes["plot_area"]
    x0 = max(0, int(np.floor(plot["x_min"])))
    y0 = max(0, int(np.floor(plot["y_min"])))
    x1 = max(x0 + 1, int(np.ceil(plot["x_max"])))
    y1 = max(y0 + 1, int(np.ceil(plot["y_max"])))
    return x0, y0, x1, y1


def _augment_transform(image_size: int) -> A.Compose:
    return A.Compose(
        [
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.25),
            A.RandomBrightnessContrast(p=0.2),
            A.GaussNoise(std_range=(0.01, 0.04), p=0.15),
        ]
    )


def _targets_from_curve_masks(curve_masks: Sequence[np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not curve_masks:
        raise ValueError("curve_masks cannot be empty")
    mask_stack = np.stack([(mask > 0).astype(np.uint8) for mask in curve_masks], axis=0)
    overlap_count = np.sum(mask_stack, axis=0)
    heatmap = (overlap_count > 0).astype(np.float32)
    valid_mask = overlap_count == 1
    instance_map = np.full(mask_stack.shape[1:], fill_value=-1, dtype=np.int64)
    for index, mask in enumerate(mask_stack):
        instance_map[(mask > 0) & valid_mask] = index
    return heatmap, instance_map, valid_mask.astype(np.uint8)
