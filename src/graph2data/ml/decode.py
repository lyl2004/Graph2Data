"""Decode mode2 outputs into instance masks and curve paths."""

from __future__ import annotations

from typing import List, Sequence

import cv2
import numpy as np
import torch
from sklearn.cluster import KMeans

from ..lines import LinePathExtractor
from ..models import CurvePath


def decode_instance_masks(
    heatmap_logits: torch.Tensor,
    embeddings: torch.Tensor,
    curve_count: int | None = None,
    heatmap_threshold: float = 0.5,
    min_pixels: int = 24,
) -> List[np.ndarray]:
    heatmap = torch.sigmoid(heatmap_logits).detach().cpu().numpy()
    if heatmap.ndim == 3:
        heatmap = heatmap[0]
    embedding_map = embeddings.detach().cpu().numpy()
    if embedding_map.ndim == 4:
        embedding_map = embedding_map[0]

    binary = heatmap >= float(heatmap_threshold)
    ys, xs = np.where(binary)
    if len(xs) < min_pixels:
        return []
    if curve_count is None or curve_count <= 1:
        curve_count = 1
    curve_count = min(int(curve_count), len(xs))

    point_embeddings = embedding_map[:, ys, xs].T
    labels = np.zeros(len(xs), dtype=np.int32)
    if curve_count > 1:
        clustering = KMeans(n_clusters=curve_count, n_init="auto", random_state=0)
        labels = clustering.fit_predict(point_embeddings)

    masks: List[np.ndarray] = []
    for cluster_id in range(curve_count):
        mask = np.zeros(binary.shape, dtype=np.uint8)
        cluster_points = labels == cluster_id
        if int(np.sum(cluster_points)) < min_pixels:
            continue
        mask[ys[cluster_points], xs[cluster_points]] = 255
        masks.append(mask)
    return masks


def instance_masks_to_paths(
    masks: Sequence[np.ndarray],
    curve_prefix: str = "mode2_curve",
) -> List[CurvePath]:
    extractor = LinePathExtractor()
    paths: List[CurvePath] = []
    for index, mask in enumerate(masks):
        color_mask = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
        path = extractor.extract_from_mask_image(color_mask, curve_id=f"{curve_prefix}_{index:02d}")
        paths.append(path)
    return paths


def masks_to_curve_paths(
    masks: Sequence[np.ndarray],
    curve_prefix: str = "mode2_curve",
) -> List[CurvePath]:
    return instance_masks_to_paths(masks, curve_prefix=curve_prefix)


def decode_to_paths(
    heatmap_logits: torch.Tensor,
    embeddings: torch.Tensor,
    curve_count: int | None = None,
    heatmap_threshold: float = 0.5,
    min_pixels: int = 24,
    curve_prefix: str = "mode2_curve",
) -> List[CurvePath]:
    masks = decode_instance_masks(
        heatmap_logits=heatmap_logits,
        embeddings=embeddings,
        curve_count=curve_count,
        heatmap_threshold=heatmap_threshold,
        min_pixels=min_pixels,
    )
    return instance_masks_to_paths(masks, curve_prefix=curve_prefix)
