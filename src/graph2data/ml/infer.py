"""Inference entry point for Graph2Data mode2."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import torch

from .config import Module2TrainConfig
from .data import load_case_plot
from .decode import decode_instance_masks, decode_to_paths
from .module2 import Module2LightningModule
from ..image_io import ensure_dir, write_json
from ..models import to_serializable


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Graph2Data mode2 inference.")
    parser.add_argument("--checkpoint", required=True, help="Lightning checkpoint path")
    parser.add_argument("--case_manifest", default=None, help="Synthetic case manifest.json path")
    parser.add_argument("--curve_count", type=int, default=None, help="Optional expected curve count override")
    parser.add_argument("--image_size", type=int, default=384)
    parser.add_argument("--heatmap_threshold", type=float, default=0.5)
    parser.add_argument("--min_pixels", type=int, default=24)
    parser.add_argument("--out", default=None, help="Optional JSON output path")
    parser.add_argument("--artifact_dir", default=None, help="Optional directory for decoded mask artifacts")
    args = parser.parse_args()

    if not args.case_manifest:
        parser.error("--case_manifest is required for the first mode2 inference implementation")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = Module2LightningModule.load_from_checkpoint(args.checkpoint, map_location=device)
    model.eval()
    sample = load_case_plot(args.case_manifest, image_size=args.image_size, augment=False)
    image = sample["image"].unsqueeze(0).to(device)
    with torch.no_grad():
        heatmap_logits, embeddings = model(image)

    curve_count = args.curve_count if args.curve_count is not None else int(sample["curve_count"])
    masks = decode_instance_masks(
        heatmap_logits=heatmap_logits[0],
        embeddings=embeddings[0],
        curve_count=curve_count,
        heatmap_threshold=args.heatmap_threshold,
        min_pixels=args.min_pixels,
    )
    paths = decode_to_paths(
        heatmap_logits=heatmap_logits[0],
        embeddings=embeddings[0],
        curve_count=curve_count,
        heatmap_threshold=args.heatmap_threshold,
        min_pixels=args.min_pixels,
        curve_prefix=Path(args.case_manifest).parent.name,
    )

    artifacts = {}
    if args.artifact_dir:
        mask_dir = Path(ensure_dir(args.artifact_dir))
        for index, mask in enumerate(masks):
            mask_path = mask_dir / f"mask_{index:02d}.png"
            cv2.imwrite(str(mask_path), mask)
        artifacts["mask_dir"] = str(mask_dir)

    payload = {
        "case_manifest": args.case_manifest,
        "curve_count": curve_count,
        "decoded_mask_count": len(masks),
        "paths": to_serializable(paths),
        "artifacts": artifacts,
    }
    if args.out:
        write_json(args.out, payload)
    else:
        print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
