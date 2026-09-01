"""OCR extraction and chart-text post-processing."""

from __future__ import annotations

from dataclasses import dataclass
import math
import re
from statistics import median
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .models import BoundingBox, OCRTextBox, Point


@dataclass
class OCRConfig:
    db_thresh: float = 0.3
    box_thresh: float = 0.5
    unclip_ratio: float = 1.2
    rec_thresh: float = 0.6
    padding_size: int = 50
    scale_factor: float = 2.0
    scale_factors: Optional[Tuple[float, ...]] = None
    use_cuda: bool = False
    enable_split_numbers: bool = True
    enable_context_numeric_split: bool = True
    filter_geometric_symbols: bool = True
    remove_vertical_text: bool = True
    max_text_angle: float = 30.0
    dedupe_iou_threshold: float = 0.55
    dedupe_center_distance_px: float = 6.0
    numeric_row_tolerance_px: float = 14.0


class OCRDetector:
    def __init__(self, config: Optional[OCRConfig] = None):
        self.config = config or OCRConfig()
        self._engines = {}

    def detect(self, image_bgr: np.ndarray) -> List[OCRTextBox]:
        try:
            from rapidocr_onnxruntime import RapidOCR
        except ImportError as exc:
            raise RuntimeError("rapidocr-onnxruntime is required for OCR") from exc

        texts: List[OCRTextBox] = []
        for scale in self._scale_factors():
            img, pad = self._preprocess(image_bgr, scale)
            engine = self._engine_for(max(img.shape[:2]), RapidOCR)
            result_group, _ = engine(img, use_det=True, use_cls=False, use_rec=True)
            texts.extend(self._raw_results_to_boxes(result_group, pad, scale))
        return self.postprocess(texts)

    def postprocess(self, texts: Sequence[OCRTextBox]) -> List[OCRTextBox]:
        """Normalize, split, filter, and dedupe raw OCR text boxes."""
        candidates = [self._normalize_text_box(text) for text in texts if text.text and text.text.strip()]
        if self.config.enable_split_numbers:
            candidates = self._split_spaced_numeric_boxes(candidates)
        candidates = self._filter_candidates(candidates)
        if self.config.enable_context_numeric_split:
            candidates = self._split_context_numeric_sequences(candidates)
        candidates = self._dedupe_candidates(candidates)
        return sorted(candidates, key=lambda item: (int(item.center.y / 15.0), item.center.x, item.text))

    def _engine_for(self, limit_side_len: int, rapid_ocr_cls):
        key = int(limit_side_len)
        if key not in self._engines:
            self._engines[key] = rapid_ocr_cls(
                det_db_thresh=self.config.db_thresh,
                det_db_unclip_ratio=self.config.unclip_ratio,
                det_db_box_thresh=self.config.box_thresh,
                det_limit_side_len=key,
                det_limit_type="max",
                det_use_cuda=self.config.use_cuda,
            )
        return self._engines[key]

    def _raw_results_to_boxes(self, result_group, pad: int, scale: float) -> List[OCRTextBox]:
        texts: List[OCRTextBox] = []
        if not result_group:
            return texts

        for box, text, confidence in result_group:
            if confidence < self.config.rec_thresh:
                continue
            restored = self._restore_box(box, pad, scale)
            if np.min(restored) < -20:
                continue
            points = [Point(float(x), float(y)) for x, y in restored]
            xs = [p.x for p in points]
            ys = [p.y for p in points]
            bbox = BoundingBox(min(xs), min(ys), max(xs), max(ys))
            center = Point(float(np.mean(xs)), float(np.mean(ys)))
            texts.append(
                OCRTextBox(
                    text=str(text),
                    confidence=float(confidence),
                    polygon=points,
                    bbox=bbox,
                    center=center,
                )
            )
        return texts

    def _scale_factors(self) -> Tuple[float, ...]:
        if self.config.scale_factors:
            return tuple(float(scale) for scale in self.config.scale_factors if scale > 0)
        return (float(self.config.scale_factor),)

    def _preprocess(self, image_bgr: np.ndarray, scale: float):
        pad = self.config.padding_size
        padded = cv2.copyMakeBorder(image_bgr, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(255, 255, 255))
        h, w = padded.shape[:2]
        resized = cv2.resize(padded, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_CUBIC)
        return resized, pad

    def _restore_box(self, box, pad: int, scale: float) -> np.ndarray:
        arr = np.array(box, dtype=np.float32)
        arr /= scale
        arr -= pad
        return arr

    def _normalize_text_box(self, text: OCRTextBox) -> OCRTextBox:
        cleaned = _clean_ocr_text(text.text)
        return OCRTextBox(
            text=cleaned,
            confidence=float(text.confidence),
            polygon=list(text.polygon),
            bbox=text.bbox,
            center=text.center,
            region_id=text.region_id,
        )

    def _split_spaced_numeric_boxes(self, texts: Sequence[OCRTextBox]) -> List[OCRTextBox]:
        split: List[OCRTextBox] = []
        for text in texts:
            parts = [part for part in str(text.text).split() if part]
            if len(parts) <= 1 or not all(_looks_numeric_token(part) for part in parts):
                split.append(text)
                continue
            split.extend(_split_box_by_parts(text, parts))
        return split

    def _filter_candidates(self, texts: Sequence[OCRTextBox]) -> List[OCRTextBox]:
        filtered: List[OCRTextBox] = []
        for text in texts:
            value = text.text.strip()
            if not value:
                continue
            angle = _box_angle(text.polygon)
            if self.config.remove_vertical_text and abs(angle) > self.config.max_text_angle:
                continue
            if self.config.filter_geometric_symbols and _is_geometric_symbol(value, text.bbox):
                continue
            filtered.append(text)
        return filtered

    def _split_context_numeric_sequences(self, texts: Sequence[OCRTextBox]) -> List[OCRTextBox]:
        rows = _group_numeric_rows(texts, self.config.numeric_row_tolerance_px)
        replacements = {}
        for row in rows:
            for item in row:
                parts = self._context_split_parts(item, row)
                if parts:
                    replacements[id(item)] = _split_box_by_parts(item, parts)

        if not replacements:
            return list(texts)
        expanded: List[OCRTextBox] = []
        for text in texts:
            expanded.extend(replacements.get(id(text), [text]))
        return expanded

    def _context_split_parts(self, text: OCRTextBox, row: Sequence[OCRTextBox]) -> Optional[List[str]]:
        token = text.text.strip()
        if not re.fullmatch(r"\d{4}|\d{6}", token):
            return None
        part_width = 2
        parts = [token[idx : idx + part_width] for idx in range(0, len(token), part_width)]
        values = [_parse_plain_numeric(part) for part in parts]
        if any(value is None for value in values):
            return None

        numeric_row = [(item, _parse_plain_numeric(item.text)) for item in row if item is not text]
        numeric_row = [(item, value) for item, value in numeric_row if value is not None]
        if len(numeric_row) < 3:
            return None
        numeric_row.sort(key=lambda pair: pair[0].center.x)
        row_values = [float(value) for _, value in numeric_row]
        diffs = [b - a for a, b in zip(row_values, row_values[1:]) if abs(b - a) > 1e-9]
        if len(diffs) < 2:
            return None
        step = float(median(diffs))
        if abs(step) < 1e-9:
            return None
        same_sign = sum(1 for diff in diffs if diff * step > 0) / len(diffs)
        if same_sign < 0.8:
            return None

        previous = [pair for pair in numeric_row if pair[0].center.x < text.center.x]
        following = [pair for pair in numeric_row if pair[0].center.x > text.center.x]
        tolerance = max(0.55, abs(step) * 0.35)
        part_values = [float(value) for value in values if value is not None]

        if previous:
            expected = float(previous[-1][1]) + step
            if all(abs(value - (expected + idx * step)) <= tolerance for idx, value in enumerate(part_values)):
                return parts
        if following:
            expected = float(following[0][1]) - step * len(part_values)
            if all(abs(value - (expected + idx * step)) <= tolerance for idx, value in enumerate(part_values)):
                return parts
        return None

    def _dedupe_candidates(self, texts: Sequence[OCRTextBox]) -> List[OCRTextBox]:
        ordered = sorted(texts, key=lambda item: (-item.confidence, -len(item.text), item.center.y, item.center.x))
        kept: List[OCRTextBox] = []
        for text in ordered:
            duplicate = False
            for existing in kept:
                if not _is_duplicate(text, existing, self.config.dedupe_iou_threshold, self.config.dedupe_center_distance_px):
                    continue
                duplicate = True
                break
            if not duplicate:
                kept.append(text)
        return kept


def _clean_ocr_text(text: str) -> str:
    cleaned = str(text).replace("\n", " ").strip()
    replacements = {
        "−": "-",
        "–": "-",
        "—": "-",
        "﹣": "-",
        "，": ",",
        "×": "x",
    }
    for src, dst in replacements.items():
        cleaned = cleaned.replace(src, dst)
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned


def _looks_numeric_token(text: str) -> bool:
    return re.fullmatch(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)", text.strip()) is not None


def _parse_plain_numeric(text: str) -> Optional[float]:
    token = str(text).strip().replace(",", "")
    if not _looks_numeric_token(token):
        return None
    try:
        return float(token)
    except ValueError:
        return None


def _split_box_by_parts(text: OCRTextBox, parts: Sequence[str]) -> List[OCRTextBox]:
    if len(parts) <= 1:
        return [text]
    weights = [max(1, len(part)) for part in parts]
    total = float(sum(weights))
    x_min, x_max = text.bbox.x_min, text.bbox.x_max
    y_min, y_max = text.bbox.y_min, text.bbox.y_max
    width = max(0.0, x_max - x_min)
    cursor = x_min
    split: List[OCRTextBox] = []
    for part, weight in zip(parts, weights):
        next_x = x_max if len(split) == len(parts) - 1 else cursor + width * (weight / total)
        bbox = BoundingBox(float(cursor), float(y_min), float(next_x), float(y_max))
        polygon = [
            Point(bbox.x_min, bbox.y_min),
            Point(bbox.x_max, bbox.y_min),
            Point(bbox.x_max, bbox.y_max),
            Point(bbox.x_min, bbox.y_max),
        ]
        split.append(
            OCRTextBox(
                text=str(part),
                confidence=float(text.confidence) * 0.96,
                polygon=polygon,
                bbox=bbox,
                center=Point((bbox.x_min + bbox.x_max) / 2.0, (bbox.y_min + bbox.y_max) / 2.0),
                region_id=text.region_id,
            )
        )
        cursor = next_x
    return split


def _box_angle(points: Sequence[Point]) -> float:
    if len(points) < 2:
        return 0.0
    p1, p2 = points[0], points[1]
    angle = math.degrees(math.atan2(p2.y - p1.y, p2.x - p1.x))
    while angle > 90:
        angle -= 180
    while angle < -90:
        angle += 180
    return float(angle)


def _is_geometric_symbol(text: str, bbox: BoundingBox) -> bool:
    token = text.strip()
    if not token:
        return True
    if re.search(r"[A-Za-z0-9]", token):
        return False
    if not re.fullmatch(r"[-_=+~:.·•|/\\]+", token):
        return False
    aspect = bbox.width / max(bbox.height, 1e-6)
    return bbox.width <= 80.0 or aspect >= 2.0


def _group_numeric_rows(texts: Sequence[OCRTextBox], tolerance_px: float) -> List[List[OCRTextBox]]:
    numeric = [text for text in texts if _parse_plain_numeric(text.text) is not None]
    numeric.sort(key=lambda item: (item.center.y, item.center.x))
    rows: List[List[OCRTextBox]] = []
    row_centers: List[float] = []
    for text in numeric:
        for idx, center_y in enumerate(row_centers):
            if abs(text.center.y - center_y) <= tolerance_px:
                rows[idx].append(text)
                row_centers[idx] = sum(item.center.y for item in rows[idx]) / len(rows[idx])
                break
        else:
            rows.append([text])
            row_centers.append(float(text.center.y))
    return [sorted(row, key=lambda item: item.center.x) for row in rows if len(row) >= 4]


def _is_duplicate(a: OCRTextBox, b: OCRTextBox, iou_threshold: float, center_distance_px: float) -> bool:
    if _bbox_iou(a.bbox, b.bbox) >= iou_threshold:
        return True
    if a.text != b.text:
        return False
    dx = a.center.x - b.center.x
    dy = a.center.y - b.center.y
    return math.hypot(dx, dy) <= center_distance_px


def _bbox_iou(a: BoundingBox, b: BoundingBox) -> float:
    x_min = max(a.x_min, b.x_min)
    y_min = max(a.y_min, b.y_min)
    x_max = min(a.x_max, b.x_max)
    y_max = min(a.y_max, b.y_max)
    inter = max(0.0, x_max - x_min) * max(0.0, y_max - y_min)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, a.width) * max(0.0, a.height)
    area_b = max(0.0, b.width) * max(0.0, b.height)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0
