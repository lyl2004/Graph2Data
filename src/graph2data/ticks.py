"""OCR tick label parsing and axis-scale estimation."""

from __future__ import annotations

import math
import re
from itertools import combinations
from dataclasses import dataclass
from typing import Iterable, List, Optional, Sequence

from .models import AxisDetection, AxisScaleEstimate, BoundingBox, DataRange, DataRangeEstimate, OCRTextBox, Point, TickLabelCandidate


@dataclass
class TickSemanticConfig:
    min_tick_count: int = 2
    axis_inner_margin_px: float = 18.0
    axis_outer_margin_ratio: float = 0.12
    axis_parallel_slack_px: float = 28.0
    dedupe_distance_px: float = 10.0
    min_axis_span_ratio: float = 0.22
    min_fit_r2: float = 0.92
    robust_min_improvement: float = 0.08
    log_score_margin: float = 0.04
    inverse_score_margin: float = 0.05


class TickSemanticParser:
    def __init__(self, config: Optional[TickSemanticConfig] = None):
        self.config = config or TickSemanticConfig()

    def estimate(self, texts: Sequence[OCRTextBox], axis: AxisDetection) -> DataRangeEstimate:
        if not axis.success or axis.plot_area is None or axis.x_axis is None or axis.y_axis is None:
            return DataRangeEstimate(warnings=["tick_semantics_requires_successful_axis_detection"])
        if not texts:
            return DataRangeEstimate(warnings=["tick_semantics_requires_ocr_text"])

        numeric_texts = self._numeric_texts(texts)
        if not numeric_texts:
            return DataRangeEstimate(warnings=["tick_semantics_found_no_numeric_ocr_text"])

        tick_labels = self._classify_tick_labels(numeric_texts, axis)
        x_ticks = [tick for tick in tick_labels if tick.axis == "x"]
        y_ticks = [tick for tick in tick_labels if tick.axis == "y"]

        x_estimate = self._estimate_axis_scale("x", x_ticks, axis.plot_area.bbox)
        y_estimate = self._estimate_axis_scale("y", y_ticks, axis.plot_area.bbox)
        warnings = []

        if x_estimate is None:
            warnings.append("x_axis_tick_estimate_unavailable")
        if y_estimate is None:
            warnings.append("y_axis_tick_estimate_unavailable")

        data_range = None
        if x_estimate is not None and y_estimate is not None:
            data_range = DataRange(
                x_min=float(x_estimate.data_min),
                x_max=float(x_estimate.data_max),
                y_min=float(y_estimate.data_min),
                y_max=float(y_estimate.data_max),
                x_scale=x_estimate.scale,
                y_scale=y_estimate.scale,
            )
            warnings.extend(x_estimate.warnings)
            warnings.extend(y_estimate.warnings)

        confidence_values = [estimate.confidence for estimate in (x_estimate, y_estimate) if estimate is not None]
        confidence = sum(confidence_values) / len(confidence_values) if confidence_values else 0.0
        if data_range is None:
            confidence *= 0.5

        return DataRangeEstimate(
            data_range=data_range,
            x_axis=x_estimate,
            y_axis=y_estimate,
            tick_labels=tick_labels,
            confidence=float(confidence),
            warnings=_unique_preserve_order(warnings),
        )

    def _numeric_texts(self, texts: Sequence[OCRTextBox]) -> List[tuple[OCRTextBox, float]]:
        numeric = []
        for text in texts:
            value = parse_numeric_text(text.text)
            if value is None or not math.isfinite(value):
                continue
            numeric.append((text, float(value)))
        return numeric

    def _classify_tick_labels(
        self,
        numeric_texts: Sequence[tuple[OCRTextBox, float]],
        axis: AxisDetection,
    ) -> List[TickLabelCandidate]:
        plot_bbox = axis.plot_area.bbox
        x_axis_y = float(axis.x_axis.start.y)
        y_axis_x = float(axis.y_axis.start.x)
        outer_margin = max(26.0, max(plot_bbox.width, plot_bbox.height) * self.config.axis_outer_margin_ratio)
        parallel_slack = max(self.config.axis_parallel_slack_px, min(plot_bbox.width, plot_bbox.height) * 0.03)
        items: List[TickLabelCandidate] = []

        for idx, (text_box, value) in enumerate(numeric_texts):
            center = text_box.center
            x_band = (
                plot_bbox.x_min - parallel_slack <= center.x <= plot_bbox.x_max + parallel_slack
                and x_axis_y - self.config.axis_inner_margin_px <= center.y <= x_axis_y + outer_margin
            )
            y_band = (
                plot_bbox.y_min - parallel_slack <= center.y <= plot_bbox.y_max + parallel_slack
                and y_axis_x - outer_margin <= center.x <= y_axis_x + self.config.axis_inner_margin_px
            )
            if not x_band and not y_band:
                continue

            x_distance = abs(center.y - x_axis_y)
            y_distance = abs(center.x - y_axis_x)
            axis_name = None
            warnings = []
            if x_band and not y_band:
                axis_name = "x"
            elif y_band and not x_band:
                axis_name = "y"
            elif x_distance <= y_distance:
                axis_name = "x"
                warnings.append("tick_axis_ambiguous_prefers_x")
            else:
                axis_name = "y"
                warnings.append("tick_axis_ambiguous_prefers_y")

            items.append(
                TickLabelCandidate(
                    tick_id=f"tick_{axis_name}_{idx:03d}",
                    axis=axis_name,
                    text=text_box.text,
                    value=float(value),
                    bbox=text_box.bbox,
                    center=Point(float(center.x), float(center.y)),
                    confidence=float(text_box.confidence),
                    warnings=warnings,
                )
            )
        return self._dedupe_tick_labels(items)

    def _dedupe_tick_labels(self, labels: Sequence[TickLabelCandidate]) -> List[TickLabelCandidate]:
        deduped: List[TickLabelCandidate] = []
        for axis_name in ("x", "y"):
            axis_labels = [label for label in labels if label.axis == axis_name]
            axis_labels.sort(
                key=lambda label: (
                    label.center.x if axis_name == "x" else label.center.y,
                    -label.confidence,
                )
            )
            kept: List[TickLabelCandidate] = []
            for label in axis_labels:
                coord = label.center.x if axis_name == "x" else label.center.y
                duplicate = None
                for existing in kept:
                    existing_coord = existing.center.x if axis_name == "x" else existing.center.y
                    if abs(existing_coord - coord) <= self.config.dedupe_distance_px:
                        duplicate = existing
                        break
                if duplicate is None:
                    kept.append(label)
                elif label.confidence > duplicate.confidence:
                    duplicate.warnings.append("duplicate_tick_replaced")
                    kept.remove(duplicate)
                    kept.append(label)
                else:
                    label.warnings.append("duplicate_tick_dropped")
            deduped.extend(sorted(kept, key=lambda item: item.center.x if axis_name == "x" else item.center.y))
        return deduped

    def _estimate_axis_scale(
        self,
        axis_name: str,
        ticks: Sequence[TickLabelCandidate],
        plot_bbox: BoundingBox,
    ) -> Optional[AxisScaleEstimate]:
        if len(ticks) < self.config.min_tick_count:
            return None

        coord_attr = "x" if axis_name == "x" else "y"
        coords = [float(getattr(tick.center, coord_attr)) for tick in ticks]
        values = [float(tick.value) for tick in ticks]
        axis_span = plot_bbox.width if axis_name == "x" else plot_bbox.height
        tick_span = max(coords) - min(coords)
        warnings = []

        if tick_span / max(axis_span, 1.0) < self.config.min_axis_span_ratio:
            warnings.append("tick_span_low_for_axis_fit")

        fit_candidates = [
            _fit_scale_candidate(
                "linear",
                coords,
                values,
                axis_name,
                min_r2=self.config.min_fit_r2,
                min_tick_count=self.config.min_tick_count,
                min_improvement=self.config.robust_min_improvement,
            )
        ]
        if all(value > 0 for value in values):
            fit_candidates.append(
                _fit_scale_candidate(
                    "log10",
                    coords,
                    values,
                    axis_name,
                    min_r2=self.config.min_fit_r2,
                    min_tick_count=self.config.min_tick_count,
                    min_improvement=self.config.robust_min_improvement,
                )
            )
        if all(value != 0 for value in values):
            fit_candidates.append(
                _fit_scale_candidate(
                    "inverse",
                    coords,
                    values,
                    axis_name,
                    min_r2=self.config.min_fit_r2,
                    min_tick_count=self.config.min_tick_count,
                    min_improvement=self.config.robust_min_improvement,
                )
            )

        valid_fits = [candidate for candidate in fit_candidates if candidate is not None]
        if not valid_fits:
            return None
        best = self._choose_best_fit(valid_fits)
        if best is None:
            return None
        outlier_indices = set(best.get("outlier_indices", []))
        for idx in sorted(outlier_indices):
            if 0 <= idx < len(ticks):
                ticks[idx].warnings.append("tick_fit_outlier")
        if best["r2"] < self.config.min_fit_r2:
            return None

        data_min, data_max, pixel_min, pixel_max = _estimate_axis_bounds(best, axis_name, plot_bbox)
        confidence = best["r2"]
        confidence *= min(1.0, best.get("inlier_count", len(ticks)) / 3.0)
        confidence *= min(1.0, tick_span / max(axis_span * 0.55, 1.0))
        if outlier_indices:
            warnings.append(f"tick_fit_outliers_removed={len(outlier_indices)}")

        if axis_name == "x" and best["slope"] <= 0:
            warnings.append("x_tick_fit_non_increasing")
            confidence *= 0.45
        if axis_name == "y" and best["slope"] >= 0:
            warnings.append("y_tick_fit_non_decreasing")
            confidence *= 0.45

        return AxisScaleEstimate(
            axis=axis_name,
            data_min=float(data_min),
            data_max=float(data_max),
            pixel_min=float(pixel_min),
            pixel_max=float(pixel_max),
            scale=str(best["scale"]),
            tick_count=int(best.get("inlier_count", len(ticks))),
            slope=float(best["slope"]),
            intercept=float(best["intercept"]),
            r2=float(best["r2"]),
            confidence=float(max(0.0, min(1.0, confidence))),
            warnings=warnings,
        )

    def _choose_best_fit(self, fits: Sequence[dict]) -> Optional[dict]:
        if not fits:
            return None
        ordered = sorted(fits, key=lambda item: (item["r2"], item["tick_count"]), reverse=True)
        best = ordered[0]
        linear = next((item for item in fits if item["scale"] == "linear"), None)
        if best["scale"] == "log10" and linear is not None and best["r2"] < linear["r2"] + self.config.log_score_margin:
            best = linear
        if best["scale"] == "inverse" and linear is not None and best["r2"] < linear["r2"] + self.config.inverse_score_margin:
            best = linear
        return best


def parse_numeric_text(text: str) -> Optional[float]:
    cleaned = _normalize_numeric_text(text)
    if not cleaned:
        return None
    plain_match = re.fullmatch(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:e[+-]?\d+)?", cleaned, flags=re.IGNORECASE)
    if plain_match:
        try:
            return float(cleaned)
        except ValueError:
            return None

    power_match = re.fullmatch(r"([+-]?(?:\d+(?:\.\d*)?|\.\d+)?)\*?10\^([+-]?\d+)", cleaned)
    if power_match:
        coefficient = float(power_match.group(1)) if power_match.group(1) not in {"", "+", "-"} else float(f"{power_match.group(1)}1")
        exponent = int(power_match.group(2))
        return coefficient * (10.0 ** exponent)

    ten_power_match = re.fullmatch(r"10\^([+-]?\d+)", cleaned)
    if ten_power_match:
        return 10.0 ** int(ten_power_match.group(1))

    return None


def _normalize_numeric_text(text: str) -> str:
    cleaned = str(text).strip()
    replacements = {
        "−": "-",
        "–": "-",
        "—": "-",
        "﹣": "-",
        "，": ",",
        "×": "*",
        "x": "*",
        "X": "*",
        " ": "",
    }
    for src, dst in replacements.items():
        cleaned = cleaned.replace(src, dst)
    cleaned = cleaned.replace("O", "0").replace("o", "0")
    cleaned = re.sub(r"^\((.*)\)$", r"\1", cleaned)
    cleaned = re.sub(r"(?<=\d),(?=\d{3}(?:\D|$))", "", cleaned)
    cleaned = cleaned.replace("**", "*")
    if cleaned.count(".") > 1:
        return ""
    return cleaned


def _fit_scale_candidate(
    scale: str,
    coords: Sequence[float],
    values: Sequence[float],
    axis_name: str,
    min_r2: float,
    min_tick_count: int,
    min_improvement: float,
) -> Optional[dict]:
    transformed = [_transform_value(value, scale) for value in values]
    if any(value is None or not math.isfinite(value) for value in transformed):
        return None
    x_values = list(coords)
    y_values = [float(value) for value in transformed if value is not None]
    if len(x_values) != len(y_values) or len(x_values) < 2:
        return None

    active = list(range(len(x_values)))
    best_fit = _ordinary_fit_scale_candidate(scale, x_values, y_values, axis_name, active)
    if best_fit is None:
        return None
    robust_min_count = max(min_tick_count, 3) if len(active) >= 3 else min_tick_count
    if len(active) <= robust_min_count:
        return best_fit

    if best_fit["r2"] >= min_r2:
        return best_fit

    candidates = [best_fit]
    for subset_size in range(len(active) - 1, robust_min_count - 1, -1):
        for subset in combinations(active, subset_size):
            candidate = _ordinary_fit_scale_candidate(scale, x_values, y_values, axis_name, list(subset))
            if candidate is not None:
                candidates.append(candidate)

    acceptable = [candidate for candidate in candidates if candidate["r2"] >= min_r2]
    if acceptable:
        acceptable.sort(
            key=lambda item: (
                item["inlier_count"],
                item["r2"],
                item.get("monotonic_ratio", 0.0),
            ),
            reverse=True,
        )
        return acceptable[0]

    candidates.sort(
        key=lambda item: (
            item["r2"],
            item["inlier_count"],
            item.get("monotonic_ratio", 0.0),
        ),
        reverse=True,
    )
    return candidates[0]


def _ordinary_fit_scale_candidate(
    scale: str,
    coords: Sequence[float],
    values: Sequence[float],
    axis_name: str,
    active_indices: Sequence[int],
) -> Optional[dict]:
    x_values = [float(coords[idx]) for idx in active_indices]
    y_values = [float(values[idx]) for idx in active_indices]
    if len(x_values) < 2:
        return None
    mean_x = sum(x_values) / len(x_values)
    mean_y = sum(y_values) / len(y_values)
    centered_x = [value - mean_x for value in x_values]
    centered_y = [value - mean_y for value in y_values]
    denom = sum(value * value for value in centered_x)
    if denom <= 1e-9:
        return None

    slope = sum(dx * dy for dx, dy in zip(centered_x, centered_y)) / denom
    intercept = mean_y - slope * mean_x
    predictions = [slope * value + intercept for value in x_values]
    ss_res = sum((pred - target) ** 2 for pred, target in zip(predictions, y_values))
    ss_tot = sum((target - mean_y) ** 2 for target in y_values)
    r2 = 1.0 if ss_tot <= 1e-9 else max(0.0, 1.0 - ss_res / ss_tot)
    orientation_ok = (axis_name == "x" and slope > 0) or (axis_name == "y" and slope < 0)
    if not orientation_ok:
        r2 *= 0.85
    monotonic_ratio = _axis_monotonic_ratio(x_values, y_values, axis_name)
    if monotonic_ratio < 1.0:
        r2 *= monotonic_ratio ** 3
    return {
        "scale": scale,
        "slope": float(slope),
        "intercept": float(intercept),
        "r2": float(r2),
        "tick_count": len(coords),
        "inlier_count": len(active_indices),
        "inlier_indices": list(active_indices),
        "outlier_indices": [idx for idx in range(len(coords)) if idx not in active_indices],
        "monotonic_ratio": float(monotonic_ratio),
    }


def _axis_monotonic_ratio(coords: Sequence[float], values: Sequence[float], axis_name: str) -> float:
    if len(coords) < 2:
        return 1.0
    ordered = sorted(zip(coords, values), key=lambda item: item[0])
    ok = 0
    total = 0
    tolerance = 1e-9
    for (_, previous), (_, current) in zip(ordered, ordered[1:]):
        total += 1
        if axis_name == "x":
            if current >= previous - tolerance:
                ok += 1
        else:
            if current <= previous + tolerance:
                ok += 1
    return ok / max(total, 1)


def _transform_value(value: float, scale: str) -> Optional[float]:
    if scale == "linear":
        return float(value)
    if scale == "log10":
        if value <= 0:
            return None
        return math.log10(float(value))
    if scale == "inverse":
        if value == 0:
            return None
        return 1.0 / float(value)
    raise ValueError(f"unsupported scale: {scale}")


def _inverse_transform_value(value: float, scale: str) -> float:
    if scale == "linear":
        return float(value)
    if scale == "log10":
        return float(10.0 ** value)
    if scale == "inverse":
        return float(1.0 / value)
    raise ValueError(f"unsupported scale: {scale}")


def _estimate_axis_bounds(best_fit: dict, axis_name: str, plot_bbox: BoundingBox) -> tuple[float, float, float, float]:
    if axis_name == "x":
        pixel_min = float(plot_bbox.x_min)
        pixel_max = float(plot_bbox.x_max)
        data_min = _inverse_transform_value(best_fit["slope"] * pixel_min + best_fit["intercept"], best_fit["scale"])
        data_max = _inverse_transform_value(best_fit["slope"] * pixel_max + best_fit["intercept"], best_fit["scale"])
        return data_min, data_max, pixel_min, pixel_max

    pixel_bottom = float(plot_bbox.y_max)
    pixel_top = float(plot_bbox.y_min)
    data_min = _inverse_transform_value(best_fit["slope"] * pixel_bottom + best_fit["intercept"], best_fit["scale"])
    data_max = _inverse_transform_value(best_fit["slope"] * pixel_top + best_fit["intercept"], best_fit["scale"])
    return data_min, data_max, pixel_bottom, pixel_top


def _unique_preserve_order(items: Iterable[str]) -> List[str]:
    seen = set()
    ordered = []
    for item in items:
        if item in seen:
            continue
        seen.add(item)
        ordered.append(item)
    return ordered
