"""Structured extraction pipeline entry point."""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from typing import Optional, Sequence

import cv2
import numpy as np

from .axes import AxisDetector, AxisDetectorConfig
from .colors import CurveColorExtractor
from .image_io import ensure_dir, load_bgr, write_json
from .instances import (
    filter_border_line_components,
    group_line_style_curve_instances,
    group_marker_curve_instances,
    should_group_line_style_curve_instances,
    should_group_marker_curve_instances,
)
from .layout import assign_text_to_regions, build_nine_grid
from .legend import LegendDetector
from .lines import LinePathExtractor, PathTracingConfig
from .mapping import map_curve_paths_to_data, write_data_series_csv
from .masks import CurveMaskExtractor
from .models import BoundingBox, CurvePath, DataRange, Point, PrototypeBinding, PipelineResult
from .ocr import OCRDetector
from .ticks import TickSemanticParser


@dataclass
class PipelineConfig:
    run_ocr: bool = False
    run_colors: bool = False
    run_masks: bool = False
    run_paths: bool = False
    run_mapping: bool = False
    data_range: Optional[DataRange] = None
    artifact_dir: Optional[str] = None
    write_debug_artifacts: bool = False
    use_adaptive_axis_threshold: bool = False
    use_morph_axis_close: bool = False
    line_filter_marker_like_components: bool = False
    auto_data_range_from_ticks: bool = True


class GraphExtractionPipeline:
    def __init__(self, config: Optional[PipelineConfig] = None):
        self.config = config or PipelineConfig()

    def run(self, image_path: str) -> PipelineResult:
        image = load_bgr(image_path)
        h, w = image.shape[:2]
        run_paths = self.config.run_paths or self.config.run_mapping
        run_masks = self.config.run_masks or run_paths
        run_colors = self.config.run_colors or run_masks
        axis_config = AxisDetectorConfig(
            use_adaptive=self.config.use_adaptive_axis_threshold,
            use_morph=self.config.use_morph_axis_close,
        )
        axis = AxisDetector(axis_config).detect(image)
        warnings = []
        ocr_results = []
        layout = None
        curves = []
        curve_masks = []
        curve_paths = []
        line_components = []
        marker_candidates = []
        marker_curve_instances = []
        line_style_curve_instances = []
        prototype_bindings = []
        prototype_bound_paths = []
        data_series = []
        prototype_bound_data_series = []
        data_range_estimate = None
        legends = []
        legend_items = []
        curve_visual_prototypes = []
        artifacts = {}

        if self.config.run_ocr:
            try:
                ocr_results = OCRDetector().detect(image)
            except Exception as exc:
                warnings.append(f"OCR failed: {exc}")

        if axis.success and axis.plot_area is not None:
            layout = build_nine_grid(axis.image_size, axis.plot_area)
            legend_detector = LegendDetector()
            if ocr_results:
                layout = assign_text_to_regions(layout, ocr_results)
                legends = legend_detector.detect(ocr_results, axis.plot_area)
                if self.config.auto_data_range_from_ticks:
                    try:
                        data_range_estimate = TickSemanticParser().estimate(ocr_results, axis)
                    except Exception as exc:
                        warnings.append(f"Tick semantic parsing failed: {exc}")
            image_legends = legend_detector.detect_from_image(image, axis.plot_area)
            legends = _merge_legend_detections(legends + image_legends)
            if legends:
                try:
                    legend_items = legend_detector.extract_items(image, legends)
                    if ocr_results:
                        legend_detector.assign_item_labels_from_ocr(legend_items, ocr_results)
                    curve_visual_prototypes = legend_detector.visual_prototypes_from_items(legend_items)
                except Exception as exc:
                    warnings.append(f"Legend item extraction failed: {exc}")

            if run_colors:
                try:
                    color_extractor = CurveColorExtractor()
                    curves = color_extractor.extract(
                        image,
                        axis.plot_area.bbox,
                        exclude_regions=[legend.bbox for legend in legends],
                    )
                except Exception as exc:
                    warnings.append(f"Color extraction failed: {exc}")

            if curves and run_masks:
                try:
                    curve_masks, curve_paths, line_components, marker_candidates, mask_artifacts = self._extract_masks_and_paths(
                        image=image,
                        curves=curves,
                        plot_bbox=axis.plot_area.bbox,
                        exclude_regions=[legend.bbox for legend in legends],
                    )
                    if mask_artifacts:
                        artifacts["masks"] = mask_artifacts
                except Exception as exc:
                    warnings.append(f"Mask/path extraction failed: {exc}")
            if axis.plot_area is not None and line_components:
                line_components = filter_border_line_components(line_components, axis.plot_area.bbox)

            if should_group_marker_curve_instances(marker_candidates, line_components):
                line_like_count = sum(1 for component in line_components if component.class_label == "line_like")
                marker_curve_instances = group_marker_curve_instances(
                    marker_candidates,
                    group_count=len(curve_visual_prototypes) if curve_visual_prototypes else None,
                    prefer_trajectory=line_like_count > (len(curve_visual_prototypes) if curve_visual_prototypes else 0) > 1,
                )
            if not marker_curve_instances and should_group_line_style_curve_instances(line_components, len(curve_visual_prototypes)):
                line_style_curve_instances = group_line_style_curve_instances(
                    line_components,
                    group_count=len(curve_visual_prototypes),
                )

            if curve_visual_prototypes and curves:
                prototype_bindings = _score_prototype_bindings(
                    curve_visual_prototypes,
                    curves,
                    line_components,
                    marker_candidates,
                    marker_curve_instances=marker_curve_instances,
                    line_style_curve_instances=line_style_curve_instances,
                )
                prototype_bound_paths = _prototype_bound_marker_paths(
                    curve_visual_prototypes,
                    prototype_bindings,
                    marker_curve_instances,
                    curve_paths,
                )
                prototype_bound_paths.extend(
                    _prototype_bound_curve_paths(
                        curve_visual_prototypes,
                        prototype_bindings,
                        curve_paths,
                        line_components,
                    )
                )
                prototype_bound_paths.extend(
                    _prototype_bound_line_style_paths(
                        curve_visual_prototypes,
                        prototype_bindings,
                        line_style_curve_instances,
                    )
                )

            if self.config.run_mapping:
                active_data_range = self.config.data_range
                if active_data_range is None and data_range_estimate is not None:
                    active_data_range = data_range_estimate.data_range
                    if active_data_range is not None:
                        warnings.append("Using OCR tick semantic data range estimate for mapping")
                if curve_paths and active_data_range is not None:
                    try:
                        data_series = map_curve_paths_to_data(curve_paths, axis.plot_area, active_data_range)
                        if prototype_bound_paths:
                            prototype_bound_data_series = map_curve_paths_to_data(
                                prototype_bound_paths,
                                axis.plot_area,
                                active_data_range,
                            )
                        if self.config.artifact_dir:
                            data_dir = ensure_dir(os.path.join(self.config.artifact_dir, "data"))
                            data_csv_path = os.path.join(data_dir, "curves.csv")
                            write_data_series_csv(data_csv_path, data_series)
                            artifacts["data_csv"] = data_csv_path
                            if prototype_bound_data_series:
                                prototype_bound_csv_path = os.path.join(data_dir, "prototype_bound_curves.csv")
                                write_data_series_csv(prototype_bound_csv_path, prototype_bound_data_series)
                                artifacts["prototype_bound_data_csv"] = prototype_bound_csv_path
                    except Exception as exc:
                        warnings.append(f"Data mapping failed: {exc}")
                elif self.config.data_range is None:
                    if self.config.auto_data_range_from_ticks and ocr_results:
                        warnings.append("Skipping data mapping because OCR tick semantic data_range estimate is unavailable")
                    else:
                        warnings.append("Skipping data mapping because data_range is not set")
                else:
                    warnings.append("Skipping data mapping because curve paths are not available")

            if self.config.write_debug_artifacts:
                if self.config.artifact_dir:
                    try:
                        artifacts["debug"] = self._write_debug_artifacts(
                            image=image,
                            axis=axis,
                            legends=legends,
                            legend_items=legend_items,
                            curves=curves,
                            curve_paths=curve_paths,
                            line_components=line_components,
                            marker_candidates=marker_candidates,
                            marker_curve_instances=marker_curve_instances,
                            line_style_curve_instances=line_style_curve_instances,
                            prototype_bound_paths=prototype_bound_paths,
                            data_range_estimate=data_range_estimate,
                        )
                    except Exception as exc:
                        warnings.append(f"Debug artifact generation failed: {exc}")
                else:
                    warnings.append("Skipping debug artifacts because artifact_dir is not set")
        else:
            warnings.append("Skipping layout and curve prototype extraction because axis detection failed")

        if self.config.artifact_dir:
            try:
                quality_dir = ensure_dir(os.path.join(self.config.artifact_dir, "quality"))
                quality_report_path = os.path.join(quality_dir, "report.json")
                write_json(
                    quality_report_path,
                    self._build_quality_report(
                        image_path=image_path,
                        axis=axis,
                        legends=legends,
                        legend_items=legend_items,
                        curve_visual_prototypes=curve_visual_prototypes,
                        curves=curves,
                        curve_masks=curve_masks,
                        curve_paths=curve_paths,
                        line_components=line_components,
                        marker_candidates=marker_candidates,
                        marker_curve_instances=marker_curve_instances,
                        line_style_curve_instances=line_style_curve_instances,
                        prototype_bindings=prototype_bindings,
                        prototype_bound_paths=prototype_bound_paths,
                        data_series=data_series,
                        prototype_bound_data_series=prototype_bound_data_series,
                        data_range_estimate=data_range_estimate,
                        warnings=warnings,
                    ),
                )
                artifacts["quality_report"] = quality_report_path
            except Exception as exc:
                warnings.append(f"Quality report generation failed: {exc}")

        return PipelineResult(
            image_path=image_path,
            image_size=(w, h),
            axis=axis,
            ocr=ocr_results,
            data_range_estimate=data_range_estimate,
            layout=layout,
            legends=legends,
            legend_items=legend_items,
            curve_visual_prototypes=curve_visual_prototypes,
            curves=curves,
            curve_masks=curve_masks,
            curve_paths=curve_paths,
            line_components=line_components,
            marker_candidates=marker_candidates,
            marker_curve_instances=marker_curve_instances,
            line_style_curve_instances=line_style_curve_instances,
            prototype_bindings=prototype_bindings,
            prototype_bound_paths=prototype_bound_paths,
            data_series=data_series,
            prototype_bound_data_series=prototype_bound_data_series,
            artifacts=artifacts,
            warnings=warnings,
        )

    def _extract_masks_and_paths(self, image, curves, plot_bbox, exclude_regions):
        mask_extractor = CurveMaskExtractor()
        path_extractor = LinePathExtractor(
            PathTracingConfig(filter_marker_like_components=self.config.line_filter_marker_like_components)
        )
        curve_masks = []
        curve_paths = []
        line_components = []
        marker_candidates = []
        mask_artifacts = {}

        mask_dir = None
        if self.config.artifact_dir:
            mask_dir = ensure_dir(os.path.join(self.config.artifact_dir, "masks"))

        for prototype in curves:
            mask, mask_info = mask_extractor.extract_mask(
                image,
                prototype,
                plot_bbox,
                exclude_regions=exclude_regions,
            )
            if mask_dir:
                mask_path = os.path.join(mask_dir, f"{prototype.curve_id}.png")
                cv2.imwrite(mask_path, mask)
                mask_info.mask_path = mask_path
                mask_artifacts[prototype.curve_id] = mask_path
            curve_masks.append(mask_info)

            mask_bgr = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
            line_components.extend(path_extractor.classify_components_from_mask_image(mask_bgr, curve_id=prototype.curve_id))
            marker_candidates.extend(path_extractor.detect_marker_candidates_from_mask_image(mask_bgr, curve_id=prototype.curve_id))
            if self.config.run_paths or self.config.run_mapping:
                curve_paths.append(path_extractor.extract_from_mask_image(mask_bgr, curve_id=prototype.curve_id))

        return curve_masks, curve_paths, line_components, marker_candidates, mask_artifacts

    def _write_debug_artifacts(
        self,
        image,
        axis,
        legends,
        legend_items,
        curves,
        curve_paths,
        line_components,
        marker_candidates,
        marker_curve_instances,
        line_style_curve_instances,
        prototype_bound_paths,
        data_range_estimate=None,
    ):
        debug_dir = ensure_dir(os.path.join(self.config.artifact_dir, "debug"))
        artifacts = {}

        overview = image.copy()
        if axis.plot_area is not None:
            _draw_bbox(overview, axis.plot_area.bbox, (0, 180, 255), 2)
        if axis.x_axis is not None:
            _draw_line(overview, axis.x_axis.start, axis.x_axis.end, (255, 0, 0), 2)
        if axis.y_axis is not None:
            _draw_line(overview, axis.y_axis.start, axis.y_axis.end, (0, 0, 255), 2)
        for legend in legends:
            _draw_bbox(overview, legend.bbox, (0, 255, 255), 2)
        _draw_curve_swatches(overview, curves)
        overview_path = os.path.join(debug_dir, "overview.png")
        cv2.imwrite(overview_path, overview)
        artifacts["overview"] = overview_path

        if legend_items:
            legend_overlay = image.copy()
            for legend in legends:
                _draw_bbox(legend_overlay, legend.bbox, (0, 255, 255), 2)
            for item in legend_items:
                _draw_bbox(legend_overlay, item.bbox, (0, 180, 0), 2)
                if item.sample_bbox is not None:
                    _draw_bbox(legend_overlay, item.sample_bbox, (255, 128, 0), 1)
                if item.text_bbox is not None:
                    _draw_bbox(legend_overlay, item.text_bbox, (255, 0, 255), 1)
                _draw_legend_item_label(legend_overlay, item)
            legend_items_path = os.path.join(debug_dir, "legend_items.png")
            cv2.imwrite(legend_items_path, legend_overlay)
            artifacts["legend_items"] = legend_items_path

        if data_range_estimate is not None and data_range_estimate.tick_labels:
            ticks_overlay = image.copy()
            if axis.plot_area is not None:
                _draw_bbox(ticks_overlay, axis.plot_area.bbox, (0, 180, 255), 2)
            for tick in data_range_estimate.tick_labels:
                color = (255, 0, 0) if tick.axis == "x" else (0, 0, 255)
                _draw_bbox(ticks_overlay, tick.bbox, color, 1)
                _draw_tick_label(ticks_overlay, tick, color)
            ticks_path = os.path.join(debug_dir, "tick_labels.png")
            cv2.imwrite(ticks_path, ticks_overlay)
            artifacts["tick_labels"] = ticks_path

        if line_components:
            component_overlay = image.copy()
            if axis.plot_area is not None:
                _draw_bbox(component_overlay, axis.plot_area.bbox, (0, 180, 255), 2)
            for component in line_components:
                color = _component_class_color(component.class_label)
                _draw_bbox(component_overlay, component.bbox, color, 1)
            component_path = os.path.join(debug_dir, "component_classification.png")
            cv2.imwrite(component_path, component_overlay)
            artifacts["component_classification"] = component_path

        if marker_candidates:
            marker_overlay = image.copy()
            if axis.plot_area is not None:
                _draw_bbox(marker_overlay, axis.plot_area.bbox, (0, 180, 255), 2)
            for marker in marker_candidates:
                _draw_bbox(marker_overlay, marker.bbox, (255, 128, 0), 1)
                _draw_marker_center(marker_overlay, marker)
            marker_path = os.path.join(debug_dir, "marker_candidates.png")
            cv2.imwrite(marker_path, marker_overlay)
            artifacts["marker_candidates"] = marker_path

        if marker_candidates or marker_curve_instances:
            instance_overlay = image.copy()
            if axis.plot_area is not None:
                _draw_bbox(instance_overlay, axis.plot_area.bbox, (0, 180, 255), 2)
            for idx, instance in enumerate(marker_curve_instances):
                color = _instance_color(idx)
                _draw_marker_instance(instance_overlay, instance, color)
            instance_path = os.path.join(debug_dir, "marker_curve_instances.png")
            cv2.imwrite(instance_path, instance_overlay)
            artifacts["marker_curve_instances"] = instance_path

        if line_style_curve_instances:
            line_instance_overlay = image.copy()
            if axis.plot_area is not None:
                _draw_bbox(line_instance_overlay, axis.plot_area.bbox, (0, 180, 255), 2)
            for idx, instance in enumerate(line_style_curve_instances):
                _draw_line_style_instance(line_instance_overlay, instance, _instance_color(idx))
            line_instance_path = os.path.join(debug_dir, "line_style_curve_instances.png")
            cv2.imwrite(line_instance_path, line_instance_overlay)
            artifacts["line_style_curve_instances"] = line_instance_path

        if prototype_bound_paths:
            bound_path_overlay = image.copy()
            if axis.plot_area is not None:
                _draw_bbox(bound_path_overlay, axis.plot_area.bbox, (0, 180, 255), 2)
            for idx, path in enumerate(prototype_bound_paths):
                _draw_confidence_curve_path(bound_path_overlay, path, _instance_color(idx), 2, max_segment_px=80.0)
            bound_path_path = os.path.join(debug_dir, "prototype_bound_paths.png")
            cv2.imwrite(bound_path_path, bound_path_overlay)
            artifacts["prototype_bound_paths"] = bound_path_path

        if curve_paths:
            path_dir = ensure_dir(os.path.join(debug_dir, "paths"))
            all_paths = image.copy()
            path_artifacts = {}
            curve_by_id = {curve.curve_id: curve for curve in curves}
            for curve_path in curve_paths:
                curve = curve_by_id.get(curve_path.curve_id)
                color = _curve_bgr(curve)
                _draw_curve_path(all_paths, curve_path, color, 1)
                per_curve = image.copy()
                if axis.plot_area is not None:
                    _draw_bbox(per_curve, axis.plot_area.bbox, (0, 180, 255), 2)
                _draw_curve_path(per_curve, curve_path, color, 2)
                path = os.path.join(path_dir, f"{curve_path.curve_id}.png")
                cv2.imwrite(path, per_curve)
                path_artifacts[curve_path.curve_id] = path

            all_paths_path = os.path.join(debug_dir, "paths_overlay.png")
            cv2.imwrite(all_paths_path, all_paths)
            artifacts["paths_overlay"] = all_paths_path
            artifacts["paths"] = path_artifacts

        return artifacts

    def _build_quality_report(
        self,
        image_path,
        axis,
        legends,
        legend_items,
        curve_visual_prototypes,
        curves,
        curve_masks,
        curve_paths,
        line_components,
        marker_candidates,
        marker_curve_instances,
        line_style_curve_instances,
        prototype_bindings,
        prototype_bound_paths,
        data_series,
        prototype_bound_data_series,
        data_range_estimate,
        warnings,
    ):
        path_points = sum(len(path.pixel_points_ordered) for path in curve_paths)
        completed_points = sum(path.completed_pixel_count for path in curve_paths)
        confidence_values = [
            confidence
            for path in curve_paths
            for confidence in (path.confidence_per_point or [])
        ]
        low_confidence_points = sum(1 for confidence in confidence_values if confidence < 0.5)
        path_coverage_values = [_curve_path_coverage_ratio(path) for path in curve_paths]
        path_coverage_values = [value for value in path_coverage_values if value is not None]
        rebuilt_path_count = sum(
            1
            for path in curve_paths
            if "path_rebuilt_from_skeleton_x_projection" in path.warnings
        )
        mask_by_id = {mask.curve_id: mask for mask in curve_masks}
        path_by_id = {path.curve_id: path for path in curve_paths}
        series_by_id = {series.curve_id: series for series in data_series}

        return {
            "image_path": image_path,
            "axis": {
                "success": axis.success,
                "confidence": axis.confidence,
                "warnings": axis.warnings,
                "error": axis.error,
            },
            "counts": {
                "legend_count": len(legends),
                "legend_item_count": len(legend_items),
                "curve_visual_prototype_count": len(curve_visual_prototypes),
                "tick_label_count": len(data_range_estimate.tick_labels) if data_range_estimate is not None else 0,
                "curve_prototype_count": len(curves),
                "curve_mask_count": len(curve_masks),
                "curve_path_count": len(curve_paths),
                "line_component_count": len(line_components),
                "marker_candidate_count": len(marker_candidates),
                "marker_curve_instance_count": len(marker_curve_instances),
                "line_style_curve_instance_count": len(line_style_curve_instances),
                "prototype_binding_count": len(prototype_bindings),
                "prototype_bound_path_count": len(prototype_bound_paths),
                "data_series_count": len(data_series),
                "prototype_bound_data_series_count": len(prototype_bound_data_series),
            },
            "legends": [
                {
                    "bbox": legend.bbox,
                    "confidence": legend.confidence,
                    "source": legend.source,
                    "warnings": legend.warnings,
                }
                for legend in legends
            ],
            "legend_items": legend_items,
            "data_range_estimate": data_range_estimate,
            "tick_semantic_summary": _tick_semantic_summary(data_range_estimate),
            "line_components": line_components,
            "component_summary": _component_summary(line_components),
            "marker_candidates": marker_candidates,
            "marker_summary": _marker_summary(marker_candidates),
            "marker_curve_instances": marker_curve_instances,
            "marker_instance_summary": _marker_instance_summary(marker_curve_instances),
            "line_style_curve_instances": line_style_curve_instances,
            "line_style_instance_summary": _line_style_instance_summary(line_style_curve_instances),
            "prototype_bindings": prototype_bindings,
            "binding_summary": _binding_summary(prototype_bindings),
            "prototype_bound_paths": prototype_bound_paths,
            "prototype_bound_path_summary": _prototype_bound_path_summary(prototype_bound_paths),
            "path_summary": {
                "total_point_count": path_points,
                "total_completed_point_count": completed_points,
                "completed_point_ratio": _safe_ratio(completed_points, path_points),
                "mean_path_confidence": _mean_values([path.confidence for path in curve_paths]),
                "mean_path_coverage_ratio": _mean_values(path_coverage_values),
                "rebuilt_path_count": rebuilt_path_count,
                "low_confidence_point_count": low_confidence_points,
                "low_confidence_point_ratio": _safe_ratio(low_confidence_points, len(confidence_values)),
            },
            "data_summary": {
                "total_point_count": sum(series.point_count for series in data_series),
                "total_completed_point_count": sum(series.completed_point_count for series in data_series),
                "completed_point_ratio": _safe_ratio(
                    sum(series.completed_point_count for series in data_series),
                    sum(series.point_count for series in data_series),
                ),
                "series_with_warnings": sum(1 for series in data_series if series.warnings),
            },
            "prototype_bound_data_series": prototype_bound_data_series,
            "prototype_bound_data_summary": {
                "total_point_count": sum(series.point_count for series in prototype_bound_data_series),
                "total_completed_point_count": sum(series.completed_point_count for series in prototype_bound_data_series),
                "completed_point_ratio": _safe_ratio(
                    sum(series.completed_point_count for series in prototype_bound_data_series),
                    sum(series.point_count for series in prototype_bound_data_series),
                ),
                "series_with_warnings": sum(1 for series in prototype_bound_data_series if series.warnings),
            },
            "curves": [
                _curve_quality_row(curve.curve_id, mask_by_id.get(curve.curve_id), path_by_id.get(curve.curve_id), series_by_id.get(curve.curve_id))
                for curve in curves
            ],
            "warnings": list(warnings),
        }


def _draw_bbox(image, bbox, color, thickness):
    p0 = (int(round(bbox.x_min)), int(round(bbox.y_min)))
    p1 = (int(round(bbox.x_max)), int(round(bbox.y_max)))
    cv2.rectangle(image, p0, p1, color, thickness)


def _draw_line(image, start, end, color, thickness):
    p0 = (int(round(start.x)), int(round(start.y)))
    p1 = (int(round(end.x)), int(round(end.y)))
    cv2.line(image, p0, p1, color, thickness)


def _draw_curve_path(image, curve_path, color, thickness, max_segment_px=8.0):
    points = curve_path.pixel_points_ordered
    if len(points) < 2:
        return
    for a, b in zip(points, points[1:]):
        if ((a.x - b.x) ** 2 + (a.y - b.y) ** 2) ** 0.5 > max_segment_px:
            continue
        p0 = (int(round(a.x)), int(round(a.y)))
        p1 = (int(round(b.x)), int(round(b.y)))
        cv2.line(image, p0, p1, color, thickness)


def _draw_confidence_curve_path(image, curve_path, color, thickness, max_segment_px=8.0):
    points = curve_path.pixel_points_ordered
    if len(points) < 2:
        return
    confidences = curve_path.confidence_per_point or [curve_path.confidence for _ in points]
    completed_color = (0, 200, 255)
    for idx, (a, b) in enumerate(zip(points, points[1:])):
        if ((a.x - b.x) ** 2 + (a.y - b.y) ** 2) ** 0.5 > max_segment_px:
            continue
        conf_a = confidences[idx] if idx < len(confidences) else curve_path.confidence
        conf_b = confidences[idx + 1] if idx + 1 < len(confidences) else curve_path.confidence
        segment_color = completed_color if min(conf_a, conf_b) < 0.5 else color
        p0 = (int(round(a.x)), int(round(a.y)))
        p1 = (int(round(b.x)), int(round(b.y)))
        cv2.line(image, p0, p1, segment_color, thickness)


def _draw_curve_swatches(image, curves):
    x0, y0 = 12, 12
    for idx, curve in enumerate(curves[:12]):
        y = y0 + idx * 16
        color = _curve_bgr(curve)
        cv2.rectangle(image, (x0, y), (x0 + 28, y + 10), color, -1)
        cv2.rectangle(image, (x0, y), (x0 + 28, y + 10), (40, 40, 40), 1)


def _draw_legend_item_label(image, item):
    x = int(round(item.bbox.x_min))
    y = max(12, int(round(item.bbox.y_min)) - 4)
    text = item.item_id
    if item.line_style != "unknown":
        text += f" {item.line_style}"
    cv2.putText(image, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (20, 20, 20), 2, cv2.LINE_AA)
    cv2.putText(image, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1, cv2.LINE_AA)


def _draw_tick_label(image, tick, color):
    x = int(round(tick.bbox.x_min))
    y = max(12, int(round(tick.bbox.y_min)) - 4)
    text = f"{tick.axis}:{tick.value:g}"
    cv2.putText(image, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (20, 20, 20), 2, cv2.LINE_AA)
    cv2.putText(image, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.38, color, 1, cv2.LINE_AA)


def _component_class_color(class_label):
    if class_label == "line_like":
        return (0, 180, 0)
    if class_label == "marker_like":
        return (255, 128, 0)
    return (0, 0, 255)


def _draw_marker_center(image, marker):
    center = (int(round(marker.center.x)), int(round(marker.center.y)))
    cv2.drawMarker(image, center, (0, 0, 255), markerType=cv2.MARKER_CROSS, markerSize=8, thickness=1)


def _draw_marker_instance(image, instance, color):
    points = sorted(instance.points, key=lambda point: (point.x, point.y))
    for point in points:
        center = (int(round(point.x)), int(round(point.y)))
        cv2.circle(image, center, 4, color, 1)
    for a, b in zip(points, points[1:]):
        p0 = (int(round(a.x)), int(round(a.y)))
        p1 = (int(round(b.x)), int(round(b.y)))
        cv2.line(image, p0, p1, color, 1)
    if points:
        cv2.putText(
            image,
            instance.instance_id,
            (int(round(points[0].x)), int(round(points[0].y)) - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.35,
            color,
            1,
            cv2.LINE_AA,
        )


def _draw_line_style_instance(image, instance, color):
    if instance.x_min is None or instance.x_max is None or instance.y_min is None or instance.y_max is None:
        return
    bbox = BoundingBox(instance.x_min, instance.y_min, instance.x_max, instance.y_max)
    _draw_bbox(image, bbox, color, 2)
    label = f"{instance.instance_id} {instance.estimated_line_style}"
    cv2.putText(
        image,
        label,
        (int(round(instance.x_min)), max(12, int(round(instance.y_min)) - 6)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.35,
        color,
        1,
        cv2.LINE_AA,
    )


def _instance_color(idx):
    colors = [
        (0, 0, 255),
        (0, 180, 0),
        (255, 0, 0),
        (0, 180, 255),
        (180, 0, 255),
        (255, 128, 0),
        (128, 0, 128),
        (0, 128, 128),
    ]
    return colors[idx % len(colors)]


def _component_summary(line_components):
    by_class = {}
    for component in line_components:
        by_class[component.class_label] = by_class.get(component.class_label, 0) + 1
    return {
        "by_class": by_class,
        "line_like_count": by_class.get("line_like", 0),
        "marker_like_count": by_class.get("marker_like", 0),
        "noise_count": by_class.get("noise", 0),
    }


def _marker_summary(marker_candidates):
    by_shape = {}
    for marker in marker_candidates:
        by_shape[marker.shape] = by_shape.get(marker.shape, 0) + 1
    return {
        "by_shape": by_shape,
        "candidate_count": len(marker_candidates),
        "mean_confidence": _mean_values([marker.confidence for marker in marker_candidates]),
    }


def _marker_instance_summary(marker_curve_instances):
    return {
        "instance_count": len(marker_curve_instances),
        "total_marker_count": sum(instance.marker_count for instance in marker_curve_instances),
        "mean_marker_count": _mean_values([instance.marker_count for instance in marker_curve_instances]),
        "mean_confidence": _mean_values([instance.confidence for instance in marker_curve_instances]),
        "grouping_methods": sorted({instance.grouping_method for instance in marker_curve_instances}),
    }


def _line_style_instance_summary(line_style_curve_instances):
    by_style = {}
    for instance in line_style_curve_instances:
        by_style[instance.estimated_line_style] = by_style.get(instance.estimated_line_style, 0) + 1
    return {
        "instance_count": len(line_style_curve_instances),
        "by_estimated_line_style": by_style,
        "mean_component_count": _mean_values([instance.component_count for instance in line_style_curve_instances]),
        "mean_confidence": _mean_values([instance.confidence for instance in line_style_curve_instances]),
        "grouping_methods": sorted({instance.grouping_method for instance in line_style_curve_instances}),
    }


def _tick_semantic_summary(data_range_estimate):
    if data_range_estimate is None:
        return {
            "available": False,
            "tick_label_count": 0,
            "confidence": 0.0,
            "warnings": ["tick_semantics_not_run"],
        }
    x_axis = data_range_estimate.x_axis
    y_axis = data_range_estimate.y_axis
    return {
        "available": data_range_estimate.data_range is not None,
        "tick_label_count": len(data_range_estimate.tick_labels),
        "x_tick_count": x_axis.tick_count if x_axis else 0,
        "y_tick_count": y_axis.tick_count if y_axis else 0,
        "x_scale": x_axis.scale if x_axis else None,
        "y_scale": y_axis.scale if y_axis else None,
        "confidence": data_range_estimate.confidence,
        "x_confidence": x_axis.confidence if x_axis else None,
        "y_confidence": y_axis.confidence if y_axis else None,
        "warnings": list(data_range_estimate.warnings),
    }


def _prototype_bound_path_summary(prototype_bound_paths):
    total_points = sum(len(path.pixel_points_ordered) for path in prototype_bound_paths)
    total_completed_points = sum(path.completed_pixel_count for path in prototype_bound_paths)
    return {
        "path_count": len(prototype_bound_paths),
        "total_point_count": total_points,
        "total_completed_point_count": total_completed_points,
        "completed_point_ratio": _safe_ratio(total_completed_points, total_points),
        "mean_point_count": _mean_values([len(path.pixel_points_ordered) for path in prototype_bound_paths]),
        "mean_confidence": _mean_values([path.confidence for path in prototype_bound_paths]),
    }


def _prototype_bound_curve_paths(visual_prototypes, prototype_bindings, curve_paths, line_components=None):
    if not visual_prototypes or not prototype_bindings or not curve_paths:
        return []
    curve_path_by_id = {path.curve_id: path for path in curve_paths}
    line_components = list(line_components or [])
    best_by_prototype = _best_unique_binding_by_prototype(prototype_bindings)

    paths = []
    used_curve_ids = set()
    for prototype in visual_prototypes:
        binding = best_by_prototype.get(prototype.prototype_id)
        if binding is None or binding.target_type != "curve":
            continue
        if binding.target_curve_id in used_curve_ids:
            continue
        source = curve_path_by_id.get(binding.target_curve_id)
        if source is None or not source.pixel_points_ordered:
            continue
        used_curve_ids.add(binding.target_curve_id)
        confidence = min(float(binding.confidence), float(source.confidence), float(prototype.confidence))
        points = list(source.pixel_points_ordered)
        completed_ranges = list(source.completed_ranges)
        confidence_per_point = list(source.confidence_per_point) or [confidence for _ in source.pixel_points_ordered]
        endpoints = list(source.endpoints)
        junctions = list(source.junctions)
        component_count = source.component_count
        observed_pixel_count = source.observed_pixel_count
        completed_pixel_count = source.completed_pixel_count
        path_length_px = source.path_length_px
        warnings = [
            f"prototype_id={prototype.prototype_id}",
            f"legend_item_id={prototype.legend_item_id}",
            f"binding_id={binding.binding_id}",
            f"target_curve={source.curve_id}",
            "prototype_bound_curve_path",
        ]
        rebuilt = _rebuild_curve_path_from_line_components(source, line_components, confidence)
        if rebuilt is not None:
            (
                points,
                completed_ranges,
                confidence_per_point,
                endpoints,
                component_count,
                observed_pixel_count,
                completed_pixel_count,
                path_length_px,
            ) = rebuilt
            warnings.append("curve_path_rebuilt_from_line_components")
        paths.append(
            CurvePath(
                curve_id=f"{prototype.prototype_id}_bound_path",
                pixel_points_ordered=points,
                label=prototype.label,
                completed_ranges=completed_ranges,
                confidence_per_point=confidence_per_point,
                endpoints=endpoints,
                junctions=junctions,
                component_count=component_count,
                observed_pixel_count=observed_pixel_count,
                completed_pixel_count=completed_pixel_count,
                path_length_px=path_length_px,
                confidence=confidence,
                warnings=warnings + list(binding.warnings) + list(source.warnings),
            )
        )
    return paths


def _rebuild_curve_path_from_line_components(source_path, line_components, confidence):
    if not line_components or not source_path.pixel_points_ordered:
        return None
    source_points = list(source_path.pixel_points_ordered)
    observed_count = max(int(source_path.observed_pixel_count or 0), len(source_points))
    completed_ratio = _safe_ratio(int(source_path.completed_pixel_count or 0), len(source_points)) or 0.0
    high_fragmentation = int(source_path.component_count or 0) >= 12
    over_connected = completed_ratio >= 0.25 or _point_path_length(source_points) > max(_point_x_span(source_points) * 2.6, 1.0)
    if observed_count <= 0:
        return None
    if len(source_points) / observed_count >= 0.55 and not (high_fragmentation and over_connected):
        return None
    components = [
        component
        for component in line_components
        if component.curve_id == source_path.curve_id and component.class_label == "line_like" and component.path_points
    ]
    if not components:
        return None
    observed_points = []
    for component in components:
        observed_points.extend(component.path_points)
    observed_points = _compress_line_style_points(sorted(observed_points, key=lambda point: (point.x, point.y)))
    observed_points = _smooth_line_style_points(observed_points)
    source_span = _point_x_span(source_points)
    observed_span = _point_x_span(observed_points)
    if not over_connected and observed_span <= source_span * 1.15:
        return None
    points, completed_ranges, _ = _build_line_style_path_from_observations(observed_points, allow_projection_fit=over_connected)
    candidate_length = _point_path_length(points)
    if not over_connected and len(points) <= len(source_points):
        return None
    if over_connected and (observed_span < source_span * 0.80 or candidate_length >= _point_path_length(source_points) * 0.90):
        return None
    completed_pixel_count = sum(max(0, end - start + 1) for start, end in completed_ranges)
    return (
        points,
        completed_ranges,
        _line_style_point_confidences(len(points), completed_ranges, confidence),
        [points[0], points[-1]] if len(points) >= 2 else list(points),
        len(components),
        len(observed_points),
        completed_pixel_count,
        _point_path_length(points),
    )


def _prototype_bound_marker_paths(visual_prototypes, prototype_bindings, marker_curve_instances, curve_paths=None):
    if not visual_prototypes or not prototype_bindings or not marker_curve_instances:
        return []
    marker_by_id = {instance.instance_id: instance for instance in marker_curve_instances}
    source_path_by_id = {path.curve_id: path for path in (curve_paths or [])}
    marker_instance_count_by_source = {}
    for instance in marker_curve_instances:
        marker_instance_count_by_source[instance.source_curve_id] = marker_instance_count_by_source.get(instance.source_curve_id, 0) + 1
    best_by_prototype = _best_unique_binding_by_prototype(prototype_bindings)

    paths = []
    used_marker_instance_ids = set()
    for prototype in visual_prototypes:
        binding = best_by_prototype.get(prototype.prototype_id)
        if binding is None or binding.target_type != "marker_instance":
            continue
        if binding.target_curve_id in used_marker_instance_ids:
            continue
        instance = marker_by_id.get(binding.target_curve_id)
        if instance is None or not instance.points:
            continue
        used_marker_instance_ids.add(binding.target_curve_id)
        confidence = min(float(binding.confidence), float(instance.confidence), float(prototype.confidence))
        source_path = None
        if marker_instance_count_by_source.get(instance.source_curve_id) == 1:
            source_path = source_path_by_id.get(instance.source_curve_id)
        warnings = [
            f"prototype_id={prototype.prototype_id}",
            f"legend_item_id={prototype.legend_item_id}",
            f"binding_id={binding.binding_id}",
            f"target_marker_instance={instance.instance_id}",
            "prototype_bound_marker_path",
        ]
        if source_path is not None and source_path.pixel_points_ordered:
            points = list(source_path.pixel_points_ordered)
            confidence = min(confidence, float(source_path.confidence))
            warnings.append("marker_path_uses_source_curve_path")
            completed_ranges = list(source_path.completed_ranges)
            confidence_per_point = list(source_path.confidence_per_point) or [confidence for _ in points]
            endpoints = list(source_path.endpoints)
            junctions = list(source_path.junctions)
            component_count = source_path.component_count
            observed_pixel_count = source_path.observed_pixel_count
            completed_pixel_count = source_path.completed_pixel_count
            path_length_px = source_path.path_length_px
            source_warnings = list(source_path.warnings)
        else:
            points = sorted(instance.points, key=lambda point: (point.x, point.y))
            completed_ranges = []
            confidence_per_point = [confidence for _ in points]
            endpoints = [points[0], points[-1]] if len(points) >= 2 else list(points)
            junctions = []
            component_count = 1
            observed_pixel_count = len(points)
            completed_pixel_count = 0
            path_length_px = _point_path_length(points)
            source_warnings = []
        paths.append(
            CurvePath(
                curve_id=f"{prototype.prototype_id}_bound_path",
                pixel_points_ordered=points,
                label=prototype.label,
                completed_ranges=completed_ranges,
                confidence_per_point=confidence_per_point,
                endpoints=endpoints,
                junctions=junctions,
                component_count=component_count,
                observed_pixel_count=observed_pixel_count,
                completed_pixel_count=completed_pixel_count,
                path_length_px=path_length_px,
                confidence=confidence,
                warnings=warnings + list(binding.warnings) + list(instance.warnings) + source_warnings,
            )
        )
    return paths


def _prototype_bound_line_style_paths(visual_prototypes, prototype_bindings, line_style_curve_instances):
    if not visual_prototypes or not prototype_bindings or not line_style_curve_instances:
        return []
    line_instance_by_id = {instance.instance_id: instance for instance in line_style_curve_instances}
    best_by_prototype = _best_unique_binding_by_prototype(prototype_bindings)

    paths = []
    used_line_instance_ids = set()
    for prototype in visual_prototypes:
        binding = best_by_prototype.get(prototype.prototype_id)
        if binding is None or binding.target_type != "line_style_instance":
            continue
        if binding.target_curve_id in used_line_instance_ids:
            continue
        instance = line_instance_by_id.get(binding.target_curve_id)
        if instance is None or not instance.points:
            continue
        used_line_instance_ids.add(binding.target_curve_id)
        observed_points = _compress_line_style_points(sorted(instance.points, key=lambda point: (point.x, point.y)))
        observed_points = _smooth_line_style_points(observed_points)
        points, completed_ranges, gap_stats = _build_line_style_path_from_observations(observed_points, allow_projection_fit=False)
        confidence = min(float(binding.confidence), float(instance.confidence), float(prototype.confidence))
        warnings = [
            f"prototype_id={prototype.prototype_id}",
            f"legend_item_id={prototype.legend_item_id}",
            f"binding_id={binding.binding_id}",
            f"target_line_style_instance={instance.instance_id}",
            "prototype_bound_line_style_path",
        ]
        if gap_stats["connected_gap_count"]:
            warnings.append(f"line_style_gaps_connected={gap_stats['connected_gap_count']}")
        if gap_stats["rejected_gap_count"]:
            warnings.append(f"line_style_gaps_rejected={gap_stats['rejected_gap_count']}")
        if gap_stats.get("projection_fit_used"):
            warnings.append("line_style_projection_fit")
        paths.append(
            CurvePath(
                curve_id=f"{prototype.prototype_id}_bound_path",
                pixel_points_ordered=points,
                label=prototype.label,
                completed_ranges=completed_ranges,
                confidence_per_point=_line_style_point_confidences(len(points), completed_ranges, confidence),
                endpoints=[points[0], points[-1]] if len(points) >= 2 else list(points),
                component_count=max(1, instance.component_count),
                observed_pixel_count=len(observed_points),
                completed_pixel_count=sum(max(0, end - start + 1) for start, end in completed_ranges),
                path_length_px=_point_path_length(points),
                confidence=confidence,
                warnings=warnings + list(binding.warnings) + list(instance.warnings),
            )
        )
    return paths


def _build_line_style_path_from_observations(points, allow_projection_fit=False):
    connected, completed_ranges, gap_stats = _connect_line_style_points(points)
    fitted = _fit_line_style_projection_path(points) if allow_projection_fit else []
    if fitted and allow_projection_fit:
        observed_span = _point_x_span(points)
        connected_sparse = len(connected) < max(80.0, observed_span * 0.55)
        rejected_many = gap_stats["rejected_gap_count"] >= max(3, gap_stats["connected_gap_count"] + 2)
        if connected_sparse or rejected_many:
            return fitted, [], {
                **gap_stats,
                "projection_fit_used": True,
            }
    return connected, completed_ranges, {
        **gap_stats,
        "projection_fit_used": False,
    }


def _connect_line_style_points(points, max_gap_px=95.0, step_px=4.0):
    if len(points) < 2:
        return list(points), [], {"connected_gap_count": 0, "rejected_gap_count": 0}
    connected = [points[0]]
    completed_ranges = []
    connected_gap_count = 0
    rejected_gap_count = 0
    for idx, (prev, current) in enumerate(zip(points, points[1:])):
        distance = ((float(current.x) - float(prev.x)) ** 2 + (float(current.y) - float(prev.y)) ** 2) ** 0.5
        should_connect = _should_connect_line_style_gap(points, idx, distance, max_gap_px)
        if should_connect:
            steps = max(1, int(distance // step_px))
            start_idx = len(connected)
            for step in range(1, steps):
                t = step / float(steps)
                connected.append(
                    Point(
                        float(prev.x) + (float(current.x) - float(prev.x)) * t,
                        float(prev.y) + (float(current.y) - float(prev.y)) * t,
                    )
                )
            end_idx = len(connected) - 1
            if end_idx >= start_idx:
                completed_ranges.append((start_idx, end_idx))
                connected_gap_count += 1
        elif distance > 1.0:
            rejected_gap_count += 1
        connected.append(current)
    return connected, completed_ranges, {
        "connected_gap_count": connected_gap_count,
        "rejected_gap_count": rejected_gap_count,
    }


def _fit_line_style_projection_path(points, max_degree=3, min_points=24, residual_px=30.0):
    if len(points) < min_points:
        return []
    ordered = sorted(points, key=lambda point: (float(point.x), float(point.y)))
    x_values = np.array([float(point.x) for point in ordered], dtype=np.float64)
    y_values = np.array([float(point.y) for point in ordered], dtype=np.float64)
    x_min = float(np.min(x_values))
    x_max = float(np.max(x_values))
    if x_max - x_min < 30.0:
        return []

    x_norm = (x_values - x_min) / max(x_max - x_min, 1.0)
    active = np.ones(len(ordered), dtype=bool)
    degree = min(int(max_degree), max(1, len(ordered) // 12))
    coeff = None
    for _ in range(4):
        if int(active.sum()) < max(min_points // 2, degree + 2):
            return []
        coeff = np.polyfit(x_norm[active], y_values[active], degree)
        predicted = np.polyval(coeff, x_norm)
        residuals = np.abs(predicted - y_values)
        active_residuals = residuals[active]
        median_residual = _median(active_residuals.tolist())
        keep_threshold = max(float(residual_px), median_residual * 3.0)
        next_active = residuals <= keep_threshold
        if int(next_active.sum()) == int(active.sum()):
            break
        active = next_active
    if coeff is None:
        return []

    xs = range(int(round(x_min)), int(round(x_max)) + 1)
    fitted = []
    for x in xs:
        t = (float(x) - x_min) / max(x_max - x_min, 1.0)
        y = float(np.polyval(coeff, t))
        fitted.append(Point(float(x), y))
    return _smooth_line_style_points(fitted, window_px=3, outlier_px=1e9)


def _should_connect_line_style_gap(points, idx, distance, max_gap_px):
    if distance <= 1.0 or distance > max_gap_px:
        return False
    prev = points[idx]
    current = points[idx + 1]
    dx = float(current.x) - float(prev.x)
    dy = float(current.y) - float(prev.y)
    if dx <= 0:
        return False
    if abs(dy) > max(32.0, abs(dx) * 0.85):
        return False

    gap_angle = _angle_degrees(dx, dy)
    tangent_angles = []
    if idx > 0:
        before = points[idx - 1]
        before_dx = float(prev.x) - float(before.x)
        before_dy = float(prev.y) - float(before.y)
        if before_dx > 0:
            tangent_angles.append(_angle_degrees(before_dx, before_dy))
    if idx + 2 < len(points):
        after = points[idx + 2]
        after_dx = float(after.x) - float(current.x)
        after_dy = float(after.y) - float(current.y)
        if after_dx > 0:
            tangent_angles.append(_angle_degrees(after_dx, after_dy))
    if tangent_angles:
        max_diff = max(_angle_difference(gap_angle, angle) for angle in tangent_angles)
        if max_diff > 70.0:
            return False
    return True


def _angle_degrees(dx, dy):
    import math

    return math.degrees(math.atan2(float(dy), float(dx)))


def _angle_difference(a, b):
    diff = abs(float(a) - float(b)) % 360.0
    return min(diff, 360.0 - diff)


def _compress_line_style_points(points):
    if not points:
        return []
    grouped = {}
    for point in points:
        key = int(round(float(point.x)))
        grouped.setdefault(key, []).append(float(point.y))
    compressed = [
        Point(float(x_key), _median(y_values))
        for x_key, y_values in sorted(grouped.items())
    ]
    return compressed


def _smooth_line_style_points(points, window_px=5, outlier_px=34.0):
    if len(points) < 5:
        return list(points)
    smoothed = []
    ys = [float(point.y) for point in points]
    radius = max(1, int(window_px))
    for idx, point in enumerate(points):
        left = max(0, idx - radius)
        right = min(len(points), idx + radius + 1)
        local = ys[left:right]
        local_median = _median(local)
        if abs(float(point.y) - local_median) > outlier_px:
            y_value = local_median
        else:
            y_value = (float(point.y) * 0.55) + (local_median * 0.45)
        smoothed.append(Point(float(point.x), float(y_value)))
    return smoothed


def _median(values):
    ordered = sorted(float(value) for value in values)
    if not ordered:
        return 0.0
    mid = len(ordered) // 2
    if len(ordered) % 2:
        return float(ordered[mid])
    return float((ordered[mid - 1] + ordered[mid]) / 2.0)


def _line_style_point_confidences(point_count, completed_ranges, observed_confidence, completed_confidence=0.35):
    confidences = [float(observed_confidence) for _ in range(point_count)]
    for start, end in completed_ranges:
        for idx in range(int(start), int(end) + 1):
            if 0 <= idx < len(confidences):
                confidences[idx] = float(min(confidences[idx], completed_confidence))
    return confidences


def _best_unique_binding_by_prototype(bindings, target_type=None):
    selected = {}
    used_targets = set()
    candidates = [
        binding
        for binding in bindings
        if target_type is None or getattr(binding, "target_type", "curve") == target_type
    ]
    candidates.sort(key=lambda item: (-float(item.score), item.prototype_id, item.target_type, item.target_curve_id))
    for binding in candidates:
        if binding.prototype_id in selected:
            continue
        target_key = (binding.target_type, binding.target_curve_id)
        if target_key in used_targets:
            continue
        selected[binding.prototype_id] = binding
        used_targets.add(target_key)
    return selected


def _score_prototype_bindings(
    visual_prototypes,
    curves,
    line_components,
    marker_candidates,
    marker_curve_instances=None,
    line_style_curve_instances=None,
):
    bindings = []
    marker_curve_instances = marker_curve_instances or []
    line_style_curve_instances = line_style_curve_instances or []
    line_by_curve = {}
    marker_by_curve = {}
    for component in line_components:
        line_by_curve.setdefault(component.curve_id, []).append(component)
    for marker in marker_candidates:
        marker_by_curve.setdefault(marker.curve_id, []).append(marker)

    for proto_idx, proto in enumerate(visual_prototypes):
        for curve in curves:
            color_similarity = _rgb_similarity(proto.rgb, curve.rgb)
            line_similarity = _line_similarity(proto.line_style, line_by_curve.get(curve.curve_id, []))
            marker_similarity = _marker_similarity(proto.marker_style, marker_by_curve.get(curve.curve_id, []))
            score_parts = []
            weights = []
            warnings = []
            if color_similarity is not None:
                score_parts.append(0.55 * color_similarity)
                weights.append(0.55)
            else:
                warnings.append("missing_color_similarity")
            if line_similarity is not None:
                score_parts.append(0.20 * line_similarity)
                weights.append(0.20)
            else:
                warnings.append("missing_line_similarity")
            if marker_similarity is not None:
                score_parts.append(0.25 * marker_similarity)
                weights.append(0.25)
            else:
                warnings.append("missing_marker_similarity")

            score = sum(score_parts) / max(sum(weights), 1e-9)
            if proto.rgb is not None and _is_achromatic_rgb(proto.rgb) and proto.line_style != "unknown" and proto.marker_style == "unknown":
                score *= 0.75
                warnings.append("achromatic_line_style_prototype_penalizes_direct_curve")
            if getattr(curve, "confidence", 1.0) < 0.8:
                if (
                    getattr(curve, "source", "") == "guided_gray"
                    and color_similarity is not None
                    and color_similarity >= 0.85
                    and proto.rgb is not None
                    and _is_achromatic_rgb(proto.rgb)
                ):
                    warnings.append("guided_gray_low_area_confidence_not_penalized")
                else:
                    score *= max(0.25, float(curve.confidence))
                    warnings.append("low_curve_prototype_confidence")
            if proto.marker_style == "unknown":
                warnings.append("prototype_marker_unknown")
            bindings.append(
                PrototypeBinding(
                    binding_id=f"binding_{len(bindings):04d}",
                    prototype_id=proto.prototype_id,
                    legend_item_id=proto.legend_item_id,
                    target_curve_id=curve.curve_id,
                    target_type="curve",
                    score=float(score),
                    color_similarity=color_similarity,
                    line_similarity=line_similarity,
                    marker_similarity=marker_similarity,
                    confidence=float(min(1.0, score * proto.confidence)),
                    warnings=warnings,
                )
            )
        ordered_marker_instances = sorted(marker_curve_instances, key=lambda item: float(item.center_y), reverse=True)
        for instance_idx, instance in enumerate(ordered_marker_instances):
            marker_similarity = _marker_instance_similarity(proto, instance)
            ordinal_similarity = _ordinal_similarity(proto_idx, instance_idx, len(visual_prototypes), len(marker_curve_instances))
            score = 0.65 * marker_similarity + 0.35 * ordinal_similarity
            warnings = []
            if proto.marker_style == "unknown":
                warnings.append("prototype_marker_unknown")
            if len(curves) >= len(visual_prototypes) > 1:
                score *= 0.88
                warnings.append("color_covered_scene_penalizes_marker_instance")
            if len(curves) >= len(visual_prototypes) and "mixed_source_curve_ids" in getattr(instance, "warnings", []):
                score *= 0.82
                warnings.append("mixed_source_marker_instance_penalty")
            bindings.append(
                PrototypeBinding(
                    binding_id=f"binding_{len(bindings):04d}",
                    prototype_id=proto.prototype_id,
                    legend_item_id=proto.legend_item_id,
                    target_curve_id=instance.instance_id,
                    target_type="marker_instance",
                    score=float(score),
                    color_similarity=None,
                    line_similarity=None,
                    marker_similarity=float(marker_similarity),
                    confidence=float(min(1.0, score * proto.confidence)),
                    source="marker_instance_score",
                    warnings=warnings,
                )
            )
        ordered_line_instances = sorted(line_style_curve_instances, key=lambda item: float(item.center_y), reverse=True)
        for instance_idx, instance in enumerate(ordered_line_instances):
            line_similarity = _line_style_instance_similarity(proto.line_style, instance.estimated_line_style)
            ordinal_similarity = _ordinal_similarity(proto_idx, instance_idx, len(visual_prototypes), len(line_style_curve_instances))
            score = 0.80 * ordinal_similarity + 0.10 * line_similarity + 0.10 * instance.confidence
            warnings = []
            if proto.line_style == "unknown":
                warnings.append("prototype_line_style_unknown")
            if instance.estimated_line_style == "unknown":
                warnings.append("line_instance_style_unknown")
            if proto.marker_style != "unknown":
                score *= 0.80
                warnings.append("marker_prototype_penalizes_line_style_instance")
            if proto.rgb is not None and not _is_achromatic_rgb(proto.rgb):
                score *= 0.70
                warnings.append("color_prototype_penalizes_line_style_instance")
            bindings.append(
                PrototypeBinding(
                    binding_id=f"binding_{len(bindings):04d}",
                    prototype_id=proto.prototype_id,
                    legend_item_id=proto.legend_item_id,
                    target_curve_id=instance.instance_id,
                    target_type="line_style_instance",
                    score=float(score),
                    color_similarity=None,
                    line_similarity=float(line_similarity),
                    marker_similarity=None,
                    confidence=float(min(1.0, score * proto.confidence)),
                    source="line_style_instance_score",
                    warnings=warnings,
                )
            )
    bindings.sort(key=lambda item: (item.prototype_id, -item.score, item.target_curve_id))
    return bindings


def _rgb_similarity(a, b):
    if a is None or b is None:
        return None
    dist = sum((float(x) - float(y)) ** 2 for x, y in zip(a, b)) ** 0.5
    return float(max(0.0, 1.0 - dist / 441.67295593))


def _line_similarity(line_style, components):
    if not components:
        return 0.0
    line_like_count = sum(1 for component in components if component.class_label == "line_like")
    marker_like_count = sum(1 for component in components if component.class_label == "marker_like")
    if line_style == "unknown":
        return 0.5 if line_like_count else 0.25
    if line_style == "solid":
        return 1.0 if line_like_count else 0.25
    if line_style in {"dashed", "dotted"}:
        if marker_like_count > line_like_count:
            return 0.85
        return 0.65 if len(components) > 3 else 0.35
    return 0.5


def _marker_similarity(marker_style, markers):
    if not markers:
        return 0.0
    if marker_style == "unknown":
        return 0.5
    known_shapes = {marker.shape for marker in markers if marker.shape != "unknown"}
    if not known_shapes:
        return 0.35
    if marker_style in known_shapes:
        return 1.0
    if marker_style in {"single_compact", "repeated_compact"}:
        return 0.75
    return 0.25


def _marker_instance_similarity(proto, instance):
    if instance.marker_count <= 0:
        return 0.0
    base = min(1.0, instance.marker_count / 8.0)
    if proto.marker_style == "unknown":
        return 0.80 * base
    return min(1.0, 0.80 * base + 0.20)


def _line_style_instance_similarity(prototype_style, instance_style):
    if prototype_style == "unknown" or instance_style == "unknown":
        return 0.45
    if prototype_style == instance_style:
        return 1.0
    if prototype_style in {"dashed", "dotted"} and instance_style in {"dashed", "dotted"}:
        return 0.65
    if prototype_style == "solid" and instance_style in {"dashed", "dotted"}:
        return 0.20
    if instance_style == "solid" and prototype_style in {"dashed", "dotted"}:
        return 0.20
    return 0.35


def _is_achromatic_rgb(rgb, tolerance=18.0):
    if rgb is None:
        return False
    r, g, b = [float(value) for value in rgb]
    return max(abs(r - g), abs(r - b), abs(g - b)) <= tolerance


def _ordinal_similarity(proto_idx, instance_idx, prototype_count, instance_count):
    if prototype_count <= 1 or instance_count <= 1:
        return 0.5
    scale = max(prototype_count - 1, instance_count - 1, 1)
    return max(0.0, 1.0 - abs(float(proto_idx) - float(instance_idx)) / float(scale))


def _binding_summary(bindings):
    if not bindings:
        return {"binding_count": 0, "best_by_prototype": []}
    best = _best_unique_binding_by_prototype(bindings)
    return {
        "binding_count": len(bindings),
        "prototype_count": len(best),
        "mean_best_score": _mean_values([binding.score for binding in best.values()]),
        "best_by_prototype": [
            {
                "prototype_id": binding.prototype_id,
                "legend_item_id": binding.legend_item_id,
                "target_curve_id": binding.target_curve_id,
                "target_type": binding.target_type,
                "score": binding.score,
                "warnings": binding.warnings,
            }
            for binding in sorted(best.values(), key=lambda item: item.prototype_id)
        ],
    }


def _curve_bgr(curve):
    if curve is None:
        return (0, 255, 0)
    r, g, b = curve.rgb
    return (int(b), int(g), int(r))


def _merge_legend_detections(legends):
    merged = []
    for legend in sorted(legends, key=lambda item: item.confidence, reverse=True):
        if any(_bbox_iou(legend.bbox, existing.bbox) > 0.4 for existing in merged):
            continue
        merged.append(legend)
    return merged


def _bbox_iou(a, b):
    x0 = max(a.x_min, b.x_min)
    y0 = max(a.y_min, b.y_min)
    x1 = min(a.x_max, b.x_max)
    y1 = min(a.y_max, b.y_max)
    inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    if inter <= 0:
        return 0.0
    union = a.width * a.height + b.width * b.height - inter
    return inter / max(union, 1.0)


def _safe_ratio(numerator: float, denominator: float):
    if denominator <= 0:
        return None
    return float(numerator) / float(denominator)


def _point_path_length(points):
    if len(points) < 2:
        return 0.0
    total = 0.0
    for a, b in zip(points, points[1:]):
        total += ((float(a.x) - float(b.x)) ** 2 + (float(a.y) - float(b.y)) ** 2) ** 0.5
    return float(total)


def _point_x_span(points):
    if not points:
        return 0.0
    xs = [float(point.x) for point in points]
    return max(xs) - min(xs)


def _mean_values(values: Sequence[float]):
    values = [float(value) for value in values]
    if not values:
        return None
    return sum(values) / len(values)


def _curve_quality_row(curve_id, mask, path, series):
    point_count = len(path.pixel_points_ordered) if path else 0
    completed_count = path.completed_pixel_count if path else 0
    confidence_values = (path.confidence_per_point or []) if path else []
    return {
        "curve_id": curve_id,
        "mask_pixel_count": mask.pixel_count if mask else 0,
        "path_point_count": point_count,
        "path_length_px": path.path_length_px if path else 0.0,
        "path_confidence": path.confidence if path else None,
        "path_coverage_ratio": _curve_path_coverage_ratio(path) if path else None,
        "path_rebuilt": bool(path and "path_rebuilt_from_skeleton_x_projection" in path.warnings),
        "completed_point_count": completed_count,
        "completed_point_ratio": _safe_ratio(completed_count, point_count),
        "low_confidence_point_ratio": _safe_ratio(
            sum(1 for confidence in confidence_values if confidence < 0.5),
            len(confidence_values),
        ),
        "data_point_count": series.point_count if series else 0,
        "data_completed_point_count": series.completed_point_count if series else 0,
        "warnings": (mask.warnings if mask else []) + (path.warnings if path else []) + (series.warnings if series else []),
    }


def _curve_path_coverage_ratio(path):
    if path is None or path.observed_pixel_count <= 0:
        return None
    observed_points = max(0, len(path.pixel_points_ordered) - int(path.completed_pixel_count or 0))
    return _safe_ratio(observed_points, path.observed_pixel_count)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the structured Graph2Data extraction pipeline.")
    parser.add_argument("--img", required=True, help="Input image path")
    parser.add_argument("--out", default=None, help="Optional JSON output path")
    parser.add_argument("--ocr", action="store_true", help="Run OCR")
    parser.add_argument("--colors", action="store_true", help="Run curve color prototype extraction")
    parser.add_argument("--masks", action="store_true", help="Generate curve masks from color prototypes")
    parser.add_argument("--paths", action="store_true", help="Generate ordered curve paths from extracted masks")
    parser.add_argument("--map_data", action="store_true", help="Map extracted curve paths into data coordinates")
    parser.add_argument("--x_min", type=float, default=None, help="Data-space x minimum for --map_data")
    parser.add_argument("--x_max", type=float, default=None, help="Data-space x maximum for --map_data")
    parser.add_argument("--y_min", type=float, default=None, help="Data-space y minimum for --map_data")
    parser.add_argument("--y_max", type=float, default=None, help="Data-space y maximum for --map_data")
    parser.add_argument("--x_scale", choices=["linear", "log10", "inverse"], default="linear")
    parser.add_argument("--y_scale", choices=["linear", "log10", "inverse"], default="linear")
    parser.add_argument(
        "--auto_range_from_ocr",
        action="store_true",
        help="Use OCR tick semantics to infer --map_data ranges when explicit bounds are omitted",
    )
    parser.add_argument("--artifact_dir", default=None, help="Optional directory for mask/debug artifacts")
    parser.add_argument("--debug_artifacts", action="store_true", help="Write visual debug overlays to artifact_dir")
    parser.add_argument("--axis_adaptive", action="store_true", help="Use adaptive thresholding for axis detection")
    parser.add_argument("--axis_morph", action="store_true", help="Use morphology close for axis detection")
    parser.add_argument(
        "--line_filter_marker_like",
        action="store_true",
        help="Experimental: skip compact marker-like components during path tracing when longer line components exist",
    )
    args = parser.parse_args()
    run_colors = args.colors or args.masks or args.paths or args.map_data
    run_masks = args.masks or args.paths or args.map_data
    run_paths = args.paths or args.map_data
    data_range = None
    if args.map_data:
        missing = [
            name
            for name, value in (
                ("--x_min", args.x_min),
                ("--x_max", args.x_max),
                ("--y_min", args.y_min),
                ("--y_max", args.y_max),
            )
            if value is None
        ]
        provided = 4 - len(missing)
        if 0 < provided < 4:
            parser.error("--map_data requires either all explicit x/y bounds or none of them when OCR auto-range is enabled")
        if missing and not (args.ocr or args.auto_range_from_ocr):
            parser.error("--map_data requires " + ", ".join(missing) + " unless --ocr or --auto_range_from_ocr is enabled")
        if not missing:
            data_range = DataRange(args.x_min, args.x_max, args.y_min, args.y_max, args.x_scale, args.y_scale)
        elif args.auto_range_from_ocr:
            args.ocr = True

    result = GraphExtractionPipeline(
        PipelineConfig(
            run_ocr=args.ocr,
            run_colors=run_colors,
            run_masks=run_masks,
            run_paths=run_paths,
            run_mapping=args.map_data,
            data_range=data_range,
            artifact_dir=args.artifact_dir,
            write_debug_artifacts=args.debug_artifacts,
            use_adaptive_axis_threshold=args.axis_adaptive,
            use_morph_axis_close=args.axis_morph,
            line_filter_marker_like_components=args.line_filter_marker_like,
            auto_data_range_from_ticks=args.ocr or args.auto_range_from_ocr,
        )
    ).run(args.img)

    if args.out:
        write_json(args.out, result)
    else:
        import json

        from .models import to_serializable

        print(json.dumps(to_serializable(result), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
