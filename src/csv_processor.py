#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
SciDataRestorer CSV data processor.

This module is intentionally UI-free. It loads WebPlotDigitizer/Automeris style
CSV files, normalizes them into one or more datasets, then applies coordinate
mapping, optional cleaning, fitting, and export helpers.
"""

from __future__ import annotations

import csv
import io
import os
import re
import warnings
from typing import Iterable, List, Optional, Sequence

import numpy as np

warnings.filterwarnings("ignore")

# Optional scientific dependencies.
try:
    from scipy.interpolate import PchipInterpolator, interp1d, splev, splrep
    from scipy.signal import savgol_filter

    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False

try:
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import ConstantKernel, RBF, WhiteKernel

    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False


ENCODING_CANDIDATES = ("utf-8-sig", "utf-8", "gb18030", "gbk", "cp936", "big5")
INPUT_MODE_NORMALIZED = "normalized"
INPUT_MODE_PHYSICAL = "physical"


def map_coords(norm_arr, vmin, vmax, scale):
    if scale == "linear":
        return vmin + norm_arr * (vmax - vmin)
    if scale == "log10":
        if vmin <= 0 or vmax <= 0:
            raise ValueError("对数轴的边界必须大于0")
        log_min, log_max = np.log10(vmin), np.log10(vmax)
        return 10 ** (log_min + norm_arr * (log_max - log_min))
    if scale == "inverse":
        if vmin == 0 or vmax == 0:
            raise ValueError("倒数轴边界不能为0")
        inv_min, inv_max = 1 / vmin, 1 / vmax
        return 1 / (inv_min + norm_arr * (inv_max - inv_min))
    raise ValueError(f"未知的坐标轴类型: {scale}")


def apply_affine_transform(points, src_pts, dst_pts):
    A = np.hstack([src_pts, np.ones((len(src_pts), 1))])
    M, _, _, _ = np.linalg.lstsq(A, dst_pts, rcond=None)
    transformed = np.hstack([points, np.ones((len(points), 1))]) @ M
    return transformed


def corner_calibration(x_norm, y_norm, tolerance_ratio=0.05):
    points = np.column_stack([x_norm, y_norm])
    min_x, max_x = np.min(x_norm), np.max(x_norm)
    min_y, max_y = np.min(y_norm), np.max(y_norm)
    bb_corners = [(min_x, min_y), (max_x, min_y), (min_x, max_y), (max_x, max_y)]
    bb_corners_std = np.array([[0, 0], [1, 0], [0, 1], [1, 1]])

    diag = np.sqrt((max_x - min_x) ** 2 + (max_y - min_y) ** 2)
    abs_tolerance = diag * tolerance_ratio

    corner_indices, actual_corners = [], []
    for bx, by in bb_corners:
        dist = np.sqrt((x_norm - bx) ** 2 + (y_norm - by) ** 2)
        idx = np.argmin(dist)
        if dist[idx] > abs_tolerance:
            return x_norm, y_norm, False, 0, np.ones(len(x_norm), dtype=bool)
        corner_indices.append(idx)
        actual_corners.append([x_norm[idx], y_norm[idx]])

    if len(set(corner_indices)) < 4:
        return x_norm, y_norm, False, 0, np.ones(len(x_norm), dtype=bool)

    transformed_all = apply_affine_transform(points, np.array(actual_corners), bb_corners_std)
    mask = np.ones(len(points), dtype=bool)
    mask[corner_indices] = False

    return transformed_all[mask, 0], transformed_all[mask, 1], True, 4, mask


def clean_mad(x, y, threshold=3.0):
    median_y = np.median(y)
    mad = np.median(np.abs(y - median_y))
    if mad == 0:
        return x, y, 0
    z_scores = 0.6745 * (y - median_y) / mad
    mask = np.abs(z_scores) <= threshold
    return x[mask], y[mask], int(np.sum(~mask))


def clean_savgol(x, y, threshold_sigma=3.0):
    if not HAS_SCIPY or len(x) < 5:
        return x, y, 0
    window = min(11, len(x) if len(x) % 2 != 0 else len(x) - 1)
    if window < 3:
        return x, y, 0
    y_smooth = savgol_filter(y, window_length=window, polyorder=2)
    residuals = np.abs(y - y_smooth)
    std_res = np.std(residuals)
    if std_res == 0:
        return x, y, 0
    mask = residuals <= threshold_sigma * std_res
    return x[mask], y[mask], int(np.sum(~mask))


def fit_data(x, y, fit_method):
    if len(x) < 2:
        raise ValueError("拟合至少需要 2 个有效点")
    if not HAS_SCIPY and fit_method in ["interp", "pchip", "bspline"]:
        raise RuntimeError("需要安装 scipy")

    x_plot = np.linspace(x.min(), x.max(), max(500, len(x) * 2))
    y_std = None

    if fit_method == "interp":
        y_plot = interp1d(x, y, kind="linear")(x_plot)
    elif fit_method == "pchip":
        y_plot = PchipInterpolator(x, y)(x_plot)
    elif fit_method == "bspline":
        tck = splrep(x, y, s=len(x) * np.var(y) * 0.1)
        y_plot = splev(x_plot, tck)
    elif fit_method == "gpr":
        if not HAS_SKLEARN:
            raise RuntimeError("需要安装 scikit-learn")
        kernel = ConstantKernel(1.0) * RBF(length_scale=1.0) + WhiteKernel(noise_level=1.0)
        gpr = GaussianProcessRegressor(kernel=kernel, n_restarts_optimizer=5, normalize_y=True)
        X_train = x.reshape(-1, 1)
        gpr.fit(X_train, y)
        y_plot, y_std = gpr.predict(x_plot.reshape(-1, 1), return_std=True)
    else:
        x_plot, y_plot = x, y

    return x_plot, y_plot, y_std


def load_points(file_path: str, encoding: Optional[str] = None) -> dict:
    """Load a CSV file and return normalized dataset dictionaries.

    Supported inputs:
    - ordinary two-column CSV, with or without one or more text header rows
    - WebPlotDigitizer wide export: label row, repeated X/Y row, then data
    - generic wide paired columns where every two columns represent one curve
    """
    rows, used_encoding = _read_csv_rows(file_path, encoding=encoding)
    datasets, input_format = _rows_to_datasets(rows)
    if not datasets:
        raise ValueError("CSV 中没有找到可解析的二维数值点")
    return {
        "file_path": file_path,
        "encoding": used_encoding,
        "format": input_format,
        "row_count": len(rows),
        "datasets": datasets,
    }


def inspect_csv(file_path: str, encoding: Optional[str] = None) -> dict:
    """Return lightweight metadata for UI preview."""
    loaded = load_points(file_path, encoding=encoding)
    return {
        "file_path": loaded["file_path"],
        "encoding": loaded["encoding"],
        "format": loaded["format"],
        "row_count": loaded["row_count"],
        "datasets": [_dataset_metadata(dataset) for dataset in loaded["datasets"]],
    }


def process_pipeline(params):
    """Process one CSV file.

    Backward compatibility: top-level x_act/y_act/x_plot/y_plot fields still
    point to the first processed dataset. Multi-dataset consumers should use
    series_results.
    """
    loaded = load_points(params["file_path"], encoding=params.get("encoding"))
    datasets = _select_datasets(loaded["datasets"], params.get("dataset_indices"))
    results = [_process_dataset(dataset, params) for dataset in datasets]
    if not results:
        raise ValueError("没有选择任何可处理的 dataset")

    first = results[0]
    output = dict(first)
    output.update(
        {
            "series_results": results,
            "series_count": len(results),
            "datasets": [_dataset_metadata(dataset) for dataset in loaded["datasets"]],
            "processed_datasets": [_series_metadata(result) for result in results],
            "encoding": loaded["encoding"],
            "input_format": loaded["format"],
            "row_count": loaded["row_count"],
            "total_removed": int(sum(result["removed"] for result in results)),
        }
    )
    return output


def write_corrected_csv(path: str, result: dict, x_header: str = "X", y_header: str = "Y") -> None:
    """Write process_pipeline output as single-curve or long-form CSV."""
    series_results = result.get("series_results") or [result]
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        if len(series_results) == 1:
            writer.writerow([x_header, y_header])
            writer.writerows(zip(series_results[0]["x_plot"], series_results[0]["y_plot"]))
            return

        writer.writerow(["dataset", "dataset_index", "point_index", x_header, y_header])
        for series in series_results:
            for point_index, (x_value, y_value) in enumerate(zip(series["x_plot"], series["y_plot"])):
                writer.writerow(
                    [
                        series["name"],
                        int(series["dataset_index"]) + 1,
                        point_index,
                        x_value,
                        y_value,
                    ]
                )


def _process_dataset(dataset: dict, params: dict) -> dict:
    x_raw = np.array(dataset["x_raw"], dtype=float)
    y_raw = np.array(dataset["y_raw"], dtype=float)
    if len(x_raw) == 0:
        raise ValueError(f"dataset {dataset['name']} 没有有效点")

    input_mode = params.get("input_mode", INPUT_MODE_NORMALIZED)
    calib_applied, corners_found = False, 0

    if input_mode == INPUT_MODE_NORMALIZED:
        x_norm, y_norm = x_raw.copy(), y_raw.copy()
        if params.get("use_corner"):
            x_norm, y_norm, calib_applied, corners_found, _ = corner_calibration(
                x_norm, y_norm, tolerance_ratio=params["corner_thresh"]
            )

        if not calib_applied:
            if params["dirty_mode"] == "clip":
                x_norm, y_norm = np.clip(x_norm, 0, 1), np.clip(y_norm, 0, 1)
            elif params["dirty_mode"] == "renorm":
                x_min, x_max = x_norm.min(), x_norm.max()
                y_min, y_max = y_norm.min(), y_norm.max()
                x_norm = (x_norm - x_min) / (x_max - x_min + 1e-10)
                y_norm = (y_norm - y_min) / (y_max - y_min + 1e-10)

        x_act = map_coords(x_norm, params["x_min"], params["x_max"], params["x_scale"])
        y_act = map_coords(y_norm, params["y_min"], params["y_max"], params["y_scale"])
    elif input_mode == INPUT_MODE_PHYSICAL:
        x_act, y_act = x_raw.copy(), y_raw.copy()
    else:
        raise ValueError(f"未知的输入坐标模式: {input_mode}")

    sort_idx = np.argsort(x_act)
    x_act, y_act = x_act[sort_idx], y_act[sort_idx]

    removed_cnt = 0
    if params["clean"] == "mad":
        x_act, y_act, removed_cnt = clean_mad(x_act, y_act, params["clean_thresh"])
    elif params["clean"] == "savgol":
        x_act, y_act, removed_cnt = clean_savgol(x_act, y_act, params["clean_thresh"])

    x_plot, y_plot, y_std = x_act, y_act, None
    if params["fit"] != "none":
        x_plot, y_plot, y_std = fit_data(x_act, y_act, params["fit"])

    return {
        "name": dataset["name"],
        "dataset_index": dataset["dataset_index"],
        "source_columns": dataset["source_columns"],
        "raw_point_count": dataset["point_count"],
        "invalid_row_count": dataset["invalid_row_count"],
        "x_raw": x_raw,
        "y_raw": y_raw,
        "x_act": x_act,
        "y_act": y_act,
        "x_plot": x_plot,
        "y_plot": y_plot,
        "y_std": y_std,
        "removed": removed_cnt,
        "calib_applied": calib_applied,
        "corners": corners_found,
    }


def _read_csv_rows(file_path: str, encoding: Optional[str] = None) -> tuple[List[List[str]], str]:
    raw = _read_file_bytes(file_path)
    encodings = (encoding,) if encoding else ENCODING_CANDIDATES
    last_error = None
    for candidate in encodings:
        if not candidate:
            continue
        try:
            text = raw.decode(candidate)
        except UnicodeDecodeError as exc:
            last_error = exc
            continue
        rows = [[cell.strip() for cell in row] for row in csv.reader(io.StringIO(text))]
        return rows, candidate
    raise UnicodeDecodeError(
        encoding or "csv",
        raw,
        getattr(last_error, "start", 0),
        getattr(last_error, "end", 1),
        "CSV 编码识别失败，请尝试另存为 UTF-8 或 GBK",
    )


def _read_file_bytes(file_path: str) -> bytes:
    with open(file_path, "rb") as f:
        return f.read()


def _rows_to_datasets(rows: Sequence[Sequence[str]]) -> tuple[List[dict], str]:
    xy_header_index = _find_xy_header_row(rows)
    if xy_header_index is not None:
        header = rows[xy_header_index]
        labels = rows[xy_header_index - 1] if xy_header_index > 0 else []
        pairs = _xy_pairs_from_header(header)
        input_format = "wpd_wide" if len(pairs) > 1 else "two_column"
        return _datasets_from_pairs(rows[xy_header_index + 1 :], pairs, labels), input_format

    max_columns = max((len(row) for row in rows), default=0)
    if max_columns >= 4:
        paired = _datasets_from_pairs(rows, [(idx, idx + 1) for idx in range(0, max_columns - 1, 2)], [])
        non_empty = [dataset for dataset in paired if dataset["point_count"] > 0]
        if len(non_empty) > 1:
            return non_empty, "paired_columns"

    dataset = _two_column_dataset(rows)
    return ([dataset] if dataset["point_count"] else []), "two_column"


def _find_xy_header_row(rows: Sequence[Sequence[str]]) -> Optional[int]:
    for idx, row in enumerate(rows[:10]):
        if len(_xy_pairs_from_header(row)) >= 1:
            return idx
    return None


def _xy_pairs_from_header(row: Sequence[str]) -> List[tuple[int, int]]:
    pairs = []
    for idx in range(0, len(row) - 1, 2):
        if _normalize_header_cell(row[idx]) == "x" and _normalize_header_cell(row[idx + 1]) == "y":
            pairs.append((idx, idx + 1))
    return pairs


def _datasets_from_pairs(rows: Sequence[Sequence[str]], pairs: Sequence[tuple[int, int]], labels: Sequence[str]) -> List[dict]:
    datasets = []
    for dataset_index, (x_col, y_col) in enumerate(pairs):
        name = _dataset_name(labels, x_col, dataset_index)
        x_values, y_values, invalid_rows = _parse_pair_rows(rows, x_col, y_col)
        if not x_values:
            continue
        datasets.append(
            {
                "name": name,
                "dataset_index": dataset_index,
                "source_columns": (x_col, y_col),
                "x_raw": np.array(x_values, dtype=float),
                "y_raw": np.array(y_values, dtype=float),
                "point_count": len(x_values),
                "invalid_row_count": invalid_rows,
            }
        )
    return datasets


def _two_column_dataset(rows: Sequence[Sequence[str]]) -> dict:
    x_values, y_values, invalid_rows = _parse_pair_rows(rows, 0, 1)
    return {
        "name": "dataset_1",
        "dataset_index": 0,
        "source_columns": (0, 1),
        "x_raw": np.array(x_values, dtype=float),
        "y_raw": np.array(y_values, dtype=float),
        "point_count": len(x_values),
        "invalid_row_count": invalid_rows,
    }


def _parse_pair_rows(rows: Sequence[Sequence[str]], x_col: int, y_col: int) -> tuple[List[float], List[float], int]:
    x_values, y_values = [], []
    invalid_rows = 0
    for row in rows:
        x_value = _parse_float(row[x_col] if x_col < len(row) else "")
        y_value = _parse_float(row[y_col] if y_col < len(row) else "")
        if x_value is None and y_value is None:
            continue
        if x_value is None or y_value is None:
            invalid_rows += 1
            continue
        x_values.append(x_value)
        y_values.append(y_value)
    return x_values, y_values, invalid_rows


def _parse_float(value: str) -> Optional[float]:
    text = str(value).strip().replace("−", "-").replace("\ufeff", "")
    if not text:
        return None
    try:
        return float(text)
    except ValueError:
        pass

    # Be conservative: only strip comma thousands separators for clear numeric forms.
    no_commas = text.replace(",", "")
    if re.fullmatch(r"[+-]?\d+(\.\d+)?([eE][+-]?\d+)?", no_commas):
        try:
            return float(no_commas)
        except ValueError:
            return None
    return None


def _normalize_header_cell(value: str) -> str:
    return str(value).strip().lower().replace("\ufeff", "")


def _dataset_name(labels: Sequence[str], x_col: int, dataset_index: int) -> str:
    candidates: Iterable[str] = []
    if x_col < len(labels):
        candidates = [labels[x_col]]
        if not str(labels[x_col]).strip() and x_col > 0:
            candidates = [labels[x_col - 1]]
    for candidate in candidates:
        cleaned = str(candidate).strip()
        if cleaned:
            return cleaned
    return f"dataset_{dataset_index + 1}"


def _select_datasets(datasets: Sequence[dict], dataset_indices: Optional[Sequence[int]]) -> List[dict]:
    if dataset_indices is None:
        return list(datasets)
    wanted = {int(idx) for idx in dataset_indices}
    selected = [dataset for dataset in datasets if int(dataset["dataset_index"]) in wanted]
    missing = sorted(wanted - {int(dataset["dataset_index"]) for dataset in selected})
    if missing:
        raise ValueError(f"选择的 dataset 不存在: {missing}")
    return selected


def _dataset_metadata(dataset: dict) -> dict:
    return {
        "name": dataset["name"],
        "dataset_index": int(dataset["dataset_index"]),
        "source_columns": tuple(int(value) for value in dataset["source_columns"]),
        "point_count": int(dataset["point_count"]),
        "invalid_row_count": int(dataset["invalid_row_count"]),
    }


def _series_metadata(series: dict) -> dict:
    return {
        "name": series["name"],
        "dataset_index": int(series["dataset_index"]),
        "raw_point_count": int(series["raw_point_count"]),
        "processed_point_count": int(len(series["x_act"])),
        "export_point_count": int(len(series["x_plot"])),
        "removed": int(series["removed"]),
        "calib_applied": bool(series["calib_applied"]),
    }
