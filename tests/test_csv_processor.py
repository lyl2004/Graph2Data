import csv
from io import StringIO
from unittest.mock import mock_open, patch

import numpy as np

from csv_processor import inspect_csv, load_points, process_pipeline, write_corrected_csv


def _default_params(path: str = "input.csv", **overrides):
    params = {
        "file_path": path,
        "input_mode": "normalized",
        "x_min": 0.0,
        "x_max": 10.0,
        "y_min": -1.0,
        "y_max": 1.0,
        "x_scale": "linear",
        "y_scale": "linear",
        "dirty_mode": "extrapolate",
        "use_corner": False,
        "corner_thresh": 0.05,
        "clean": "none",
        "clean_thresh": 3.0,
        "fit": "none",
    }
    params.update(overrides)
    return params


def test_load_wpd_wide_gbk_multiple_datasets():
    raw = (
        "总消光,,大气消光,,气溶胶消光,\n"
        "X,Y,X,Y,X,Y\n"
        "0.0,1.0,0.2,0.8,0.3,0.7\n"
        "0.5,0.5,,,0.6,0.4\n"
    ).encode("gbk")

    with patch("csv_processor._read_file_bytes", return_value=raw):
        loaded = load_points("wpd.csv")
        result = process_pipeline(_default_params("wpd.csv", input_mode="physical"))

    assert loaded["encoding"] in {"gb18030", "gbk", "cp936"}
    assert loaded["format"] == "wpd_wide"
    assert [dataset["name"] for dataset in loaded["datasets"]] == ["总消光", "大气消光", "气溶胶消光"]
    assert [dataset["point_count"] for dataset in loaded["datasets"]] == [2, 1, 2]

    assert result["series_count"] == 3
    assert [series["name"] for series in result["series_results"]] == ["总消光", "大气消光", "气溶胶消光"]
    assert np.allclose(result["series_results"][0]["x_plot"], [0.0, 0.5])
    assert np.allclose(result["series_results"][2]["y_plot"], [0.7, 0.4])


def test_process_two_column_csv_keeps_backward_top_level_result():
    raw = b"X,Y\n0.0,0.0\n0.5,1.0\n"

    with patch("csv_processor._read_file_bytes", return_value=raw):
        result = process_pipeline(_default_params("single.csv"))

    assert result["series_count"] == 1
    assert np.allclose(result["x_act"], [0.0, 5.0])
    assert np.allclose(result["y_act"], [-1.0, 1.0])
    assert np.allclose(result["series_results"][0]["x_act"], result["x_act"])


def test_log10_axis_supports_negative_exponent_range():
    raw = b"X,Y\n0.0,0.0\n0.5,0.5\n1.0,1.0\n"

    with patch("csv_processor._read_file_bytes", return_value=raw):
        result = process_pipeline(
            _default_params(
                "single.csv",
                x_min=1e-8,
                x_max=1e-3,
                x_scale="log10",
            )
        )

    assert np.allclose(result["x_act"], [1e-8, np.sqrt(1e-8 * 1e-3), 1e-3])


def test_write_corrected_csv_uses_long_table_for_multiple_datasets():
    raw = (
        "A,,B,\n"
        "X,Y,X,Y\n"
        "0.0,1.0,0.2,0.8\n"
        "0.5,0.5,0.6,0.4\n"
    ).encode("utf-8")
    with patch("csv_processor._read_file_bytes", return_value=raw):
        result = process_pipeline(_default_params("wpd.csv", input_mode="physical"))

    opened = mock_open()
    with patch("csv_processor.os.makedirs"), patch("builtins.open", opened):
        write_corrected_csv("corrected.csv", result, "X_none", "Y_none")

    handle = opened()
    written = "".join(call.args[0] for call in handle.write.call_args_list)
    rows = list(csv.DictReader(StringIO(written)))

    assert rows[0]["dataset"] == "A"
    assert rows[0]["dataset_index"] == "1"
    assert rows[0]["X_none"] == "0.0"
    assert rows[2]["dataset"] == "B"
    assert rows[2]["dataset_index"] == "2"


def test_inspect_csv_returns_lightweight_metadata():
    with patch("csv_processor._read_file_bytes", return_value=b"0.0,1.0\n"):
        info = inspect_csv("single.csv")

    assert info["datasets"] == [
        {
            "name": "dataset_1",
            "dataset_index": 0,
            "source_columns": (0, 1),
            "point_count": 1,
            "invalid_row_count": 0,
        }
    ]
