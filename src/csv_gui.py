#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import tempfile

import numpy as np
import plotly.graph_objects as go
from nicegui import app, run, ui

from csv_processor import inspect_csv, process_pipeline, write_corrected_csv


SCALE_OPT = {"线性": "linear", "对数 (log10)": "log10", "倒数": "inverse"}
DIRTY_OPT = {"允许外推": "extrapolate", "裁剪至边界": "clip", "重新归一化": "renorm"}
CLEAN_OPT = {"不剔除": "none", "MAD": "mad", "Savitzky-Golay": "savgol"}
FIT_OPT = {"不拟合": "none", "线性插值": "interp", "PCHIP保形": "pchip", "B-样条平滑": "bspline", "高斯过程回归": "gpr"}
INPUT_MODE_OPT = {"归一化坐标": "normalized", "已是物理坐标": "physical"}


class AppState:
    """Per-session UI state."""

    def __init__(self):
        self.file_path = None
        self.file_name = "未命名.csv"
        self.out_path = None
        self.has_result = False
        self.is_processing = False

        self.csv_info = None
        self.file_summary = "尚未加载 CSV"
        self.dataset_choice = "全部"

        self.input_mode = "归一化坐标"
        self.x_min, self.x_max = 0.0, 100.0
        self.y_min, self.y_max = 0.0, 100.0
        self.x_scale, self.y_scale = "线性", "线性"
        self.dirty_mode = "允许外推"

        self.use_corner = False
        self.corner_thresh = 0.05

        self.clean_method = "不剔除"
        self.clean_thresh = 3.0
        self.fit_method = "不拟合"

        self.save_dir = os.path.expanduser("~/Downloads")
        self.line_id = ""


@ui.page("/")
def main_page():
    state = AppState()

    with ui.header(elevated=True).classes("items-center justify-between px-4"):
        ui.label("📈 SciDataRestorer Pro").classes("text-h5 font-bold text-white")
        with ui.row():
            ui.button("▶ 运行处理", icon="play_arrow", on_click=lambda: execute_pipeline(state)).props("color=primary")

    with ui.splitter(value=35).classes("w-full h-full") as splitter:
        with splitter.before:
            with ui.column().classes("p-4 gap-3 w-full"):
                upload = ui.upload(label="选择原始 CSV 数据", auto_upload=True, on_upload=lambda e: handle_upload(e, state))
                upload.props("accept=.csv").classes("w-full")

                ui.label().bind_text_from(state, "file_summary").classes("text-xs text-gray-600")
                dataset_select = ui.select(["全部"], label="Dataset 处理范围").bind_value(state, "dataset_choice")
                dataset_select.classes("w-full").props("dense")

                with ui.expansion("📐 坐标与映射设置", icon="straighten").classes("w-full border rounded-lg bg-gray-50").props(
                    "default-opened"
                ):
                    ui.select(list(INPUT_MODE_OPT.keys()), label="CSV 输入坐标").bind_value(state, "input_mode").classes(
                        "w-full"
                    ).props("dense")

                    with ui.grid(columns=2).classes("w-full gap-2 mt-2"):
                        ui.number("X Min", format="%.12g").bind_value(state, "x_min").props("dense outlined step=any")
                        ui.number("X Max", format="%.12g").bind_value(state, "x_max").props("dense outlined step=any")
                        ui.number("Y Min", format="%.12g").bind_value(state, "y_min").props("dense outlined step=any")
                        ui.number("Y Max", format="%.12g").bind_value(state, "y_max").props("dense outlined step=any")

                    ui.select(list(SCALE_OPT.keys()), label="X 轴尺度").bind_value(state, "x_scale").classes(
                        "w-full mt-2"
                    ).props("dense")
                    ui.select(list(SCALE_OPT.keys()), label="Y 轴尺度").bind_value(state, "y_scale").classes(
                        "w-full"
                    ).props("dense")
                    ui.select(list(DIRTY_OPT.keys()), label="归一化越界处理").bind_value(state, "dirty_mode").classes(
                        "w-full"
                    ).props("dense")

                with ui.expansion("🎯 角点仿射校正", icon="crop").classes("w-full border rounded-lg bg-gray-50"):
                    ui.checkbox("启用四角自适应提取", value=state.use_corner).bind_value(state, "use_corner")
                    corner_slider = ui.slider(min=0.01, max=0.2, step=0.01).bind_value(state, "corner_thresh")
                    corner_slider.bind_enabled_from(state, "use_corner")
                    ui.label().bind_text_from(
                        state, "corner_thresh", backward=lambda v: f"边缘容差: {v:.2f}"
                    ).classes("text-xs text-gray-500")

                with ui.expansion("✨ 清洗与拟合", icon="auto_fix_high").classes("w-full border rounded-lg bg-gray-50"):
                    ui.select(list(CLEAN_OPT.keys()), label="离群点剔除").bind_value(state, "clean_method").classes(
                        "w-full"
                    ).props("dense")
                    clean_slider = ui.slider(min=1.0, max=10.0, step=0.1).bind_value(state, "clean_thresh")
                    clean_slider.bind_enabled_from(state, "clean_method", backward=lambda v: v != "不剔除")
                    ui.label().bind_text_from(
                        state, "clean_thresh", backward=lambda v: f"剔除强度(Sigma/MAD): {v:.1f}"
                    ).classes("text-xs text-gray-500")

                    ui.select(list(FIT_OPT.keys()), label="曲线数学拟合").bind_value(state, "fit_method").classes(
                        "w-full mt-2"
                    ).props("dense")

                with ui.expansion("💾 输出与保存", icon="save").classes("w-full border rounded-lg bg-gray-50"):
                    ui.input("输出目录").bind_value(state, "save_dir").classes("w-full").props("dense")
                    ui.input("文件后缀标识").bind_value(state, "line_id").classes("w-full").props("dense")

                    download_btn = ui.button("⬇️ 下载当前结果", icon="download", on_click=lambda: ui.download(state.out_path))
                    download_btn.classes("w-full mt-2 text-white").props("color=secondary")
                    download_btn.bind_visibility_from(state, "has_result")

        with splitter.after:
            chart = ui.plotly(go.Figure()).classes("w-full h-full p-2")

            with ui.element("div").classes(
                "absolute inset-0 flex items-center justify-center bg-white/70 z-50"
            ).bind_visibility_from(state, "is_processing", value=True):
                ui.spinner("dots", size="xl", color="primary")

    async def handle_upload(e, s: AppState):
        with tempfile.NamedTemporaryFile(delete=False, suffix=".csv") as tmp:
            tmp.write(await e.file.read())
            s.file_path = tmp.name

        s.file_name = getattr(e, "name", getattr(e, "filename", "uploaded.csv"))

        try:
            info = await run.io_bound(inspect_csv, s.file_path)
            s.csv_info = info
            options = ["全部"] + [
                _dataset_option(dataset)
                for dataset in info["datasets"]
            ]
            dataset_select.options = options
            dataset_select.update()
            s.dataset_choice = "全部"
            s.file_summary = _file_summary(info)
            ui.notify(f"文件已加载: {s.file_name}", type="positive")
        except Exception as ex:
            s.csv_info = None
            s.file_summary = f"CSV 解析失败: {ex}"
            ui.notify(f"CSV 解析失败: {ex}", type="negative", position="top")

    async def execute_pipeline(s: AppState):
        if not s.file_path:
            ui.notify("请先上传原始 CSV 文件！", type="warning", position="top")
            return

        s.is_processing = True
        try:
            params = {
                "file_path": s.file_path,
                "dataset_indices": _selected_dataset_indices(s),
                "input_mode": INPUT_MODE_OPT[s.input_mode],
                "x_min": s.x_min,
                "x_max": s.x_max,
                "y_min": s.y_min,
                "y_max": s.y_max,
                "x_scale": SCALE_OPT[s.x_scale],
                "y_scale": SCALE_OPT[s.y_scale],
                "dirty_mode": DIRTY_OPT[s.dirty_mode],
                "use_corner": s.use_corner,
                "corner_thresh": s.corner_thresh,
                "clean": CLEAN_OPT[s.clean_method],
                "clean_thresh": s.clean_thresh,
                "fit": FIT_OPT[s.fit_method],
            }

            res = await run.io_bound(process_pipeline, params)

            base_name = os.path.splitext(s.file_name)[0]
            suffix = f"_{s.line_id}" if s.line_id else ""
            s.out_path = os.path.join(s.save_dir, f"{base_name}_corrected{suffix}.csv")
            write_corrected_csv(s.out_path, res, f"X_{FIT_OPT[s.fit_method]}", f"Y_{FIT_OPT[s.fit_method]}")

            fig = _result_figure(res, s)
            chart.update_figure(fig)
            s.has_result = True

            ui.notify(
                f"处理完成：{res['series_count']} 个 dataset，已保存至 {s.out_path}",
                type="positive",
                position="bottom-right",
            )
        except Exception as ex:
            ui.notify(f"算法执行出错: {ex}", type="negative", position="top")
        finally:
            s.is_processing = False


def _dataset_option(dataset: dict) -> str:
    return f"{int(dataset['dataset_index']) + 1}: {dataset['name']} ({dataset['point_count']} 点)"


def _file_summary(info: dict) -> str:
    names = ", ".join(dataset["name"] for dataset in info["datasets"])
    return f"编码: {info['encoding']} | 格式: {info['format']} | dataset: {names}"


def _selected_dataset_indices(state: AppState):
    if state.dataset_choice == "全部":
        return None
    try:
        return [int(str(state.dataset_choice).split(":", 1)[0]) - 1]
    except (TypeError, ValueError):
        return None


def _result_figure(res: dict, state: AppState):
    fig = go.Figure()
    fit_name = state.fit_method

    for series in res.get("series_results", [res]):
        label = series["name"]
        fig.add_trace(
            go.Scatter(
                x=series["x_act"],
                y=series["y_act"],
                mode="markers",
                name=f"{label} 有效点",
                marker=dict(size=5, opacity=0.65),
            )
        )
        if state.fit_method != "不拟合":
            fig.add_trace(
                go.Scatter(
                    x=series["x_plot"],
                    y=series["y_plot"],
                    mode="lines",
                    name=f"{label} {fit_name}",
                    line=dict(width=2),
                )
            )
            if series.get("y_std") is not None:
                fig.add_trace(
                    go.Scatter(
                        x=np.concatenate([series["x_plot"], series["x_plot"][::-1]]),
                        y=np.concatenate(
                            [
                                series["y_plot"] - 1.96 * series["y_std"],
                                (series["y_plot"] + 1.96 * series["y_std"])[::-1],
                            ]
                        ),
                        fill="toself",
                        fillcolor="rgba(0,0,255,0.12)",
                        line=dict(color="rgba(255,255,255,0)"),
                        name=f"{label} 95% 置信",
                    )
                )

    title = (
        f"数据校正分析 | dataset: {res['series_count']} | "
        f"剔除: {res['total_removed']} 点 | 输入: {state.input_mode}"
    )
    if state.use_corner:
        applied_count = sum(1 for series in res.get("series_results", []) if series.get("calib_applied"))
        title += f" | 四角校正: {applied_count}/{res['series_count']}"

    fig.update_layout(title=title, template="plotly_white", hovermode="x unified", margin=dict(l=40, r=20, t=60, b=40))
    if state.x_scale == "对数 (log10)":
        fig.update_xaxes(type="log")
    if state.y_scale == "对数 (log10)":
        fig.update_yaxes(type="log")
    return fig


if __name__ in {"__main__", "__mp_main__"}:
    ui.run(title="SciDataRestorer", favicon="📈", reload=False, dark=False)
