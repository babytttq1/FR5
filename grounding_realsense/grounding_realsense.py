import json
import os
import subprocess
import sys
import tkinter as tk
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import monotonic
from tkinter import messagebox, ttk

import numpy as np
from PIL import Image, ImageDraw, ImageOps, ImageTk

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "grounding_demo"), str(ROOT / "realsense_preview")]
from grounding_demo import Detector, draw_boxes
from realsense_preview import make_config, rs


DETECTION_INTERVAL = 0.45
NO_COORDINATES = "X  —      Y  —      Z  —"
CALIBRATION = ROOT / "camera_calibration" / "calibration.json"


def base_coordinates(camera_mm):
    payload = json.loads(CALIBRATION.read_text(encoding="utf-8"))
    result = payload.get("result")
    if not result:
        raise ValueError("请在标定工具中计算并保存转换。")
    rotation = np.asarray(result["rotation"], dtype=float)
    translation = np.asarray(result["translation_mm"], dtype=float)
    if rotation.shape != (3, 3) or translation.shape != (3,):
        raise ValueError("标定矩阵尺寸有误，请重新计算转换。")
    if not np.isfinite(rotation).all() or not np.isfinite(translation).all():
        raise ValueError("标定结果包含无效数字。")
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5) or not np.isclose(np.linalg.det(rotation), 1, atol=1e-5):
        raise ValueError("标定旋转矩阵有误，请重新计算转换。")
    return rotation @ camera_mm + translation


def hover_pose(target_mm, orientation_deg, clearance_mm):
    target = np.asarray(target_mm, dtype=float)
    orientation = np.asarray(orientation_deg, dtype=float)
    if target.shape != (3,) or orientation.shape != (3,):
        raise ValueError("请填写三个姿态角 RX、RY、RZ。")
    if not np.isfinite(target).all() or not np.isfinite(orientation).all():
        raise ValueError("坐标和姿态角应为有限数字。")
    clearance = float(clearance_mm)
    if not np.isfinite(clearance) or clearance <= 0:
        raise ValueError("悬停高度应为大于零的毫米数。")
    position = target + [0, 0, clearance]
    return [*position.tolist(), *orientation.tolist()]


def surface_point(box, depth, scale, intrinsics):
    """Return a supported surface pixel and its position in camera coordinates."""
    height, width = depth.shape
    left, top, right, bottom = box
    x = round((left + right) / 2)
    y = round((top + bottom) / 2)
    if not (0 <= x < width and 0 <= y < height):
        raise ValueError("检测框中心超出深度画面。")
    radius = min(12, int(min(right - left, bottom - top) / 6))
    if radius < 2:
        raise ValueError("检测框太小，无法在框内取稳定深度。")
    x0, y0 = max(0, x - radius), max(0, y - radius)
    patch = depth[y0:min(height, y + radius + 1), x0:min(width, x + radius + 1)]
    rows, cols = np.nonzero(patch)
    if len(rows) < max(5, patch.size // 3):
        raise ValueError("框中心附近的有效深度像素太少。")
    distances = patch[rows, cols] * scale
    low, high = np.percentile(distances, [25, 75])
    if high - low > 0.05:
        raise ValueError("框中心附近读到了差异较大的深度。")
    # Keep a real measured pixel near the median range and the center of the box.
    near_median = np.abs(distances - np.median(distances)) <= 0.01
    rows, cols, distances = rows[near_median], cols[near_median], distances[near_median]
    if not len(rows):
        raise ValueError("框中心附近没有一致的深度读数。")
    index = np.argmin((cols + x0 - x) ** 2 + (rows + y0 - y) ** 2)
    pixel = (int(cols[index] + x0), int(rows[index] + y0))
    xyz = rs.rs2_deproject_pixel_to_point(intrinsics, list(pixel), float(distances[index]))
    return pixel, xyz


class LiveVision:
    def __init__(self, root, pipeline):
        self.root = root
        self.pipeline = pipeline
        self.align = rs.align(rs.stream.color)
        self.executor = ThreadPoolExecutor(max_workers=1)
        self.detector = None
        self.pending = None
        self.prompt = ""
        self.request_version = 0
        self.next_detection = 0
        self.last_frame = monotonic()
        self.result_time = None
        self.result_message = ""
        self.last_camera_xyz = None
        self.hover_process = None
        self.photos = [None, None]
        self.live_bounds = None
        self.region = None
        self.drag_start = None
        self.drag_region = None

        root.title("Grounding DINO × RealSense")
        root.geometry("1120x620")
        root.minsize(680, 360)
        panel = ttk.Frame(root, padding=12)
        panel.pack(fill="both", expand=True)
        bar = ttk.Frame(panel)
        bar.pack(fill="x")
        ttk.Label(bar, text="要找的物体（英文）").pack(side="left")
        self.target = tk.StringVar(value="a soda can")
        entry = ttk.Entry(bar, textvariable=self.target)
        entry.pack(side="left", fill="x", expand=True, padx=8)
        entry.bind("<Return>", lambda _event: self.apply_target())
        ttk.Button(bar, text="识别此目标", command=self.apply_target).pack(side="left")
        ttk.Button(bar, text="恢复全画面", command=lambda: self.set_region(None)).pack(side="left", padx=(6, 0))
        ttk.Button(bar, text="暂停", command=self.pause).pack(side="left", padx=(6, 0))
        readout = ttk.Frame(panel)
        readout.pack(fill="x", pady=(10, 0))
        ttk.Label(readout, text="相机坐标（毫米）").pack(side="left")
        self.xyz_readout = tk.StringVar(value=NO_COORDINATES)
        ttk.Label(readout, textvariable=self.xyz_readout, font=("Segoe UI", 16, "bold")).pack(side="left", padx=12)
        base_readout = ttk.Frame(panel)
        base_readout.pack(fill="x", pady=(4, 0))
        ttk.Label(base_readout, text="FR5 基座坐标（毫米）").pack(side="left")
        self.base_readout = tk.StringVar(value=NO_COORDINATES)
        ttk.Label(base_readout, textvariable=self.base_readout, font=("Segoe UI", 16, "bold")).pack(side="left", padx=12)
        ttk.Button(base_readout, text="冻结目标并预览悬停", command=self.preview_hover).pack(side="right")
        self.status = tk.StringVar(value="相机已开启。把物体放进画面，再点「识别此目标」。")
        ttk.Label(panel, textvariable=self.status, wraplength=630).pack(anchor="w", pady=8)
        images = ttk.Frame(panel)
        images.pack(fill="both", expand=True)
        images.columnconfigure((0, 1), weight=1, uniform="image")
        images.rowconfigure(1, weight=1)
        self.canvases = []
        for index, title in enumerate(("实时画面 · 拖动鼠标框选识别区域", "最近一次识别使用的画面")):
            ttk.Label(images, text=title).grid(row=0, column=index, sticky="w", padx=4)
            canvas = tk.Canvas(images, background="#172028", highlightthickness=0)
            canvas.grid(row=1, column=index, sticky="nsew", padx=4)
            self.canvases.append(canvas)
        self.canvases[0].bind("<ButtonPress-1>", self.start_selection)
        self.canvases[0].bind("<B1-Motion>", self.move_selection)
        self.canvases[0].bind("<ButtonRelease-1>", self.finish_selection)
        root.after(10, self.tick)

    def clear_result(self):
        self.result_time = None
        self.last_camera_xyz = None
        self.xyz_readout.set(NO_COORDINATES)
        self.base_readout.set(NO_COORDINATES)
        self.canvases[1].delete("all")
        self.photos[1] = None

    def preview_hover(self):
        if self.last_camera_xyz is None or self.result_time is None or monotonic() - self.result_time > 2:
            self.status.set("请先识别目标，等相机和基座坐标出现后再预览。")
            return
        try:
            calibration_snapshot = CALIBRATION.read_bytes()
            target = base_coordinates(self.last_camera_xyz)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            self.status.set(f"悬停预览暂不可用。{exc}")
            return
        popup = tk.Toplevel(self.root)
        popup.title("法兰中心悬停位姿预览")
        panel = ttk.Frame(popup, padding=15)
        panel.pack(fill="both", expand=True)
        xyz = "  ".join(f"{axis} {value:.1f}" for axis, value in zip("XYZ", target))
        ttk.Label(panel, text=f"冻结的表面采样点（基座坐标，毫米）\n{xyz}").pack(anchor="w", pady=(0, 12))
        ttk.Label(panel, text="沿基座 +Z 增加的悬停高度（毫米）").pack(anchor="w")
        clearance = tk.StringVar(value="100")
        ttk.Entry(panel, textvariable=clearance).pack(fill="x", pady=(3, 10))
        ttk.Label(panel, text="示教器上的法兰 RX、RY、RZ（度，逗号分隔）").pack(anchor="w")
        orientation = tk.StringVar()
        ttk.Entry(panel, textvariable=orientation, width=52).pack(fill="x", pady=(3, 10))
        output = tk.StringVar(value="填写姿态角后，点「计算悬停位姿」。")
        def invalidate(*_args):
            output.set("填写姿态角后，点「计算悬停位姿」。")
            execute_button.state(["disabled"])
        clearance.trace_add("write", invalidate)
        orientation.trace_add("write", invalidate)
        def calculate():
            try:
                angles = orientation.get().replace("，", ",").split(",")
                pose = hover_pose(target, [float(value.strip()) for value in angles], clearance.get())
            except (ValueError, TypeError) as exc:
                output.set(f"请检查输入。{exc}")
                return
            position = "  ".join(f"{axis} {value:.1f}" for axis, value in zip("XYZ", pose[:3]))
            rotation = "  ".join(f"{axis} {value:.2f}" for axis, value in zip(("RX", "RY", "RZ"), pose[3:]))
            output.set(f"悬停位姿（毫米、度）\n{position}\n{rotation}")
            execute_button.state(["!disabled"])
        def execute():
            if self.hover_process is not None and self.hover_process.poll() is None:
                output.set("已有悬停执行窗口，请先完成或关闭该窗口。")
                return
            try:
                if CALIBRATION.read_bytes() != calibration_snapshot:
                    raise ValueError("标定结果已变化，请关闭预览并重新冻结目标。")
                angles = [float(value.strip()) for value in orientation.get().replace("，", ",").split(",")]
                hover_pose(target, angles, clearance.get())
                python = Path(os.environ.get("FR5_POINT_PYTHON") or ROOT / ".venv" / "Scripts" / "python.exe")
                runner = Path(__file__).resolve().with_name("fr5_hover_execute.py")
                if not python.is_file() or not runner.is_file():
                    raise ValueError("找不到 FR5 Python 3.11 或悬停执行脚本。")
                command = [
                    str(python), "-X", "utf8", "-B", str(runner),
                    "--surface", *[str(value) for value in target],
                    "--angles", *[str(value) for value in angles],
                    "--clearance", clearance.get(),
                ]
                self.hover_process = subprocess.Popen(command, creationflags=subprocess.CREATE_NEW_CONSOLE)
            except (OSError, ValueError, KeyError) as exc:
                output.set(f"执行窗口启动失败。{exc}")
                return
            output.set("已打开执行窗口。核对起点到目标的直线路径，按窗口提示输入 RUN。")
        ttk.Button(panel, text="计算悬停位姿", command=calculate).pack(fill="x", pady=(0, 10))
        execute_button = ttk.Button(panel, text="执行悬停（速度 5%）", command=execute, state="disabled")
        execute_button.pack(fill="x", pady=(0, 10))
        ttk.Label(panel, textvariable=output, wraplength=420, justify="left").pack(anchor="w")

    def apply_target(self):
        prompt = self.target.get().strip()
        if not prompt:
            self.status.set("请输入英文物体名称。")
            return
        self.prompt = prompt
        self.request_version += 1
        self.next_detection = 0
        self.clear_result()
        self.status.set("正在加载模型并识别…" if self.detector is None else "正在识别…")

    def pause(self):
        self.prompt = ""
        self.request_version += 1
        self.clear_result()
        self.status.set("已暂停识别。")

    def show_image(self, index, image):
        canvas = self.canvases[index]
        width, height = canvas.winfo_width(), canvas.winfo_height()
        if width < 2 or height < 2:
            return
        display = ImageOps.contain(image, (width, height))
        left = (width - display.width) // 2
        top = (height - display.height) // 2
        self.photos[index] = ImageTk.PhotoImage(display)
        canvas.delete("all")
        canvas.create_image(left, top, image=self.photos[index], anchor="nw")
        if index == 0:
            self.live_bounds = (left, top, display.width, display.height, image.width, image.height)
            self.show_selection()

    def image_point(self, event):
        left, top, shown_width, shown_height, width, height = self.live_bounds
        x = round((event.x - left) * width / shown_width)
        y = round((event.y - top) * height / shown_height)
        return min(width, max(0, x)), min(height, max(0, y))

    def start_selection(self, event):
        if self.live_bounds is None:
            return
        left, top, width, height, _, _ = self.live_bounds
        if left <= event.x < left + width and top <= event.y < top + height:
            self.drag_start = self.image_point(event)

    def move_selection(self, event):
        if self.drag_start is None:
            return
        x, y = self.image_point(event)
        start_x, start_y = self.drag_start
        self.drag_region = (min(x, start_x), min(y, start_y), max(x, start_x), max(y, start_y))
        self.show_selection()

    def finish_selection(self, event):
        if self.drag_start is None:
            return
        self.move_selection(event)
        region = self.drag_region
        self.drag_start = self.drag_region = None
        if region[2] - region[0] >= 32 and region[3] - region[1] >= 32:
            self.set_region(region)
        else:
            self.show_selection()

    def set_region(self, region):
        self.region = region
        self.request_version += 1
        self.next_detection = 0
        self.clear_result()
        self.show_selection()
        mode = "已框选识别区域。" if region else "已恢复全画面识别。"
        self.status.set(mode + (" 正在识别…" if self.prompt else " 点「识别此目标」开始。"))

    def show_selection(self):
        canvas = self.canvases[0]
        canvas.delete("selection")
        region = self.drag_region or self.region
        if region is None or self.live_bounds is None:
            return
        left, top, shown_width, shown_height, width, height = self.live_bounds
        x1, y1, x2, y2 = region
        canvas.create_rectangle(
            left + x1 * shown_width / width, top + y1 * shown_height / height,
            left + x2 * shown_width / width, top + y2 * shown_height / height,
            outline="#5cddff", dash=(5, 3), width=2, tags="selection",
        )

    def infer(self, image, depth, scale, intrinsics, prompt, region):
        if self.detector is None:
            self.detector = Detector()
        search_image = image.crop(region) if region else image
        detections, _ = self.detector.detect(search_image, prompt)
        if not detections:
            return image, f"本帧未找到 {prompt}。", None
        box, score, label = max(detections, key=lambda item: item[1])
        if region:
            x1, y1, x2, y2 = region
            left, top, right, bottom = box
            box = (
                min(x2, max(x1, x1 + left)), min(y2, max(y1, y1 + top)),
                min(x2, max(x1, x1 + right)), min(y2, max(y1, y1 + bottom)),
            )
        annotated = draw_boxes(image, [(box, score, label)])
        summary = f"{label} · 匹配分 {score:.0%}"
        try:
            (u, v), xyz = surface_point(box, depth, scale, intrinsics)
        except ValueError as exc:
            return annotated, f"{summary} · {exc}", None
        ImageDraw.Draw(annotated).ellipse((u - 5, v - 5, u + 5, v + 5), fill="#ffe057")
        return annotated, summary, tuple(value * 1000 for value in xyz)

    def update_result(self, now):
        if self.pending is not None:
            request_version, captured, future = self.pending
            if future.done():
                self.pending = None
                try:
                    image, message, xyz = future.result()
                except Exception as exc:
                    if self.request_version == request_version:
                        self.pause()
                        self.status.set(f"识别出错。{exc}")
                    return
                if self.request_version == request_version:
                    self.show_image(1, image)
                    self.last_camera_xyz = xyz
                    self.base_readout.set(NO_COORDINATES)
                    if xyz is None:
                        self.xyz_readout.set(NO_COORDINATES)
                    else:
                        x, y, z = xyz
                        self.xyz_readout.set(f"X  {x:.0f}      Y  {y:.0f}      Z  {z:.0f}")
                        try:
                            bx, by, bz = base_coordinates(xyz)
                            self.base_readout.set(f"X  {bx:.1f}      Y  {by:.1f}      Z  {bz:.1f}")
                        except (OSError, ValueError, KeyError, TypeError) as exc:
                            message += f" · 基座转换暂不可用。{exc}"
                    self.result_time = captured
                    self.result_message = message
        if self.result_time is not None:
            age = now - self.result_time
            if age > 2:
                self.clear_result()
                self.status.set("识别结果已超过 2 秒，正在等待新结果。")
            else:
                self.status.set(f"{self.result_message}  ·  画面距今 {age:.1f} 秒")

    def tick(self):
        now = monotonic()
        self.update_result(now)
        try:
            self.capture(now)
        except RuntimeError as exc:
            self.pause()
            self.status.set(f"相机读取中断。{exc}")
            return
        self.root.after(40, self.tick)

    def capture(self, now):
        frames = self.pipeline.poll_for_frames()
        if not frames:
            if now - self.last_frame > 3:
                raise RuntimeError("连续 3 秒没有收到画面。")
            return
        color = frames.get_color_frame()
        if not color:
            return
        self.last_frame = now
        image = Image.fromarray(np.asanyarray(color.get_data())[:, :, ::-1])
        self.show_image(0, image)

        if not self.prompt or self.pending is not None or now < self.next_detection:
            return
        aligned = self.align.process(frames)
        depth = aligned.get_depth_frame()
        if not depth:
            self.clear_result()
            self.status.set("已收到彩色画面，正在等待对齐的深度帧。")
            return
        samples = np.asanyarray(depth.get_data()).copy()
        intrinsics = depth.profile.as_video_stream_profile().intrinsics
        future = self.executor.submit(
            self.infer, image, samples, depth.get_units(), intrinsics, self.prompt, self.region
        )
        self.pending = (self.request_version, now, future)
        self.next_detection = now + DETECTION_INTERVAL


def main():
    root = tk.Tk()
    root.withdraw()
    pipeline = rs.pipeline()
    try:
        pipeline.start(make_config())
    except RuntimeError as exc:
        messagebox.showerror("D435i 启动失败", f"请确认 D435i 已接好，并关闭 RealSense Viewer 或深度预览。\n\n{exc}")
        root.destroy()
        return 1
    app = None
    try:
        app = LiveVision(root, pipeline)
        root.deiconify()
        root.mainloop()
    finally:
        if app is not None:
            app.executor.shutdown(wait=False, cancel_futures=True)
        pipeline.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
