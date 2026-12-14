import json
import re
import sys
import tkinter as tk
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import monotonic
from tkinter import messagebox, ttk

import numpy as np
from PIL import Image, ImageTk

FOLDER = Path(__file__).resolve().parent
DATA = FOLDER / "calibration.json"
sys.path.insert(0, str(FOLDER.parent / "realsense_preview"))
from realsense_preview import HEIGHT, WIDTH, make_config, rs


def coordinates(text):
    values = re.split(r"[\s,，]+", text.strip())
    if len(values) != 3:
        raise ValueError("请输入三个数，单位为毫米。例如 320, 150, 220。")
    xyz = np.asarray([float(value) for value in values])
    if not np.isfinite(xyz).all():
        raise ValueError("坐标必须是有限数字。")
    return xyz.tolist()


def fit_transform(records):
    fit = [record for record in records if record["role"] == "fit"]
    if len(fit) < 3:
        raise ValueError("至少需要三组不共线的标定点，建议采六组或更多。")
    camera = np.array([record["camera_mm"] for record in fit])
    base = np.array([record["base_mm"] for record in fit])
    ca, cb = camera.mean(axis=0), base.mean(axis=0)
    a, b = camera - ca, base - cb
    for group in (a, b):
        sizes = np.linalg.svd(group, compute_uv=False)
        if sizes[1] <= max(1e-6, sizes[0] * 0.001):
            raise ValueError("标定点过于集中或接近一条线，请把点分散在工作区。")
    u, _, vt = np.linalg.svd(a.T @ b)
    sign = -1 if np.linalg.det(vt.T @ u.T) < 0 else 1
    rotation = vt.T @ np.diag([1, 1, sign]) @ u.T
    translation = cb - rotation @ ca

    errors = {"fit": [], "check": []}
    for index, record in enumerate(records, start=1):
        predicted = rotation @ record["camera_mm"] + translation
        error = np.linalg.norm(predicted - record["base_mm"])
        errors[record["role"]].append({"point": index, "error_mm": float(error)})
    return {
        "formula": "base_mm = rotation @ camera_mm + translation_mm",
        "rotation": rotation.tolist(),
        "translation_mm": translation.tolist(),
        "fit_rms_mm": float(np.sqrt(np.mean([row["error_mm"] ** 2 for row in errors["fit"]]))),
        "validation_errors": errors["check"],
    }


def camera_point(depth, intrinsics, scale, x, y):
    height, width = depth.shape
    patch = depth[max(0, y - 2):min(height, y + 3), max(0, x - 2):min(width, x + 3)]
    valid = patch[patch > 0]
    if len(valid) < max(3, patch.size // 2):
        raise ValueError("这个点附近有效深度不足，请点十字中心或稍微调整光照。")
    z = float(np.median(valid) * scale)
    point = rs.rs2_deproject_pixel_to_point(intrinsics, [x, y], z)
    return [float(value * 1000.0) for value in point]


class Calibration:
    def __init__(self, root):
        self.root = root
        self.pipeline = None
        self.align = None
        self.frame = None
        self.frame_time = 0
        self.photo = None
        self.marker = None
        self.disk_text = DATA.read_text(encoding="utf-8") if DATA.exists() else None
        self.records = json.loads(self.disk_text)["pairs"] if self.disk_text else []

        root.title("D435i 到 FR5 基座标定")
        panel = ttk.Frame(root, padding=12)
        panel.pack(fill="both", expand=True)
        left = ttk.Frame(panel)
        left.pack(side="left", anchor="n")
        ttk.Button(left, text="打开 D435i 相机", command=self.connect).pack(anchor="w", pady=(0, 6))
        self.canvas = tk.Canvas(left, width=WIDTH, height=HEIGHT, bg="#202a30", highlightthickness=0)
        self.canvas.pack()
        self.canvas.bind("<Button-1>", self.pick)
        ttk.Label(left, text="已保存的点（坐标单位为毫米）").pack(anchor="w", pady=(10, 4))
        table = ttk.Frame(left)
        table.pack(fill="x")
        self.point_list = ttk.Treeview(
            table, columns=("number", "role", "camera", "base"),
            show="headings", height=4, selectmode="browse",
        )
        for name, title, width in (
            ("number", "序号", 40), ("role", "类型", 80),
            ("camera", "相机 XYZ", 245), ("base", "FR5 基座 XYZ", 245),
        ):
            self.point_list.heading(name, text=title)
            self.point_list.column(name, width=width, minwidth=width, stretch=False)
        self.point_list.pack(side="left", fill="x", expand=True)
        scrollbar = ttk.Scrollbar(table, orient="vertical", command=self.point_list.yview)
        scrollbar.pack(side="right", fill="y")
        self.point_list.configure(yscrollcommand=scrollbar.set)
        deletion = ttk.Frame(left)
        deletion.pack(fill="x", pady=(6, 0))
        ttk.Button(deletion, text="删除选中点", command=self.delete_selected).pack(side="left")
        ttk.Button(deletion, text="清空全部点", command=self.clear_points).pack(side="left", padx=8)
        right = ttk.Frame(panel, padding=(12, 0, 0, 0))
        right.pack(side="left", fill="both", expand=True)
        ttk.Label(right, text="相机 XYZ（毫米），可点击左图填入").pack(anchor="w")
        self.camera_input = tk.StringVar()
        ttk.Entry(right, textvariable=self.camera_input, width=37).pack(fill="x", pady=(3, 9))
        ttk.Button(right, text="转换当前相机点", command=self.predict).pack(fill="x", pady=(0, 6))
        ttk.Label(right, text="预测的 FR5 基座坐标（毫米）").pack(anchor="w")
        self.predicted_base = tk.StringVar(value="X —\nY —\nZ —")
        ttk.Label(right, textvariable=self.predicted_base, font=("Segoe UI", 14, "bold")).pack(anchor="w", pady=(3, 10))
        self.camera_input.trace_add("write", self.clear_prediction)
        ttk.Label(right, text="同一个点的 FR5 基座 XYZ（毫米）").pack(anchor="w")
        self.base_input = tk.StringVar()
        self.base_entry = ttk.Entry(right, textvariable=self.base_input)
        self.base_entry.pack(fill="x", pady=(3, 9))
        self.role = tk.StringVar(value="标定点")
        ttk.Combobox(right, values=["标定点", "独立验证点"], textvariable=self.role,
                     state="readonly").pack(fill="x", pady=(0, 8))
        ttk.Button(right, text="保存一组点", command=self.record).pack(fill="x", pady=(0, 6))
        ttk.Button(right, text="撤销最后一组", command=self.undo).pack(fill="x", pady=(0, 6))
        ttk.Button(right, text="计算转换与误差", command=self.calculate).pack(fill="x", pady=(0, 6))
        self.count = tk.StringVar()
        ttk.Label(right, textvariable=self.count).pack(anchor="w", pady=(6, 5))
        self.status = tk.StringVar(value="打开相机，点同一个标记的十字中心，再填入基座坐标。")
        ttk.Label(right, textvariable=self.status, wraplength=270, justify="left").pack(anchor="w")
        self.refresh_count()
        root.after(40, self.tick)

    def refresh_count(self):
        fit = sum(record["role"] == "fit" for record in self.records)
        self.count.set(f"标定点 {fit} 组 · 验证点 {len(self.records) - fit} 组")
        for item in self.point_list.get_children():
            self.point_list.delete(item)
        for index, record in enumerate(self.records):
            self.point_list.insert(
                "", "end", iid=str(index),
                values=(
                    index + 1, "标定点" if record["role"] == "fit" else "验证点",
                    ", ".join(f"{value:.2f}" for value in record["camera_mm"]),
                    ", ".join(f"{value:.2f}" for value in record["base_mm"]),
                ),
            )

    def delete_selected(self):
        selected = self.point_list.selection()
        if not selected:
            self.status.set("请先在左下列表选中要删除的点。")
            return
        index = int(selected[0])
        try:
            self.save(self.records[:index] + self.records[index + 1:], None)
        except (ValueError, OSError) as exc:
            self.status.set(str(exc))
            return
        if self.records:
            self.point_list.selection_set(str(min(index, len(self.records) - 1)))
        self.status.set(f"已删除原第 {index + 1} 组，剩余点已重新编号。可重新采点或计算转换。")

    def clear_points(self):
        if not self.records:
            self.status.set("当前还没有采点。")
            return
        if not messagebox.askyesno(
            "清空标定点",
            f"确定清空全部 {len(self.records)} 组点和转换结果，重新测量吗？",
            parent=self.root,
        ):
            return
        try:
            self.save([], None)
        except (ValueError, OSError) as exc:
            self.status.set(str(exc))
            return
        self.camera_input.set("")
        self.base_input.set("")
        self.marker = None
        self.status.set("已清空全部点，可以重新测量。")

    def save(self, records, result):
        current = DATA.read_text(encoding="utf-8") if DATA.exists() else None
        if current != self.disk_text:
            raise ValueError("标定文件在其他窗口被修改，请重开本程序。")
        serialized = json.dumps({"pairs": records, "result": result}, ensure_ascii=False, indent=2) + "\n"
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=FOLDER, delete=False) as file:
            pending = Path(file.name)
            file.write(serialized)
        try:
            pending.replace(DATA)
        finally:
            pending.unlink(missing_ok=True)
        self.disk_text = serialized
        self.records = records
        self.clear_prediction()
        self.refresh_count()

    def connect(self):
        if self.pipeline is not None:
            return
        pipeline = rs.pipeline()
        try:
            pipeline.start(make_config())
        except RuntimeError as exc:
            self.status.set(f"相机连接失败。请检查 USB，并关闭其他相机预览。\n{exc}")
            return
        self.pipeline = pipeline
        self.align = rs.align(rs.stream.color)
        self.status.set("相机已打开，点击标记的十字中心。")

    def pick(self, event):
        self.camera_input.set("")
        self.marker = None
        if self.frame is None or monotonic() - self.frame_time > 1:
            self.status.set("请先打开相机，等左边出现实时画面。")
            return
        try:
            xyz = camera_point(*self.frame, event.x, event.y)
        except ValueError as exc:
            self.status.set(str(exc))
            return
        self.marker = (event.x, event.y)
        self.camera_input.set(", ".join(f"{value:.2f}" for value in xyz))
        if sum(record["role"] == "fit" for record in self.records) >= 3:
            self.predict()
        else:
            self.status.set("已取相机坐标。请输入这个十字的 FR5 基座坐标。")
        self.base_entry.focus_set()

    def clear_prediction(self, *_args):
        self.predicted_base.set("X —\nY —\nZ —")

    def predict(self):
        self.clear_prediction()
        try:
            camera = coordinates(self.camera_input.get())
            if camera[2] <= 0:
                raise ValueError("相机的 Z 深度应为正数，请检查输入的坐标和单位。")
            current = DATA.read_text(encoding="utf-8") if DATA.exists() else None
            if current != self.disk_text:
                raise ValueError("标定文件在其他窗口被修改，请重开本程序。")
            result = fit_transform(self.records)
            rotation = np.asarray(result["rotation"])
            x, y, z = rotation @ camera + result["translation_mm"]
        except (ValueError, OSError, np.linalg.LinAlgError) as exc:
            self.status.set(str(exc))
            return
        self.predicted_base.set(f"X {x:.2f}\nY {y:.2f}\nZ {z:.2f}")
        count = sum(record["role"] == "fit" for record in self.records)
        self.status.set(
            f"已按 {count} 组标定点转换。\n标定点均方根误差 {result['fit_rms_mm']:.1f} mm。"
            "\n可填写这个点的实测基座坐标，保存为独立验证点。"
        )

    def record(self):
        try:
            camera = coordinates(self.camera_input.get())
            base = coordinates(self.base_input.get())
            if camera[2] <= 0:
                raise ValueError("相机的 Z 深度应为正数，请检查输入的坐标和单位。")
            role = "fit" if self.role.get() == "标定点" else "check"
            self.save([*self.records, {"camera_mm": camera, "base_mm": base, "role": role}], None)
        except (ValueError, OSError) as exc:
            self.status.set(str(exc))
            return
        self.camera_input.set("")
        self.base_input.set("")
        self.marker = None
        self.status.set(f"已保存第 {len(self.records)} 组。")

    def undo(self):
        if not self.records:
            self.status.set("当前还没有采点。")
            return
        try:
            self.save(self.records[:-1], None)
        except (ValueError, OSError) as exc:
            self.status.set(str(exc))
            return
        self.status.set("已撤销最后一组。")

    def calculate(self):
        try:
            result = fit_transform(self.records)
            self.save(self.records, result)
        except (ValueError, OSError, np.linalg.LinAlgError) as exc:
            self.status.set(str(exc))
            return
        checks = result["validation_errors"]
        validation = ("独立验证误差 " + "、".join(f"#{row['point']} {row['error_mm']:.1f} mm"
                                                for row in checks)) if checks else "还需采独立验证点。"
        self.status.set(f"标定点均方根误差 {result['fit_rms_mm']:.1f} mm\n{validation}\n结果已保存到 calibration.json。")

    def tick(self):
        if self.pipeline is not None:
            try:
                frames = self.pipeline.poll_for_frames()
                if frames:
                    aligned = self.align.process(frames)
                    color, depth = aligned.get_color_frame(), aligned.get_depth_frame()
                    if color and depth:
                        image = Image.fromarray(np.asanyarray(color.get_data())[:, :, ::-1])
                        self.frame = (np.asanyarray(depth.get_data()).copy(),
                                      depth.profile.as_video_stream_profile().intrinsics, depth.get_units())
                        self.frame_time = monotonic()
                        self.photo = ImageTk.PhotoImage(image)
                        self.canvas.delete("all")
                        self.canvas.create_image(0, 0, anchor="nw", image=self.photo)
                        if self.marker is not None:
                            x, y = self.marker
                            self.canvas.create_oval(x - 5, y - 5, x + 5, y + 5, outline="#ffff55", width=2)
            except RuntimeError as exc:
                self.pipeline.stop()
                self.pipeline = None
                self.frame = None
                self.status.set(f"相机画面中断。{exc}")
        self.root.after(40, self.tick)


def main():
    root = tk.Tk()
    app = Calibration(root)
    try:
        root.mainloop()
    finally:
        if app.pipeline is not None:
            app.pipeline.stop()


if __name__ == "__main__":
    main()
