import csv
from datetime import datetime
import math
import os
from pathlib import Path
import sys
import tempfile
import time
import tkinter as tk
from tkinter import messagebox, ttk

sys.path.insert(0, str(Path(__file__).with_name("vendor")))

import cv2
import mediapipe as mp
from PIL import Image, ImageTk


MODEL = Path(__file__).with_name("hand_landmarker.task")
WINDOW_TITLE = "FR5 手部跟踪"
PALM_POINTS = (0, 5, 9, 13, 17)
STILL_RADIUS = 0.015
STILL_SECONDS = 0.45
TRIAL_DIRECTORY = Path(__file__).resolve().parent / "trials"
TRIAL_STEPS = (
    (3, "准备", "把一只手伸进画面"),
    (8, "静止", "保持手掌静止"),
    (13, "移动", "左右移动手掌"),
    (16, "移出", "把手完全移出画面"),
    (20, "重新出现", "把手伸回画面并停住"),
)
TRIAL_COLUMNS = (
    "elapsed_ms", "phase", "status", "palm_x_px", "palm_y_px",
    "inference_ms", "frame_width_px", "frame_height_px",
)


def create_detector():
    return mp.tasks.vision.HandLandmarker.create_from_options(
        mp.tasks.vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(
                model_asset_path=str(MODEL),
                delegate=mp.tasks.BaseOptions.Delegate.CPU,
            ),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_hands=1,
        )
    )


def open_camera():
    for backend in (cv2.CAP_DSHOW, cv2.CAP_MSMF):
        camera = cv2.VideoCapture(0, backend)
        if camera.isOpened():
            camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            available, frame = camera.read()
            if available and frame is not None:
                return camera
        camera.release()
    raise RuntimeError("打开摄像头失败。请关闭正在使用摄像头的网页或应用，再重新打开本工具。")


class PalmTracker:
    def __init__(self):
        self.anchor = None
        self.anchor_time = 0.0
        self.seen = False

    def update(self, palm, now):
        if palm is None:
            self.anchor = None
            return "目标丢失" if self.seen else "等待手掌"
        self.seen = True
        if self.anchor is None or math.dist(palm, self.anchor) > STILL_RADIUS:
            self.anchor = palm
            self.anchor_time = now
        return "手已停稳" if now - self.anchor_time >= STILL_SECONDS else "跟随中"


def annotate(frame, result):
    if not result.hand_landmarks:
        return None
    landmarks = result.hand_landmarks[0]
    height, width = frame.shape[:2]
    pixels = [(round(point.x * (width - 1)), round(point.y * (height - 1))) for point in landmarks]
    for edge in mp.tasks.vision.HandLandmarksConnections.HAND_CONNECTIONS:
        cv2.line(frame, pixels[edge.start], pixels[edge.end], (60, 205, 100), 2, cv2.LINE_AA)
    for pixel in pixels:
        cv2.circle(frame, pixel, 3, (50, 75, 240), -1, cv2.LINE_AA)
    palm_x = sum(landmarks[index].x for index in PALM_POINTS) / len(PALM_POINTS)
    palm_y = sum(landmarks[index].y for index in PALM_POINTS) / len(PALM_POINTS)
    cv2.circle(frame, (round(palm_x * (width - 1)), round(palm_y * (height - 1))), 7, (50, 220, 255), 2)
    return palm_x, palm_y


def trial_step(elapsed):
    for end, phase, instruction in TRIAL_STEPS:
        if elapsed < end:
            return phase, instruction, math.ceil(end - elapsed)
    return None


def save_trial(rows):
    TRIAL_DIRECTORY.mkdir(parents=True, exist_ok=True)
    filename = datetime.now().strftime("手部跟踪_%Y%m%d_%H%M%S_%f.csv")
    path = TRIAL_DIRECTORY / filename
    temporary = tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8-sig", newline="", dir=TRIAL_DIRECTORY, delete=False
    )
    temporary_path = Path(temporary.name)
    try:
        with temporary:
            writer = csv.writer(temporary)
            writer.writerow(TRIAL_COLUMNS)
            writer.writerows(rows)
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)
    return path


def display(root, camera, detector):
    root.title(WINDOW_TITLE)
    panel = ttk.Frame(root, padding=14)
    panel.pack(fill="both", expand=True)
    preview = ttk.Label(panel)
    preview.pack()
    row = ttk.Frame(panel)
    row.pack(fill="x", pady=(8, 0))
    status = tk.StringVar(value="等待手掌")
    ttk.Label(row, textvariable=status).pack(side="left")
    ttk.Button(row, text="关闭摄像头", command=root.destroy).pack(side="right")
    trial_message = tk.StringVar()
    trial_row = ttk.Frame(panel)
    trial_row.pack(fill="x", pady=(8, 0))
    trial_button = ttk.Button(trial_row, text="开始 20 秒测试")
    trial_button.pack(side="left")
    folder_button = ttk.Button(
        trial_row, text="打开记录文件夹", command=lambda: os.startfile(TRIAL_DIRECTORY)
    )
    folder_button.pack(side="left", padx=(6, 0))
    if not TRIAL_DIRECTORY.is_dir():
        folder_button.state(["disabled"])
    ttk.Label(panel, textvariable=trial_message).pack(anchor="w", pady=(4, 0))

    tracker = PalmTracker()
    previous_ms = -1
    missed_frames = 0
    trial_start = None
    trial_rows = []

    def finish_trial():
        nonlocal trial_start
        trial_start = None
        trial_button.state(["!disabled"])
        if not trial_rows:
            trial_button.configure(text="开始 20 秒测试")
            trial_message.set("测试期间未收到画面，请再试一次。")
            return
        try:
            file_path = save_trial(trial_rows)
        except OSError:
            trial_button.configure(text="重试保存")
            trial_message.set("保存失败，测试数据暂留在窗口中。")
            return
        trial_rows.clear()
        trial_button.configure(text="开始 20 秒测试")
        folder_button.state(["!disabled"])
        trial_message.set(f"已保存 {file_path.name}")

    def start_trial():
        nonlocal trial_start
        if trial_rows:
            finish_trial()
            return
        trial_start = time.monotonic()
        trial_button.state(["disabled"])
        trial_message.set("准备 · 把一只手伸进画面")

    trial_button.configure(command=start_trial)

    def update():
        nonlocal previous_ms, missed_frames
        try:
            available, frame = camera.read()
            if not available:
                missed_frames += 1
                if missed_frames >= 15:
                    raise RuntimeError("摄像头未返回画面，请检查是否被其他应用占用。")
                root.after(30, update)
                return
            missed_frames = 0
            frame = cv2.flip(frame, 1)
            now = time.monotonic()
            previous_ms = max(previous_ms + 1, round(now * 1000))
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            inference_start = time.perf_counter()
            result = detector.detect_for_video(image, previous_ms)
            inference_ms = (time.perf_counter() - inference_start) * 1000
            palm = annotate(frame, result)
            hand_status = tracker.update(palm, now)
            label = hand_status
            height, width = frame.shape[:2]
            x_px = y_px = ""
            if palm is not None:
                x_px = f"{palm[0] * (width - 1):.2f}"
                y_px = f"{palm[1] * (height - 1):.2f}"
                label += f"    掌心像素 ({x_px}, {y_px})"
            status.set(label)
            if trial_start is not None:
                elapsed = now - trial_start
                step = trial_step(elapsed)
                if step is None:
                    finish_trial()
                else:
                    phase, instruction, remaining = step
                    trial_message.set(f"{phase} · {instruction}（{remaining} 秒）")
                    trial_rows.append((
                        round(elapsed * 1000), phase, hand_status, x_px, y_px,
                        f"{inference_ms:.2f}", width, height,
                    ))
            photo = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
            preview.configure(image=photo)
            preview.image = photo
            root.after(10, update)
        except Exception as error:
            messagebox.showerror(WINDOW_TITLE, str(error), parent=root)
            root.destroy()

    root.bind("<Escape>", lambda _: root.destroy())
    root.after(0, update)
    root.deiconify()
    root.mainloop()


def main():
    root = tk.Tk()
    root.withdraw()
    try:
        with create_detector() as detector:
            camera = open_camera()
            try:
                display(root, camera, detector)
            finally:
                camera.release()
    except Exception as error:
        messagebox.showerror(WINDOW_TITLE, str(error), parent=root)
        root.destroy()
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
