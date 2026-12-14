import argparse
import queue
import sys
import threading
from pathlib import Path
from time import perf_counter
import tkinter as tk
from tkinter import filedialog, ttk

ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "model"
SAMPLE = ROOT / "sample.jpg"
sys.path.insert(0, str(ROOT / "vendor"))

from PIL import Image, ImageDraw, ImageOps, ImageTk


def open_image(path):
    with Image.open(path) as photo:
        return ImageOps.exif_transpose(photo).convert("RGB")


class Detector:
    def __init__(self):
        if not (MODEL / "model.safetensors").is_file():
            raise FileNotFoundError("找不到模型权重 model/model.safetensors。")
        import torch
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

        self.torch = torch
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.device_name = torch.cuda.get_device_name(0) if self.device.type == "cuda" else "CPU"
        self.processor = AutoProcessor.from_pretrained(MODEL, local_files_only=True)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(
            MODEL, local_files_only=True, use_safetensors=True
        ).to(self.device).eval()

    def detect(self, image, text):
        phrases = [piece.strip().lower() for piece in text.replace(",", ".").split(".") if piece.strip()]
        if not phrases:
            raise ValueError("请输入要找的英文物体名称。")
        # Grounding DINO uses periods to separate target phrases.
        prompt = ". ".join(phrases) + "."
        start = perf_counter()
        inputs = self.processor(images=image, text=prompt, return_tensors="pt").to(self.device)
        with self.torch.inference_mode():
            outputs = self.model(**inputs)
            result = self.processor.post_process_grounded_object_detection(
                outputs,
                inputs.input_ids,
                threshold=0.35,
                text_threshold=0.25,
                target_sizes=[(image.height, image.width)],
            )[0]
        boxes = result["boxes"].cpu().tolist()
        scores = result["scores"].cpu().tolist()
        labels = result["text_labels"]
        elapsed_ms = (perf_counter() - start) * 1000
        return list(zip(boxes, scores, labels)), elapsed_ms


def draw_boxes(image, detections):
    result = image.copy()
    draw = ImageDraw.Draw(result)
    box_width = max(2, max(image.size) // 350)
    font_size = max(13, max(image.size) // 48)
    for box, score, label in detections:
        x1, y1, x2, y2 = map(round, box)
        x1, x2 = sorted(max(0, min(x, image.width - 1)) for x in (x1, x2))
        y1, y2 = sorted(max(0, min(y, image.height - 1)) for y in (y1, y2))
        draw.rectangle((x1, y1, x2, y2), outline="#00efb2", width=box_width)
        text = f"{label}  {score:.0%}"
        _, _, width, height = draw.textbbox((0, 0), text, font_size=font_size)
        title_x = max(0, min(x1, image.width - width - 10))
        title_y = max(0, y1 - height - 9)
        draw.rectangle((title_x, title_y, title_x + width + 8, title_y + height + 8), fill="#0f2428")
        draw.text((title_x + 4, title_y + 2), text, fill="white", font_size=font_size)
    return result


class Demo:
    def __init__(self, root):
        self.root = root
        self.root.title("Grounding DINO 文字找物体")
        self.root.geometry("900x720")
        self.root.minsize(620, 440)
        self.image = None
        self.preview = None
        self.preview_photo = None
        self.detector = None
        self.results = queue.Queue()

        panel = ttk.Frame(root, padding=12)
        panel.pack(fill="both", expand=True)
        ttk.Label(panel, text="输入要找的英文物体，多个词用逗号隔开").pack(anchor="w")
        toolbar = ttk.Frame(panel)
        toolbar.pack(fill="x", pady=(5, 8))
        self.open_button = ttk.Button(toolbar, text="选择图片", command=self.choose_image)
        self.open_button.pack(side="left")
        self.sample_button = ttk.Button(toolbar, text="打开示例", command=lambda: self.load_image(SAMPLE))
        self.sample_button.pack(side="left", padx=(6, 10))
        self.target = tk.StringVar(value="a bus")
        entry = ttk.Entry(toolbar, textvariable=self.target)
        entry.pack(side="left", fill="x", expand=True)
        entry.bind("<Return>", lambda _event: self.detect())
        self.run_button = ttk.Button(toolbar, text="识别", command=self.detect)
        self.run_button.pack(side="left", padx=(8, 0))
        self.status = tk.StringVar(value="请选择一张图片。")
        ttk.Label(panel, textvariable=self.status, wraplength=720).pack(anchor="w", pady=(0, 8))
        self.canvas = tk.Canvas(panel, background="#162128", highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        self.canvas.bind("<Configure>", self.render)
        if SAMPLE.is_file():
            self.load_image(SAMPLE)
        else:
            self.sample_button.state(["disabled"])

    def choose_image(self):
        path = filedialog.askopenfilename(
            title="选择一张图片",
            filetypes=[("图片", "*.jpg *.jpeg *.png *.webp *.bmp"), ("所有文件", "*.*")],
        )
        if path:
            self.load_image(Path(path))

    def load_image(self, path):
        try:
            image = open_image(path)
        except (OSError, ValueError) as exc:
            self.status.set(f"打开图片失败。{exc}")
            return
        self.image = self.preview = image
        self.status.set(f"{path.name}。输入要找的物体，再点识别。")
        self.render()

    def render(self, _event=None):
        if self.preview is None:
            return
        width, height = self.canvas.winfo_width(), self.canvas.winfo_height()
        if width < 2 or height < 2:
            return
        preview = ImageOps.contain(self.preview, (width, height))
        self.preview_photo = ImageTk.PhotoImage(preview)
        self.canvas.delete("all")
        self.canvas.create_image(width // 2, height // 2, image=self.preview_photo)

    def detect(self):
        if self.run_button.instate(["disabled"]):
            return
        if self.image is None or not self.target.get().strip():
            self.status.set("请选择图片，并输入英文物体名称。")
            return
        for button in (self.open_button, self.sample_button, self.run_button):
            button.state(["disabled"])
        self.status.set("首次识别正在加载本地模型…" if self.detector is None else "正在识别…")
        threading.Thread(
            target=self.run_inference, args=(self.image, self.target.get()), daemon=True
        ).start()
        self.root.after(100, self.show_result)

    def run_inference(self, image, text):
        try:
            if self.detector is None:
                self.detector = Detector()
            detections, elapsed = self.detector.detect(image, text)
            message = f"{text}  ·  找到 {len(detections)} 个  ·  {self.detector.device_name}  ·  {elapsed:.0f} ms"
            self.results.put((draw_boxes(image, detections), message))
        except Exception as exc:
            self.results.put((image, f"识别失败。{exc}"))

    def show_result(self):
        try:
            self.preview, message = self.results.get_nowait()
        except queue.Empty:
            self.root.after(100, self.show_result)
            return
        self.status.set(message)
        self.render()
        self.open_button.state(["!disabled"])
        self.run_button.state(["!disabled"])
        if SAMPLE.is_file():
            self.sample_button.state(["!disabled"])


def main():
    parser = argparse.ArgumentParser(description="Grounding DINO Tiny image demo")
    parser.add_argument("--image", type=Path)
    parser.add_argument("--text", action="append")
    args = parser.parse_args()
    if args.image:
        if not args.text:
            parser.error("--image requires --text")
        image = open_image(args.image)
        detector = Detector()
        print(f"Device: {detector.device_name}", flush=True)
        for text in args.text:
            detections, elapsed = detector.detect(image, text)
            print(f"{text}: {len(detections)} detections in {elapsed:.0f} ms", flush=True)
            for box, score, label in detections:
                print(f"  {label} {score:.3f} {[round(value, 1) for value in box]}")
            draw_boxes(image, detections)
        if detector.device.type == "cuda":
            print(f"Peak allocated GPU memory: {detector.torch.cuda.max_memory_allocated() / 2**20:.0f} MiB")
        return

    root = tk.Tk()
    Demo(root)
    root.mainloop()


if __name__ == "__main__":
    main()
