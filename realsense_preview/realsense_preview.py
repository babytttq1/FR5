import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "vendor"))
import pyrealsense2 as rs


WINDOW = "RealSense | Color and Depth"
WIDTH = 640
HEIGHT = 480
FPS = 30


def make_config():
    config = rs.config()
    config.enable_stream(rs.stream.color, WIDTH, HEIGHT, rs.format.bgr8, FPS)
    config.enable_stream(rs.stream.depth, WIDTH, HEIGHT, rs.format.z16, FPS)
    return config


def read_frames(pipeline, align):
    frames = align.process(pipeline.wait_for_frames(5000))
    color = frames.get_color_frame()
    depth = frames.get_depth_frame()
    if not color or not depth:
        raise RuntimeError("No synchronized color and depth frames received.")
    return color, depth


def check_streams(pipeline, align, profile):
    device = profile.get_device()
    print("Camera:", device.get_info(rs.camera_info.name))
    print("USB:", device.get_info(rs.camera_info.usb_type_descriptor))
    for stream in (rs.stream.color, rs.stream.depth):
        video = profile.get_stream(stream).as_video_stream_profile()
        print(f"{stream}: {video.width()} x {video.height()} @ {video.fps()} FPS")
    valid_counts = []
    color_frames = set()
    depth_frames = set()
    for _ in range(30):
        color, depth = read_frames(pipeline, align)
        color_frames.add(color.get_frame_number())
        depth_frames.add(depth.get_frame_number())
        valid_counts.append(np.count_nonzero(np.asanyarray(depth.get_data())))
    print(f"Received {len(color_frames)} color frames and {len(depth_frames)} aligned depth frames.")
    print(f"Depth frames with valid pixels: {sum(count > 0 for count in valid_counts)} of 30.")
    print(f"Median pixels with depth: {np.median(valid_counts) / (WIDTH * HEIGHT):.1%}.")
    if min(len(color_frames), len(depth_frames)) < 2 or not any(valid_counts):
        raise RuntimeError("The selected streams did not return usable color and depth data.")


def preview(pipeline, align, iterations=None):
    colorizer = rs.colorizer()
    point = [WIDTH // 2, HEIGHT // 2]

    def select_point(event, x, y, _flags, _param):
        if event == cv2.EVENT_LBUTTONDOWN and 0 <= x < WIDTH * 2 and 0 <= y < HEIGHT:
            point[:] = [x % WIDTH, y]

    cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(WINDOW, select_point)
    try:
        while iterations is None or iterations > 0:
            color, depth = read_frames(pipeline, align)
            left = np.asanyarray(color.get_data()).copy()
            depth_rgb = np.asanyarray(colorizer.colorize(depth).get_data())
            right = cv2.cvtColor(depth_rgb, cv2.COLOR_RGB2BGR)
            x, y = point
            z = depth.get_distance(x, y)
            measurement = f"Depth: {z:.3f} m" if z > 0 else "Depth unavailable at this point"
            for pane, title in ((left, "COLOR"), (right, "ALIGNED DEPTH")):
                cv2.drawMarker(pane, (x, y), (255, 255, 255), cv2.MARKER_CROSS, 17, 2)
                cv2.rectangle(pane, (0, 0), (WIDTH, 30), (28, 28, 28), cv2.FILLED)
                cv2.putText(pane, title, (10, 21), cv2.FONT_HERSHEY_SIMPLEX, .55, (255, 255, 255), 1)
            frame = np.hstack((left, right))
            footer = np.full((42, 2 * WIDTH, 3), 28, dtype=np.uint8)
            cv2.putText(footer, measurement, (10, 27), cv2.FONT_HERSHEY_SIMPLEX, .7, (255, 255, 255), 1)
            cv2.putText(footer, "Click a point to measure   |   Esc or Q to exit",
                        (WIDTH + 10, 27), cv2.FONT_HERSHEY_SIMPLEX, .55, (255, 255, 255), 1)
            cv2.imshow(WINDOW, np.vstack((frame, footer)))
            if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                break
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
            if iterations is not None:
                iterations -= 1
    finally:
        cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description="RealSense color and depth preview")
    parser.add_argument("--check", action="store_true", help="Verify both streams without opening a window")
    args = parser.parse_args()

    pipeline = rs.pipeline()
    config = make_config()
    profile = pipeline.start(config)
    try:
        align = rs.align(rs.stream.color)
        if args.check:
            check_streams(pipeline, align, profile)
        else:
            preview(pipeline, align)
    finally:
        pipeline.stop()


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, cv2.error) as exc:
        raise SystemExit(f"RealSense preview failed: {exc}") from exc
