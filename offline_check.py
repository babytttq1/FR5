"""Windows offline smoke tests. No SDK, camera, model or network required."""
import sys
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main():
    for file in [*ROOT.glob("*.py"), *ROOT.glob("*/*.py")]:
        if not file.parent.name.startswith("."):
            compile(file.read_bytes(), str(file), "exec")
    with tempfile.TemporaryDirectory() as folder:
        file = Path(folder) / "demo.json"
        def cli(*args):
            return subprocess.run(
                [sys.executable, "-X", "utf8", "-B", str(ROOT / "fr5_points.py"),
                 "--file", str(file), *args], check=True, capture_output=True,
                encoding="utf-8"
            ).stdout
        cli("add", "A", "0", "0", "0", "0", "0", "0")
        cli("add", "B", "1", "2", "3", "4", "5", "6")
        preview = cli("preview", "A,B,A")
        print(preview)
        if "A → B" not in preview or "B → A" not in preview:
            raise RuntimeError("路线预览结果不符合预期")
    print("通过：源码语法、临时点位保存和路线预览。未连接设备。")
    if "--vision" in sys.argv:
        import numpy as np
        sys.path[:0] = [str(ROOT / "camera_calibration"), str(ROOT / "grounding_realsense")]
        from fr5_camera_calibration import fit_transform
        from grounding_realsense import hover_pose, surface_point, rs
        records = [
            {"role": role, "camera_mm": [x, y, z], "base_mm": [100-y, 200+x, 300+z]}
            for role, x, y, z in [("fit", 0, 0, 0), ("fit", 100, 0, 0),
                                  ("fit", 0, 100, 0), ("check", 10, 20, 30)]
        ]
        result = fit_transform(records)
        if result["validation_errors"][0]["error_mm"] > 1e-6:
            raise RuntimeError("合成标定测试失败")
        intr = rs.intrinsics()
        intr.width = intr.height = 64
        intr.ppx = intr.ppy = 32.0
        intr.fx = intr.fy = 60.0
        _, point = surface_point([12, 12, 52, 52], np.full((64, 64), 800, np.uint16), 0.001, intr)
        np.testing.assert_allclose(point, [0, 0, 0.8], atol=1e-6)
        np.testing.assert_allclose(hover_pose([1, 2, 3], [4, 5, 6], 100), [1, 2, 103, 4, 5, 6])
        print("通过：合成深度、坐标标定与悬停位姿计算。未连接设备。")


if __name__ == "__main__":
    main()
