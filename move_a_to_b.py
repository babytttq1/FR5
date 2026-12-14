"""早期两点运动示例。使用本机实测点位，导入模块不会连接控制器。"""
from fr5_points import DEFAULT_FILE, load_points, require_point
from fr5_execute import execute_route


def main():
    points = load_points(DEFAULT_FILE)
    for name in ("A", "B"):
        require_point(points, name)
    execute_route(points, ["A", "B"])


if __name__ == "__main__":
    main()
