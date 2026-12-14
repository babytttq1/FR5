import argparse
from datetime import datetime
import json
import math
import msvcrt
import os
from pathlib import Path
import sys
import tempfile


DEFAULT_FILE = Path(__file__).resolve().parent / "data" / "points.json"
POINT_FIELDS = {"joints_deg", "source", "saved_at", "tool", "workpiece"}


def validate_name(name):
    if (
        not name
        or name != name.strip()
        or any(char in ",，" or not char.isprintable() for char in name)
    ):
        raise ValueError("点位名称须非空，且不能包含逗号、控制字符或首尾空格。")


def validate_point(name, point):
    validate_name(name)
    if not isinstance(point, dict) or point.keys() != POINT_FIELDS:
        raise ValueError(f"点位 {name} 的字段不完整或包含未知字段。")

    joints = point["joints_deg"]
    if not isinstance(joints, list) or len(joints) != 6:
        raise ValueError(f"点位 {name} 需要六个关节角度。")
    for axis, angle in enumerate(joints, start=1):
        try:
            finite = type(angle) in (int, float) and math.isfinite(angle)
        except OverflowError:
            finite = False
        if not finite:
            raise ValueError(f"点位 {name} 的 J{axis} 必须是有限数值。")

    if not isinstance(point["source"], str) or not point["source"].strip():
        raise ValueError(f"点位 {name} 缺少来源。")
    try:
        saved_at = datetime.fromisoformat(point["saved_at"])
        if saved_at.utcoffset() is None:
            raise ValueError
    except (TypeError, ValueError):
        raise ValueError(f"点位 {name} 的保存时间须包含时区。") from None
    for key, label in (("tool", "工具号"), ("workpiece", "工件坐标号")):
        value = point[key]
        if value is not None and (type(value) is not int or value < 0):
            raise ValueError(f"点位 {name} 的{label}须为非负整数或未知。")


def unique_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"点位库的 JSON 包含重复键 {key!r}。")
        result[key] = value
    return result


def load_points(path):
    try:
        content = path.read_text(encoding="utf-8-sig")
    except FileNotFoundError:
        return {}
    try:
        points = json.loads(content, object_pairs_hook=unique_keys)
    except json.JSONDecodeError as error:
        raise ValueError(f"点位库 JSON 格式错误（第 {error.lineno} 行，第 {error.colno} 列）。") from error
    if not isinstance(points, dict):
        raise ValueError("点位库 JSON 的顶层须为以名称为键的对象。")
    for name, point in points.items():
        validate_point(name, point)
    return points


def save_points(path, points):
    # 在同一目录写完整的临时文件，再替换点位库。
    temporary = tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, delete=False
    )
    temporary_path = Path(temporary.name)
    try:
        with temporary:
            json.dump(points, temporary, ensure_ascii=False, indent=2, allow_nan=False)
            temporary.write("\n")
            temporary.flush()
            os.fsync(temporary.fileno())
        os.replace(temporary_path, path)
    finally:
        temporary_path.unlink(missing_ok=True)


def require_point(points, name):
    if name not in points:
        raise ValueError(f"找不到点位 {name!r}。")
    return points[name]


def print_point(name, point):
    angles = "  ".join(f"J{axis}={value}" for axis, value in enumerate(point["joints_deg"], 1))
    print(f"{name}（°）  {angles}")


def show_point(name, point):
    print_point(name, point)
    print(f"  来源 {point['source']}  |  保存时间 {point['saved_at']}")
    tool = "未知" if point["tool"] is None else point["tool"]
    workpiece = "未知" if point["workpiece"] is None else point["workpiece"]
    print(f"  工具号 {tool}  |  工件坐标号 {workpiece}")


def preview_route(points, route):
    names = [name.strip() for name in route.replace("，", ",").split(",")]
    if len(names) < 2 or not all(names):
        raise ValueError("路线需要至少两个点位，逗号之间须填写点位名称，例如 A,B。")
    for name in names:
        require_point(points, name)
    print("路线预览（仅列出点位与顺序）")
    for name in names:
        print_point(name, points[name])
    for index, (start, end) in enumerate(zip(names, names[1:]), start=1):
        print(f"第 {index} 段  {start} → {end}")
    return names


def new_point(args):
    if args.command == "capture":
        from fr5_capture import read_current_point

        return read_current_point()
    return {
        "joints_deg": args.joints,
        "source": "手动录入",
        "saved_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "tool": args.tool,
        "workpiece": args.workpiece,
    }


def change_point(path, args):
    name = args.name
    validate_name(name)
    path.parent.mkdir(parents=True, exist_ok=True)
    # 锁定独立文件，替换 JSON 时锁仍然有效。进程关闭文件时释放锁。
    lock_path = path.with_name(f".{path.name}.lock")
    with lock_path.open("a+b") as lock:
        lock.seek(0)
        try:
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            raise ValueError("另一个命令正在修改点位库，请稍后重试。") from None
        points = load_points(path)
        replacing = args.command == "capture" and args.replace
        if args.command in {"add", "capture"} and not replacing:
            if name in points:
                raise ValueError(f"点位 {name!r} 已存在。重新采集请使用菜单选项 4 或 capture --replace。")
        else:
            show_point(name, require_point(points, name))

        if args.command == "delete":
            if input(f"输入 DELETE 确认删除 {name}：").strip() != "DELETE":
                print("已取消，点位库未修改。")
                return
            del points[name]
        else:
            point = new_point(args)
            validate_point(name, point)
            if args.command in {"edit", "capture"}:
                print("待保存的点位")
                show_point(name, point)
                if input(f"输入 SAVE 确认保存 {name}：").strip() != "SAVE":
                    print("已取消，点位库未修改。")
                    return
            points[name] = point

        save_points(path, points)
        action = "已删除" if args.command == "delete" else "已保存"
        print(f"{action}点位 {name}。")


def make_parser():
    parser = argparse.ArgumentParser(description="FR5 点位管理、只读采集与路线预览")
    parser.add_argument("--file", type=Path, default=DEFAULT_FILE, help="指定点位库 JSON")
    commands = parser.add_subparsers(dest="command")
    parser.set_defaults(command="list")
    commands.add_parser("list", help="列出全部点位")
    commands.add_parser("show", help="查看指定点位和元数据").add_argument("name")
    commands.add_parser("preview", help="预览路线").add_argument("route", help="点位顺序，如 A,B")
    execute = commands.add_parser("execute", help="预检并确认执行路线")
    execute.add_argument("route", help="点位顺序，如 A,B")
    execute.add_argument("--check", action="store_true", help="只检查控制器状态与起点")
    commands.add_parser("delete", help="确认后删除指定点位").add_argument("name")
    capture = commands.add_parser("capture", help="读取 FR5 当前点位，确认后保存")
    capture.add_argument("name")
    capture.add_argument("--replace", action="store_true", help="重新采集已保存的点位")
    commands.add_parser("menu", help="打开交互菜单")
    for command, description in (("add", "新增点位"), ("edit", "确认后修改点位")):
        subparser = commands.add_parser(command, help=description)
        subparser.add_argument("name")
        subparser.add_argument("joints", nargs=6, type=float, metavar="角度", help="依次输入 J1 到 J6，单位为度")
        subparser.add_argument("--tool", type=int, help="已知的工具号")
        subparser.add_argument("--workpiece", type=int, help="已知的工件坐标号")
    return parser


def run_command(path, args):
    if args.command in {"add", "edit", "delete", "capture"}:
        change_point(path, args)
        return

    points = load_points(path)
    if args.command == "list":
        if not points:
            print("点位库为空。")
        for name, point in points.items():
            print_point(name, point)
    elif args.command == "show":
        show_point(args.name, require_point(points, args.name))
    else:
        names = preview_route(points, args.route)
        if args.command == "execute":
            from fr5_execute import execute_route

            execute_route(points, names, check_only=args.check)


def run_menu(path):
    last_route = ""
    while True:
        print("\nFR5 点位工具")
        print("1  采集新点位")
        print("2  查看点位列表")
        print("4  重新采集已有点位")
        print("5  路线预览与执行")
        print("6  删除点位")
        print("0  退出")
        choice = input("请选择：").strip()
        if choice == "0":
            return

        try:
            if choice in {"1", "4", "6"}:
                name = input("点位名称（直接回车返回）：").strip()
                if not name:
                    continue
                command = "delete" if choice == "6" else "capture"
                args = argparse.Namespace(command=command, name=name, replace=choice == "4")
            elif choice == "2":
                args = argparse.Namespace(command="list")
            elif choice == "5":
                if last_route:
                    prompt = f"输入路线（回车使用 {last_route}，输入 0 返回）："
                else:
                    prompt = "输入路线，例如 B,A（直接回车返回）："
                route = input(prompt).strip()
                if route == "0":
                    continue
                route = route or last_route
                if not route:
                    continue

                points = load_points(path)
                names = preview_route(points, route)
                last_route = ",".join(names)
                from fr5_execute import execute_route

                execute_route(points, names)
                continue
            else:
                print("请选择菜单中显示的数字。")
                continue

            run_command(path, args)
        except (ValueError, OSError) as error:
            print(f"错误：{error}", file=sys.stderr)



def main():
    args = make_parser().parse_args()
    try:
        path = args.file.resolve()
        if args.command == "menu":
            run_menu(path)
        else:
            run_command(path, args)
    except (KeyboardInterrupt, EOFError):
        print("\n已取消，点位库未修改。", file=sys.stderr)
        return 1
    except (ValueError, OSError) as error:
        print(f"错误：{error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
