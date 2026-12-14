"""One confirmed Cartesian move to a frozen visual target's hover point."""
import argparse
import math
import sys
from http.client import RemoteDisconnected
from pathlib import Path
from xmlrpc.client import ServerProxy

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from fr5_capture import (
    CONTROLLER_IP, check_joint_limits, read_joint_limits,
    robot_connection, wait_for_fresh_state,
)
from fr5_execute import (
    POSITION_TOLERANCE, SingleRequestTransport, check_idle,
    position_error, request_stop, route_lock, wait_for_arrival,
)

SPEED_PERCENT = 5.0


def six_numbers(values, label):
    if len(values) != 6 or not all(math.isfinite(value) for value in values):
        raise ValueError(f"{label}需要六个有效数字。")
    return list(values)


def check_flange_context(state):
    enabled = check_idle(state, 0, 0)
    flange = six_numbers(state.flange_cur_pos, "当前法兰位姿")
    tcp = six_numbers(state.tl_cur_pos, "当前 TCP 位姿")
    distance = math.dist(flange[:3], tcp[:3])
    angle = max(abs((a - b + 180) % 360 - 180) for a, b in zip(flange[3:], tcp[3:]))
    if distance > 0.1 or angle > 0.1:
        raise ValueError("当前 TCP 与法兰坐标存在偏移，请核对工具 0 为零偏移、工件坐标 0 为基座。")
    return enabled


def solve_target(robot, pose, current, ranges):
    reply = robot.GetInverseKinRef(0, pose, current)
    if not isinstance(reply, (list, tuple)) or len(reply) != 2 or reply[0] != 0:
        raise ValueError(f"目标逆解失败，控制器返回 {reply!r}。")
    joints = six_numbers(reply[1], "目标关节角")
    check_joint_limits("悬停目标", joints, ranges)
    return joints


def execute_hover(surface, angles, clearance, confirm=input):
    pose = six_numbers([*surface, *angles], "悬停输入")
    if not math.isfinite(clearance) or clearance <= 0:
        raise ValueError("悬停高度应大于零，单位毫米。")
    pose[2] += clearance
    transport = SingleRequestTransport(headers=(("Connection", "close"),))
    with route_lock(), robot_connection() as (robot, packet_type), ServerProxy(
        f"http://{CONTROLLER_IP}:20003", transport=transport
    ) as proxy:
        with robot.robot:
            pass
        robot.robot = proxy
        state = wait_for_fresh_state(robot, packet_type)
        enabled = check_flange_context(state)
        current = six_numbers(state.jt_cur_pos, "当前关节角")
        ranges = read_joint_limits(robot)
        check_joint_limits("当前位置", current, ranges)
        target_joints = solve_target(robot, pose, current, ranges)
        start = list(state.flange_cur_pos)

        print("当前法兰位姿（毫米、度）", [round(value, 3) for value in start])
        print("冻结的目标表面点（基座毫米）", list(surface))
        print("悬停位姿（毫米、度）", [round(value, 3) for value in pose])
        print(f"法兰中心沿基座 +Z 高于目标 {clearance:g} mm，速度参数 {SPEED_PERCENT:g}%。")
        print("将执行一段从当前法兰位姿到悬停位姿的 MoveL 直线运动。")
        if not enabled:
            print("状态帧缺少使能字段，请现场核实机器人已使能。")
        print("请现场核对整段路径和末端转动空间，保持目标与相机固定，人员退出运动区域并保持急停可用。")
        if confirm("输入 RUN 执行悬停，直接回车取消：").strip() != "RUN":
            print("已取消。")
            return False

        latest = wait_for_fresh_state(robot, packet_type)
        check_flange_context(latest)
        if position_error(latest, current) > POSITION_TOLERANCE:
            raise ValueError("确认期间机器人位置变化，请重新核对起点。")
        # Query limits and solve again using the latest controller context.
        ranges = read_joint_limits(robot)
        check_joint_limits("当前位置", latest.jt_cur_pos, ranges)
        target_joints = solve_target(robot, pose, list(latest.jt_cur_pos), ranges)
        try:
            code = robot.MoveL(
                pose, tool=0, user=0, joint_pos=target_joints,
                vel=SPEED_PERCENT, ovl=100.0, blendR=0.0,
            )
        except (Exception, KeyboardInterrupt) as exc:
            request_stop(robot, packet_type)
            if isinstance(exc, RemoteDisconnected):
                raise ValueError("运动连接关闭，未收到回执。请在现场核实停止状态。") from exc
            raise ValueError(f"悬停运动中断。{exc}") from exc
        if type(code) is not int or code != 0:
            request_stop(robot, packet_type)
            raise ValueError(f"MoveL 返回异常或拒绝运动，返回值 {code!r}。")
        try:
            error = wait_for_arrival(robot, packet_type, target_joints, 0, 0)
            final = wait_for_fresh_state(robot, packet_type)
            check_flange_context(final)
            actual = six_numbers(final.flange_cur_pos, "最终法兰位姿")
        except (Exception, KeyboardInterrupt) as exc:
            request_stop(robot, packet_type)
            raise ValueError(f"悬停到位确认中断。{exc}") from exc
        print(f"悬停已到位，最大关节偏差 {error:.3f}°。")
        print("实际法兰位姿（毫米、度）", [round(value, 3) for value in actual])
        print(f"法兰位置与指令位置相差 {math.dist(actual[:3], pose[:3]):.2f} mm。")
        return True


def main():
    parser = argparse.ArgumentParser(description="FR5 单点低速悬停执行")
    parser.add_argument("--surface", type=float, nargs=3, required=True)
    parser.add_argument("--angles", type=float, nargs=3, required=True)
    parser.add_argument("--clearance", type=float, required=True)
    args = parser.parse_args()
    code = 0
    try:
        execute_hover(args.surface, args.angles, args.clearance)
    except (Exception, KeyboardInterrupt) as exc:
        print(f"悬停执行结束。{exc}", file=sys.stderr)
        code = 1
    try:
        input("按回车关闭执行窗口。")
    except (EOFError, KeyboardInterrupt):
        pass
    return code


if __name__ == "__main__":
    raise SystemExit(main())
