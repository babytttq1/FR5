from contextlib import contextmanager, nullcontext
from http.client import RemoteDisconnected
import math
import msvcrt
import sys
import time
from xmlrpc.client import ServerProxy, Transport

from fr5_capture import (
    CONTROLLER_IP,
    SDK_DIRECTORY,
    STATE_TIMEOUT,
    check_joint_limits,
    read_joint_limits,
    robot_connection,
    wait_for_fresh_state,
)


SPEED_PERCENT = 5.0
POSITION_TOLERANCE = 0.2
SEGMENT_TIMEOUT = 90.0
# The controller counts payload bytes after the five-byte header.
FRAME_HEADER_SIZE = 5


class SingleRequestTransport(Transport):
    def request(self, host, handler, request_body, verbose=False):
        # Do not reuse idle connections or retry a request with an unknown outcome.
        try:
            return self.single_request(host, handler, request_body, verbose)
        finally:
            self.close()


@contextmanager
def route_lock():
    lock_path = SDK_DIRECTORY / "data" / ".route-execution.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+b") as lock:
        lock.seek(0)
        try:
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as error:
            raise ValueError("已有一个路线执行进程。") from error
        yield


def validate_context(points, names):
    tool, workpiece = points[names[0]]["tool"], points[names[0]]["workpiece"]
    for name in names:
        point = points[name]
        context = point["tool"], point["workpiece"]
        if any(number is None or not 0 <= number <= 14 for number in context):
            raise ValueError(f"点位 {name} 缺少有效的工具号或工件坐标号。请重新采集或补齐这两项。")
        if context != (tool, workpiece):
            raise ValueError(f"点位 {name} 的工具号或工件坐标号与起点不同。")
    return tool, workpiece


def check_route_limits(robot, points, names):
    ranges = read_joint_limits(robot)
    for name in names:
        check_joint_limits(f"点位 {name} ", points[name]["joints_deg"], ranges)


def position_error(state, target):
    angles = tuple(state.jt_cur_pos)
    if len(angles) != len(target) or not all(map(math.isfinite, angles)):
        raise ValueError("控制器返回了无效的关节角。")
    return max(abs(actual - expected) for actual, expected in zip(angles, target))


def check_feedback(state, tool, workpiece):
    packet_size = state.data_len + FRAME_HEADER_SIZE
    packet_type = type(state)
    last_required = packet_type.safety_stop1_state
    if packet_size < last_required.offset + last_required.size:
        raise ValueError("控制器状态帧太短，无法核对运动状态。")
    if state.EmergencyStop or state.safety_stop0_state or state.safety_stop1_state or state.collisionState:
        raise ValueError("控制器检测到急停、安全停止或碰撞。")
    if state.main_code or state.sub_code:
        raise ValueError(f"控制器有故障，主码 {state.main_code}，子码 {state.sub_code}。")
    if state.robot_mode != 0:
        raise ValueError("控制器处于手动模式。执行路线需要在现场选择自动模式。")
    if state.robot_state not in (1, 2):
        raise ValueError("控制器处于暂停、拖动或未知运动状态。")
    if (state.tool, state.user) != (tool, workpiece):
        raise ValueError(f"控制器工具号/工件号为 {state.tool}/{state.user}，路线使用 {tool}/{workpiece}。")
    enable_field = packet_type.rbtEnableState
    if packet_size < enable_field.offset + enable_field.size:
        return False
    if state.rbtEnableState != 1:
        raise ValueError("控制器未报告已使能。")
    return True


def check_idle(state, tool, workpiece):
    enable_reported = check_feedback(state, tool, workpiece)
    if state.program_state != 1 or not stopped(state) or state.motion_done != 1:
        raise ValueError("控制器正在运行程序或机械臂尚未停稳。")
    return enable_reported


def check_position(state, name, target):
    error = position_error(state, target)
    if error > POSITION_TOLERANCE:
        raise ValueError(f"机械臂不在 {name}，最大关节偏差 {error:.2f}°，允许 {POSITION_TOLERANCE:.1f}°。")


def stopped(state):
    return state.robot_state == 1 and state.mc_queue_len == 0


def wait_for_arrival(robot, packet_type, target, tool, workpiece):
    deadline = time.monotonic() + SEGMENT_TIMEOUT
    stable_frames = 0
    while (remaining := deadline - time.monotonic()) > 0:
        state = wait_for_fresh_state(robot, packet_type, timeout=min(STATE_TIMEOUT, remaining))
        check_feedback(state, tool, workpiece)
        error = position_error(state, target)
        if stopped(state) and state.motion_done == 1 and error <= POSITION_TOLERANCE:
            stable_frames += 1
            if stable_frames == 3:
                return error
        else:
            stable_frames = 0
    raise ValueError(f"{SEGMENT_TIMEOUT:g} 秒内未确认到位。")


def request_stop(robot, packet_type):
    try:
        code = robot.StopMotion()
        if type(code) is not int or code != 0:
            raise ValueError(f"StopMotion 返回 {code!r}")
        deadline = time.monotonic() + STATE_TIMEOUT
        while (remaining := deadline - time.monotonic()) > 0:
            state = wait_for_fresh_state(robot, packet_type, timeout=remaining)
            if stopped(state):
                print("控制器已回报停止，路线已中止。", file=sys.stderr)
                return
        raise ValueError("未收到停止状态")
    except (Exception, KeyboardInterrupt) as error:
        print(f"无法确认机械臂已停止（{error}）。若仍在运动，请立即使用现场急停。", file=sys.stderr)


def run_segment(robot, packet_type, target, tool, workpiece):
    try:
        code = robot.MoveJ(target, tool=tool, user=workpiece, vel=SPEED_PERCENT, blendT=0.0)
    except (Exception, KeyboardInterrupt) as error:
        request_stop(robot, packet_type)
        message = "操作员中止" if isinstance(error, KeyboardInterrupt) else str(error)
        if isinstance(error, RemoteDisconnected):
            message = "控制器关闭命令连接，未收到回执；程序未重发指令"
        raise ValueError(f"路线执行中止：{message}。") from error
    if type(code) is not int:
        request_stop(robot, packet_type)
        raise ValueError(f"MoveJ 返回异常值 {code!r}。")
    if code != 0:
        raise ValueError(f"控制器拒绝该段运动，MoveJ 返回 {code}。")
    try:
        return wait_for_arrival(robot, packet_type, target, tool, workpiece)
    except (Exception, KeyboardInterrupt) as error:
        request_stop(robot, packet_type)
        message = "操作员中止" if isinstance(error, KeyboardInterrupt) else str(error)
        raise ValueError(f"路线执行中止：{message}。") from error


def move_to_start(robot, packet_type, state, name, point):
    current_angles = tuple(state.jt_cur_pos)
    target = point["joints_deg"]
    angles_text = "  ".join(f"J{axis}={angle:.3f}°" for axis, angle in enumerate(current_angles, 1))
    print(f"当前关节角  {angles_text}")
    print(f"机械臂不在起点 {name}，最大关节偏差 {position_error(state, target):.2f}°。")
    print(f"请现场确认当前位置到 {name} 这一段的路径、人员已退出、机器人已使能且急停可用。")
    if input(f"输入 MOVE 确认先移动到 {name}（直接回车取消）：").strip() != "MOVE":
        print("已取消前往起点，路线未执行。")
        return False

    tool, workpiece = point["tool"], point["workpiece"]
    ranges = read_joint_limits(robot)
    latest = wait_for_fresh_state(robot, packet_type)
    check_idle(latest, tool, workpiece)
    if position_error(latest, current_angles) > POSITION_TOLERANCE:
        raise ValueError("确认前后机械臂位置已变化，请重新检查当前位置到起点的路径。")
    check_joint_limits("当前位置", latest.jt_cur_pos, ranges)
    check_joint_limits(f"起点 {name} ", target, ranges)
    print(f"正在前往起点 {name}。", flush=True)
    error = run_segment(robot, packet_type, target, tool, workpiece)
    print(f"已到起点 {name} 并停稳，最大关节偏差 {error:.3f}°。")
    return True


def execute_route(points, names, check_only=False):
    tool, workpiece = validate_context(points, names)
    first_name = names[0]
    first_point = points[first_name]
    lock = nullcontext() if check_only else route_lock()
    # Keep the SDK motion wrappers and use a fresh HTTP connection for each request.
    transport = SingleRequestTransport(headers=(("Connection", "close"),))
    with lock, robot_connection() as (robot, packet_type), ServerProxy(
        f"http://{CONTROLLER_IP}:20003", transport=transport
    ) as proxy:
        with robot.robot:
            pass
        robot.robot = proxy
        problems = []
        try:
            check_route_limits(robot, points, names)
        except ValueError as error:
            problems.append(str(error))
        try:
            state = wait_for_fresh_state(robot, packet_type)
            enable_reported = check_idle(state, tool, workpiece)
            start_error = position_error(state, first_point["joints_deg"])
            if check_only:
                check_position(state, first_name, first_point["joints_deg"])
        except ValueError as error:
            problems.append(str(error))
        if problems:
            raise ValueError(" ".join(problems))
        if not enable_reported:
            print("状态帧不含使能字段，请在现场核实使能状态。")
        if start_error > POSITION_TOLERANCE:
            if not move_to_start(robot, packet_type, state, first_name, first_point):
                return
        print(f"起点 {first_name} 已核对，工具号/工件号 {tool}/{workpiece}。")
        if check_only:
            print("就绪检查结束。")
            return
        print(f"即将按所列顺序执行关节运动，速度参数 {SPEED_PERCENT:g}%。")
        print("请现场确认各段路径已验证、人员已退出、机器人已使能，并保持急停可用。")
        if input("输入 RUN 确认执行（直接回车取消）：").strip() != "RUN":
            print("已取消路线。")
            return
        for index, (start, end) in enumerate(zip(names, names[1:]), 1):
            state = wait_for_fresh_state(robot, packet_type)
            check_idle(state, tool, workpiece)
            check_position(state, start, points[start]["joints_deg"])
            print(f"执行第 {index} 段  {start} → {end}", flush=True)
            target = points[end]["joints_deg"]
            if points[start]["joints_deg"] == target:
                print(f"已在 {end}，两点关节角相同。")
                continue
            error = run_segment(robot, packet_type, target, tool, workpiece)
            print(f"已到 {end}，最大关节偏差 {error:.3f}°。")
        print("路线执行完成。")
