from contextlib import contextmanager
from datetime import datetime
import math
import os
from pathlib import Path
import socket
import sys
import time


SDK_DIRECTORY = Path(os.environ.get("FR5_SDK_DIR") or Path(__file__).resolve().parent).resolve()
SDK_EXTENSION = SDK_DIRECTORY / "fairino" / "Robot.cp311-win_amd64.pyd"
CONTROLLER_IP = os.environ.get("FR5_CONTROLLER_IP", "").strip()
STATE_TIMEOUT = 3.0


def load_sdk():
    if sys.version_info[:2] != (3, 11):
        raise ValueError("采集需要与原 SDK 匹配的 Python 3.11。")
    if not SDK_EXTENSION.is_file():
        raise ValueError(f"找不到原 SDK 扩展 {SDK_EXTENSION}")
    sys.path.insert(0, str(SDK_DIRECTORY))
    try:
        from fairino import Robot
    except ImportError as error:
        raise ValueError(f"原 SDK 导入失败：{error}") from error
    finally:
        sys.path.pop(0)
    if Path(Robot.__file__).resolve() != SDK_EXTENSION.resolve():
        raise ValueError(f"加载到了其他 SDK：{Robot.__file__}")
    return Robot


def wait_for_fresh_state(robot, packet_type, timeout=STATE_TIMEOUT):
    # 使用收到的新状态帧确认连接有效。
    # 从同一帧读取关节角、工具号和工件坐标号。
    previous = robot.robot_state_pkg
    previous_count = previous.frame_cnt if isinstance(previous, packet_type) else None
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        current = robot.robot_state_pkg
        if isinstance(current, packet_type):
            state = packet_type.from_buffer_copy(current)
            if state.frame_head == 0x5A5A and state.frame_cnt != previous_count:
                return state
        time.sleep(0.02)
    raise ValueError("未收到更新的控制器状态帧。请检查连接后重试。")


@contextmanager
def robot_connection():
    if not CONTROLLER_IP:
        raise ValueError("未设置 FR5_CONTROLLER_IP，离线模式不连接机械臂。")
    sdk = load_sdk()
    previous_timeout = socket.getdefaulttimeout()
    try:
        socket.setdefaulttimeout(STATE_TIMEOUT)
        robot = sdk.RPC(CONTROLLER_IP)
        try:
            socket.setdefaulttimeout(STATE_TIMEOUT)
            yield robot, sdk.RobotStatePkg
        finally:
            robot.CloseRPC()
    finally:
        socket.setdefaulttimeout(previous_timeout)


def read_joint_limits(robot):
    result = robot.GetJointSoftLimitDeg()
    if not isinstance(result, (tuple, list)) or len(result) != 2 or result[0] != 0:
        raise ValueError(f"无法读取当前关节软限位，SDK 返回 {result!r}。")
    limits = result[1]
    if (
        not isinstance(limits, (tuple, list))
        or len(limits) != 12
        or not all(type(value) in (int, float) and math.isfinite(value) for value in limits)
    ):
        raise ValueError("控制器返回了无效的关节软限位。")
    ranges = list(zip(limits[::2], limits[1::2]))
    if any(low > high for low, high in ranges):
        raise ValueError("控制器返回的关节软限位顺序无效。")
    return ranges


def check_joint_limits(label, angles, ranges):
    if len(angles) != len(ranges) or not all(map(math.isfinite, angles)):
        raise ValueError(f"{label}的关节角无效。")
    for axis, (angle, (low, high)) in enumerate(zip(angles, ranges), 1):
        if not low <= angle <= high:
            raise ValueError(f"{label}的 J{axis} 为 {angle:.3f}°，超出软限位 {low:g}° 到 {high:g}°。")


def read_current_point():
    with robot_connection() as (robot, packet_type):
        state = wait_for_fresh_state(robot, packet_type)
        if state.robot_state != 1:
            raise ValueError("控制器报告机械臂未停止。请等待停稳后重新采集。")
        angles = list(state.jt_cur_pos)
        check_joint_limits("当前位置", angles, read_joint_limits(robot))
        return {
            "joints_deg": angles,
            "source": "FR5 控制器状态读取",
            "saved_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "tool": state.tool,
            "workpiece": state.user,
        }
