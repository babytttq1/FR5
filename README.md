# FR5 人机递物项目

用文字指定桌面目标，Grounding DINO Tiny 在彩色图中框选目标，固定在桌架上的 RealSense D435i 提供对齐深度。程序从目标表面取一个有效点，通过现场标定将它转换到 FR5 基座坐标系。当前阶段支持坐标与悬停预览、点位管理和路线调试。尚未实现完整物体姿态估计、自动抓取或动态递物。

## 第一次运行（Windows 64 位）

1. 安装带 Python Launcher 和 Tk 的 Python 3.11 x64。下载 [ZIP](https://github.com/babytttq1/FR5/archive/refs/heads/main.zip) 后解压到短路径，例如 `C:\FR5`，或运行 `git clone https://github.com/babytttq1/FR5.git`。
2. 双击 `setup.cmd`。它在本目录建立独立的 `.venv`，运行源码检查，在临时目录保存两个模拟点并预览 A → B → A。看到“通过”即可。只调试点位与路线预览可先停在这一步，不需要 SDK、模型或设备。
3. 以后双击 `Offline Check.cmd` 可重复检查。要试自己的点位名称，在项目目录打开 PowerShell，执行下面的离线示例。示例点只用于验证数据读写。

```powershell
.\.venv\Scripts\python.exe fr5_points.py --file data/demo.json add A 0 0 0 0 0 0
.\.venv\Scripts\python.exe fr5_points.py --file data/demo.json add B 1 2 3 4 5 6
.\.venv\Scripts\python.exe fr5_points.py --file data/demo.json preview A,B
```

## 视觉调试

在项目目录打开 PowerShell，安装视觉依赖并检查合成深度、坐标变换与悬停计算。此项自检无需硬件或模型。

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -X utf8 offline_check.py --vision
```

双击 `Download Models.cmd` 下载 [Grounding DINO Tiny](https://huggingface.co/IDEA-Research/grounding-dino-tiny) 到 `grounding_demo/model/`，权重约 689 MB。脚本依次尝试 Hugging Face 与 ModelScope，按本项目使用的 SHA-256 校验。网络受限时可将同版本文件手动放入该目录，重新执行以校验。推理在本机运行，优先使用可用的 CUDA，亦可使用 CPU。

| 想调试的功能 | 启动文件 | 检查内容 |
| --- | --- | --- |
| 单张图片检测 | `grounding_demo/Grounding DINO.cmd` | 选自己的图片，输入 `a computer mouse` 或 `a soda can` |
| D435i 预览 | `realsense_preview/RealSense Preview.cmd` | 查看彩色和深度图，使用前关闭 Viewer 及其他占用相机的程序 |
| 相机到基座标定 | `camera_calibration/FR5 Camera Calibration.cmd` | 采集相同物理点的两组 XYZ，区分标定点和独立验证点，计算并保存转换 |
| 文字识别和三维定位 | `grounding_realsense/Grounding RealSense.cmd` | 观察框、采样点与相机 XYZ，有本地标定后显示基座 XYZ |
| 保存、查看及删除点位 | `FR5点位工具.cmd` | 菜单 5 包含真实执行流程，仅预览请用上面的 preview 命令 |
| 手部跟踪（独立实验） | `FR5手部跟踪.cmd` | 普通摄像头和 MediaPipe，先按下方安装 |

可选手部跟踪模块使用独立模型。

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-hand.txt
.\.venv\Scripts\python.exe download_models.py --hand
```

## 标定和现场配置

- 固定外置相机，建议用分布在工作区的 6 组以上标定点，另留独立验证点。转换为 `base_mm = rotation @ camera_mm + translation_mm`。移动相机、支架或基座后需要重新标定。测得的 XYZ 代表可见表面采样点，检测框可能含背景。
- 位置 X、Y、Z 用毫米，末端姿态 RX、RY、RZ 用度。姿态要单独核对，不能把位置数值填到角度栏里。悬停预览沿基座 +Z 增加高度。
- 公开版默认未设置控制器地址。采集和执行需要另备匹配的 FAIRINO Windows SDK（实验环境为 2.0.8 / robot 3.7.8）。`FR5_SDK_DIR` 指向含 `fairino/Robot.cp311-win_amd64.pyd` 的 windows 目录，`FR5_CONTROLLER_IP` 仅在现场按实际设备设置。可用 `FR5_POINT_PYTHON` 和 `FR5_VISION_PYTHON` 指定两个解释器的绝对路径，默认均使用仓库的 `.venv\Scripts\python.exe`。
- **真实运动入口**包括点位菜单 5、`execute`、`move_a_to_b.py` 和悬停执行窗口。前往起点的 MOVE 和执行路线的 RUN 均可触发真实运动。远程调试请保持离线，使用自检和 preview。路线预览只列顺序，逆解通过也不能证明路径无碰撞。
- 分享版使用本机重新采集的 A、B 点代替早期示例的固定关节角，通过共用路线检查执行。分享版路线和悬停速度参数均为 5%，与实验机上原有的路线参数 50% 有区别。实际悬停运动尚未在本分享版验证。
- SDK、模型权重、个人照片、采集日志、点位库和现场标定结果均不随仓库分发。请勿提交本地配置和采集数据。
