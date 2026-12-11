# Robot Client — 多平台机器人 WebSocket 策略推理客户端

`robot_client` 是一个面向多机器人平台的通用 WebSocket 策略推理客户端，默认部署形态为**同一局域网内双机协作**（GPU 推理机运行服务端，机器人主机运行本客户端）。

- **平台与布局一一对应**：每个机器人平台的 20 维状态/动作顺序和相机键名严格对齐 `lerobot-xense` 驱动的原生 `observation_features` / `action_features`。
- **内置三大双臂平台**：
  - **BiFlexiv Rizon4 RT**（`bi_flexiv_rizon4_rt`，layout：`flexiv`，默认平台，内置 `forward-04-taccap`、`diagonal-02-taccap`）
  - **BiRebot B601 RT**（`bi_rebot_b601_rt`，layout：`rebot`，内置 `dm-taccap00-09`）
  - **BiElite CS66 RT**（`bi_elite_cs66_rt`，layout：`elite`，内置 `diagonal-08-taccap`）
- **默认实时推理**：默认 **30 Hz** 并开启 **RTC（Real-Time Chunking）**。每轮推理完成后，在下一控制 tick 用最新图像和 state 再次推理，不等待当前 chunk 快执行完；同时最多一个在途请求。服务端权重支持前缀条件化时自动发送已承诺动作前缀；不支持前缀时自动异步刷新无前缀 chunk；`use_length == 1` 或传 `--no-rtc` 时自动走同步执行。
- **采集与推理解耦**：独立线程按 **30 Hz** 采集并维护历史，推理读取最新完整快照；等待模型返回或动作队列为空时，采集仍继续。重复控制 tick 不会针对同一份快照重复发起推理。

## 安装

- 无硬件模拟（`--dry-run`）：需要 **Python >= 3.10**。
- 真机部署：在机器人宿主机已配置好的 **`lerobot-xense`** 环境中安装（**Python >= 3.12**，需已包含目标平台的机械臂、夹爪与相机驱动依赖）。
- WebSocket 依赖：`websockets>=15.0,<16`。

```bash
cd robot_client
python -m pip install .
```

## 运行前查看各平台 Layout

启动服务端前，可直接查看所有已注册平台的内置 recipe、20 维字段索引与全部相机键名（含腕部与头部相机，无需连接服务端或硬件）：

```bash
robot-client --list-platforms
```

## 快速启动（局域网双机）

以下 `<SERVER_IP>` 为局域网内 GPU 推理机的 IP（如 `10.142.1.1` 或 `192.168.1.100`）；若本机测试可省略 `--host`（默认 `127.0.0.1`）。

### 方式一：配合命令行策略服务（`deploy.serve_policy`）

**GPU 推理机（Server）**：

```bash
python -m deploy.serve_policy \
  --model_path <checkpoint_dir> \
  --host 0.0.0.0 \
  --port 8006
```

**机器人主机（Client，通过 `--recipe` 选择对应平台与工位）**：

```bash
# 1. BiFlexiv Rizon4 — forward-04 + TacCap（默认，layout: flexiv）
robot-client --host <SERVER_IP> --port 8006 --dry-run --max-steps 90
robot-client --host <SERVER_IP> --port 8006

# 2. BiFlexiv Rizon4 — diagonal-02 + TacCap（layout: flexiv）
robot-client --host <SERVER_IP> --port 8006 --recipe diagonal-02-taccap --dry-run --max-steps 90
robot-client --host <SERVER_IP> --port 8006 --recipe diagonal-02-taccap

# 3. BiRebot B601 — dm-taccap00-09（layout: rebot）
robot-client --host <SERVER_IP> --port 8006 --recipe dm-taccap00-09 --dry-run --max-steps 90
robot-client --host <SERVER_IP> --port 8006 --recipe dm-taccap00-09

# 4. BiElite CS66 — diagonal-08-taccap（layout: elite）
robot-client --host <SERVER_IP> --port 8006 --recipe diagonal-08-taccap --dry-run --max-steps 90
robot-client --host <SERVER_IP> --port 8006 --recipe diagonal-08-taccap

# 5. 关闭 RTC（同步 chunk 模式）或使用外部 recipe YAML
robot-client --host <SERVER_IP> --port 8006 --no-rtc --recipe /path/to/bench.yaml

# 6. 运行多轮有限步数 episode（每轮自动复位策略与机器人环境）
robot-client --host <SERVER_IP> --port 8006 --dry-run --num-episodes 2 --max-steps 45
```

### 方式二：配合离线网页控制台（`deploy.serve_console`）

同时支持 `action_policy` 与完整 `vla` 权重。

**GPU 推理机（Server）**：

```bash
python -m deploy.serve_console \
  --checkpoint-root outputs \
  --host 0.0.0.0 \
  --web-port 8080 \
  --port 8006
```

在局域网任意浏览器打开 `http://<SERVER_IP>:8080` 选择并加载权重（完整 VLA 权重另在页面输入任务文本）；待控制台显示模型就绪后，在**机器人主机（Client）**启动：

```bash
# 无硬件验证
robot-client --host <SERVER_IP> --port 8006 --dry-run --max-steps 90

# 真机推理（按需通过 --recipe 切换平台与工位）
robot-client --host <SERVER_IP> --port 8006 --recipe forward-04-taccap
```

> 完整 VLA 权重说明：
> - 连接**命令行服务**时需通过 `--task "..."` 传入任务文本，例如：`robot-client --host <SERVER_IP> --dry-run --task "Pick up the block"`。
> - 连接**离线网页控制台**时，服务端声明 `task_source=server`，客户端无需传 `--task`，在网页输入任务前会自动等待而不下发动作。

## 常用参数与安全提示

- **鉴权密钥**：服务端与客户端均支持 `--api-key` 或环境变量 `POLICY_API_KEY`。
- **服务端配置校验**：客户端默认使用服务端握手返回的 `robot_name` 发起 `reset`，并校验动作维度及相机 schema；如需额外断言服务端 `robot_name`，可传 `--robot-name <name>`。
- **硬件配置覆盖**：
  - 所有平台均支持 `--go-to-start` / `--no-go-to-start` 与自定义 `--recipe /path/to/bench.yaml`。
  - `bi_flexiv_rizon4_rt` 支持 `--left-robot-sn`、`--right-robot-sn`。
  - `bi_elite_cs66_rt` 支持 `--left-robot-ip`、`--right-robot-ip`。
- **RTC 调参**：默认开启 `--rtc`（可用 `--no-rtc` 关闭），控制频率由 `--control-hz` 指定（默认 `30.0`）。不传 `--rtc-trigger-remaining` 时连续重规划；显式传入该参数才会启用“剩余动作数不超过阈值时请求”的节流模式，范围为 `[0, use_length)`。已有启动命令若带此参数，移除即可使用连续重规划。
- **采集新鲜度**：`--observation-max-age` 默认 `0.1` 秒，检查采集线程最新快照的年龄；采集异常或最新快照过期时，主循环停止下发后续动作并退出。此阈值不是推理耗时上限；推理期间只要采集继续更新，最新快照仍可保持新鲜。RTC 请求自身的有效期另外从该请求使用的快照采集时间计算。
- **策略图像传输**：Linux 下默认设置策略 TCP socket 的发送节奏上限为 **48 MiB/s**（`--send-bandwidth-mib`），减少整帧原始图像突发发送对实时通信的影响。保留“推理完成后的下一控制 tick 使用最新观测”的连续 RTC，不增加固定推理间隔，也不改变图像、服务端协议或机械臂底层参数。非 Linux 系统会提示不支持 TCP pacing。降低该值会增加传输延迟，仍须满足 checkpoint 的 RTC 延迟预算。
- **RTC 延迟**：`--rtc-initial-delay-steps` 默认采用 checkpoint 支持的最大前缀长度（不超过 `use_length - 1`），无前缀策略默认 `2`；随后根据实际已执行步数更新估计。单次返回延迟超过支持范围时丢弃该结果，继续执行仍有效的旧队列，并用下一控制 tick 的新观测重试；不会执行未被前缀覆盖的迟到动作，也不会延长旧队列有效期。空队列推理超过观测新鲜度预算时也会报错，避免反复提交必然丢弃的请求。应检查端到端推理延迟，并使用支持相应延迟范围的 checkpoint。`--queue-wait-timeout`、`--recv-timeout`、`--stale-retry-timeout` 控制其他等待与重试超时。

> **真机运动安全提示**：
> - `bi_flexiv_rizon4_rt` 与 `bi_elite_cs66_rt` 在连接、复位及断开连接（含 `Ctrl-C` 或策略异常退出）时会驱动双臂回到初始/home 位姿。
> - `bi_rebot_b601_rt` 在 `reset_on_exit: true` 时断开连接会将双臂归零后再停止控制器。
> - 运行前请务必确保双臂运动范围内无障碍物。

## 各平台原生观测与动作布局（对齐 `lerobot-xense`）

每个平台的 20 维字段顺序与相机键名由 `lerobot-xense` 驱动的原生 `observation_features` / `action_features` 唯一决定：

| 平台 (`robot.type`) | Layout 名 | 内置 Recipe | 20 维 State / Action 顺序 | 腕部相机 (`observation.images.*`) | 头部相机 (`observation.images.*`) |
| --- | --- | --- | --- | --- | --- |
| `bi_flexiv_rizon4_rt` | `flexiv` | [forward-04-taccap.yaml](src/robot_client/recipes/forward-04-taccap.yaml)、[diagonal-02-taccap.yaml](src/robot_client/recipes/diagonal-02-taccap.yaml) | `left_tcp[0:9]` → `right_tcp[9:18]` → `left_gripper[18]` → `right_gripper[19]` | `left_wrist`、`right_wrist` | `head` |
| `bi_rebot_b601_rt` | `rebot` | [dm-taccap00-09.yaml](src/robot_client/recipes/dm-taccap00-09.yaml) | `left_tcp[0:9]` → `left_gripper[9]` → `right_tcp[10:19]` → `right_gripper[19]` | `left_left_wrist`、`right_right_wrist` | `head` |
| `bi_elite_cs66_rt` | `elite` | [diagonal-08-taccap.yaml](src/robot_client/recipes/diagonal-08-taccap.yaml) | `left_tcp[0:9]` → `left_gripper[9]` → `right_tcp[10:19]` → `right_gripper[19]` | `left_wrist`、`right_wrist` | `head` |

- **TCP 语义**：每臂 9 维为绝对位置 `x/y/z` + 旋转矩阵前两列 `r1–r6`（下发前自动校验有限值与 6D 旋转非退化）。
- **夹爪语义**：TacCap 归一化位置（`0` 闭合，`1` 张开），下发前裁剪到 `[0, 1]` 并在后续 RTC 前缀中复用同一份动作。
- **头部相机**：完整 VLA 模式自动按服务端 `history_memory` / `history_stride`，从独立的 30 Hz 采集历史组装 `head` → `observation.images.head`。

### 采集、历史与推理快照

每个 episode 在机器人复位完成后启动一个采集线程，由它独占调用 `get_observation()`。一次读取返回的 state、腕部图像、当前头部图像会被复制为只读快照；历史末帧就是该快照中的当前头部图像。推理取走整份快照引用，后续采集不会改写它。这里保证的是同一次 `get_observation()` 返回结果的一致性，不提供相机与机械臂的硬件同步。

VLA 头部历史队列容量为 `history_memory * history_stride + 1`。例如 `history_memory=3`、`history_stride=30` 时，最多保留 **91 帧**，每次请求发送相对当前观测约 **[-3, -2, -1, 0] 秒**的 **4 帧**。根据单调采集时间戳选择最接近目标时刻的已有帧，启动时不足的历史用最早帧补齐。采集耗时超过周期时跳过错过的时隙，不突发补采；因此 30 Hz 是目标频率，实际仍取决于设备读取耗时和线程调度。

发布和读取快照只在短锁内交换引用；图像复制在采集侧锁外完成，历史图像堆叠、编码与网络请求在推理侧完成。采集次数不会计入 RTC 的已执行动作步数，RTC delay 仍受服务端 checkpoint 声明约束。采集固定采用 30 Hz 时间基准，`--control-hz` 不会改变它；训练 FPS 应与采集频率匹配。

每轮结束先停止并等待采集线程，再进入下一轮复位或断开设备；下一轮重新建立空历史队列。客户端内部接口直接使用 `ObservationSnapshot`，已移除旧的控制循环历史缓冲接口。

### 扩展新的机器人平台

接入其他机器人平台只需三步，无需改动传输层、执行器或主循环：

1. 在 `src/robot_client/platforms/` 下新增平台模块，声明对应 `lerobot-xense` 原生顺序的 `RobotLayout` 并实现 `RobotPlatform` 子类。
2. 在 [platforms/\_\_init\_\_.py](src/robot_client/platforms/__init__.py) 中调用 `register_platform(...)` 注册该平台的 `robot_type`。
3. 准备对应 `robot.type` 的 YAML recipe（放入 `src/robot_client/recipes/` 或通过 `--recipe /path/to/bench.yaml` 指定）。

## 无硬件测试与联调验证

```bash
cd robot_client
python -m pip install -e '.[dev]'
python -m pytest -v tests
python scripts/e2e_verify.py
```

测试套件自带协议一致的本地 WebSocket 测试服务端（无需任何模型权重或机器人 SDK）；本地允许回环 TCP 时走真实 TCP，在受限沙箱中自动回退到进程内字节传输。如需将测试直接指向外部策略服务端源码目录，可设置环境变量 `POLICY_SERVER_REPO=/path/to/server_repo`。
