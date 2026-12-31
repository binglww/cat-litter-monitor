# 配置指南

本文档面向部署与使用用户，说明 `.env` 环境变量、摄像头接入与校准、网页端监测参数、登录鉴权、通知推送及手机小组件接口的完整配置方式。

---

## 一、配置生效机制（先看这一条）

系统的配置分为两类：

1. **基础运行配置（读取 `.env`，修改后需重启生效）**：
   - 宿主机映射端口 `CLM_HOST_PORT`、数据目录 `CLM_DATA_DIR`、运行模式 `CLM_MODE`、登录鉴权开关 `CLM_AUTH_ENABLED` 等。
2. **监测、摄像头与推送配置（保存在 `data/litter_monitor.db`，网页端修改即热生效）**：
   - **首次启动**时，系统会把 `.env` 中的模型路径、帧率、阈值与 `CLM_VIDEO_SOURCE` 导入 SQLite；
   - **此后以数据库中的值为准**，直接在网页「设置」中修改并保存即可生效（无需重启服务），`.env` 中已导入的监测项也可按需移除。

---

## 二、`.env` 环境变量完整参考

复制 `.env.example` 为 `.env` 后按需修改：

### 1. 基础与端口
| 变量名 | 默认值 | 说明 |
| --- | --- | --- |
| `CLM_HOST_PORT` | `18080` | Docker 宿主机映射端口（容器内仍监听 `8080`） |
| `CLM_DATA_DIR` | `./data` | 持久化数据目录（数据库、录像、截图、模型均存于此；Docker 内固定映射为 `/data`） |
| `CLM_MODE` | `full` | 运行模式：`full`（完整监测）；`collector`（仅运动触发录像与自动抽帧，适合前期纯攒训练集） |

### 2. 摄像头初始地址
| 变量名 | 默认值 | 说明 |
| --- | --- | --- |
| `CLM_VIDEO_SOURCE` | 空 | 初始 RTSP 地址（如 `rtsp://用户名:密码@192.168.1.100:554/stream2`）；开启登录后也可留空，启动后在网页中配置 |
| `CLM_RTSP_TRANSPORT` | `tcp` | RTSP 传输协议：`tcp`（推荐，抗丢包花屏）或 `udp` |

### 3. 视觉模型与性能
| 变量名 | 默认值 | 说明 |
| --- | --- | --- |
| `CLM_POSE_BACKEND` | `onnx_pose` | 视觉后端：`onnx_pose`（6 关键点姿态模型，推荐）、`yolo_cat`（通用猫检测兜底） |
| `CLM_MODEL_PATH` | `models/cat_pose_v2.onnx` | 相对 `CLM_DATA_DIR` 的模型路径（放在 `./data/models/` 下） |
| `CLM_MODEL_IMGSZ` | `320` | 模型输入尺寸（6 关键点模型为 `320`，通用 `yolo11n_cat.onnx` 为 `640`） |
| `CLM_CAT_CONF_THRES` | `0.40` | 猫检测置信度阈值（偏高可减少误报，偏低可提高夜间召回） |
| `CLM_NUM_THREADS` | `2` | ONNX Runtime CPU 推理线程数（轻量 4 核主机建议保持 `2`） |
| `CLM_MODEL_IDLE_UNLOAD_SEC` | `180.0` | 无运动多少秒后自动卸载模型释放内存 |

### 4. 登录鉴权
| 变量名 | 默认值 | 说明 |
| --- | --- | --- |
| `CLM_AUTH_ENABLED` | `false` | 是否开启网页登录鉴权（公网或内网穿透访问**强烈建议设为 `true`**） |
| `CLM_ADMIN_PASSWORD` | 空 | 首次开启鉴权时的初始管理员密码（至少 8 位）；留空会自动生成随机密码并在启动日志中打印一次 |
| `CLM_RESET_ADMIN_PASSWORD` | `false` | 忘记密码时设为 `true` 重启即可重新初始化密码，**重置完成后务必改回 `false`** |

---

## 三、摄像头接入、四角校准与砂盆标尺

启动服务后打开 `http://<主机IP>:18080`，进入 **「设置 → 砂盆与设备」**：

### 1. 配置 RTSP 视频流
- 建议使用摄像头的**子码流**（如 `640×480` H.264、`10 fps`），既省 CPU 与磁盘空间，对 320×320 视觉模型已完全足够。
- 点击「RTSP 设置」，填入完整地址 `rtsp://用户名:密码@主机:端口/路径`，点击「连接并保存」。系统收到第一帧画面后才会切换并写入数据库，连接失败自动保留原配置。
- 如出现花屏或偶发卡顿，可在「RTSP 高级配置」切换 `TCP / UDP`（只改协议时地址留空即可沿用现有凭据）。
- 界面中仅展示主机和端口以防泄密；完整地址保存在 `data/litter_monitor.db`，备份数据库时请注意保护。

### 2. 砂盆四角单应性校准（必做）
- 在实时画面中，按顺序将 4 个角点拖拽到**猫砂盆内部砂面的四个内角**（跳过盆沿厚度），保存后即建立 3×3 九宫格透视映射（画面左上角为 `R1C1`，右下角为 `R3C3`）。
- 每次移动摄像头位置或更换砂盆后，请重新核对四角。

### 3. 砂盆标尺与入口方向（可选）
- 填写砂盆实际内径宽高（cm）与入口方位，用于热力图方位标注以及通知推送中的“靠近入口 / 内侧”等人类可读描述。

---

## 四、网页端监测与录像参数说明

以下参数均可在网页 **「设置」** 中修改并热生效（无需重启）：

### 1. 采样帧率与行为识别
| 参数 | 默认值 | 含义与调优建议 |
| --- | --- | --- |
| 空闲采样帧率 `idle_fps` | `2.0` | 无运动时的运动检测频率，保持 `2` 即可 |
| 活动采样帧率 `active_fps` | `3.0` | 检测到猫进入后的识别帧率；性能充裕时可设为 `5.0` 获取更细粒度动作 |
| 入盆确认时长 `enter_confirm_sec` | `2.0s` | 连续检测到猫多久才算有效进盆，过滤边缘瞬时误检 |
| 蹲姿确认时长 `squat_confirm_sec` | `5.0s` | 有效静止蹲姿持续满此时长才确认为排泄 |
| 离盆宽限时长 `exit_grace_sec` | `12.0s` | 猫短暂遮挡或离开后很快返回，合并为同一次进盆记录 |
| 静止度阈值 `stillness_std_max` | `0.045` | 蹲姿期间关键点位移标准差上限，越大越宽松 |
| 弓背压缩比 `spine_compression_ratio` | `0.86` | 脊柱弦长/链长比低于此值判定为弓背蹲姿 |
| 刨砂光流阈值 `anterior_flow_dig_threshold` | `1.6` | 前半身归一化光流超过此值判定为刨砂/埋砂而非排泄 |
| 姿态模型与置信度 | `cat_pose_v2.onnx` / `0.40` | 可在网页直接切换 `./data/models/` 下的 `.onnx` 模型，保存后自动热加载 |

### 2. 录像、抽帧与保留周期
- **自动录像（`record_clips`）**：开启后在有运动时录制 H.264 MP4 片段（含 `4s` 预录与 `8s` 延录），方便事后核对。关闭后仍正常识别事件与保存快照。
- **自动抽帧（`auto_extract_dataset_frames`）与抽帧间隔（`dataset_sample_interval_sec`）**：
  - 准备微调自家猫咪模型时开启，间隔设为 `1.5 ~ 2.0s`；
  - 模型稳定后可调大到 `4.0 ~ 5.0s` 或直接关闭以节省磁盘（抽帧图片存于 `data/dataset_raw/`，不会自动清理）。
- **保留时间**（系统每小时自动清理过期文件，不影响数据库中的历史如厕统计）：
  - **录像（`clip_retention_days`）**：默认 `30` 天；如果想攒多月录像用于后续训练，可调大至 `60 ~ 90` 天（每天约 50 MB）。
  - **快照（`snapshot_retention_days`）**：默认 `180` 天（体积很小，几百张仅二三十 MB）。
  - **设备日志（`health_log_retention_days`）**：默认 `30` 天。

### 3. 告警规则
- **频繁进盆告警**：统计时长默认 `60 分钟`，触发次数默认 `3 次`（包含进盆未排泄），用于及时发现尿频或尿闭前兆。
- **长时间未排泄提醒**：默认 `20 小时`（仅在过去 24 小时摄像头在线率 ≥ 90% 时触发，避免断网误报）。
- **摄像头离线告警**：连续断流默认 `30 秒` 触发，恢复在线后自动发送恢复提醒。

---

## 五、登录鉴权与公网访问

1. 在 `.env` 中设置 `CLM_AUTH_ENABLED=true`，可选填写 `CLM_ADMIN_PASSWORD`（至少 8 位），重启服务。
2. 如未填密码，查看容器日志（`docker compose logs`）获取一次性随机初始密码；登录后前往 **「设置 → 安全与接口」** 修改密码，并可移除 `.env` 中的明文密码（数据库仅存加盐哈希）。
3. 浏览器会话采用 `HttpOnly Cookie`，有效期 7 天；修改密码或重启服务会注销所有旧会话。
4. 通过公网访问时，请配合反向代理（Nginx / Caddy / Cloudflare Tunnel / Tailscale 等）启用 HTTPS，并正确转发 `X-Forwarded-Proto`。
5. **忘记密码**：在 `.env` 设置 `CLM_RESET_ADMIN_PASSWORD=true` 重启，按第 1 步重新初始化密码后，**立即改回 `false`**。

---

## 六、基础配置与通知推送

### 1. 基础配置（站点名称与系统地址）
在 **「设置 → 基础配置」** 中可自定义：
- **站点名称**：用于网页标题、登录页与推送消息标题。
- **系统访问地址**：填写手机可访问的 HTTP/HTTPS 地址（如 `https://cat.example.com` 或内网 IP）。配置后，推送通知可点击直达对应事件详情页，Bark 也可附带现场缩略图（临时链接 5 分钟后自动失效）。

### 2. 配置通知渠道
在 **「设置 → 通知推送」** 中可添加多个推送渠道，每个渠道支持独立勾选提醒事件、夜间免打扰时段、是否允许重要告警穿透免打扰，以及一键「发送测试消息」。

支持渠道与地址格式：

| 渠道 / 格式 | 填写说明 |
| --- | --- |
| **Bark** | 填写 Bark 设备推送地址，如 `https://api.day.app/<设备密钥>` |
| **通用 JSON Webhook** | 任意接收 `POST application/json` 的地址（包含事件、优先级、时间、标题、正文与可选缩略图） |
| **企业微信机器人** | 群机器人完整 Webhook 地址 |
| **飞书机器人** | 未开启签名校验的飞书群机器人地址 |
| **钉钉机器人** | 无需加签的钉钉群机器人地址 |
| **Server酱** | 包含 SendKey 的完整 `.send` 地址 |
| **Gotify** | 包含应用令牌的 `/message?token=...` 地址 |
| **ntfy** | 主题地址，如 `https://ntfy.sh/<主题名>` |
| **Telegram Bot** | `https://api.telegram.org/bot<TOKEN>/sendMessage`（同时填写 `Chat ID`） |

---

## 七、手机桌面小组件只读接口

开启登录后，可在 **「设置 → 安全与接口」** 为手机小组件（如 iOS Scriptable、Android KWGT、Home Assistant 等）创建专用 **API Key**：
- Key 仅在创建时显示一次，数据库只保存哈希；退出登录、改密或重启均不影响 Key 有效性，可随时单独吊销。
- 仅拥有以下 3 个 `GET` 只读权限，无法修改数据、查看实时画面或下载录像。
- 请求头传入 `X-API-Key: <你的Key>` 或 `Authorization: Bearer <你的Key>`：

| 接口 | 说明 |
| --- | --- |
| `GET /api/widget/summary?limit=5` | 今日确认次数、嘘嘘/噗噗计数、距上次排泄小时数、最近 1～20 条记录、摄像头状态与未读告警数 |
| `GET /api/widget/latest.jpg` | 最近一次确认排泄的缩略图（宽 ≤ 320 px，无图返回 404） |
| `GET /api/widget/heatmap?days=7` | 最近指定天数的九宫格落点分布（默认 30 天） |

调用示例：

```bash
curl -H "X-API-Key: <你的API_KEY>" "http://127.0.0.1:18080/api/widget/summary?limit=3"
```

---

## 八、本地开发与直接运行（非 Docker）

适合在 macOS 或 Linux 上直接运行与二次开发（建议 Python 3.11～3.13 + Node.js 20+）：

```bash
# 1. 安装后端依赖
python3 -m venv .venv
.venv/bin/pip install -r backend/requirements.txt

# 2. 构建前端静态资源
npm --prefix frontend ci
npm --prefix frontend run build

# 3. 启动服务（确保 .env 与 data/models/ 已就绪）
./scripts/run_mac.sh full
# 或直接用 uvicorn 启动：
# PYTHONPATH=backend .venv/bin/uvicorn app.main:app --host 0.0.0.0 --port 8080 --workers 1
```

运行测试：

```bash
PYTHONPATH=backend .venv/bin/pytest -q
```

### 项目目录说明
- `backend/`：FastAPI 服务、RTSP 采集、状态机、单应性融合、P2 分类器与 SQLite 持久化
- `frontend/`：React 19 + TypeScript + Vite + Tailwind CSS v4 监控看板与内置标注工作台
- `scripts/`：数据集整理、P2 分类器训练、性能压测与本地启动脚本
- `tests/`：后端单元与集成测试
- `data/`（运行期目录，已忽略）：数据库、录像、截图、标注与模型权重

