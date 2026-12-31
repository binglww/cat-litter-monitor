# AGENTS.md

> 本文件面向 AI 编程代理与贡献者，定义了本仓库的开发约束、代码风格、反过度防御原则与协作规范。动手改代码前请先阅读本文档，涉及 UI 改动须同步遵循 [DESIGN.md](./DESIGN.md)，功能规划参考 [ROADMAP.md](./ROADMAP.md)。

---

## 1. 反过度防御性编程（核心约束）

本仓库追求**直接、克制、可读、易维护**的工程代码，**严禁过度防御性编程**：

1. **只在外边界做校验，不在内部代码层层设防**
   - 仅在真正不可信的外部边界（HTTP 请求入参、环境变量、RTSP 断流、磁盘 I/O）做校验与容错。
   - 内部函数、已通过 Pydantic / TypeScript 类型约束的数据，**不要**反复写冗余的 `if x is None`、`getattr(obj, "a", None)`、`isinstance(...)` 或无意义的兜底默认值。
2. **禁止吞异常与宽泛 `except Exception`**
   - 不要为了“防报错”随意套 `try / except Exception: pass` 或静默返回空值。
   - 该暴露的 bug 让它尽早失败（Fail Fast）；只有在明确的外部故障点（如网络超时、单帧解码失败）才捕获具体异常并记录清晰日志。
3. **禁止过度抽象与过度设计**
   - 不为“未来可能扩展”提前写抽象基类、策略工厂、通用适配器或多余的 wrapper 层。
   - 只有当真实出现 2~3 处以上重复逻辑时才抽取复用函数。
4. **禁止保留僵尸兼容代码**
   - 修改接口或字段时直接同步更新调用方，不要堆砌新旧字段双写、五层 fallback 读取或注释掉的死代码。
5. **改动最小化**
   - 只修改与当前任务直接相关的文件与代码行，不顺手重构无关模块。

---

## 2. 项目结构与技术栈

- **后端 (`backend/`)**：Python 3 + FastAPI + SQLite (WAL) + OpenCV + ONNX Runtime（`cat_pose_v1.onnx`），单进程统一模式（Web API + 视觉工作线程同进程运行，静态托管 `frontend/dist/`）。
- **前端 (`frontend/`)**：React 19 + TypeScript + Vite + Tailwind CSS v4 + shadcn/ui (Radix UI) + `motion/react` + Recharts + Lucide React + Sonner。
- **数据与模型 (`data/`)**：**运行期数据目录（受 `.gitignore` 保护），严禁删除、清空或覆盖用户已有数据库、标注与录像。**

---

## 3. 代码风格规范

### Python（后端）
- 保持函数短小、扁平，优先用早返回（early return）减少嵌套缩进。
- 使用标准类型注解与 Pydantic Schema（`backend/app/schemas.py`），SQLite 操作统一收口在 `backend/app/db.py`。
- 禁止在热路径（每帧推理循环）中做阻塞磁盘写入或重型内存拷贝。
- 修改后端逻辑后必须运行测试确认通过：
  ```bash
  PYTHONPATH=backend .venv/bin/pytest -q
  ```

### TypeScript / React（前端）
- 严格通过 `tsc -b` 类型检查，不使用 `any` 掩盖类型问题。
- 组件职责单一：状态管理简洁，避免多余的 `useEffect` 同步派生状态（能用 `useMemo` 或直接计算的不要放 `useState` + `useEffect`）。
- 样式与交互**必须严格遵守 [DESIGN.md](./DESIGN.md)**：
  - 100% 去卡片化（无圆角白卡、无 `box-shadow`），暖纸白底 `#fcfcfb` + `1px` 发丝线 `border-black/[0.08]`。
  - 字号一律 `>= 13px`（禁止 `text-xs`），数字统一加 `.tabular`。
  - 禁止 `transition-all`，禁止蓝紫渐变风，禁止无用副标题。
- 修改前端后必须执行构建验证：
  ```bash
  npm --prefix frontend run build
  ```

---

## 4. 运行与部署注意事项

- **重启线上常驻服务的环境限制**：
  - 在本机直接运行时可直接执行重启；**不要通过 SSH 或 Codex 等受限客户端拉起常驻服务**（在 macOS 上这类会话受「本地网络（Local Network）」隐私权限或沙箱归属限制，会导致连接局域网摄像头 RTSP `554` 端口持续报 `No route to host` 假离线）。
  - 标准重启命令（在项目根目录执行）：
    ```bash
    nohup ./scripts/run_mac.sh --restart full </dev/null > data/run.log 2>&1 &
    ```
- **单实例保护**：视觉监测进程依赖 `data/.worker.lock` 文件锁防止重复拉流写双份事件，切勿在已有服务运行时直接再起第二个 `uvicorn` 进程。
- **前端变更**：只需重新执行 `npm --prefix frontend run build`，FastAPI 直接托管最新 `frontend/dist/`，无需重启后端。

---

## 5. Git 提交规范

- 使用**简洁单行中文 Conventional Commits**，不写冗长的多行正文：
  - 示例：`feat(frontend): 首页热力图新增近两天时间窗`
  - 示例：`fix(backend): 修复接口鉴权未校验过期令牌问题`
- **禁止提交** `data/`、`.env`、`.venv*`、`runs/`、`*.pt`、`*.onnx`、`frontend/dist/` 等忽略文件。
