# UI 设计规范（Cardless Editorial Gallery）

> 本文档定义了本项目的视觉语言、色彩 Token、排版层级、去卡片化布局、组件形态、动效参数与交互红线。所有前端开发与 AI 工具在新增或修改页面时应严格遵循本规范，保持全站视觉统一。

---

## 1. 核心视觉哲学

- **风格定位**：**100% 去卡片化（Cardless）编辑画廊工作台** — 像一份克制、精致、高信息密度的 Apple / Swiss Editorial 展板，而不是套壳的传统后台或圆角 Bento 卡片堆砌。
- **零装饰原则**：
  - **无卡片盒子**：不使用白底圆角卡片配灰底背景，不使用 `box-shadow` 悬浮阴影。
  - **无无用副标题**：标题直白精炼，禁止在每个区块下堆叠解释性的灰色副标题或营销文案。
  - **结构靠留白与细线**：用统一的画布底色 + `1px` 极淡发丝线（`border-black/[0.08]`）划分版面，靠字号对比与留白建立主次层级。
  - **拒绝“AI 蓝紫渐变风”**：严禁使用蓝/紫/青霓虹渐变、发光边框、暗黑科幻仪表盘风格。

---

## 2. 技术栈约定

- **框架**：React 19 + TypeScript + Vite
- **样式**：Tailwind CSS v4（Token 定义于 `frontend/src/style.css`）
- **组件基座**：shadcn/ui（Radix UI 原语，如 Dialog、Sheet、Table、Input、Button），按去卡片化风格定制
- **动效**：`motion/react`（轻量弹簧与 `layoutId` 共享元素下划线）
- **图表 / 图标 / 提示**：Recharts、Lucide React、Sonner（`richColors={false}`）

---

## 3. 色彩系统（Color Tokens）

所有颜色围绕**暖纸白画布 + 墨黑文字 + 柿红点缀 + 墨绿语义**展开，保持克制的高对比度：

| 语义角色 | CSS 变量 / 色值 | 用途说明 |
| --- | --- | --- |
| 主画布背景 | `--background: #fcfcfb` | 全站统一暖白纸面底色（含主页面、顶栏、侧抽屉） |
| 浮层/弹窗背景 | `--popover: #ffffff` | 模态 Dialog 等纯白浮层 |
| 浅辅助底色 | `--secondary / --muted: #f3f3f0`（沙盘/网格底 `#f7f7f4`） | 仅用于次级按钮、占位缩略图、平面网格底板 |
| 主墨色文字 | `--foreground / --primary: #121212` | 标题、核心数字、选中态、主按钮填充 |
| 次级说明文字 | `--muted-foreground: #73736e`（未选中 Tab `#7c7c76`） | 标签、时间戳、辅助指标 |
| 极弱文字/图标 | `#9c9c95` / `#a8a8a2` | 网格水印字、箭头图标、次要计数 |
| 主强调色（柿红） | `--accent: #e85d2a`（hover `#d14e1e`） | 热力高点、选中高亮、噗噗/混合标识、关键提醒 |
| 紧急/警告红 | `--destructive: #d93829`（浅底 `#fdf5f2`） | 未读告警红点、顶部单行提醒横幅 |
| 健康/正向绿 | `#1f8a5b` | 在线状态圆点、嘘嘘语义标识 |
| 结构分割线 | `--border: rgba(18, 18, 18, 0.08)`（Tailwind `border-black/[0.08]`） | 区块分隔线、表头线、侧抽屉边框 |
| 控件描边 | `--input: rgba(18, 18, 18, 0.12)` ~ `0.14` | Input、Outline Button、网格外框 |
| 影像画布底色 | `#141413` | 实景摄像头画面、快照、录像播放器容器 |

---

## 4. 字体与排版层级

### 字体族
原生 Apple / 中文系统无衬线字体栈，不加载厚重外链字体：
```css
font-family: -apple-system, BlinkMacSystemFont, 'SF Pro Display', 'SF Pro Text',
  'PingFang SC', 'Hiragino Sans GB', 'Helvetica Neue', sans-serif;
```

### 严格字号阶梯（禁止小于 `13px` / `text-xs`）

| 类名 / Token | 字号 | 行高 / 字重 / 字距 | 用途 |
| --- | --- | --- | --- |
| `.text-ui-sm` (`--text-sm`) | `13px` (`0.8125rem`) | `1.45` / 400~500 | 辅助标签、时间戳、Tab、按钮、表头、提示 |
| `.text-ui-body` (`--text-body`) | `15px` (`0.9375rem`) | `1.5` / 400~600 | 正文、列表标题、表单输入 |
| `.text-ui-heading` (`--text-heading`) | `17px` (`1.0625rem`) | `1.3` / 600 / `-0.02em` | 区块标题、抽屉标题 |
| `.text-hero-num` (`--text-hero-num`) | `clamp(2.4rem, 3.8vw, 3.35rem)` | `1.0` / 600 / `-0.042em` | 顶部开放式核心指标大数字 |

### 数字规范
- 所有动态数字、时间、坐标、百分比、FPS、计数必须添加 `.tabular`（`font-variant-numeric: tabular-nums`），防止刷新时抖动。
- 中文与数字/英文单位之间保留 1 个半角空格（如 `80 cm`、`距左 29 cm`、`最近 14 日`）。

---

## 5. 布局与网格规范

- **页面容器**：`max-w-[1360px] mx-auto px-5 sm:px-9`，单画布连续排布。
- **顶部导航栏（Masthead）**：
  - 单行极简吸顶：`sticky top-0 z-30 h-14 border-b border-black/[0.08] bg-[#fcfcfb]/90 backdrop-blur-md`。
  - 左侧：站点名（`18px` 粗体）。
  - 右侧：基线滑动导航 Tab（`概览 · 历史 · 设置`）+ 通知铃铛（带未读红点与计数）+ 刷新图标。
- **主内容区结构**：
  - **顶带指标条**：`12` 列网格（`lg:col-span-7` 开放式大数字 + `lg:col-span-5` 今日 24h 细线时刻轴），底部一条 `border-b border-black/[0.08]`。
  - **主舞台非对称双栏**：`grid-cols-1 lg:grid-cols-12 lg:divide-x lg:divide-black/[0.08]`，左侧 `7` 列为主视觉舞台（热力图 / 平面沙盘 / 实时流），右侧 `5` 列为趋势图 + 最近记录列表（内部仅用 `divide-y divide-black/[0.08]` 分隔）。
- **信息分层原则**：
  - 主导航仅保留面向日常使用的核心入口（如 `概览 / 历史 / 设置`）。
  - 低频或开发/校准类工具（四角校准、关键点标注、原始录像）统一收拢至 `设置` 二级标签中，不污染首页。

---

## 6. 核心组件形态

### 导航与分段切换（`SegmentedControl`）
- **禁止**使用灰色胶囊底槽（Pill Track）或方形边框按钮组。
- 统一使用**纯排版文字 + 底部滑动墨黑下划线**：
  - 顶栏模式（`size="nav"`）：`h-14`，底部 `2px` 墨黑线（`bg-[#121212]`），通过 Motion `layoutId` 弹性滑移。
  - 页内模式（`size="sm" | "md"`）：整体底边 `border-b border-black/[0.08]`，选中项底部 `1.5px` 墨黑滑线。

### 按钮（`Button`）
- 统一微圆角 `rounded-[6px]`，高度 `h-9`（默认）/ `h-8`（`sm`），无阴影。
- 变体：`default`（墨黑实心 `#121212`）、`accent`（柿红实心 `#e85d2a`）、`outline`（透明底 + `border-black/[0.14]`）、`secondary`（`#f2f2ee`）、`ghost`（无底色）。

### 侧边抽屉（`Sheet`）
- 用于详情检查、人工验收、通知中心，从右侧滑入（`max-w-[560px]`，遮罩 `bg-black/20`）。
- 画布延续 `#fcfcfb` + `border-l border-black/[0.1]`，内部区块通过 `divide-y divide-black/[0.07]` 直接平铺，不套内层卡片。

### 影像与可视化容器
- 实景图、热力图、实时流、快照缩略图采用克制微圆角：`rounded-[6px]`（大图）或 `rounded-[4px]`（列表缩略图），无外阴影。
- 平面沙盘 / 交互点选网格使用 `border border-black/[0.12~0.14] bg-[#f7f7f4]`，内部分割线 `border-black/[0.06]`。

### 通知与提醒
- 紧急未读告警：顶栏下方全宽单行浅红提醒条（`bg-[#fdf5f2] border-b border-[#e85d2a]/25`），点击直接拉出通知中心抽屉。
- 轻反馈：Sonner Toast（`position="bottom-right" richColors={false}`）。

---

## 7. 动效规范

- 全局包裹 `<MotionConfig reducedMotion="user">`，并在 CSS 中保留 `@media (prefers-reduced-motion: reduce)` 降级。
- **克制、利落**：
  - 页面 Tab 切换：仅做 `0.15s` 轻微淡入淡出（`opacity: 0 -> 1`）。
  - 导航/分段下划线滑移：`spring(stiffness: 520, damping: 42)`。
  - 右侧抽屉滑入：`spring(stiffness: 440, damping: 42, mass: 0.9)`。
  - 交互态过渡：只声明具体属性（`transition-colors duration-150`、`transition-opacity duration-150`、`transition-transform duration-150`），**严禁使用 `transition-all`**。

---

## 8. 绝对禁止清单（Anti-Patterns）

1. **禁止卡片化**：不要给区块套 `bg-white rounded-xl shadow-sm p-6` 之类的独立盒子。
2. **禁止小字**：正文字号与辅助字号一律 `>= 13px`，不使用 Tailwind `text-xs`（12px）或更小字号。
3. **禁止滥用蓝紫配色**：不要引入默认 Tailwind 蓝/紫/靛蓝作为品牌色或图表主色。
4. **禁止 `transition-all`**：所有 CSS 过渡必须显式指定属性。
5. **禁止多余装饰文案**：不要写无意义的副标题、功能简介或英文破折号（`—`）堆砌；文案保持自然、简洁、有温度（如 `铲屎官验收`、`嘘嘘`、`噗噗`）。
