from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from typing import Literal
from urllib.parse import urlencode

from app.schemas import MonitoringSettings, PushEvent


@dataclass(frozen=True)
class Notice:
    event: PushEvent | Literal["test"]
    title: str
    body: str
    occurred_at: str
    priority: Literal["normal", "reminder", "important"] = "normal"
    event_id: str | None = None
    snapshot: str | None = None

    @property
    def path(self) -> str:
        if self.event_id:
            return "/?" + urlencode({"event": self.event_id})
        return "/?view=history" if self.event == "no_elimination" else "/?view=system"

    @property
    def text(self) -> str:
        return f"{self.title}\n{self.body}"


POSITIONS = {
    "none": ("左上角", "正上方", "右上角", "左侧中区", "砂盆中央", "右侧中区", "左下角", "正下方", "右下角"),
    "top": ("入口左侧", "正对入口", "入口右侧", "左侧中区", "砂盆中央", "右侧中区", "左下内角", "后壁中区", "右下内角"),
    "bottom": ("左上内角", "后壁中区", "右上内角", "左侧中区", "砂盆中央", "右侧中区", "入口左侧", "正对入口", "入口右侧"),
    "left": ("入口上侧", "正上方", "右上内角", "正对入口", "砂盆中央", "右壁中区", "入口下侧", "正下方", "右下内角"),
    "right": ("左上内角", "正上方", "入口上侧", "左壁中区", "砂盆中央", "正对入口", "左下内角", "正下方", "入口下侧"),
}
CELLS = [f"R{r}C{c}" for r in range(1, 4) for c in range(1, 4)]
CAMERA = {
    "dark": ("🌙 摄像头画面过暗", "画面亮度过低，请检查夜视功能及镜头。"),
    "blurry": ("📷 摄像头画面模糊", "画面清晰度下降，请检查镜头是否需要清洁。"),
    "occluded": ("🚧 摄像头画面被遮挡", "监测区域可能被遮挡，请检查摄像头前方是否有异物。"),
}


def visit_notice(record: dict, cell: str, count: int, previous: str | None, entrance: str) -> Notice:
    start = datetime.fromisoformat(record["elim_start_time"] or record["enter_time"])
    day = "今日" if start.date() == datetime.fromisoformat(record["exit_time"]).date() else start.strftime("%m/%d")
    lines = [f"{start:%H:%M} · {day}第 {count} 次"]
    details = [f"持续 {record['duration_sec']:.1f} 秒"]
    if label := {"urine": "嘘嘘", "feces": "噗噗", "both": "嘘嘘 + 噗噗"}.get(record["excretion_type"]):
        details.append(label)
    if cell in CELLS:
        details.append(POSITIONS[entrance][CELLS.index(cell)])
    lines.append(" · ".join(details))
    if previous:
        minutes = int((start - datetime.fromisoformat(previous)).total_seconds() // 60)
        h, m = divmod(minutes, 60)
        gap = " ".join(part for part in (f"{h} 小时" if h else "", f"{m} 分钟" if m else "") if part)
        lines.append(f"距上次如厕 {gap or '不足 1 分钟'}")
    return Notice("visit", "🐱 猫咪刚刚上完厕所", "\n".join(lines), record["exit_time"],
                  event_id=record["event_id"],
                  snapshot=record["snapshot_squat"] or record["snapshot_after"] or record["snapshot_enter"])


def merge_visit(alert: Notice, visit: Notice) -> Notice:
    # Keep a single alert title and action, plus the subscribed visit context.
    return replace(alert, body=f"{alert.body}\n\n{visit.body}", snapshot=visit.snapshot)


def squat_notice(record: dict, window: int, visits: int) -> Notice:
    seconds = record["duration_sec"]
    if record["status"] == "suspected_straining":
        return Notice("frequent", "🚨 猫咪疑似排尿异常",
                      f"最近 {window} 分钟内进盆 {visits} 次\n持续蹲姿 {seconds:.0f} 秒，砂面无明显变化\n"
                      "请立即检查猫咪状态及砂盆内是否有尿团。",
                      record["exit_time"], "important", record["event_id"])
    start = datetime.fromisoformat(record["elim_start_time"] or record["enter_time"])
    return Notice("frequent", "🔍 本次如厕需要确认",
                  f"{start:%H:%M} · 持续蹲姿 {seconds:.0f} 秒\n离盆后未检测到明显的砂面变化\n建议查看现场记录。",
                  record["exit_time"], "reminder", record["event_id"])


def frequent_notice(record: dict, window: int, visits: int) -> Notice:
    return Notice("frequent", "⚠️ 猫咪频繁进出砂盆",
                  f"最近 {window} 分钟内进盆 {visits} 次\n最近一次停留 {record['total_visit_sec']:.0f} 秒\n"
                  "请检查砂盆内是否有正常尿团。",
                  record["exit_time"], "important", record["event_id"])


def absence_notice(now: str, hours: float, uptime: float, last: str | None) -> Notice:
    elapsed = f"已有 {hours:g} 小时未检测到如厕"
    if uptime < 90:
        return Notice("camera", "📊 近期监测数据不完整",
                      f"{elapsed}\n过去 24 小时监测在线率仅 {uptime:.1f}%\n请检查摄像头连接及画面。",
                      now, "reminder")
    line = ""
    if last:
        stamp = datetime.fromisoformat(last)
        days = (datetime.fromisoformat(now).date() - stamp.date()).days
        day = {0: "今天", 1: "昨天"}.get(days, stamp.strftime("%m/%d"))
        line = f"上次如厕为{day} {stamp:%H:%M}\n"
    return Notice("no_elimination", f"⏰ {elapsed}",
                  f"{line}过去 24 小时监测在线率 {uptime:.1f}%\n请留意猫咪的排泄情况。", now, "important")


def camera_notice(now: str, status: str) -> Notice:
    title, detail = CAMERA[status]
    return Notice("camera", title, f"{datetime.fromisoformat(now):%H:%M} 检测到{detail}", now, "reminder")


def connection_notice(now: str, elapsed: float, online: bool) -> Notice:
    stamp = datetime.fromisoformat(now)
    if not online:
        start = stamp - timedelta(seconds=elapsed)
        return Notice("offline", "📷 砂盆监控已离线",
                      f"{start:%H:%M} 起视频连接中断\n正在自动重连，期间暂停监测。", now, "reminder")
    minutes, seconds = divmod(int(elapsed), 60)
    duration = f"{minutes} 分 {seconds} 秒" if minutes else f"{seconds} 秒"
    return Notice("online", "✅ 砂盆监控已恢复",
                  f"{stamp:%H:%M} 恢复连接\n本次中断 {duration}\n监测已继续。", now)


def test_notice(now: str, name: str, site_name: str) -> Notice:
    return Notice("test", f"🔔 {site_name} · 测试通知",
                  f"推送渠道连接成功\n渠道名称：{name}\n测试时间：{datetime.fromisoformat(now):%m 月 %d 日 %H:%M}", now)


def previews(cfg: MonitoringSettings) -> list[Notice]:
    window = cfg.frequent_visit_window_min
    threshold = cfg.frequent_visit_threshold
    hours = cfg.no_elim_alert_hours
    now = datetime.now().astimezone().replace(hour=10, minute=32, second=0, microsecond=0)
    stamp = now.isoformat()
    record = dict(event_id="example", status="confirmed", enter_time=stamp, elim_start_time=stamp,
                  exit_time=stamp, duration_sec=8.5, total_visit_sec=18, excretion_type="unknown",
                  snapshot_squat=None, snapshot_after=None, snapshot_enter=None)
    return [
        visit_notice(record, "R2C3", 2, (now - timedelta(hours=5, minutes=27)).isoformat(), "none"),
        frequent_notice(record, window, threshold),
        squat_notice(record, window, 1),
        squat_notice(record | {"status": "suspected_straining"}, window, threshold),
        absence_notice(stamp, hours, 99.2, (now - timedelta(hours=hours)).isoformat()),
        absence_notice(stamp, hours, 75.2, None),
        connection_notice(stamp, cfg.camera_offline_alert_sec, False),
        connection_notice(stamp, max(192, cfg.camera_offline_alert_sec), True),
        *(camera_notice(stamp, status) for status in CAMERA),
    ]
