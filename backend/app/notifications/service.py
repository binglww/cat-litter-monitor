from __future__ import annotations

import base64
import logging
import secrets
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from threading import Lock

from app.db import Database, SystemSettings
from app.schemas import PushChannel
from app.thumbnails import thumbnail_jpeg
from .channels import send
from .templates import Notice, merge_visit

logger = logging.getLogger(__name__)


def subscribed(channel: PushChannel, notice: Notice) -> bool:
    if not channel.enabled or notice.event not in channel.events:
        return False
    start, end = channel.quiet_start, channel.quiet_end
    if start is None or (channel.allow_important and notice.priority == "important"):
        return True
    now = datetime.fromisoformat(notice.occurred_at).astimezone().strftime("%H:%M")
    if start < end:
        return not start <= now < end
    return end <= now < start


class Notifications:
    def __init__(self, db: Database, snapshots: Path):
        self.db = db
        self.snapshots = snapshots
        self.pool = ThreadPoolExecutor(max_workers=3, thread_name_prefix="push")
        self.images: dict[str, tuple[float, bytes]] = {}
        self.image_lock = Lock()

    def publish(self, *notices: Notice) -> None:
        # Each call groups exactly one occurrence. Break ties in the detector's order.
        priority = {"important": 0, "reminder": 1, "normal": 2}
        ranked = sorted(notices, key=lambda n: priority[n.priority])
        settings = self.db.get_system_settings()
        for row in self.db.list_push_channels():
            channel = PushChannel.model_validate_json(row["config"])
            selected = [n for n in ranked if subscribed(channel, n)]
            if not selected:
                continue
            notice = selected[0]
            if notice.event == "frequent" and selected[-1].event == "visit":
                notice = merge_visit(notice, selected[-1])
            future = self.pool.submit(self._deliver, row["id"], channel, notice, settings)
            future.add_done_callback(self._report_failure)

    @staticmethod
    def _report_failure(future) -> None:
        if error := future.exception():
            logger.error("通知任务失败", exc_info=error)

    def _deliver(self, channel_id: int, channel: PushChannel, notice: Notice, settings: SystemSettings) -> None:
        address = settings.address
        image = None
        if channel.thumbnail and notice.snapshot and (channel.kind != "bark" or address):
            jpeg = thumbnail_jpeg(self.snapshots / notice.snapshot)
            if jpeg and channel.kind == "bark":
                token = secrets.token_urlsafe(24)
                now = time.monotonic()
                with self.image_lock:
                    self.images = {k: v for k, v in self.images.items() if v[0] > now}
                    self.images[token] = (now + 300, jpeg)
                image = f"{address}/api/notifications/thumbnail/{token}"
            elif jpeg:
                image = base64.b64encode(jpeg).decode()
        error = send(channel, notice, settings, image)
        if error:
            logger.warning("推送渠道 %s 发送失败：%s", channel_id, error)
        self.db.record_push_result(channel_id, error)
