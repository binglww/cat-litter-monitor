from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, replace
from http.client import HTTPConnection, HTTPException, HTTPSConnection
from urllib.parse import urlencode, urlsplit

from app.db import SystemSettings
from app.schemas import PushChannel
from .templates import Notice


@dataclass(frozen=True)
class Adapter:
    encode: Callable[[PushChannel, Notice, str, str | None, str | None], tuple[bytes, str]]
    accepts: Callable[[dict], bool] | None = None


def json_body(payload: dict) -> tuple[bytes, str]:
    return json.dumps(payload, ensure_ascii=False).encode(), "application/json"


def bark(channel: PushChannel, notice: Notice, site_name: str, image: str | None, link: str | None) -> tuple[bytes, str]:
    payload = {"title": notice.title, "body": notice.body, "group": site_name}
    if link:
        payload["url"] = link
    if image:
        payload["icon"] = image
    return json_body(payload)


def webhook(channel: PushChannel, notice: Notice, site_name: str, image: str | None, link: str | None) -> tuple[bytes, str]:
    payload = {"event": notice.event, "title": notice.title, "body": notice.body, "occurred_at": notice.occurred_at}
    payload["priority"] = notice.priority
    if notice.event_id:
        payload["event_id"] = notice.event_id
    if link:
        payload["url"] = link
    if image:
        payload["thumbnail_base64"] = image
    return json_body(payload)


text_robot = Adapter(
    lambda c, n, site_name, image, link: json_body({"msgtype": "text", "text": {"content": n.text}}),
    lambda data: data.get("errcode") == 0,
)
ADAPTERS = {
    "json": Adapter(webhook),
    "bark": Adapter(bark, lambda data: data.get("code") == 200),
    "wecom": text_robot,
    "dingtalk": text_robot,
    "feishu": Adapter(
        lambda c, n, site_name, image, link: json_body({"msg_type": "text", "content": {"text": n.text}}),
        lambda data: data.get("code", data.get("StatusCode")) == 0,
    ),
    "telegram": Adapter(
        lambda c, n, site_name, image, link: json_body({"chat_id": c.chat_id, "text": n.text}),
        lambda data: data.get("ok") is True,
    ),
    "serverchan": Adapter(
        lambda c, n, site_name, image, link: (urlencode({"title": n.title, "desp": n.body}).encode(),
                             "application/x-www-form-urlencoded"),
        lambda data: data.get("code") == 0,
    ),
    "gotify": Adapter(lambda c, n, site_name, image, link: json_body({"title": n.title, "message": n.body})),
    "ntfy": Adapter(lambda c, n, site_name, image, link: (n.text.encode(), "text/plain")),
}


def send(channel: PushChannel, notice: Notice, settings: SystemSettings, image: str | None = None) -> str | None:
    url = urlsplit(str(channel.endpoint))
    name = channel.format if channel.kind == "webhook" else channel.kind
    adapter = ADAPTERS[name]
    link = settings.address + notice.path if settings.address and channel.include_link else None
    if link and name not in ("bark", "json"):
        notice = replace(notice, body=f"{notice.body}\n{link}")
    body, content_type = adapter.encode(channel, notice, settings.site_name, image, link)
    connection = HTTPSConnection if url.scheme == "https" else HTTPConnection
    client = connection(url.hostname, url.port, timeout=5)
    try:
        path = url.path or "/"
        if url.query:
            path += "?" + url.query
        client.request("POST", path, body, {"Content-Type": f"{content_type}; charset=utf-8"})
        response = client.getresponse()
        if not 200 <= response.status < 300:
            return f"接收端返回 HTTP {response.status}"
        if adapter.accepts:
            result = json.loads(response.read(8192))
            if not isinstance(result, dict) or not adapter.accepts(result):
                return "接收端拒绝了消息，请检查地址和机器人设置"
    except TimeoutError:
        return "连接超时，请检查推送地址"
    except (OSError, HTTPException, ValueError):
        return "推送失败，请检查地址、网络和接收端响应"
    finally:
        client.close()
    return None
