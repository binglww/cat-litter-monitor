import base64
import json
import threading
import time
from datetime import datetime, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace
from unittest.mock import Mock
from urllib.parse import parse_qs

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.db import utc_now_iso
from app.main import create_app
from app.notifications.service import subscribed
from app.notifications.templates import Notice, visit_notice
from app.schemas import PushChannel
from app.vision.pipeline import MonitorPipeline
from app.vision.state_machine import CompletedVisit


@pytest.fixture
def receiver():
    received = []

    class Sink(BaseHTTPRequestHandler):
        def do_POST(self):
            raw = self.rfile.read(int(self.headers["Content-Length"])).decode()
            if self.headers.get_content_type() == "text/plain":
                data = raw
            elif self.headers.get_content_type() == "application/x-www-form-urlencoded":
                data = parse_qs(raw)
            else:
                data = json.loads(raw)
            received.append((self.path, data))
            self.send_response(503 if self.path == "/fail" else 200)
            self.end_headers()
            code = 400 if self.path == "/reject" else 0 if self.path in ("/serverchan", "/feishu") else 200
            self.wfile.write(json.dumps({"code": code, "ok": True, "errcode": 0}).encode())

    with ThreadingHTTPServer(("127.0.0.1", 0), Sink) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        yield f"http://127.0.0.1:{server.server_port}", received
        server.shutdown()
        thread.join()


@pytest.fixture
def app(tmp_path):
    return create_app(Settings(_env_file=None, data_dir=str(tmp_path), enable_worker=False,
                               pose_backend="contour", auth_enabled=True, admin_password="push-test"))


URL = "/api/notifications"
SETTINGS = "/api/system/settings"
BARK = dict(name="手机", kind="bark", events=["visit", "offline"])
LOGIN = {"password": "push-test"}


def test_channel_management(app, receiver):
    base, received = receiver
    settings = dict(**BARK, endpoint=base + "/device-secret")
    with TestClient(app) as client:
        assert client.get(URL).status_code == 401
        assert client.post(URL + "/test", json=settings).status_code == 401
        client.post("/api/auth/login", json=LOGIN)
        for bad in ({"endpoint": None}, {"endpoint": "file:///etc"}, {"name": " "}, {"events": []},
                    {"quiet_start": "22:00"}, {"quiet_start": "24:00", "quiet_end": "08:00"}):
            assert client.put(URL, json=settings | bad).status_code == 422
        assert client.post(URL + "/test", json=settings).status_code == 200
        assert client.get(URL).json() == []
        assert received[0][0] == "/device-secret" and received[0][1]["group"] == "史记"
        assert received[0][1]["title"] == "🔔 史记 · 测试通知"
        cid = client.put(URL, json=settings).json()["id"]
        entry = client.get(URL).json()[0]
        assert "device-secret" not in str(entry) and "endpoint" not in entry
        assert client.put(URL, json=entry | {"enabled": False}).status_code == 200
        client.put(SETTINGS, json={"site_name": "十一日记", "address": None})
        assert client.post(URL + "/test", json=entry).status_code == 200
        assert received[-1][1]["group"] == "十一日记"
        assert received[-1][1]["title"] == "🔔 十一日记 · 测试通知"
        assert received[-1][0] == "/device-secret"
        assert client.post(URL + "/test", json=settings | {"endpoint": base + "/reject"}).status_code == 502
    with TestClient(create_app(app.state.settings)) as client:
        client.post("/api/auth/login", json=LOGIN)
        assert not client.get(URL).json()[0]["enabled"]
        assert client.delete(f"{URL}/{cid}").status_code == 200
        assert client.get(URL).json() == []


def test_quiet_window():
    channel = PushChannel(**BARK, endpoint="https://example.org/key", quiet_start="22:00", quiet_end="07:00")
    for clock, expected in (("21:59", True), ("22:00", False), ("01:05", False), ("07:00", True)):
        when = datetime.fromisoformat("2026-12-14T" + clock).astimezone().isoformat()
        notice = Notice("visit", "", "", when)
        assert subscribed(channel, notice) == expected
    channel.quiet_start, channel.quiet_end = "06:00", "09:00"
    assert not subscribed(channel, notice)
    channel.enabled = False
    assert not subscribed(channel, notice)


def test_fanout_thumbnail_and_failures(app, receiver):
    base, received = receiver
    with TestClient(app) as client:
        client.post("/api/auth/login", json=LOGIN)
        channels = [
            dict(**BARK, endpoint=base + "/fail"),
            dict(**BARK, endpoint=base + "/key", thumbnail=True),
            dict(name="家庭", kind="webhook", events=["visit"], endpoint=base + "/home?k=abc", thumbnail=True),
            dict(**BARK, endpoint=base + "/disabled", enabled=False),
            dict(name="离线", kind="webhook", events=["offline"], endpoint=base + "/offline"),
        ]
        for channel in channels:
            assert client.put(URL, json=channel).status_code == 200
        service = app.state.notifications
        cv2.imwrite(str(service.snapshots / "sample.jpg"), np.zeros((480, 640, 3), np.uint8))
        record = dict(event_id="sample", excretion_type="urine", elim_start_time=utc_now_iso(), exit_time=utc_now_iso(),
                      duration_sec=8.3, snapshot_squat="sample.jpg")
        client.put(SETTINGS, json={"site_name": "十一日记", "address": "https://testserver/"})
        service.publish(visit_notice(record, "R2C3", 2, None, "none"))
        service.pool.shutdown()
        sent = dict(received)
        assert set(sent) == {"/fail", "/key", "/home?k=abc"}
        entries = client.get(URL).json()
        assert "503" in entries[0]["last_error"] and entries[1]["last_error"] is None
        assert entries[1]["last_sent_at"] and entries[-1]["last_sent_at"] is None
        data = sent["/home?k=abc"]
        assert "8.3 秒" in data["body"] and "右侧中区" in data["body"] and "嘘嘘" in data["body"]
        jpeg = base64.b64decode(data["thumbnail_base64"])
        assert cv2.imdecode(np.frombuffer(jpeg, np.uint8), 1).shape[:2] == (240, 320)
        assert data["url"] == sent["/key"]["url"] == "https://testserver/?event=sample"
        assert sent["/key"]["group"] == "十一日记"
        icon = sent["/key"]["icon"]
        guest = TestClient(app)
        assert guest.get(icon).content == jpeg
        assert guest.get(URL + "/thumbnail/bad").status_code == 404
        service.images[icon.split("/")[-1]] = (0, jpeg)
        assert guest.get(icon).status_code == 404


def test_pipeline_triggers(app):
    src = SimpleNamespace(is_live=True, open=lambda: True, close=lambda: None, measured_fps=10)
    pipeline = MonitorPipeline(app.state.settings, app.state.db, src)
    pushes = Mock()
    pipeline.notifications = pushes
    when = utc_now_iso()
    visit = CompletedVisit("first", when, when, when, when, 7.5, 30, .9, "confirmed")
    pipeline.location_fusion.estimate = Mock(return_value={"grid_cell": "R2C2"})
    pipeline._handle_completed_visit(visit, 640, 480)
    assert pushes.publish.call_args.args[0].event == "visit"
    assert "待确认" not in pushes.publish.call_args.args[0].body
    assert "今日第 1 次" in pushes.publish.call_args.args[0].body
    visit.status = "visit_no_elimination"
    for visit.event_id in ("second", "third"):
        pipeline._handle_completed_visit(visit, 640, 480)
    assert [call.args[0].event for call in pushes.publish.call_args_list] == ["visit", "frequent"]
    pipeline.db.get_summary_stats = Mock(return_value={"hours_since_last_elim": 23, "camera_uptime_24h_pct": 95, "last_elim_time": when})
    pipeline._check_long_no_elimination_alert(time.monotonic())
    assert pushes.publish.call_args.args[0].event == "no_elimination"
    pipeline._offline_since_ts = time.monotonic() - 35
    packet = SimpleNamespace(timestamp=time.monotonic())
    src.read = Mock(side_effect=[None, None, packet, packet])
    pipeline.process_packet = Mock()
    pipeline.run(max_frames=2)
    assert [call.args[0].event for call in pushes.publish.call_args_list][-2:] == ["offline", "online"]
    assert [a["alert_type"] for a in pipeline.db.list_alerts()].count("camera_online") == 1

def test_webhook_formats(app, receiver):
    base, received = receiver
    with TestClient(app) as client:
        client.post("/api/auth/login", json=LOGIN)
        client.put(SETTINGS, json={"site_name": "十一日记", "address": "https://home.example.org"})
        for fmt in ("wecom", "feishu", "dingtalk", "serverchan", "gotify", "ntfy", "telegram", "json"):
            cfg = dict(name="接收端", kind="webhook", events=["visit"], endpoint=f"{base}/{fmt}", format=fmt)
            if fmt == "telegram":
                assert client.post(URL + "/test", json=cfg).status_code == 422
                cfg["chat_id"] = "1234"
            assert client.post(URL + "/test", json=cfg).status_code == 200
    payloads = dict(received)
    assert payloads["/wecom"] == payloads["/dingtalk"]
    assert "测试通知" in payloads["/wecom"]["text"]["content"]
    assert "测试通知" in payloads["/feishu"]["content"]["text"]
    assert "测试通知" in payloads["/serverchan"]["title"][0]
    assert "测试通知" in payloads["/ntfy"]
    assert "接收端" in payloads["/gotify"]["message"]
    assert payloads["/telegram"]["chat_id"] == "1234"
    assert payloads["/json"]["event"] == "test"
    assert len(payloads) == 8
    assert all("🔔 十一日记 · 测试通知" in str(payload) for payload in payloads.values())
    assert all("https://home.example.org/?view=system" in str(payload) for payload in payloads.values())


def test_disabled_auth_forbids_push_configuration(tmp_path):
    cfg = Settings(_env_file=None, data_dir=str(tmp_path), enable_worker=False, auth_enabled=False)
    with TestClient(create_app(cfg)) as client:
        assert client.get(URL).status_code == 403
        assert client.post(URL + "/test", json=BARK).status_code == 403


def test_system_address_migration_and_preview(app):
    db = app.state.db
    # Reproduce an existing installation with a single Bark image address.
    legacy = dict(**BARK, endpoint="https://example.org/device", image_base="https://old.example.org/", thumbnail=True)
    db.save_push_channel(None, json.dumps(legacy))
    with db.connect() as conn:
        conn.execute("DROP TABLE system_settings")
    with TestClient(create_app(app.state.settings)) as client:
        assert client.get(SETTINGS).status_code == 401
        assert client.put(SETTINGS, json={"site_name": "史记", "address": None}).status_code == 401
        assert client.get(URL + "/preview").status_code == 401
        client.post("/api/auth/login", json=LOGIN)
        assert client.get(SETTINGS).json()["address"] == "https://old.example.org"
        ch = client.get(URL).json()[0]
        assert "image_base" not in ch and ch["thumbnail"] and ch["include_link"] and not ch["allow_important"]
        for bad in ["ftp://server", "https://user:password@site", "https://a?key=x", "http://site/#"]:
            assert client.put(SETTINGS, json={"site_name": "史记", "address": bad}).status_code == 422
        assert client.put(SETTINGS, json={"site_name": "史记", "address": "https://site:8080/cats///"}).json()["address"] == "https://site:8080/cats"
        samples = client.get(URL + "/preview").json()
        assert len(samples) == 11
        assert {s["priority"] for s in samples} == {"important", "normal", "reminder"}
        assert "3 分 12 秒" in samples[7]["body"]
        assert all("RTSP" not in n["body"] and "example" not in n["body"] for n in samples)
        assert client.get(URL).json()[0]["last_sent_at"] is None
        assert client.put(SETTINGS, json={"site_name": "史记", "address": None}).json()["address"] is None
    assert create_app(app.state.settings).state.db.get_system_settings().address is None


def test_merged_delivery_and_quiet_exception(app, receiver):
    base, received = receiver
    when = datetime.fromisoformat("2026-12-14T23:35").astimezone().isoformat()
    quiet = dict(quiet_start="22:00", quiet_end="06:00")
    with TestClient(app) as client:
        client.post("/api/auth/login", json=LOGIN)
        client.put(SETTINGS, json={"site_name": "史记", "address": "https://home.example.com/cats/"})
        for path, options in {
            "all": {}, "quiet": quiet, "urgent": quiet | {"allow_important": True},
            "only_visit": {"events": ["visit"], "include_link": False},
            "disabled": {"allow_important": True, "enabled": False},
        }.items():
            channel = dict(name=path, kind="webhook", events=["visit", "frequent"], endpoint=f"{base}/{path}")
            assert client.put(URL, json=channel | options).status_code == 200
        service = app.state.notifications
        visit = Notice("visit", "普通", "如厕统计", when, event_id="a&b")
        warning = Notice("frequent", "提醒", "正文", when, "reminder", "a&b")
        urgent = Notice("frequent", "重要", "正文", when, "important", "a&b")
        service.publish(visit, warning, urgent)
        service.pool.shutdown()
        sent = dict(received)
        assert len(received) == 3 and set(sent) == {"/all", "/urgent", "/only_visit"}
        for path in ("/all", "/urgent"):
            assert sent[path]["priority"] == "important" and sent[path]["event_id"] == "a&b"
            assert sent[path]["url"] == "https://home.example.com/cats/?event=a%26b"
        assert "如厕统计" in sent["/all"]["body"] and "如厕统计" not in sent["/urgent"]["body"]
        assert sent["/only_visit"]["priority"] == "normal" and "url" not in sent["/only_visit"]
        ch = PushChannel.model_validate(channel | quiet | {"allow_important": True})
        assert not subscribed(ch, warning) and not subscribed(ch, visit)


def test_pipeline_stats_and_overlapping_alerts(app):
    db = app.state.db
    db.save_box_ruler(80, 60, "right", False)
    src = SimpleNamespace(is_live=True, measured_fps=10)
    pipeline = MonitorPipeline(app.state.settings, db, src)
    pipeline.notifications = Mock()
    pipeline.location_fusion.estimate = Mock(return_value={"grid_cell": "R2C3"})
    now = datetime.now().astimezone()
    start = now.replace(hour=7, minute=58, second=0, microsecond=0)
    for index, stamp in enumerate([start - timedelta(days=1), start - timedelta(hours=5, minutes=27), start]):
        when = stamp.isoformat()
        visit = CompletedVisit(str(index), when, when, when, when, 8.5, 30, .9, "confirmed")
        pipeline._handle_completed_visit(visit, 640, 480)
    message = pipeline.notifications.publish.call_args.args[-1]
    assert "今日第 2 次" in message.body and "5 小时 27 分钟" in message.body
    assert "正对入口" in message.body and "待确认" not in message.body
    assert message.path == "/?event=2"
    pipeline.sand_analyzer.analyze = Mock(return_value=SimpleNamespace(has_change=False))
    db.count_recent_visits = Mock(return_value=3)
    when = now.isoformat()
    pipeline._handle_completed_visit(CompletedVisit("multi", when, when, when, when, 15, 28, .9, "confirmed"), 640, 480)
    notices = pipeline.notifications.publish.call_args.args
    assert len(notices) == 2 and "疑似排尿异常" in notices[0].title
    assert {a["alert_type"] for a in db.list_alerts()} >= {"suspected_urinary_blockage", "frequent_litter_visits"}


def test_address_changes_affect_each_delivery(app, receiver):
    base, received = receiver
    with TestClient(app) as client:
        client.post("/api/auth/login", json=LOGIN)
        cfg = dict(**BARK, endpoint=base + "/bark")
        for site in ("https://one.local", "https://two.local", None):
            client.put(SETTINGS, json={"site_name": "史记", "address": site})
            assert client.post(URL + "/test", json=cfg).status_code == 200
            data = received[-1][1]
            assert data.get("url") == (site + "/?view=system" if site else None)
            assert "测试时间" in data["body"] and "手机" in data["body"]
