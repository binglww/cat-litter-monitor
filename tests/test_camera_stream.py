import time
from unittest.mock import Mock

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from app.vision.frame_source import RTSPFrameSource


URL = "/api/camera/stream"
LOGIN = {"password": "stream-test"}
OLD = "rtsp://old:secret@old.local/stream"
NEW = "rtsp://camera:p%40ss@new.local:8554/live?token=secret"


@pytest.fixture
def cfg(tmp_path):
    return Settings(_env_file=None, data_dir=str(tmp_path), auth_enabled=True, admin_password=LOGIN["password"],
                    video_source=OLD, pose_backend="contour", rtsp_timeout_sec=0.4, idle_fps=10, record_clips=False)


@pytest.fixture
def captures(monkeypatch):
    opened = {}

    def connect(source):
        cap = Mock()
        opened[source.url] = cap
        frame = np.zeros((480, 640, 3), np.uint8)
        if source.url == NEW:
            frame.fill(128)

        def read():
            time.sleep(0.02)
            return (False, None) if "broken" in source.url else (True, frame)

        cap.read.side_effect = read
        return cap

    monkeypatch.setattr(RTSPFrameSource, "_open_capture", connect)
    return opened


def test_stream_replacement(cfg, captures):
    app = create_app(cfg)
    with TestClient(app) as client:
        assert client.get(URL).status_code == 401
        assert client.put(URL, json={"url": NEW}).status_code == 401
        client.post("/api/auth/login", json=LOGIN)
        assert client.get(URL).json() == {"host": "old.local", "editable": True, "transport": "tcp"}
        for bad in ("", "file:///tmp/file", "http://host", "rtsp://", "rtsp://secret@host:90000", "rtsp://bad host"):
            response = client.put(URL, json={"url": bad})
            assert response.status_code == 422 and "secret" not in response.text
        response = client.put(URL, json={"url": "rtsp://broken.local/secret"})
        assert response.status_code == 502 and "secret" not in response.text
        assert client.get(URL).json()["host"] == "old.local"
        assert app.state.pipeline.source.url == OLD and not captures[OLD].release.called
        response = client.put(URL, json={"url": NEW})
        assert response.json() == {"host": "new.local:8554", "editable": True, "transport": "tcp"}
        assert client.get(URL).json() == response.json()
        assert "secret" not in client.get("/api/system/settings").text
        for _ in range(60):
            if app.state.pipeline.source.url == NEW and app.state.pipeline._live_frame.mean() == 128:
                break
            time.sleep(0.05)
        assert app.state.pipeline.source.url == NEW and app.state.pipeline._live_frame.mean() == 128
        assert captures[OLD].release.called
        replay = cfg.model_copy(update={"video_source": "replay.mp4"})
        assert app.state.db.resolve_video_source(replay) == ("replay.mp4", "tcp")
    assert captures[NEW].release.called
    restarted = create_app(cfg)
    with TestClient(restarted):
        assert restarted.state.pipeline.source.url == NEW


def test_transport_change_preserves_url_and_survives_restart(cfg, captures):
    app = create_app(cfg)
    with TestClient(app) as client:
        client.post("/api/auth/login", json=LOGIN)
        assert client.put(URL, json={"transport": "invalid"}).status_code == 422
        result = client.put(URL, json={"transport": "udp"})
        assert result.json() == {"host": "old.local", "transport": "udp", "editable": True}
        assert app.state.db.resolve_video_source(cfg) == (OLD, "udp")
        for _ in range(40):
            if app.state.pipeline.source.transport == "udp":
                break
            time.sleep(0.05)
        assert app.state.pipeline.source.transport == "udp"
        assert app.state.pipeline.source.url == OLD
        failed = client.put(URL, json={"url": "rtsp://broken.local/live", "transport": "tcp"})
        assert failed.status_code == 502
        assert client.get(URL).json() == result.json()
        assert client.put(URL, json={"url": NEW}).json()["transport"] == "udp"
    cfg.video_source = ""
    restarted = create_app(cfg)
    with TestClient(restarted) as client:
        assert restarted.state.pipeline.source.url == NEW
        assert restarted.state.pipeline.source.transport == "udp"
        client.post("/api/auth/login", json=LOGIN)
        assert client.put(URL, json={"transport": "tcp"}).json()["transport"] == "tcp"
        assert restarted.state.db.resolve_video_source(cfg) == (NEW, "tcp")


def test_first_stream(cfg, captures):
    cfg.video_source = ""
    app = create_app(cfg)
    with TestClient(app) as client:
        client.post("/api/auth/login", json=LOGIN)
        assert client.get(URL).json() == {"host": None, "editable": True, "transport": "tcp"}
        assert client.put(URL, json={"transport": "udp"}).status_code == 422
        assert not captures
        assert client.put(URL, json={"url": NEW}).status_code == 200
        for _ in range(40):
            if app.state.pipeline.get_live_frame_meta():
                break
            time.sleep(0.05)
        assert client.get("/api/preview/raw.jpg").status_code == 200


def test_stream_requires_auth_enabled(cfg):
    cfg.auth_enabled = False
    cfg.enable_worker = False
    with TestClient(create_app(cfg)) as client:
        assert client.get(URL).status_code == 403
        assert client.put(URL, json={"url": NEW}).status_code == 403
