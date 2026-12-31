import os
import time
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.db import Database, utc_now_iso
from app.main import create_app
from app.vision.frame_source import FramePacket
from app.vision.pipeline import MonitorPipeline
from app.vision.state_machine import CompletedVisit


URL = "/api/system/monitoring"
LOGIN = {"password": "config-test"}


@pytest.fixture
def cfg(tmp_path):
    return Settings(_env_file=None, enable_worker=False, data_dir=str(tmp_path), pose_backend="contour",
                    auth_enabled=True, admin_password=LOGIN["password"], video_source="rtsp://secret@camera/live",
                    idle_fps=2.5, frequent_visit_threshold=4, clip_retention_days=21)


def test_monitoring_import_auth_and_restart(cfg):
    with TestClient(create_app(cfg)) as client:
        assert client.get(URL).status_code == 401
        assert client.patch(URL, json={"idle_fps": 3}).status_code == 401
        client.post("/api/auth/login", json=LOGIN)
        initial = client.get(URL).json()
        assert initial["idle_fps"] == 2.5 and initial["clip_retention_days"] == 21
        assert initial["frequent_visit_threshold"] == 4 and initial["camera_offline_alert_sec"] == 30
        assert "video_source" not in initial and "password" not in str(initial)
        for bad in ({"preroll_seconds": 360}, {"snapshot_retention_days": 0}, {"idle_fps": -5},
                    {"frequent_visit_threshold": 1}, {"camera_offline_alert_sec": 0}, {"video_source": "file"},
                    {"active_fps": 2.0, "motion_area_ratio": 2}, {"record_clips": "false"}):
            assert client.patch(URL, json=bad).status_code == 422
        assert client.get(URL).json() == initial
        updated = {"auto_extract_dataset_frames": False, "record_clips": False, "idle_fps": 3}
        assert client.patch(URL, json=updated).json() == initial | updated
        assert client.patch(URL, json={"health_log_retention_days": 10}).status_code == 200
    cfg.frequent_visit_threshold = 8
    with TestClient(create_app(cfg)) as client:
        client.post("/api/auth/login", json=LOGIN)
        assert client.get(URL).json() == initial | updated | {"health_log_retention_days": 10}
    cfg.auth_enabled = False
    with TestClient(create_app(cfg)) as client:
        assert client.get(URL).status_code == 403
        assert client.patch(URL, json=updated).status_code == 403


def test_live_monitoring_and_retention(cfg):
    db = Database(cfg.db_path)
    pipeline = MonitorPipeline(cfg, db, SimpleNamespace(is_live=True, measured_fps=10))
    packet = FramePacket(np.zeros((240, 320, 3), np.uint8), 1, utc_now_iso(), 1)
    with TestClient(create_app(cfg, pipeline)) as client:
        client.post("/api/auth/login", json=LOGIN)
        options = dict(active_fps=6, idle_fps=3, motion_area_ratio=0.03, preroll_seconds=0, postroll_seconds=12,
                       max_clip_seconds=45, clip_retention_days=2, snapshot_retention_days=4, health_log_retention_days=5,
                       auto_extract_dataset_frames=False, dataset_sample_interval_sec=2.5, squat_confirm_sec=7,
                       exit_grace_sec=9, enter_confirm_sec=3, stillness_std_max=0.033, spine_compression_ratio=0.92,
                       anterior_flow_dig_threshold=1.2)
        old = pipeline.collector
        old.update(packet, True, 0.2)
        assert old.is_recording
        assert client.patch(URL, json=options).status_code == 200
        pipeline._apply_settings()
        assert old is pipeline.collector and old.is_recording
        old.flush(packet)
        pipeline.process_packet(packet)
        collector = pipeline.collector
        assert collector.nominal_fps == 6 and pipeline.settings.idle_fps == 3
        assert collector.postroll_seconds == 12 and collector.max_clip_seconds == 45
        assert not collector.auto_extract_frames and collector.sample_interval_sec == 2.5
        assert collector._preroll.maxlen == 0 and pipeline.motion.motion_area_ratio == 0.03
        assert pipeline.fsm.squat_confirm_sec == 7 and pipeline.fsm.exit_grace_sec == 9
        assert pipeline.fsm.stillness_std_max == 0.033 and pipeline.fsm.spine_compression_ratio == 0.92
        assert client.patch(URL, json={"record_clips": False}).status_code == 200
        pipeline.process_packet(packet)
        assert not pipeline.settings.record_clips
        clip = cfg.clips_dir / "old.mp4"
        snapshot = cfg.snapshots_dir / "old.jpg"
        sample = cfg.dataset_raw_dir / "sample.jpg"
        stamp = time.time() - 3 * 86400
        for file in (clip, snapshot, sample):
            file.touch()
            os.utime(file, (stamp, stamp))
        db.prune_old_health_logs = Mock()
        pipeline._maybe_run_retention(time.monotonic())
        assert not clip.exists() and snapshot.exists() and sample.exists()
        db.prune_old_health_logs.assert_called_once_with(5)


def test_live_alert_rules_and_preview(cfg):
    db = Database(cfg.db_path)
    source = SimpleNamespace(is_live=True, open=lambda: True, close=lambda: None, measured_fps=10)
    pipeline = MonitorPipeline(cfg, db, source)
    with TestClient(create_app(cfg, pipeline)) as client:
        client.post("/api/auth/login", json=LOGIN)
        changes = dict(frequent_visit_threshold=2, frequent_visit_window_min=15, no_elim_alert_hours=8,
                       camera_offline_alert_sec=10, camera_health_interval_sec=15)
        assert client.patch(URL, json=changes).status_code == 200
        previews = client.get("/api/notifications/preview").json()
        assert "15 分钟内进盆 2 次" in previews[1]["body"] and "8 小时" in previews[4]["title"]
        now = utc_now_iso()
        for event_id in ("a", "b"):
            visit = CompletedVisit(event_id, now, None, None, now, 0, 18, 0.8, "visit_no_elimination")
            pipeline._handle_completed_visit(visit, 640, 480)
        db.get_summary_stats = Mock(return_value={"hours_since_last_elim": 9, "camera_uptime_24h_pct": 99,
                                                  "last_elim_time": now})
        pipeline._check_long_no_elimination_alert(time.monotonic())
        pipeline._offline_since_ts = time.monotonic() - 12
        source.read = Mock(side_effect=[None, SimpleNamespace(timestamp=time.monotonic())])
        pipeline.process_packet = Mock()
        pipeline.run(max_frames=1)
        kinds = [a["alert_type"] for a in db.list_alerts()]
        assert kinds.count("frequent_litter_visits") == 1
        assert {"camera_offline", "camera_online", "prolonged_no_elimination"} <= set(kinds)
