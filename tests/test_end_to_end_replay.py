import sys
from pathlib import Path

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from generate_demo_video import generate_synthetic_visit_video

from app.config import Settings
from app.db import Database
from app.main import create_app
from app.vision.frame_source import VideoFileFrameSource
from app.vision.pipeline import MonitorPipeline


def test_full_end_to_end_offline_replay(tmp_path: Path):
    video_path = tmp_path / "synthetic_visit.mp4"
    generate_synthetic_visit_video(video_path, target_row=1, target_col=2, fps=6)  # R2C3

    settings = Settings(
        _env_file=None,
        video_source=str(video_path),
        mode="full",
        data_dir=str(tmp_path / "data"),
        pose_backend="contour",
        record_clips=True,
        auto_extract_dataset_frames=True,
        enter_confirm_sec=2.0,
        squat_confirm_sec=5.0,
        exit_grace_sec=10.0,
    )
    db = Database(settings.db_path)
    source = VideoFileFrameSource(video_path, sample_fps=3.0)
    pipeline = MonitorPipeline(settings=settings, db=db, source=source)

    summary = pipeline.run()
    assert summary["processed_frames"] > 60
    assert summary["events_created"] == 1
    assert summary["clips_created"] >= 1

    events = db.list_events()
    assert len(events) == 1
    ev = events[0]
    assert ev["status"] == "confirmed"
    assert 5.0 <= ev["duration_sec"] <= 12.0
    assert ev["location"] is not None
    assert ev["location"]["grid_cell"] == "R2C3"
    if ev["location"]["method"] == "pose_surface_verified":
        bout = ev["location"]["multi_frame_stats"]["bouts"][0]
        assert bout["location_source"] == "surface"
        assert (bout["x"], bout["y"]) == (ev["location"]["x"], ev["location"]["y"])
        assert (settings.snapshots_dir / ev["snapshot_post_squat"]).exists()
    else:
        assert ev["location"]["method"] in ("pose_sand_verified", "pose_primary_broad_sand")
    assert ev["snapshot_enter"] is not None
    assert (settings.snapshots_dir / ev["snapshot_enter"]).exists()
    assert (settings.snapshots_dir / ev["snapshot_squat"]).exists()
    assert (settings.snapshots_dir / ev["snapshot_before"]).exists()
    assert (settings.snapshots_dir / ev["snapshot_after"]).exists()

    # Verify collected motion clip (relative path + H.264 playable + linked event_id) + dataset frames
    clips = db.list_motion_clips()
    assert len(clips) >= 1
    assert not Path(clips[0]["clip_path"]).is_absolute()
    abs_clip = settings.clips_dir / clips[0]["clip_path"]
    assert abs_clip.exists()
    assert clips[0]["extracted_frames"] >= 1
    assert clips[0]["event_id"] == ev["event_id"]

    # Verify clip was recorded as browser-playable H.264 when ffmpeg is available
    import shutil, subprocess
    if shutil.which("ffprobe") and shutil.which("ffmpeg"):
        stream = subprocess.check_output(
            ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=codec_name,nb_read_frames,pix_fmt", "-count_frames", "-of", "csv=p=0", str(abs_clip)],
            text=True,
        ).strip()
        assert stream == f"h264,yuv420p,{clips[0]['frame_count']}"

    # Verify zero preview / status files were written to disk (pure RAM hub!)
    assert not (settings.data_path / "latest_preview.jpg").exists()
    assert not (settings.data_path / "latest_raw.jpg").exists()
    assert not (settings.data_path / "worker_status.json").exists()

    # Verify FastAPI serves the recorded event, heatmap, snapshot, and in-memory preview cleanly
    settings.enable_worker = False
    app = create_app(settings=settings, pipeline=pipeline)
    client = TestClient(app)

    r_sum = client.get("/api/summary")
    assert r_sum.status_code == 200
    assert r_sum.json()["today_confirmed_count"] == 1
    assert r_sum.json()["camera_status"] == "ok"

    r_heat = client.get("/api/analytics/heatmap?days=30")
    assert r_heat.status_code == 200
    assert r_heat.json()["total_located"] == 1
    r2c3 = next(c for c in r_heat.json()["cells"] if c["grid_cell"] == "R2C3")
    assert r2c3["count"] == 1

    r_snap = client.get(f"/api/snapshots/{ev['snapshot_squat']}")
    assert r_snap.status_code == 200
    assert r_snap.headers["content-type"] == "image/jpeg"

    original = client.get("/api/preview/raw.jpg").content
    r_prev = client.get("/api/preview/latest.jpg")
    assert r_prev.status_code == 200
    assert r_prev.headers["content-type"] == "image/jpeg"
    assert len(r_prev.content) > 2000

    r_raw = client.get("/api/preview/raw.jpg")
    assert r_raw.status_code == 200
    assert r_raw.content == original
    assert r_raw.headers["content-type"] == "image/jpeg"

    r_cap = client.post("/api/preview/capture-once")
    assert r_cap.status_code == 200
    assert r_cap.json()["width"] == 640


def test_permanent_sand_change_does_not_loop_recordings(tmp_path: Path):
    """Regression test: a permanent sand mound/clump after exit must be absorbed and stop recording."""
    import cv2
    import numpy as np
    from datetime import datetime, timedelta
    from app.vision.frame_source import FramePacket

    model_path = ROOT / "data" / "models" / "yolo11n_cat.onnx"
    settings = Settings(
        _env_file=None,
        mode="full",
        data_dir=str(tmp_path / "data"),
        pose_backend="yolo_cat",
        model_path=str(model_path),
        model_imgsz=640,
        record_clips=True,
        postroll_seconds=4.0,
        max_clip_seconds=20.0,
        enable_worker=False,
    )
    db = Database(settings.db_path)

    class _DummySrc:
        is_live = False
        measured_fps = 2.0
        def open(self): return True
        def read(self, timeout_sec=5.0): return None
        def close(self): pass

    pipeline = MonitorPipeline(settings=settings, db=db, source=_DummySrc())

    rng = np.random.default_rng(1)
    base = np.clip(180 + rng.normal(0, 8, (480, 640, 3)), 0, 255).astype(np.uint8)
    changed = base.copy()
    # Permanent static 10% ROI change (e.g. scooped sand mound or moved object, NOT a cat)
    cv2.rectangle(changed, (240, 180), (360, 290), (110, 110, 110), -1)

    t0 = datetime(2026, 12, 10, 22, 0, 0)
    # 4 clean idle frames
    for i in range(4):
        ts = i * 0.5
        pkt = FramePacket(base.copy(), ts, (t0 + timedelta(seconds=ts)).isoformat(timespec="seconds"), i)
        pipeline.process_packet(pkt)

    # 80 frames (40 seconds) of permanent static scene change with NO cat
    for i in range(4, 84):
        ts = i * 0.5
        pkt = FramePacket(changed.copy(), ts, (t0 + timedelta(seconds=ts)).isoformat(timespec="seconds"), i)
        res = pipeline.process_packet(pkt)

    # Must have absorbed the static background and stopped recording!
    assert res["triggered"] is False
    assert res["motion_ratio"] == 0.0
    assert pipeline.collector.is_recording is False
    assert len(db.list_motion_clips()) <= 1


def test_real_yolo_idle_unload_and_motion_reload_cycle(tmp_path: Path):
    """Verify REAL yolo11n_cat.onnx unloads after idle timeout and reloads cleanly on cat arrival."""
    import cv2
    import numpy as np
    from datetime import datetime, timedelta
    from app.vision.frame_source import FramePacket

    model_path = ROOT / "data" / "models" / "yolo11n_cat.onnx"
    cat_path = ROOT / "tests" / "fixtures" / "sample_cat.jpg"
    assert model_path.exists() and cat_path.exists()

    settings = Settings(
        _env_file=None,
        mode="full",
        data_dir=str(tmp_path / "data"),
        pose_backend="yolo_cat",
        model_path=str(model_path),
        model_imgsz=640,
        model_idle_unload_sec=2.0,
        record_clips=False,
        enable_worker=False,
    )
    db = Database(settings.db_path)

    class _DummySrc:
        is_live = False
        measured_fps = 2.0
        def open(self): return True
        def read(self, timeout_sec=5.0): return None
        def close(self): pass

    pipeline = MonitorPipeline(settings=settings, db=db, source=_DummySrc())
    assert pipeline.pose.is_loaded is True

    empty = np.full((480, 640, 3), 185, dtype=np.uint8)
    cat_img = cv2.resize(cv2.imread(str(cat_path)), (640, 480))
    t0 = datetime(2026, 12, 10, 22, 0, 0)

    # Run empty idle frames past model_idle_unload_sec (2.0s)
    for i in range(10):
        ts = i * 0.5
        pkt = FramePacket(empty.copy(), ts, (t0 + timedelta(seconds=ts)).isoformat(timespec="seconds"), i)
        pipeline.process_packet(pkt)

    assert pipeline.pose.is_loaded is False  # Reclaimed RAM during idle!

    # Cat appears -> motion triggers -> model lazily reloads and detects real cat!
    pkt_cat = FramePacket(cat_img, 5.0, (t0 + timedelta(seconds=5.0)).isoformat(timespec="seconds"), 10)
    res = pipeline.process_packet(pkt_cat)
    assert pipeline.pose.is_loaded is True
    assert res["state"] == "ENTER_PENDING"


def test_sleep_or_stream_gap_never_splices_stale_preroll_into_new_clip(tmp_path: Path):
    """
    Regression test for 07:45 -> 08:02 video jump bug:
    When macOS sleeps (monotonic clock pauses while wall_time_iso jumps 17 minutes) or RTSP drops,
    pre-sleep Night-IR pre-roll frames must NEVER be spliced onto post-wake daytime clips.
    """
    import cv2
    import numpy as np
    from datetime import datetime, timedelta
    from app.vision.frame_source import FramePacket

    settings = Settings(
        _env_file=None,
        mode="full",
        data_dir=str(tmp_path / "data"),
        pose_backend="contour",
        record_clips=True,
        auto_extract_dataset_frames=False,
        preroll_seconds=4.0,
        postroll_seconds=3.0,
        enable_worker=False,
    )
    db = Database(settings.db_path)

    class _DummySrc:
        is_live = False
        measured_fps = 3.0
        def open(self): return True
        def read(self, timeout_sec=5.0): return None
        def close(self): pass

    pipeline = MonitorPipeline(settings=settings, db=db, source=_DummySrc())

    # 1. Pre-sleep frames at 07:45:07..07:45:11 (dim grayscale IR, pixel value ~70)
    ir_frame = np.full((480, 640, 3), 70, dtype=np.uint8)
    t_pre = datetime.fromisoformat("2026-12-13T07:45:07+08:00")
    for i in range(12):
        ts = i * 0.35
        wall = (t_pre + timedelta(seconds=ts)).isoformat(timespec="seconds")
        pipeline.process_packet(FramePacket(ir_frame.copy(), ts, wall, i))

    assert len(pipeline.collector._preroll) > 0

    # 2. System sleeps 17m 30s -> monotonic timestamp advances by only 0.4s, wall clock is 08:02:39!
    day_bg = np.full((480, 640, 3), 185, dtype=np.uint8)
    day_motion = day_bg.copy()
    cv2.circle(day_motion, (320, 260), 65, (30, 90, 170), -1)

    t_wake = datetime.fromisoformat("2026-12-13T08:02:38+08:00")
    # First wake frame reseeds post-gap background cleanly without triggering stale IR diff
    pkt_wake0 = FramePacket(day_bg.copy(), 4.6, t_wake.isoformat(timespec="seconds"), 12)
    pipeline.process_packet(pkt_wake0)
    assert len(pipeline.collector._preroll) <= 1

    # Active motion at 08:02:39..08:02:41 followed by quiet post-roll
    mono_ts = 5.0
    for j in range(18):
        mono_ts += 0.35
        wall = (t_wake + timedelta(seconds=1.0 + j * 0.35)).isoformat(timespec="seconds")
        frm = day_motion.copy() if j < 5 else day_bg.copy()
        # Jitter moving circle during active motion frames so frame_diff_ratio >= 0.003
        if j < 5:
            cv2.circle(frm, (300 + j * 12, 255), 55, (25, 80, 165), -1)
        pipeline.process_packet(FramePacket(frm, mono_ts, wall, 13 + j))

    clips = db.list_motion_clips()
    assert len(clips) == 1
    clip = clips[0]
    # Clip start timestamp MUST be >= 08:02:38, NEVER 07:45:07!
    assert clip["created_at"].startswith("2026-12-13T08:02:")

    # Verify first frame of the recorded MP4 is daytime brightness (~185), NOT dark 07:45 IR (~70)
    cap = cv2.VideoCapture(str(settings.clips_dir / clip["clip_path"]))
    ok, first_frame = cap.read()
    cap.release()
    assert ok and first_frame is not None
    assert float(first_frame.mean()) > 130.0

