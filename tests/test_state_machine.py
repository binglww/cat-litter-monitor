import math
from datetime import datetime, timedelta

import numpy as np

from app.vision.calibration import LitterBoxCalibrator
from app.vision.frame_source import FramePacket
from app.vision.pose_estimator import PoseObservation
from app.vision.state_machine import BehaviorState, BehaviorStateMachine


def _make_obs(cx: float, cy: float, half_len: float = 60.0, heading: float = 0.0) -> PoseObservation:
    dx = math.cos(heading)
    dy = math.sin(heading)

    def pt(offset: float) -> tuple[float, float, float]:
        return (cx + offset * dx, cy + offset * dy, 0.9)

    kpts = {
        "head_center": pt(half_len * 0.95),
        "neck_shoulder": pt(half_len * 0.65),
        "spine_mid": pt(0.0),
        "hip_center": pt(-half_len * 0.55),
        "tail_base": pt(-half_len * 0.85),
        "tail_mid": pt(-half_len * 1.05),
    }
    return PoseObservation(
        bbox=(cx - half_len, cy - 30, cx + half_len, cy + 30),
        det_conf=0.9,
        keypoints=kpts,
        body_length_px=half_len * 1.5,
        heading_rad=heading,
        backend_name="test",
    )


def _packet(ts: float) -> FramePacket:
    base = datetime(2026, 12, 10, 20, 0, 0)
    frame = np.full((480, 640, 3), 128, dtype=np.uint8)
    return FramePacket(
        frame=frame,
        timestamp=ts,
        wall_time_iso=(base + timedelta(seconds=ts)).isoformat(timespec="seconds"),
        frame_index=int(ts * 2),
    )


def _calibrator() -> LitterBoxCalibrator:
    return LitterBoxCalibrator([[100, 60], [540, 60], [540, 420], [100, 420]], 640, 480)


def test_pass_by_does_not_create_event():
    fsm = BehaviorStateMachine(enter_confirm_sec=2.0, squat_confirm_sec=5.0, exit_grace_sec=10.0)
    cal = _calibrator()
    for t in [0.0, 0.5, 1.0]:
        assert fsm.update(_packet(t), None, cal) is None
    # Cat peeks for 1.0s (< 2.0s) then leaves (advance past miss_grace_sec=1.5s)
    assert fsm.update(_packet(1.5), _make_obs(300, 240), cal) is None
    assert fsm.state == BehaviorState.ENTER_PENDING
    assert fsm.update(_packet(2.0), _make_obs(300, 240), cal) is None
    for t in [2.5, 3.0, 3.5, 4.0]:
        assert fsm.update(_packet(t), None, cal) is None
    assert fsm.state == BehaviorState.IDLE


def test_digging_without_still_squat_marks_visit_no_elimination():
    fsm = BehaviorStateMachine(enter_confirm_sec=2.0, squat_confirm_sec=5.0, exit_grace_sec=6.0)
    cal = _calibrator()
    # Idle pre-frames
    for t in [0.0, 0.5]:
        fsm.update(_packet(t), None, cal)
    # Cat enters and keeps digging actively (high anterior flow)
    for i in range(20):
        t = 1.0 + i * 0.5
        obs = _make_obs(300 + 8 * math.sin(i), 240, half_len=65.0, heading=0.2 * math.sin(i))
        assert fsm.update(_packet(t), obs, cal, anterior_flow=2.5) is None
    # Cat leaves and stays out past exit_grace_sec
    visit = None
    for i in range(18):
        t = 11.5 + i * 0.5
        visit = fsm.update(_packet(t), None, cal)
        if visit:
            break
    assert visit is not None
    assert visit.status == "visit_no_elimination"
    assert visit.duration_sec == 0.0
    assert visit.squat_frame is None
    assert visit.post_squat_frame is None


def test_pre_frame_ring_excludes_half_entered_cat_frames():
    fsm = BehaviorStateMachine()
    cal = _calibrator()
    empty_pkt = FramePacket(
        frame=np.full((480, 640, 3), 200, dtype=np.uint8),
        timestamp=0.0,
        wall_time_iso="2026-12-12T08:00:00+08:00",
        frame_index=0,
    )
    fsm.update(empty_pkt, None, cal)
    # Cat detected at outer edge (not yet inside box) -> must NOT overwrite clean empty pre-frame ring
    edge_pkt = FramePacket(
        frame=np.full((480, 640, 3), 50, dtype=np.uint8),
        timestamp=0.5,
        wall_time_iso="2026-12-12T08:00:01+08:00",
        frame_index=1,
    )
    fsm.update(edge_pkt, _make_obs(30, 30, half_len=40.0), cal)
    assert len(fsm._pre_frame_ring) == 1
    assert int(fsm._pre_frame_ring[0][0, 0, 0]) == 200


def test_confirmed_squat_and_brief_reentry_not_duplicated():
    fsm = BehaviorStateMachine(enter_confirm_sec=2.0, squat_confirm_sec=5.0, exit_grace_sec=10.0)
    cal = _calibrator()
    # Idle
    for t in [0.0, 0.5, 1.0]:
        fsm.update(_packet(t), None, cal)
    # Walk in stretched (half_len=72) for 3.5s
    for i in range(8):
        t = 1.5 + i * 0.5
        fsm.update(_packet(t), _make_obs(180 + i * 18, 240, half_len=72.0), cal, anterior_flow=0.5)
    assert fsm.state == BehaviorState.IN_BOX_ACTIVE

    # Stationary compressed squat (half_len=48 -> ratio 0.67 < 0.86) for 8s
    for i in range(17):
        t = 5.5 + i * 0.5
        fsm.update(_packet(t), _make_obs(320, 240, half_len=48.0), cal, anterior_flow=0.2)
    assert fsm.state == BehaviorState.ELIM_CONFIRMED

    # Cat leaves for 4s (< 10s grace) and briefly returns to bury -> should NOT emit duplicate!
    for i in range(8):
        t = 14.0 + i * 0.5
        assert fsm.update(_packet(t), None, cal) is None
    assert fsm.state == BehaviorState.EXIT_PENDING

    for i in range(4):
        t = 18.0 + i * 0.5
        assert fsm.update(_packet(t), _make_obs(310 + i * 5, 240, half_len=65.0), cal, anterior_flow=2.0) is None
    assert fsm.state == BehaviorState.POST_ELIM_ACTIVE

    # Final exit past grace window -> emits exactly 1 confirmed event
    visit = None
    for i in range(28):
        t = 20.0 + i * 0.5
        visit = fsm.update(_packet(t), None, cal)
        if visit:
            break

    assert visit is not None
    assert visit.status == "confirmed"
    assert visit.duration_sec >= 5.0
    assert len(visit.squat_observations) >= 10
    assert fsm.state == BehaviorState.IDLE


def test_single_frame_miss_during_squat_does_not_abort_elimination():
    fsm = BehaviorStateMachine(enter_confirm_sec=2.0, squat_confirm_sec=5.0, exit_grace_sec=8.0, miss_grace_sec=1.5)
    cal = _calibrator()
    for t in [0.0, 0.5]:
        fsm.update(_packet(t), None, cal)
    for i in range(6):
        fsm.update(_packet(1.0 + i * 0.5), _make_obs(200 + i * 20, 240, half_len=70.0), cal)
    assert fsm.state == BehaviorState.IN_BOX_ACTIVE

    # Squat stably for 8.5s -> enters ELIM_CONFIRMED
    for i in range(18):
        fsm.update(_packet(4.0 + i * 0.5), _make_obs(320, 240, half_len=48.0), cal)
    assert fsm.state == BehaviorState.ELIM_CONFIRMED

    # Single missed detection (0.5s < 1.5s miss_grace_sec) must NOT drop out of ELIM_CONFIRMED!
    assert fsm.update(_packet(13.0), None, cal) is None
    assert fsm.state == BehaviorState.ELIM_CONFIRMED
    assert fsm.update(_packet(13.5), _make_obs(320, 240, half_len=48.0), cal) is None
    assert fsm.state == BehaviorState.ELIM_CONFIRMED


def test_capture_early_uncovered_frames_without_recording(tmp_path):
    import cv2
    from fastapi.testclient import TestClient

    from app.config import Settings
    from app.main import create_app
    from app.vision.frame_source import VideoFileFrameSource
    from app.vision.pipeline import MonitorPipeline

    settings = Settings(data_dir=str(tmp_path), pose_backend="contour", record_clips=False,
                        enable_worker=False, auth_enabled=False)
    app = create_app(settings)
    pipeline = MonitorPipeline(settings, app.state.db, VideoFileFrameSource(tmp_path / "unused.mp4"))
    fsm = pipeline.fsm
    cal = pipeline.calibrator = _calibrator()
    fsm.update(_packet(0), None, cal)
    for i in range(6):
        fsm.update(_packet(1 + i * 0.5), _make_obs(200 + i * 20, 240, half_len=70), cal)
    for i in range(18):
        fsm.update(_packet(4 + i * 0.5), _make_obs(320, 240, half_len=48), cal)
    assert fsm.state == BehaviorState.ELIM_CONFIRMED
    # A brief glimpse during the debounce period, then the sand is covered.
    for i in range(32):
        packet = _packet(13 + i * 0.5)
        if i < 2:
            cv2.circle(packet.frame, (285, 240), 12, (25, 25, 40), -1)
        visit = fsm.update(packet, None, cal)
        if visit:
            break
    assert visit is not None
    assert visit.post_squat_frame is not None
    event_id = pipeline._handle_completed_visit(visit, 640, 480)
    client = TestClient(app)
    event = client.get(f"/api/events/{event_id}").json()
    assert event["snapshot_post_squat"] == f"{event_id}_post_squat.jpg"
    assert event["excretion_type"] == "unknown"
    assert event["clip_path"] is None
    raw = client.get(f"/api/snapshots/{event['snapshot_post_squat']}")
    image = cv2.imdecode(np.frombuffer(raw.content, np.uint8), cv2.IMREAD_COLOR)
    assert image.shape == (480, 640, 3)
    assert image[240, 285, 0] < 50
    assert len(list(settings.snapshots_dir.glob("*_post_squat.jpg"))) == 1


def test_capture_uses_each_bout_and_keeps_one_best_original():
    from app.vision.post_squat import PostSquatCapture

    capture = PostSquatCapture()
    before = _packet(0).frame
    for ts, x, value in [(1, 210, 80), (16, 430, 20), (30, 210, 75)]:
        cal = _calibrator()
        capture.start(ts, cal.pixel_to_norm(x, 240), before, cal)
        for t in [ts + 10, ts + 10.4]:
            pkt = _packet(t)
            pkt.frame[230:250, x-10:x+10] = value
            capture.consider(pkt)
        assert capture.best_frame is not None
    assert capture.best_frame[240, 430, 0] == 20


def test_capture_skips_old_spots_moving_objects_and_late_changes():
    from app.vision.post_squat import PostSquatCapture

    cal = _calibrator()
    capture = PostSquatCapture()
    old = _packet(0)
    old.frame[230:250, 310:330] = 20
    capture.start(1, (0.5, 0.5), old.frame, cal)
    for ts, x in [(1, 320), (1.5, 320), (2, 350), (2.5, 365), (3, 380), (14, 350), (15, 350)]:
        packet = _packet(ts)
        packet.frame[230:250, x-10:x+10] = 20
        capture.consider(packet)
    assert capture.best_frame is None
    capture.start(15, None, old.frame, cal)
    capture.consider(_packet(15))
    capture.consider(_packet(15.5))
    assert capture.best_frame is None


def test_capture_without_baseline_requires_a_strong_stable_target():
    from app.vision.post_squat import PostSquatCapture

    capture = PostSquatCapture()
    capture.start(1, (0.5, 0.5), None, _calibrator())
    # Low contrast, away from the estimated drop point, moving, then a single glimpse.
    for t, x, value in [(1, 320, 85), (1.5, 320, 85), (2, 399, 25), (2.5, 399, 25),
                        (3, 280, 25), (3.5, 300, 25), (4, 320, 25)]:
        pkt = _packet(t)
        pkt.frame[225:255, x-15:x+15] = value
        capture.consider(pkt)
        assert capture.best_frame is None

    # A partial obstruction shifts the center a little, but the same target is still visible.
    second = _packet(4.5)
    second.frame[225:255, 313:343] = 25
    capture.consider(second)
    assert capture.best_frame is pkt.frame


def test_capture_night_exposure_change_and_existing_clump():
    from app.vision.post_squat import PostSquatCapture

    capture = PostSquatCapture()
    before = _packet(0).frame
    before[230:250, 270:290] = 48
    capture.start(1, (0.5, 0.5), before, _calibrator())
    for ts in [1, 1.5, 2, 2.5]:
        pkt = _packet(ts)
        pkt.frame[:] = before + 35
        if ts >= 2:
            # Only 10 darker than before, but 45 darker than the newly brightened sand.
            pkt.frame[230:250, 310:330] = 118
        capture.consider(pkt)
        if ts < 2.5:
            assert capture.best_frame is None
    assert capture.best_frame is not None


def test_capture_night_rejects_small_sand_marks_and_changing_silhouette():
    from app.vision.post_squat import PostSquatCapture

    capture = PostSquatCapture()
    capture.start(1, (0.5, 0.5), _packet(0).frame, _calibrator())
    for t, radius in [(1, 6), (1.5, 6), (2, 11), (2.5, 20)]:
        pkt = _packet(t)
        pkt.frame[240-radius:240+radius, 320-radius:320+radius] = 30
        capture.consider(pkt)
    assert capture.best_frame is None


def test_second_upright_squat_survives_a_stretch_but_digging_pauses_do_not_count():
    from app.vision.location_fusion import LocationFusionEngine

    cal = _calibrator()
    fsm = BehaviorStateMachine(enter_confirm_sec=2, squat_confirm_sec=5, exit_grace_sec=6)
    fsm.update(_packet(0), None, cal)
    for i in range(6):
        fsm.update(_packet(1 + i * 0.5), _make_obs(180 + i * 18, 170, half_len=70), cal)
    for i in range(22):
        fsm.update(_packet(4 + i * 0.5), _make_obs(350, 170, half_len=46), cal)
    assert fsm.state == BehaviorState.ELIM_CONFIRMED

    # Short bouts of stillness between paw movements are not a second elimination.
    for i in range(28):
        flow = 2.5 if i < 6 or i % 6 == 0 else 0.1
        fsm.update(_packet(15 + i * 0.5), _make_obs(410, 290, half_len=48), cal, flow)
    assert fsm.state != BehaviorState.ELIM_CONFIRMED

    # Same stationary hips, with the head farther from the tail than when walking.
    for i in range(32):
        length = 75 if i < 20 else 82
        fsm.update(_packet(29 + i * 0.5), _make_obs(245, 240, half_len=length), cal)
    assert fsm.state == BehaviorState.ELIM_CONFIRMED
    for i in range(20):
        frame = _packet(45 + i * 0.5)
        frame.frame[223:257, 184:218] = 25
        visit = fsm.update(frame, None, cal)
        if visit:
            break
    assert visit is not None and len(visit.bouts) == 2
    assert visit.bouts[0].surface_xy is None
    assert visit.bouts[1].surface_xy is not None
    assert visit.post_squat_frame is not None
    estimate = LocationFusionEngine().estimate(visit.squat_observations, cal, 640, 480, bouts=visit.bouts)
    first, second = estimate["multi_frame_stats"]["bouts"]
    assert first["grid_cell"] == "R1C2"
    assert second["grid_cell"] == "R2C1"
    assert second["location_source"] == "surface"
    assert np.allclose([second["x"], second["y"]], cal.pixel_to_norm(201, 240), atol=0.01)


def test_confirmed_squat_survives_hip_jitter_but_splits_on_real_translation():
    cal = _calibrator()
    for moves in (False, True):
        fsm = BehaviorStateMachine()
        for i in range(84):
            # Same hip displacement, either an isolated keypoint error or a
            # translation of the entire cat within the same grid cell.
            offset = 36 if 30 <= i < 37 or (moves and i >= 37) else 0
            obs = _make_obs(320 + (offset if moves else 0), 240, half_len=90)
            if not moves:
                x, y, confidence = obs.keypoints["hip_center"]
                obs.keypoints["hip_center"] = (x + offset, y, confidence)
            fsm.update(_packet(i / 3), obs, cal, anterior_flow=0.1)
        visit = fsm.force_finalize_if_active(_packet(28))
        assert visit is not None
        assert len(visit.bouts) == (2 if moves else 1)
        if not moves:
            assert visit.duration_sec > 24


def test_capture_separates_new_spot_touching_moving_warm_fur():
    from app.vision.post_squat import PostSquatCapture

    cal = _calibrator()
    for with_spot in (False, True):
        capture = PostSquatCapture()
        capture.start(1, (0.5, 0.5), _packet(0).frame, cal)
        for i in range(3):
            pkt = _packet(1 + i * 0.4)
            # Warm fur and the spot touch in the colour mask. Only the spot
            # is locally darker and fixed as the cat shifts upward.
            pkt.frame[170 - i * 8:300 - i * 8, 180:310] = (64, 67, 80)
            if with_spot:
                pkt.frame[225:255, 310:334] = (12, 15, 34)
            capture.consider(pkt)
        assert (capture.best_frame is not None) == with_spot
        if with_spot:
            assert capture.best_position is not None
            assert np.allclose(capture.best_position[1:], cal.pixel_to_norm(322, 240), atol=0.02)


def test_short_squat_with_collapsed_spine_confirms_without_false_pause_credit():
    cal = _calibrator()
    fsm = BehaviorStateMachine(enter_confirm_sec=2.0, squat_confirm_sec=5.0, exit_grace_sec=6.0)
    fsm.update(_packet(0.0), None, cal)
    # Walk in for 4s
    for i in range(12):
        t = 0.5 + i / 3.0
        fsm.update(_packet(t), _make_obs(180 + i * 12, 240, half_len=70.0), cal, anterior_flow=1.2)
    assert fsm.state == BehaviorState.IN_BOX_ACTIVE

    # Active sniffing/digging (flow=1.0) at a fixed spot for 3.5s followed by a 1.7s pause
    # must NOT backdate stillness over the active frames to falsely confirm.
    for i in range(11):
        t = 4.5 + i / 3.0
        fsm.update(_packet(t), _make_obs(320, 240, half_len=55.0), cal, anterior_flow=1.0)
    for i in range(5):
        t = 8.2 + i / 3.0
        fsm.update(_packet(t), _make_obs(320, 240, half_len=55.0), cal, anterior_flow=0.2)
    assert fsm.state != BehaviorState.ELIM_CONFIRMED

    # Now cat moves to corner and performs a real 6.0s quiet urination squat (10.5s..16.5s)
    # with brief collapsed-spine keypoint flips (body_len < 0.12) while bbox stays frozen.
    for i in range(3):
        t = 9.8 + i * 0.2
        fsm.update(_packet(t), _make_obs(360 + i * 20, 300, half_len=65.0), cal, anterior_flow=1.2)
    for i in range(19):
        t = 10.5 + i / 3.0
        if 11 <= i <= 14:
            obs = _make_obs(420, 330, half_len=12.0, heading=2.5 if i == 12 else -2.3)
            obs.bbox = (360.0, 290.0, 480.0, 370.0)
        else:
            obs = _make_obs(420, 330, half_len=36.0, heading=-1.5)
            obs.bbox = (360.0, 290.0, 480.0, 370.0)
        fsm.update(_packet(t), obs, cal, anterior_flow=0.15)
    assert fsm.state == BehaviorState.ELIM_CONFIRMED


def test_manual_feedback_promotes_visit_no_elimination_without_skewing_avg(tmp_path):
    from app.db import Database

    db = Database(tmp_path / "test.db")
    today = datetime.now().strftime("%Y-%m-%d")
    db.insert_event(
        {
            "event_id": "evt_real",
            "enter_time": f"{today}T10:00:00+08:00",
            "elim_start_time": f"{today}T10:00:10+08:00",
            "elim_end_time": f"{today}T10:00:22+08:00",
            "exit_time": f"{today}T10:00:35+08:00",
            "duration_sec": 12.0,
            "total_visit_sec": 35.0,
            "confidence": 0.85,
            "status": "confirmed",
            "excretion_type": "urine",
        }
    )
    db.insert_event(
        {
            "event_id": "evt_missed",
            "enter_time": f"{today}T19:21:43+08:00",
            "elim_start_time": None,
            "elim_end_time": None,
            "exit_time": f"{today}T19:22:14+08:00",
            "duration_sec": 0.0,
            "total_visit_sec": 31.6,
            "confidence": 0.65,
            "status": "visit_no_elimination",
            "excretion_type": "unknown",
        }
    )
    updated = db.update_event_feedback("evt_missed", grid_cell="R3C3", excretion_type="urine", x=0.79, y=0.74)
    assert updated is not None
    assert updated["status"] == "confirmed"
    assert updated["excretion_type"] == "urine"
    summary = db.get_summary_stats()
    assert summary["today_confirmed_count"] == 2
    assert summary["today_urine_count"] == 2
    assert summary["today_feces_count"] == 0
    assert summary["today_avg_duration_sec"] == 12.0

    db.insert_event(
        {
            "event_id": "evt_both",
            "enter_time": f"{today}T20:00:00+08:00",
            "elim_start_time": f"{today}T20:00:10+08:00",
            "elim_end_time": f"{today}T20:00:40+08:00",
            "exit_time": f"{today}T20:01:00+08:00",
            "duration_sec": 30.0,
            "total_visit_sec": 60.0,
            "confidence": 0.9,
            "status": "confirmed",
            "excretion_type": "both",
        }
    )
    summary2 = db.get_summary_stats()
    assert summary2["today_confirmed_count"] == 3
    assert summary2["today_urine_count"] == 3
    assert summary2["today_feces_count"] == 1

    trends = db.get_daily_trends(days=3)
    today_point = [p for p in trends if p["date"] == today][0]
    assert today_point["confirmed_count"] == 3
    assert today_point["urine_count"] == 3
    assert today_point["feces_count"] == 1


def test_upright_still_urination_above_098_ratio_confirms():
    cal = _calibrator()
    fsm = BehaviorStateMachine(enter_confirm_sec=2.0, squat_confirm_sec=5.0, exit_grace_sec=6.0)
    fsm.update(_packet(0.0), None, cal)
    # Walk in with half_len=65 to establish walking baseline
    for i in range(6):
        fsm.update(_packet(1.0 + i * 0.5), _make_obs(200 + i * 20, 240, half_len=65.0), cal, anterior_flow=1.0)
    # Stand/squat rock-steady with slightly extended spine (ratio ~1.015) for 7.5s
    for i in range(16):
        fsm.update(_packet(4.0 + i * 0.5), _make_obs(320, 240, half_len=66.0), cal, anterior_flow=0.2)
    assert fsm.state == BehaviorState.ELIM_CONFIRMED
    visit = None
    for i in range(18):
        visit = fsm.update(_packet(12.0 + i * 0.5), None, cal)
        if visit:
            break
    assert visit is not None
    assert visit.status == "confirmed"
    assert visit.has_compressed_squat is False


def test_anterior_flow_normalizes_box_scale_and_dt():
    import cv2
    from app.vision.motion import ROIMotionDetector

    f1 = np.full((240, 320, 3), 120, dtype=np.uint8)
    f2 = f1.copy()
    cv2.circle(f1, (180, 120), 16, (40, 40, 40), -1)
    cv2.circle(f2, (186, 120), 16, (40, 40, 40), -1)

    f1_2x = cv2.resize(f1, (640, 480), interpolation=cv2.INTER_LINEAR)
    f2_2x = cv2.resize(f2, (640, 480), interpolation=cv2.INTER_LINEAR)

    flow_1x = ROIMotionDetector.compute_anterior_flow(
        f1, f2, head_px=(165.0, 120.0), shoulder_px=(120.0, 120.0), box_scale_px=145.0, dt_sec=1.0 / 3.0
    )
    flow_2x = ROIMotionDetector.compute_anterior_flow(
        f1_2x, f2_2x, head_px=(330.0, 240.0), shoulder_px=(240.0, 240.0), box_scale_px=290.0, dt_sec=1.0 / 3.0
    )
    assert flow_1x > 0.2 and flow_2x > 0.2
    assert abs(flow_1x - flow_2x) / max(flow_1x, flow_2x) < 0.25

    flow_slow = ROIMotionDetector.compute_anterior_flow(
        f1_2x, f2_2x, head_px=(330.0, 240.0), shoulder_px=(240.0, 240.0), box_scale_px=290.0, dt_sec=2.0 / 3.0
    )
    assert abs(flow_slow - flow_2x * 0.5) < 0.05


def test_upright_still_without_sand_change_downgrades_to_no_elimination(tmp_path):
    from app.config import Settings
    from app.db import Database
    from app.vision.frame_source import VideoFileFrameSource
    from app.vision.pipeline import MonitorPipeline
    from app.vision.state_machine import CompletedVisit

    settings = Settings(_env_file=None, data_dir=str(tmp_path), mode="full", pose_backend="contour")
    db = Database(settings.db_path)
    pipeline = MonitorPipeline(settings=settings, db=db, source=VideoFileFrameSource(tmp_path / "dummy.mp4"))
    blank = np.full((480, 640, 3), 180, dtype=np.uint8)
    obs = _make_obs(320, 240, half_len=66.0)
    visit = CompletedVisit(
        event_id="evt_stare_cat",
        enter_time="2026-12-21T10:00:00+08:00",
        elim_start_time="2026-12-21T10:00:04+08:00",
        elim_end_time="2026-12-21T10:00:12+08:00",
        exit_time="2026-12-21T10:00:15+08:00",
        duration_sec=8.0,
        total_visit_sec=15.0,
        confidence=0.80,
        status="confirmed",
        squat_observations=[obs],
        pre_frames=[blank],
        post_frames=[blank],
        enter_frame=blank,
        squat_frame=blank,
        has_compressed_squat=False,
    )
    pipeline._handle_completed_visit(visit, 640, 480)
    ev = db.list_events()[0]
    assert ev["status"] == "visit_no_elimination"
    assert ev["duration_sec"] == 0.0
    assert ev["location"] is None



