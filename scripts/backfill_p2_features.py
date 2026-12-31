#!/usr/bin/env python3
"""
Backfill P2 posture, timing, and sand-diff features into existing events in data/litter_monitor.db
by replaying associated motion clips with the V1 6-keypoint ONNX model while strictly preserving
all existing user manual feedback (excretion_type, manual_feedback_cell, manual_feedback, notes).
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timedelta
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.config import get_settings
from app.db import Database
from app.vision.calibration import LitterBoxCalibrator
from app.vision.frame_source import FramePacket
from app.vision.location_fusion import LocationFusionEngine
from app.vision.motion import ROIMotionDetector
from app.vision.pose_estimator import create_pose_estimator
from app.vision.sand_diff import SandSurfaceAnalyzer
from app.vision.state_machine import BehaviorState, BehaviorStateMachine


def _iso_diff(a: str | None, b: str | None) -> float | None:
    if not a or not b:
        return None
    try:
        return round(max(0.0, (datetime.fromisoformat(b) - datetime.fromisoformat(a)).total_seconds()), 1)
    except ValueError:
        return None


def replay_clips_for_event(
    clip_paths: list[Path],
    base_wall_iso: str,
    calibrator: LitterBoxCalibrator,
    pose,
    settings,
):
    fsm = BehaviorStateMachine(
        enter_confirm_sec=settings.enter_confirm_sec,
        squat_confirm_sec=settings.squat_confirm_sec,
        exit_grace_sec=settings.exit_grace_sec,
        stillness_std_max=settings.stillness_std_max,
        spine_compression_ratio=settings.spine_compression_ratio,
        anterior_flow_dig_threshold=settings.anterior_flow_dig_threshold,
    )
    motion_det = ROIMotionDetector()
    t_cursor = 0.0
    try:
        base_dt = datetime.fromisoformat(base_wall_iso)
    except ValueError:
        base_dt = datetime.now().astimezone()

    completed = []
    frame_w, frame_h = 640, 480
    prev_frame = None
    idx = 0
    last_frame = None

    for cp in clip_paths:
        if not cp.exists():
            continue
        cap = cv2.VideoCapture(str(cp))
        fps = cap.get(cv2.CAP_PROP_FPS) or 3.0
        dt_step = 1.0 / max(1.0, fps)
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            last_frame = frame
            frame_h, frame_w = frame.shape[:2]
            t_cursor += dt_step
            wall_str = (base_dt + timedelta(seconds=t_cursor)).isoformat(timespec="seconds")
            pkt = FramePacket(frame=frame, timestamp=t_cursor, wall_time_iso=wall_str, frame_index=idx)
            idx += 1
            roi_mask = calibrator.roi_mask(frame.shape, expand_ratio=0.18)
            roi_rect = calibrator.roi_bounding_rect(frame.shape, expand_ratio=0.22)
            m_res = motion_det.detect(frame, roi_mask, allow_bg_update=fsm.is_idle)
            obs = pose.infer(frame, foreground_mask=m_res.foreground_mask, roi_rect=roi_rect)
            anterior_flow = 0.0
            if obs is not None and "head_center" in obs.keypoints and "neck_shoulder" in obs.keypoints:
                hc = obs.keypoints["head_center"]
                sh = obs.keypoints["neck_shoulder"]
                if hc[2] >= 0.35 and sh[2] >= 0.35:
                    anterior_flow = motion_det.compute_anterior_flow(
                        prev_frame, frame, (hc[0], hc[1]), (sh[0], sh[1])
                    )
            prev_frame = frame
            visit = fsm.update(pkt, obs, calibrator, anterior_flow=anterior_flow)
            if visit is not None:
                completed.append(visit)
        cap.release()

    # Flush active visit at end of clip
    if fsm.state != BehaviorState.IDLE and last_frame is not None:
        for _ in range(int(settings.exit_grace_sec * 3) + 8):
            t_cursor += 0.35
            wall_str = (base_dt + timedelta(seconds=t_cursor)).isoformat(timespec="seconds")
            dummy = FramePacket(frame=last_frame, timestamp=t_cursor, wall_time_iso=wall_str, frame_index=idx)
            visit = fsm.update(dummy, None, calibrator, anterior_flow=0.0)
            if visit is not None:
                completed.append(visit)
                break

    # Prefer confirmed visit with longest squat duration
    confirmed = [v for v in completed if v.status == "confirmed"]
    if confirmed:
        confirmed.sort(key=lambda v: v.duration_sec, reverse=True)
        return confirmed[0], frame_w, frame_h
    if completed:
        return completed[0], frame_w, frame_h
    return None, frame_w, frame_h


def main() -> None:
    cfg = get_settings()
    db = Database(cfg.db_path)
    cal_data = db.get_calibration()
    calibrator = LitterBoxCalibrator(
        box_corners=cal_data["box_corners"],
        frame_width=cal_data["frame_width"],
        frame_height=cal_data["frame_height"],
        drop_lambda=cal_data["drop_lambda"],
        parallax_kappa=cal_data["parallax_kappa"],
    )
    pose = create_pose_estimator(
        backend=cfg.pose_backend,
        model_path=cfg.resolved_model_path,
        imgsz=cfg.model_imgsz,
        conf_thres=cfg.cat_conf_thres,
        num_threads=cfg.num_threads,
    )
    fusion = LocationFusionEngine()
    sand_analyzer = SandSurfaceAnalyzer()

    events = db.list_events(limit=200)
    with db.connect() as conn:
        all_clips = conn.execute("SELECT * FROM motion_clips ORDER BY created_at ASC").fetchall()

    updated_cnt = 0
    for ev in reversed(events):
        eid = ev["event_id"]
        linked = [ROOT / "data" / "clips" / r["clip_path"] for r in all_clips if r["event_id"] == eid]
        if not linked and ev.get("clip_path"):
            linked = [ROOT / "data" / "clips" / ev["clip_path"]]

        visit, fw, fh = replay_clips_for_event(linked, ev["enter_time"], calibrator, pose, cfg)
        if visit is None or not visit.squat_observations:
            print(f"[SKIP] {eid}: no squat observations in clip replay")
            continue

        # Load saved before/after snapshots if available for accurate sand_diff
        pre_frames = visit.pre_frames
        post_frames = visit.post_frames
        if ev.get("snapshot_before"):
            p_bef = cfg.snapshots_dir / ev["snapshot_before"]
            if p_bef.exists():
                img = cv2.imread(str(p_bef))
                if img is not None:
                    pre_frames = [img]
        if ev.get("snapshot_after"):
            p_aft = cfg.snapshots_dir / ev["snapshot_after"]
            if p_aft.exists():
                img = cv2.imread(str(p_aft))
                if img is not None:
                    post_frames = [img]

        sand_diff = sand_analyzer.analyze(
            sand_analyzer.median_composite(pre_frames),
            sand_analyzer.median_composite(post_frames),
            calibrator,
        )
        enter_t = ev["enter_time"]
        elim_s = ev["elim_start_time"] or visit.elim_start_time
        elim_e = ev["elim_end_time"] or visit.elim_end_time
        exit_t = ev["exit_time"]
        dur_s = ev["duration_sec"] if ev["duration_sec"] > 0 else visit.duration_sec

        visit_timing = {
            "elim_duration_sec": round(float(dur_s), 1),
            "total_visit_sec": round(float(ev["total_visit_sec"]), 1),
            "pre_dig_sec": _iso_diff(enter_t, elim_s),
            "post_bury_sec": _iso_diff(elim_e, exit_t),
        }
        loc = fusion.estimate(
            squat_observations=visit.squat_observations,
            calibrator=calibrator,
            frame_width=fw,
            frame_height=fh,
            sand_diff=sand_diff,
            bouts=visit.bouts,
            visit_timing=visit_timing,
        )

        # Merge into existing location_estimates preserving manual_feedback & manual_feedback_cell
        with db.connect() as conn:
            row = conn.execute(
                "SELECT * FROM location_estimates WHERE event_id = ?", (eid,)
            ).fetchone()
            new_mf = loc["multi_frame_stats"] or {}
            if row and row["multi_frame_json"]:
                old_mf = json.loads(row["multi_frame_json"])
                if "manual_feedback" in old_mf:
                    new_mf["manual_feedback"] = old_mf["manual_feedback"]

            if row:
                # Only update x/y/grid_cell if previously missing; always enrich multi_frame_json & keypoints_json
                upd_x = row["x"] if row["x"] is not None else loc["x"]
                upd_y = row["y"] if row["y"] is not None else loc["y"]
                upd_cell = row["grid_cell"] if row["grid_cell"] != "unknown" else loc["grid_cell"]
                upd_row = row["grid_row"] if row["grid_row"] is not None else loc["grid_row"]
                upd_col = row["grid_col"] if row["grid_col"] is not None else loc["grid_col"]
                upd_conf = row["confidence"] if row["confidence"] > 0 else loc["confidence"]
                upd_method = row["method"] if row["method"] not in ("unknown", "manual_only") else loc["method"]
                conn.execute(
                    """
                    UPDATE location_estimates
                    SET x = ?, y = ?, grid_cell = ?, grid_row = ?, grid_col = ?,
                        confidence = ?, method = ?,
                        keypoints_json = ?, multi_frame_json = ?, sand_diff_json = COALESCE(sand_diff_json, ?)
                    WHERE event_id = ?
                    """,
                    (
                        upd_x,
                        upd_y,
                        upd_cell,
                        upd_row,
                        upd_col,
                        upd_conf,
                        upd_method,
                        json.dumps(loc["keypoints_summary"]),
                        json.dumps(new_mf),
                        json.dumps(loc["sand_diff_result"]) if loc.get("sand_diff_result") else None,
                        eid,
                    ),
                )
            else:
                conn.execute(
                    """
                    INSERT INTO location_estimates (
                        event_id, x, y, grid_cell, grid_row, grid_col,
                        confidence, method, keypoints_json, multi_frame_json, sand_diff_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        eid,
                        loc["x"],
                        loc["y"],
                        loc["grid_cell"],
                        loc["grid_row"],
                        loc["grid_col"],
                        loc["confidence"],
                        loc["method"],
                        json.dumps(loc["keypoints_summary"]),
                        json.dumps(new_mf),
                        json.dumps(loc["sand_diff_result"]) if loc.get("sand_diff_result") else None,
                    ),
                )
            updated_cnt += 1
            print(
                f"[OK] {eid} ({ev['excretion_type']}): bouts={new_mf['p2_features']['bout_count']} "
                f"dur={visit_timing['elim_duration_sec']}s bury={visit_timing['post_bury_sec']}s "
                f"posture={new_mf['p2_features']['posture']}"
            )

    print(f"Backfilled P2 features for {updated_cnt}/{len(events)} events.")


if __name__ == "__main__":
    main()
