from __future__ import annotations

import logging
import threading
import time
from datetime import datetime
from queue import SimpleQueue
from typing import Optional

import cv2
import numpy as np

from app.config import Settings
from app.db import Database, utc_now_iso
from app.notifications import Notifications, templates
from app.vision.calibration import LitterBoxCalibrator
from app.vision.collector import MotionClipCollector
from app.vision.frame_source import FramePacket, FrameSource, RTSPFrameSource
from app.vision.health import CameraHealthMonitor
from app.vision.location_fusion import LocationFusionEngine
from app.vision.motion import ROIMotionDetector
from app.vision.p2_classifier import P2ExcretionClassifier
from app.vision.pose_estimator import PoseEstimator, PoseObservation, create_pose_estimator
from app.vision.sand_diff import SandSurfaceAnalyzer
from app.vision.state_machine import BehaviorStateMachine, CompletedVisit

logger = logging.getLogger(__name__)


class MonitorPipeline:
    """
    Single-process zero-preview-disk-write vision pipeline:
    FrameSource -> HealthMonitor -> ROIMotionDetector -> MotionClipCollector
    -> PoseEstimator -> BehaviorStateMachine (P0) -> SandDiff + LocationFusion (P1) -> SQLite.

    Latest live frame & telemetry live strictly in RAM; JPEG encoding only happens on-demand
    when a browser client requests the live MJPEG stream or snapshot endpoint.
    """

    def __init__(
        self,
        settings: Settings,
        db: Database,
        source: FrameSource,
        pose_estimator: Optional[PoseEstimator] = None,
    ):
        self.settings = settings
        self.requested_settings = settings
        self.db = db
        self.source = source
        self.source_changes = SimpleQueue[RTSPFrameSource]()
        self.notifications: Notifications | None = None

        self._cal_updated_at: Optional[str] = None
        self.calibrator = self._load_calibrator()
        self.health = CameraHealthMonitor()
        self.motion = ROIMotionDetector(motion_area_ratio=settings.motion_area_ratio)
        self.collector = self._make_collector(settings)
        self.pose = pose_estimator or create_pose_estimator(
            backend=settings.pose_backend,
            model_path=settings.resolved_model_path,
            imgsz=settings.model_imgsz,
            conf_thres=settings.cat_conf_thres,
            num_threads=settings.num_threads,
        )
        self.fsm = BehaviorStateMachine(
            enter_confirm_sec=settings.enter_confirm_sec,
            squat_confirm_sec=settings.squat_confirm_sec,
            exit_grace_sec=settings.exit_grace_sec,
            stillness_std_max=settings.stillness_std_max,
            spine_compression_ratio=settings.spine_compression_ratio,
            anterior_flow_dig_threshold=settings.anterior_flow_dig_threshold,
        )
        self.sand_analyzer = SandSurfaceAnalyzer()
        self.location_fusion = LocationFusionEngine()
        self.p2_classifier = P2ExcretionClassifier(settings.data_path / "models" / "p2_classifier.json")

        # In-memory live preview & status hub (0 preview disk writes!)
        self._live_lock = threading.Lock()
        self._live_frame: Optional[np.ndarray] = None
        self._live_obs: Optional[PoseObservation] = None
        self._live_motion_ratio: float = 0.0
        self._live_frame_seq: int = 0
        self._live_running: bool = False
        self._live_health_status: str = "starting"
        self._live_fps: float = 0.0
        self._live_updated_at: str = utc_now_iso()

        self._prev_frame: Optional[np.ndarray] = None
        self._prev_frame_ts: Optional[float] = None
        self._last_health_ts: float = -1e9
        self._last_health_alert_status: str = "ok"
        self._last_health_alert_ts: float = -1e9
        self._last_cal_check_ts: float = -1e9
        self._last_idle_pose_ts: float = -1e9
        self._last_pose_used_ts: float = -1e9
        self._startup_pose_checked: bool = False
        self._last_retention_ts: float = -1e9
        self._offline_since_ts: Optional[float] = None
        self._offline_alerted: bool = False
        self._last_offline_health_ts: float = -1e9
        self._last_no_elim_alert_ts: float = -1e9

        self._pending_clip_event_id: Optional[str] = None
        self._visit_clip_ids: list[int] = []
        self._last_visit_clip_path: Optional[str] = None
        self._last_verified_cat_bbox: Optional[tuple[float, float, float, float]] = None
        self._events_created: int = 0
        self._clips_created: int = 0
        self._last_packet: Optional[FramePacket] = None
        self._last_packet_wall_epoch: Optional[float] = None

    @staticmethod
    def _make_collector(settings: Settings) -> MotionClipCollector:
        return MotionClipCollector(
            clips_dir=settings.clips_dir,
            dataset_raw_dir=settings.dataset_raw_dir,
            preroll_seconds=settings.preroll_seconds,
            postroll_seconds=settings.postroll_seconds,
            max_clip_seconds=settings.max_clip_seconds,
            nominal_fps=settings.active_fps,
            auto_extract_frames=settings.auto_extract_dataset_frames,
            sample_interval_sec=settings.dataset_sample_interval_sec,
        )

    def _apply_settings(self) -> None:
        cfg = self.requested_settings
        if cfg is self.settings or self.collector.is_recording or not self.fsm.is_idle:
            return
        # Only replace the video writer/buffer when its format or pre-roll changes.
        if (cfg.active_fps, cfg.preroll_seconds, cfg.record_clips) != (
            self.settings.active_fps, self.settings.preroll_seconds, self.settings.record_clips
        ):
            self.collector = self._make_collector(cfg)
        self.collector.postroll_seconds = cfg.postroll_seconds
        self.collector.max_clip_seconds = cfg.max_clip_seconds
        self.collector.auto_extract_frames = cfg.auto_extract_dataset_frames
        self.collector.sample_interval_sec = cfg.dataset_sample_interval_sec
        self.motion.motion_area_ratio = cfg.motion_area_ratio
        self.fsm.enter_confirm_sec = cfg.enter_confirm_sec
        self.fsm.squat_confirm_sec = cfg.squat_confirm_sec
        self.fsm.exit_grace_sec = cfg.exit_grace_sec
        self.fsm.stillness_std_max = cfg.stillness_std_max
        self.fsm.spine_compression_ratio = cfg.spine_compression_ratio
        self.fsm.anterior_flow_dig_threshold = cfg.anterior_flow_dig_threshold
        if (cfg.pose_backend, cfg.model_path, cfg.cat_conf_thres) != (
            self.settings.pose_backend,
            self.settings.model_path,
            self.settings.cat_conf_thres,
        ):
            self.pose.unload()
            self.pose = create_pose_estimator(
                backend=cfg.pose_backend,
                model_path=cfg.resolved_model_path,
                imgsz=cfg.model_imgsz,
                conf_thres=cfg.cat_conf_thres,
                num_threads=cfg.num_threads,
            )
            self._startup_pose_checked = False
            logger.info("Reloaded pose estimator: backend=%s model=%s conf=%.2f", cfg.pose_backend, cfg.model_path, cfg.cat_conf_thres)
        self.settings = cfg

    def _load_calibrator(self) -> LitterBoxCalibrator:
        cfg = self.db.get_calibration()
        self._cal_updated_at = cfg.get("updated_at")
        return LitterBoxCalibrator(
            box_corners=cfg["box_corners"],
            frame_width=cfg["frame_width"],
            frame_height=cfg["frame_height"],
            drop_lambda=cfg["drop_lambda"],
            parallax_kappa=cfg["parallax_kappa"],
        )

    def _maybe_reload_calibration(self, now_ts: float) -> None:
        if now_ts - self._last_cal_check_ts < 2.0:
            return
        self._last_cal_check_ts = now_ts
        cfg = self.db.get_calibration()
        if cfg.get("updated_at") != self._cal_updated_at:
            try:
                new_cal = self._load_calibrator()
                with self._live_lock:
                    self.calibrator = new_cal
                self.motion.reset()
                self.fsm.reset_baseline()
                self.pose.reset()
                logger.info("Reloaded litter box calibration from DB")
            except Exception as exc:
                logger.error("Ignored invalid calibration in DB: %s", exc)

    def _save_snapshot(self, frame: Optional[np.ndarray], prefix: str, event_id: str) -> Optional[str]:
        if frame is None:
            return None
        rel = f"{event_id}_{prefix}.jpg"
        path = self.settings.snapshots_dir / rel
        if not cv2.imwrite(str(path), frame, [cv2.IMWRITE_JPEG_QUALITY, 88]):
            logger.warning("Failed to save snapshot %s", rel)
            return None
        return rel

    # ------------------------------------------------------------------
    # Pure In-Memory Preview & Telemetry API (called on-demand by FastAPI)
    # ------------------------------------------------------------------
    def _update_live_memory(
        self,
        frame: Optional[np.ndarray],
        obs: Optional[PoseObservation],
        motion_ratio: float,
        health_status: str,
        fps: float,
        running: bool = True,
    ) -> None:
        with self._live_lock:
            if frame is not None:
                self._live_frame = frame
                self._live_frame_seq += 1
            self._live_obs = obs
            self._live_motion_ratio = motion_ratio
            self._live_health_status = health_status
            self._live_fps = fps
            self._live_running = running
            self._live_updated_at = utc_now_iso()

    def get_live_status(self) -> dict:
        with self._live_lock:
            running = self._live_running
            return {
                "running": running,
                "updated_at": self._live_updated_at,
                "mode": self.settings.mode,
                "pose_backend": self.pose.backend_name,
                "model_loaded": self.pose.is_loaded,
                "fsm_state": self.fsm.state.value if running else "stopped",
                "camera_status": self._live_health_status,
                "fps": self._live_fps,
                "motion_ratio": self._live_motion_ratio,
                "is_recording": self.collector.is_recording if running else False,
                "events_created": self._events_created,
                "clips_created": self._clips_created,
            }

    def get_live_frame_meta(self) -> Optional[dict]:
        with self._live_lock:
            if self._live_frame is None:
                return None
            h, w = self._live_frame.shape[:2]
            return {
                "width": int(w),
                "height": int(h),
                "seq": self._live_frame_seq,
                "captured_at": self._live_updated_at,
            }

    def get_live_jpeg(self, overlay: bool = True, quality: int = 80) -> Optional[tuple[bytes, int]]:
        """Encode the latest in-memory frame to JPEG strictly on-demand (zero disk writes)."""
        with self._live_lock:
            if self._live_frame is None:
                return None
            frame = self._live_frame
            obs = self._live_obs
            motion_ratio = self._live_motion_ratio
            calibrator = self.calibrator
            seq = self._live_frame_seq
            state_str = self.fsm.state.value
            rec_on = self.collector.is_recording
            backend_name = self.pose.backend_name

        if overlay:
            vis = calibrator.draw_overlay(frame)
            if obs is not None:
                x1, y1, x2, y2 = [int(v) for v in obs.bbox]
                cv2.rectangle(vis, (x1, y1), (x2, y2), (34, 197, 94), 2)
                cv2.putText(
                    vis,
                    f"cat {obs.det_conf:.2f}",
                    (x1, max(44, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (34, 197, 94),
                    2,
                    cv2.LINE_AA,
                )
                for name, (kx, ky, kc) in obs.keypoints.items():
                    if kc >= 0.35:
                        color = (239, 68, 68) if name in ("hip_center", "tail_base") else (250, 204, 21)
                        cv2.circle(vis, (int(kx), int(ky)), 4, color, -1)

            hud = (
                f"AI: {backend_name} | State: {state_str} "
                f"| Motion: {motion_ratio:.3f} | Rec: {'ON' if rec_on else 'OFF'}"
            )
            cv2.rectangle(vis, (0, 0), (vis.shape[1], 28), (15, 23, 42), -1)
            cv2.putText(vis, hud, (10, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (248, 250, 252), 1, cv2.LINE_AA)
            target = vis
        else:
            target = frame

        ok, buf = cv2.imencode(".jpg", target, [cv2.IMWRITE_JPEG_QUALITY, quality])
        if not ok:
            return None
        return buf.tobytes(), seq

    # ------------------------------------------------------------------
    # Event Persistence, Alerts & Retention
    # ------------------------------------------------------------------
    def _alert(self, severity: str, alert_type: str, notice: templates.Notice) -> None:
        self.db.insert_alert(severity, alert_type, notice.text)
        if self.notifications:
            self.notifications.publish(notice)

    def _handle_completed_visit(self, visit: CompletedVisit, frame_w: int, frame_h: int) -> str:
        pre_comp = self.sand_analyzer.median_composite(visit.pre_frames)
        post_comp = self.sand_analyzer.median_composite(visit.post_frames)
        sand_diff = self.sand_analyzer.analyze(pre_comp, post_comp, self.calibrator)

        location: Optional[dict] = None
        if visit.status == "confirmed":
            pre_dig_sec: Optional[float] = None
            post_bury_sec: Optional[float] = None
            try:
                if visit.enter_time and visit.elim_start_time:
                    t0 = datetime.fromisoformat(visit.enter_time)
                    t1 = datetime.fromisoformat(visit.elim_start_time)
                    pre_dig_sec = round(max(0.0, (t1 - t0).total_seconds()), 1)
                if visit.elim_end_time and visit.exit_time:
                    t2 = datetime.fromisoformat(visit.elim_end_time)
                    t3 = datetime.fromisoformat(visit.exit_time)
                    post_bury_sec = round(max(0.0, (t3 - t2).total_seconds()), 1)
            except ValueError:
                pass
            visit_timing = {
                "elim_duration_sec": round(float(visit.duration_sec), 1),
                "total_visit_sec": round(float(visit.total_visit_sec), 1),
                "pre_dig_sec": pre_dig_sec,
                "post_bury_sec": post_bury_sec,
            }
            try:
                location = self.location_fusion.estimate(
                    squat_observations=visit.squat_observations,
                    calibrator=self.calibrator,
                    frame_width=frame_w,
                    frame_height=frame_h,
                    sand_diff=sand_diff,
                    bouts=visit.bouts,
                    visit_timing=visit_timing,
                )
            except Exception as exc:
                logger.exception("Location fusion failed for %s: %s", visit.event_id, exc)
                location = {
                    "x": None,
                    "y": None,
                    "grid_cell": "unknown",
                    "grid_row": None,
                    "grid_col": None,
                    "confidence": 0.0,
                    "method": "error_fallback",
                }

        status = visit.status
        duration_sec = visit.duration_sec
        notes: Optional[str] = None
        no_sand_straining = (
            status == "confirmed"
            and sand_diff is not None
            and not sand_diff.has_change
            and visit.duration_sec >= self.settings.squat_confirm_sec
        )

        recent_before = self.db.count_recent_visits(self.requested_settings.frequent_visit_window_min)
        if no_sand_straining:
            if recent_before + 1 >= 2:
                status = "suspected_straining"
                notes = "短时间内多次进盆且检测到蹲姿但离盆后砂面无明显变化，请立即人工检查是否存在尿闭急症！"
            elif not visit.has_compressed_squat:
                status = "visit_no_elimination"
                duration_sec = 0.0
                location = None
                notes = "检测到直身静止但未见弓背蹲姿且离盆后砂面无变化，已按未排泄处理。"
            else:
                notes = "检测到有效蹲姿，但离盆后砂面差分未见明显扰动（可能为轻微尿团或红外光照对比度偏低），建议留意。"

        snap_enter = self._save_snapshot(visit.enter_frame, "enter", visit.event_id)
        snap_squat = self._save_snapshot(visit.squat_frame, "squat", visit.event_id)
        snap_post_squat = self._save_snapshot(visit.post_squat_frame, "post_squat", visit.event_id)
        snap_before = self._save_snapshot(pre_comp, "before", visit.event_id)
        snap_after = self._save_snapshot(post_comp, "after", visit.event_id)

        excretion_type = "unknown"
        if status == "confirmed" and location is not None:
            mf_stats = location.get("multi_frame_stats")
            p2_features = mf_stats.get("p2_features") if isinstance(mf_stats, dict) else None
            if isinstance(p2_features, dict):
                pred = self.p2_classifier.predict(
                    p2_features,
                    duration_sec=duration_sec,
                    total_visit_sec=visit.total_visit_sec,
                )
                if pred is not None:
                    mf_stats["p2_prediction"] = pred.to_dict()
                    excretion_type = pred.applied_type

        event_record = {
            "event_id": visit.event_id,
            "enter_time": visit.enter_time,
            "elim_start_time": visit.elim_start_time if status != "visit_no_elimination" else None,
            "elim_end_time": visit.elim_end_time if status != "visit_no_elimination" else None,
            "exit_time": visit.exit_time,
            "duration_sec": duration_sec,
            "total_visit_sec": visit.total_visit_sec,
            "confidence": visit.confidence,
            "status": status,
            "excretion_type": excretion_type,
            "snapshot_enter": snap_enter,
            "snapshot_squat": snap_squat,
            "snapshot_post_squat": snap_post_squat,
            "snapshot_before": snap_before,
            "snapshot_after": snap_after,
            "clip_path": self.collector.active_clip_path or self._last_visit_clip_path,
            "notes": notes,
        }
        self.db.insert_event(event_record, location)
        if self._visit_clip_ids:
            for cid in self._visit_clip_ids:
                self.db.link_clip_to_event(cid, visit.event_id)
            self._visit_clip_ids.clear()
            self._last_visit_clip_path = None
        self._events_created += 1

        window = self.requested_settings.frequent_visit_window_min
        recent_visits = self.db.count_recent_visits(window)
        notices = []
        if no_sand_straining or status == "suspected_straining":
            squat = templates.squat_notice(event_record, window, recent_visits)
            if status == "suspected_straining":
                self.db.insert_alert("critical", "suspected_urinary_blockage", squat.text)
            else:
                self.db.insert_alert("warning", "no_sand_change_squat", squat.text)
            notices.append(squat)
        if recent_visits >= self.requested_settings.frequent_visit_threshold:
            frequent = templates.frequent_notice(event_record, window, recent_visits)
            self.db.insert_alert("critical", "frequent_litter_visits", frequent.text)
            notices.append(frequent)

        if self.notifications:
            if status == "confirmed":
                context = self.db.visit_context(visit.elim_start_time or visit.enter_time)
                cell = location["grid_cell"] if location else "unknown"
                notices.append(templates.visit_notice(event_record, cell, *context))
            if notices:
                self.notifications.publish(*notices)

        logger.info(
            "Saved event %s | status=%s | type=%s | dur=%.1fs | grid=%s",
            visit.event_id,
            status,
            excretion_type,
            visit.duration_sec,
            location["grid_cell"] if location else "n/a",
        )
        return visit.event_id

    def _check_long_no_elimination_alert(self, now_ts: float) -> None:
        if now_ts - self._last_no_elim_alert_ts < 3600.0:
            return
        summary = self.db.get_summary_stats()
        hours = summary.get("hours_since_last_elim")
        if hours is None or hours < self.requested_settings.no_elim_alert_hours:
            return
        self._last_no_elim_alert_ts = now_ts
        uptime = summary.get("camera_uptime_24h_pct", 0.0)
        notice = templates.absence_notice(utc_now_iso(), hours, uptime, summary["last_elim_time"])
        kind = "prolonged_no_elimination" if notice.event == "no_elimination" else "monitoring_gap"
        self._alert("warning", kind, notice)

    def _maybe_run_retention(self, now_ts: float) -> None:
        if now_ts - self._last_retention_ts < 3600.0:
            return
        self._last_retention_ts = now_ts
        now_epoch = time.time()

        try:
            self.db.prune_old_health_logs(self.requested_settings.health_log_retention_days)
        except Exception as exc:
            logger.warning("Failed pruning health logs: %s", exc)

        for folder, max_days, pattern in (
            (self.settings.clips_dir, self.requested_settings.clip_retention_days, "*.mp4"),
            (self.settings.snapshots_dir, self.requested_settings.snapshot_retention_days, "*.jpg"),
        ):
            cutoff = now_epoch - max_days * 86400.0
            for f in folder.rglob(pattern):
                try:
                    if f.is_file() and f.stat().st_mtime < cutoff:
                        f.unlink(missing_ok=True)
                except OSError:
                    pass

    def _persist_finished_clip(
        self, finished_clip, completed_event_id: Optional[str] = None
    ) -> None:
        linked_event_id = completed_event_id or self._pending_clip_event_id
        self._pending_clip_event_id = None
        clip_id = self.db.insert_motion_clip(
            created_at=finished_clip.created_at,
            ended_at=finished_clip.ended_at,
            duration_sec=finished_clip.duration_sec,
            frame_count=finished_clip.frame_count,
            extracted_frames=finished_clip.extracted_frames,
            clip_path=finished_clip.clip_path,
            peak_motion_ratio=finished_clip.peak_motion_ratio,
            event_id=linked_event_id,
        )
        if linked_event_id:
            self.db.update_event_clip_path(linked_event_id, finished_clip.clip_path)
        elif not self.fsm.is_idle:
            self._visit_clip_ids.append(clip_id)
            self._last_visit_clip_path = finished_clip.clip_path
        self._clips_created += 1

    def _handle_time_discontinuity_if_needed(self, packet: FramePacket) -> None:
        try:
            cur_epoch = datetime.fromisoformat(packet.wall_time_iso).timestamp()
        except Exception:
            cur_epoch = packet.timestamp

        prev_epoch = self._last_packet_wall_epoch
        self._last_packet_wall_epoch = cur_epoch
        if prev_epoch is None or self._last_packet is None:
            return

        wall_gap = abs(cur_epoch - prev_epoch)
        if wall_gap < 15.0:
            return

        logger.warning(
            "Detected %.1fs wall-clock stream/sleep discontinuity; flushing active state & clearing stale buffers",
            wall_gap,
        )
        self._finish_stream(self._last_packet)

    def _finish_stream(self, prev_pkt: FramePacket) -> None:
        ph, pw = prev_pkt.frame.shape[:2]
        gap_event_id: Optional[str] = None
        if not self.fsm.is_idle:
            visit = self.fsm.force_finalize_if_active(prev_pkt)
            if visit is not None:
                gap_event_id = self._handle_completed_visit(visit, pw, ph)
        if self.settings.record_clips:
            flushed = self.collector.flush(prev_pkt)
            if flushed is not None:
                self._persist_finished_clip(flushed, gap_event_id)
            elif gap_event_id:
                self._pending_clip_event_id = None
        self.collector.clear_preroll()
        self.fsm.clear_pre_frames()
        self.pose.reset()
        self._last_verified_cat_bbox = None
        self.motion.reset()
        self._prev_frame = None
        self._prev_frame_ts = None

    def process_packet(self, packet: FramePacket) -> dict:
        self._apply_settings()
        self._handle_time_discontinuity_if_needed(packet)
        self._last_packet = packet
        ts = packet.timestamp
        frame = packet.frame
        h, w = frame.shape[:2]

        self._maybe_reload_calibration(ts)
        roi_mask = self.calibrator.roi_mask(frame.shape, expand_ratio=0.18)
        roi_patch = self.calibrator.warp_box_patch(frame, size=160)

        health_metrics = self.health.evaluate(
            frame=frame,
            fps=self.source.measured_fps,
            roi_patch=roi_patch,
            is_idle=self.fsm.is_idle,
        )
        if ts - self._last_health_ts >= self.requested_settings.camera_health_interval_sec or self._last_health_ts < 0:
            self._last_health_ts = ts
            self.db.record_camera_health(
                status=health_metrics.status,
                fps=health_metrics.fps,
                mean_luma=health_metrics.mean_luma,
                blur_score=health_metrics.blur_score,
                detail=health_metrics.detail,
            )
            if health_metrics.status != "ok":
                if (
                    health_metrics.status != self._last_health_alert_status
                    or (ts - self._last_health_alert_ts) >= 3600.0
                ):
                    self._last_health_alert_status = health_metrics.status
                    self._last_health_alert_ts = ts
                    logger.warning("Camera %s: %s", health_metrics.status, health_metrics.detail)
                    self._alert("warning", f"camera_{health_metrics.status}",
                                templates.camera_notice(utc_now_iso(), health_metrics.status))
            else:
                self._last_health_alert_status = "ok"

        motion_res = self.motion.detect(frame, roi_mask, allow_bg_update=self.fsm.is_idle)

        obs: Optional[PoseObservation] = None
        completed_event_id: Optional[str] = None
        was_idle = self.fsm.is_idle

        if self.settings.mode == "full":
            if (
                self.fsm.is_idle
                and not motion_res.triggered
                and self.pose.is_loaded
                and self.settings.model_idle_unload_sec > 0
                and self._last_pose_used_ts > -1e8
                and (ts - self._last_pose_used_ts) >= self.settings.model_idle_unload_sec
            ):
                self.pose.unload()

            idle_heartbeat = self.fsm.is_idle and (
                (not self._startup_pose_checked)
                or (self.pose.is_loaded and (ts - self._last_idle_pose_ts >= 6.0))
            )
            should_run_pose = motion_res.triggered or (not self.fsm.is_idle) or idle_heartbeat
            if should_run_pose:
                self._startup_pose_checked = True
                if idle_heartbeat:
                    self._last_idle_pose_ts = ts
                roi_rect = self.calibrator.roi_bounding_rect(frame.shape, expand_ratio=0.22)
                obs = self.pose.infer(frame, foreground_mask=motion_res.foreground_mask, roi_rect=roi_rect)
                if obs is not None:
                    self._last_verified_cat_bbox = obs.bbox
                elif (
                    not self.fsm.is_idle
                    and self.fsm.state.value != "ENTER_PENDING"
                    and self._last_verified_cat_bbox is not None
                    and hasattr(self.pose, "infer_continuity_from_mask")
                ):
                    # Bridge monochrome IR hunched-squat dropouts for an ALREADY YOLO-verified cat
                    obs = self.pose.infer_continuity_from_mask(
                        foreground_mask=motion_res.foreground_mask,
                        last_bbox=self._last_verified_cat_bbox,
                        roi_rect=roi_rect,
                    )
                    if obs is not None:
                        self._last_verified_cat_bbox = obs.bbox
                if motion_res.triggered or (not self.fsm.is_idle) or obs is not None or self._last_pose_used_ts < -1e8:
                    self._last_pose_used_ts = ts

            anterior_flow = 0.0
            if obs is not None and "head_center" in obs.keypoints and "neck_shoulder" in obs.keypoints:
                hc = obs.keypoints["head_center"]
                sh = obs.keypoints["neck_shoulder"]
                if hc[2] >= 0.35 and sh[2] >= 0.35:
                    dt_sec = (ts - self._prev_frame_ts) if self._prev_frame_ts is not None else None
                    anterior_flow = self.motion.compute_anterior_flow(
                        self._prev_frame,
                        frame,
                        (hc[0], hc[1]),
                        (sh[0], sh[1]),
                        box_scale_px=self.calibrator.box_pixel_scale(w, h),
                        dt_sec=dt_sec,
                    )

            visit = self.fsm.update(packet, obs, self.calibrator, anterior_flow=anterior_flow)
            if visit is not None:
                completed_event_id = self._handle_completed_visit(visit, w, h)
                if self.collector.is_recording:
                    self._pending_clip_event_id = completed_event_id

            if not was_idle and self.fsm.is_idle:
                self.pose.reset()
                self._last_verified_cat_bbox = None
                # Cat just exited leaving dug/buried sand -> reseed background so new sand doesn't loop recordings!
                self.motion.reseed_background(frame)

            # Break permanent static foreground deadlock (e.g. human scooped sand, shadow/toy shifted)
            if self.fsm.is_idle and obs is None:
                if self.motion.absorb_static_if_idle(frame, motion_res.frame_diff_ratio, motion_res.motion_ratio):
                    logger.info("Reseeded static idle background (absorbed permanent sand/scene change)")
                    motion_res.triggered = False
                    motion_res.motion_ratio = 0.0
        else:
            # In collector-only mode (no YOLO), still absorb static scene changes to avoid 180s static loops
            if self.motion.absorb_static_if_idle(frame, motion_res.frame_diff_ratio, motion_res.motion_ratio):
                motion_res.triggered = False
                motion_res.motion_ratio = 0.0

        if self.settings.record_clips:
            keep_alive = (not self.fsm.is_idle) and (not self.fsm.is_exit_pending)
            # Require real pixel-to-pixel movement (or detected cat) to start/sustain clip recording
            real_motion_trigger = motion_res.triggered and (motion_res.frame_diff_ratio >= 0.003)
            finished_clip = self.collector.update(
                packet=packet,
                motion_triggered=real_motion_trigger,
                motion_ratio=motion_res.motion_ratio,
                cat_present=(obs is not None),
                force_keep_alive=keep_alive,
            )
            if finished_clip is not None:
                self._persist_finished_clip(finished_clip, completed_event_id)

        # Update RAM live frame hub only (zero disk writes!)
        self._update_live_memory(
            frame=frame,
            obs=obs,
            motion_ratio=motion_res.motion_ratio,
            health_status=health_metrics.status,
            fps=health_metrics.fps,
            running=True,
        )

        self._prev_frame = frame
        self._prev_frame_ts = ts
        return {
            "state": self.fsm.state.value,
            "motion_ratio": motion_res.motion_ratio,
            "triggered": motion_res.triggered,
            "event_id": completed_event_id,
            "health": health_metrics.status,
        }

    @staticmethod
    def _redact_source(source: str) -> str:
        if "://" in source and "@" in source:
            scheme, rest = source.split("://", 1)
            creds, host = rest.rsplit("@", 1)
            if ":" in creds:
                user = creds.split(":", 1)[0]
                return f"{scheme}://{user}:***@{host}"
        return source

    def run(
        self,
        max_seconds: Optional[float] = None,
        max_frames: Optional[int] = None,
        stop_event: Optional[threading.Event] = None,
    ) -> dict:
        waiting = isinstance(self.source, RTSPFrameSource) and not self.source.url
        opened = not waiting and self.source.open()
        if not opened and not self.source.is_live:
            self.source.close()
            self.db.record_camera_health("offline", 0.0, 0.0, 0.0, "Failed to open video file")
            raise RuntimeError(f"Failed to open video source: {self._redact_source(self.settings.video_source)}")
        if waiting:
            self._update_live_memory(None, None, 0.0, "unconfigured", 0.0, running=True)
        elif not opened and self.source.is_live:
            logger.warning("Initial RTSP connect timed out; entering reconnect monitor loop")
            self._offline_since_ts = time.monotonic()
            self._update_live_memory(None, None, 0.0, "offline", 0.0, running=True)
        else:
            self._update_live_memory(None, None, 0.0, "ok", self.source.measured_fps, running=True)

        start_wall = time.monotonic()
        processed = 0
        try:
            while True:
                if stop_event is not None and stop_event.is_set():
                    break
                if max_seconds is not None and (time.monotonic() - start_wall) >= max_seconds:
                    break
                if max_frames is not None and processed >= max_frames:
                    break

                # Switch only between frames, after the replacement has decoded its first frame.
                if not self.source_changes.empty():
                    self.source.close()
                    if self._last_packet is not None:
                        self._finish_stream(self._last_packet)
                        self._last_packet = None
                    self.fsm.reset_baseline()
                    self.health = CameraHealthMonitor()
                    self._last_health_ts = -1e9
                    self.source = self.source_changes.get_nowait()
                    waiting = False
                if waiting:
                    time.sleep(0.2)
                    continue

                iter_start = time.monotonic()
                packet = self.source.read(timeout_sec=min(1.5, self.settings.rtsp_timeout_sec))
                if packet is None:
                    if not self.source.is_live:
                        break
                    now_m = time.monotonic()
                    if self._offline_since_ts is None:
                        self._offline_since_ts = now_m
                    if now_m - self._last_offline_health_ts >= self.requested_settings.camera_health_interval_sec:
                        self._last_offline_health_ts = now_m
                        self.db.record_camera_health("offline", 0.0, 0.0, 0.0, "RTSP stream unreachable")
                    self._update_live_memory(None, None, 0.0, "offline", 0.0, running=True)

                    if now_m - self._offline_since_ts >= self.requested_settings.camera_offline_alert_sec and not self._offline_alerted:
                        self._offline_alerted = True
                        self._alert(
                            "critical",
                            "camera_offline",
                            templates.connection_notice(utc_now_iso(), now_m - self._offline_since_ts, online=False),
                        )
                    continue

                if self._offline_alerted:
                    elapsed = time.monotonic() - self._offline_since_ts
                    self._alert("info", "camera_online", templates.connection_notice(utc_now_iso(), elapsed, online=True))
                self._offline_since_ts = None
                self._offline_alerted = False
                self.process_packet(packet)
                processed += 1

                if self.source.is_live:
                    self._check_long_no_elimination_alert(packet.timestamp)
                    self._maybe_run_retention(packet.timestamp)
                    target_fps = self.settings.idle_fps if self.fsm.is_idle else self.settings.active_fps
                    interval = 1.0 / max(0.5, target_fps)
                    elapsed = time.monotonic() - iter_start
                    remaining = interval - elapsed
                    if remaining > 0.01:
                        if stop_event is not None:
                            stop_event.wait(remaining)
                        else:
                            time.sleep(remaining)
        finally:
            if not self.source.is_live and self._last_packet is not None:
                h, w = self._last_packet.frame.shape[:2]
                visit = self.fsm.force_finalize_if_active(self._last_packet)
                if visit is not None:
                    eid = self._handle_completed_visit(visit, w, h)
                    self._pending_clip_event_id = eid
            finished_clip = self.collector.flush(self._last_packet)
            if finished_clip is not None:
                linked_event_id = self._pending_clip_event_id
                self._pending_clip_event_id = None
                self.db.insert_motion_clip(
                    created_at=finished_clip.created_at,
                    ended_at=finished_clip.ended_at,
                    duration_sec=finished_clip.duration_sec,
                    frame_count=finished_clip.frame_count,
                    extracted_frames=finished_clip.extracted_frames,
                    clip_path=finished_clip.clip_path,
                    peak_motion_ratio=finished_clip.peak_motion_ratio,
                    event_id=linked_event_id,
                )
                if linked_event_id:
                    self.db.update_event_clip_path(linked_event_id, finished_clip.clip_path)
                self._clips_created += 1

            self._update_live_memory(None, None, 0.0, "stopped", 0.0, running=False)
            self.source.close()
            while not self.source_changes.empty():
                self.source_changes.get_nowait().close()

        return {
            "processed_frames": processed,
            "events_created": self._events_created,
            "clips_created": self._clips_created,
        }
