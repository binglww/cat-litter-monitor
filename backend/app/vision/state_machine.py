from __future__ import annotations

import enum
import math
import uuid
from collections import deque
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from app.vision.calibration import LitterBoxCalibrator
from app.vision.frame_source import FramePacket
from app.vision.location_fusion import LocationFusionEngine
from app.vision.pose_estimator import PoseObservation
from app.vision.post_squat import PostSquatCapture


class BehaviorState(str, enum.Enum):
    IDLE = "IDLE"
    ENTER_PENDING = "ENTER_PENDING"
    IN_BOX_ACTIVE = "IN_BOX_ACTIVE"
    ELIM_CANDIDATE = "ELIM_CANDIDATE"
    ELIM_CONFIRMED = "ELIM_CONFIRMED"
    POST_ELIM_ACTIVE = "POST_ELIM_ACTIVE"
    EXIT_PENDING = "EXIT_PENDING"


@dataclass
class EliminationBout:
    start_time: str
    end_time: str
    duration_sec: float
    observations: list[PoseObservation] = field(default_factory=list)
    surface_xy: tuple[float, float] | None = None


@dataclass
class CompletedVisit:
    event_id: str
    enter_time: str
    elim_start_time: Optional[str]
    elim_end_time: Optional[str]
    exit_time: str
    duration_sec: float
    total_visit_sec: float
    confidence: float
    status: str  # confirmed | visit_no_elimination | suspected_straining
    squat_observations: list[PoseObservation] = field(default_factory=list)
    bouts: list[EliminationBout] = field(default_factory=list)
    pre_frames: list[np.ndarray] = field(default_factory=list)
    post_frames: list[np.ndarray] = field(default_factory=list)
    enter_frame: Optional[np.ndarray] = None
    squat_frame: Optional[np.ndarray] = None
    post_squat_frame: Optional[np.ndarray] = None
    has_compressed_squat: bool = True


def _angular_diff(a: float, b: float) -> float:
    d = (a - b + math.pi) % (2.0 * math.pi) - math.pi
    return abs(d)


class BehaviorStateMachine:
    """
    P0 Cat Litter Behavior State Machine (7 active states + COMPLETED emission).

    Key robustness features:
    - Single-frame missing-detection debounce (`miss_grace_sec`) prevents jitter from breaking squats
    - Squat-break hysteresis (`squat_break_grace_sec`) prevents transient motion glitches
    - Supports multi-bout visits (`POST_ELIM_ACTIVE -> ELIM_CANDIDATE`) e.g. urination + defecation
    - Soft spine compression fallback when sustained stillness + low digging flow hold >= 6.5s
    """

    def __init__(
        self,
        enter_confirm_sec: float = 2.0,
        squat_confirm_sec: float = 5.0,
        exit_grace_sec: float = 12.0,
        stillness_std_max: float = 0.045,
        spine_compression_ratio: float = 0.86,
        anterior_flow_dig_threshold: float = 1.6,
        miss_grace_sec: float = 1.5,
        squat_break_grace_sec: float = 1.5,
    ):
        self.enter_confirm_sec = float(enter_confirm_sec)
        self.squat_confirm_sec = float(squat_confirm_sec)
        self.exit_grace_sec = float(exit_grace_sec)
        self.stillness_std_max = float(stillness_std_max)
        self.spine_compression_ratio = float(spine_compression_ratio)
        self.anterior_flow_dig_threshold = float(anterior_flow_dig_threshold)
        self.miss_grace_sec = float(miss_grace_sec)
        self.squat_break_grace_sec = float(squat_break_grace_sec)

        self.state: BehaviorState = BehaviorState.IDLE
        self._pre_frame_ring: deque[np.ndarray] = deque(maxlen=5)
        self._walk_lengths_norm: deque[float] = deque(maxlen=120)
        self._reset_visit()

    def reset_baseline(self) -> None:
        self._walk_lengths_norm.clear()

    def _reset_visit(self) -> None:
        self._enter_ts: float = 0.0
        self._enter_wall: str = ""
        self._enter_frame: Optional[np.ndarray] = None
        self._pre_frames_snapshot: list[np.ndarray] = []

        self._elim_cand_ts: float = 0.0
        self._elim_cand_wall: str = ""
        self._elim_confirmed_any: bool = False
        self._elim_start_ts: Optional[float] = None
        self._elim_start_wall: Optional[str] = None
        self._elim_end_ts: Optional[float] = None
        self._elim_end_wall: Optional[str] = None
        self._bout_start_ts: Optional[float] = None
        self._accum_elim_sec: float = 0.0

        self._exit_start_ts: float = 0.0
        self._exit_start_wall: str = ""
        self._post_frames_buf: list[np.ndarray] = []

        self._last_seen_in_box_ts: float = 0.0
        self._last_squat_ok_ts: float = 0.0
        self._last_active_flow_ts: float = -1e9
        self._still_since_ts: Optional[float] = None

        self._recent_hips: deque[tuple[float, float, float]] = deque(maxlen=15)
        self._recent_headings: deque[tuple[float, float]] = deque(maxlen=10)
        self._recent_bboxes: deque[tuple[float, float, float, float, float]] = deque(maxlen=15)
        self._squat_obs: list[PoseObservation] = []
        self._completed_bouts: list[EliminationBout] = []
        self._active_bout_obs: list[PoseObservation] = []
        self._active_bout_start_wall: str = ""
        self._cand_obs: list[PoseObservation] = []
        self._cand_confs: list[float] = []
        self._cand_best_frame: Optional[np.ndarray] = None
        self._cand_best_score: float = -1.0
        self._cand_has_compressed: bool = False
        self._had_compressed_squat: bool = False
        self._last_frame_compressed: bool = False
        self._best_squat_frame: Optional[np.ndarray] = None
        self._best_squat_score: float = -1.0
        self._capture = PostSquatCapture()
        self._confidence_samples: list[float] = []

    def _clear_candidate_buf(self) -> None:
        self._cand_obs.clear()
        self._cand_confs.clear()
        self._cand_best_frame = None
        self._cand_best_score = -1.0
        self._cand_has_compressed = False

    def _commit_candidate_buf(self) -> None:
        if self._cand_obs:
            self._squat_obs.extend(self._cand_obs)
            self._active_bout_obs = list(self._cand_obs)
        else:
            self._active_bout_obs = []
        self._active_bout_start_wall = self._elim_cand_wall
        self._had_compressed_squat = self._had_compressed_squat or self._cand_has_compressed
        if self._cand_confs:
            self._confidence_samples.extend(self._cand_confs)
        if self._cand_best_frame is not None and self._cand_best_score >= self._best_squat_score:
            self._best_squat_score = self._cand_best_score
            self._best_squat_frame = self._cand_best_frame
        self._clear_candidate_buf()

    def _close_active_bout(self, end_ts: float, end_wall: str) -> None:
        if self._bout_start_ts is not None:
            bout_dur = max(0.0, end_ts - self._bout_start_ts)
            self._accum_elim_sec += bout_dur
            if self._active_bout_obs:
                self._completed_bouts.append(
                    EliminationBout(
                        start_time=self._active_bout_start_wall or end_wall,
                        end_time=end_wall,
                        duration_sec=round(bout_dur, 1),
                        observations=list(self._active_bout_obs),
                    )
                )
            self._active_bout_obs = []
            self._bout_start_ts = None

    @property
    def is_idle(self) -> bool:
        return self.state == BehaviorState.IDLE

    @property
    def is_exit_pending(self) -> bool:
        return self.state == BehaviorState.EXIT_PENDING

    def _is_cat_in_box(
        self, obs: Optional[PoseObservation], calibrator: LitterBoxCalibrator, w: int, h: int
    ) -> bool:
        if obs is None:
            return False
        torso_keys = ("neck_shoulder", "spine_mid", "hip_center")
        inside_cnt = 0
        for key in torso_keys:
            kpt = obs.keypoints.get(key)
            if kpt is None or kpt[2] < 0.35:
                continue
            nx, ny = calibrator.pixel_to_norm(kpt[0], kpt[1], w, h)
            if calibrator.is_inside_box(nx, ny, margin=0.06):
                inside_cnt += 1
        return inside_cnt >= 2

    def _norm_body_length(
        self, obs: PoseObservation, calibrator: LitterBoxCalibrator, w: int, h: int
    ) -> float:
        sh = obs.keypoints.get("neck_shoulder")
        tb = obs.keypoints.get("tail_base")
        if sh is None or tb is None or sh[2] < 0.35 or tb[2] < 0.35:
            return 0.0
        sx, sy = calibrator.pixel_to_norm(sh[0], sh[1], w, h)
        tx, ty = calibrator.pixel_to_norm(tb[0], tb[1], w, h)
        return float(math.hypot(sx - tx, sy - ty))

    def _is_still_squatting(
        self,
        obs: PoseObservation,
        calibrator: LitterBoxCalibrator,
        w: int,
        h: int,
        ts: float,
        anterior_flow: float,
    ) -> tuple[bool, float]:
        hip = obs.keypoints.get("hip_center")
        if hip is None or hip[2] < 0.35:
            return False, 0.0
        hx, hy = calibrator.pixel_to_norm(hip[0], hip[1], w, h)
        self._recent_hips.append((ts, hx, hy))
        body_len = self._norm_body_length(obs, calibrator, w, h)
        if body_len == 0.0 or body_len >= 0.12:
            self._recent_headings.append((ts, obs.heading_rad))

        # Track normalized bbox center & dimensions as a flip-immune stillness backup
        bx1, by1, bx2, by2 = obs.bbox
        bcx, bcy = calibrator.pixel_to_norm(0.5 * (bx1 + bx2), 0.5 * (by1 + by2), w, h)
        b_diag_w = max(0.0, (bx2 - bx1) / max(1.0, float(w)))
        b_diag_h = max(0.0, (by2 - by1) / max(1.0, float(h)))
        self._recent_bboxes.append((ts, bcx, bcy, b_diag_w, b_diag_h))

        recent_window = [p for p in self._recent_hips if ts - p[0] <= 3.5]
        if len(recent_window) < 3:
            return False, 0.0

        xs = np.array([p[1] for p in recent_window], dtype=np.float32)
        ys = np.array([p[2] for p in recent_window], dtype=np.float32)
        pos_std = float(math.hypot(float(np.std(xs)), float(np.std(ys))))
        net_disp = float(math.hypot(float(xs[-1] - xs[0]), float(ys[-1] - ys[0])))

        recent_h = [hv for t_h, hv in self._recent_headings if ts - t_h <= 3.5]
        heading_spread = 0.0
        if len(recent_h) >= 3:
            ref_h = recent_h[-1]
            heading_spread = max(_angular_diff(h_val, ref_h) for h_val in recent_h[-4:])

        baseline = float(np.percentile(self._walk_lengths_norm, 90)) if len(self._walk_lengths_norm) >= 5 else 0.0

        hip_still = (
            pos_std <= self.stillness_std_max
            and net_disp <= self.stillness_std_max * 1.6
            and heading_spread <= math.radians(22.0)
        )

        # Flip-immune bbox stillness backup: if pose keypoints momentarily flip/collapse on a novel angle
        # while the cat's actual bounding box and anterior flow remain completely frozen, preserve stillness.
        bbox_still = False
        bbox_win = [b for b in self._recent_bboxes if ts - b[0] <= 3.5]
        if len(bbox_win) >= 5 and anterior_flow < 0.70:
            bxs = np.array([b[1] for b in bbox_win], dtype=np.float32)
            bys = np.array([b[2] for b in bbox_win], dtype=np.float32)
            bws = np.array([b[3] for b in bbox_win], dtype=np.float32)
            bhs = np.array([b[4] for b in bbox_win], dtype=np.float32)
            b_std = float(math.hypot(float(np.std(bxs)), float(np.std(bys))))
            b_disp = float(math.hypot(float(bxs[-1] - bxs[0]), float(bys[-1] - bys[0])))
            b_size_std = float(math.hypot(float(np.std(bws)), float(np.std(bhs))))
            # Only rescue stillness when keypoints show an obvious flip/collapse/jump glitch
            # (keypoints jumping > 3x more than the actual cat bounding box moved) while box is frozen
            kpt_glitch = (
                (heading_spread >= math.radians(90.0))
                or (body_len < 0.28)
                or (pos_std > max(0.05, b_std * 3.0))
                # A jump can break the displacement limit even with low spread.
                # Only sustain an existing squat when the whole cat stays put.
                or (
                    self.state == BehaviorState.ELIM_CONFIRMED
                    and net_disp > max(self.stillness_std_max * 1.6, b_disp * 3.0)
                    and pos_std <= self.stillness_std_max
                    and heading_spread <= math.radians(22.0)
                )
            )
            bbox_still = (
                kpt_glitch
                and b_std <= 0.016
                and b_disp <= 0.030
                and b_size_std <= 0.022
            )

        is_still = hip_still or bbox_still
        not_digging = anterior_flow < self.anterior_flow_dig_threshold
        if anterior_flow >= 0.70:
            self._last_active_flow_ts = ts

        if is_still and not_digging:
            if self._still_since_ts is None:
                self._still_since_ts = min(ts, max(recent_window[0][0], self._last_active_flow_ts))
        else:
            self._still_since_ts = None

        still_elapsed = (ts - self._still_since_ts) if self._still_since_ts is not None else 0.0

        # Spine compression check: strict when short, softer when prolonged stillness (urination squats)
        compression_bonus = 0.0
        if baseline > 0.12 and body_len > 0.0:
            ratio = body_len / baseline
            if ratio <= self.spine_compression_ratio:
                compression_ok = True
                compression_bonus = 0.10
                self._last_frame_compressed = True
            else:
                # Allow upright/extended urination postures if rock-steady >= squat_confirm_sec
                ratio_cap = 1.05 if pos_std <= 0.030 else 0.98
                compression_ok = (ratio <= ratio_cap) and (still_elapsed >= self.squat_confirm_sec)
                self._last_frame_compressed = False
        else:
            compression_ok = True
            self._last_frame_compressed = True

        # Only record walking baseline when clearly moving inside the box
        if not is_still and body_len > 0.12 and self.state in (BehaviorState.ENTER_PENDING, BehaviorState.IN_BOX_ACTIVE):
            self._walk_lengths_norm.append(body_len)

        # A second squat can be more upright. Keep tracking while the hips
        # stay anchored, even if the spine extends or the head turns.
        if self._completed_bouts and hip_still and (
            self.state == BehaviorState.ELIM_CONFIRMED or pos_std <= self.stillness_std_max * 0.5
        ):
            compression_ok = True

        squat_ok = is_still and not_digging and compression_ok and (bbox_still or body_len == 0.0 or body_len >= 0.12)
        still_score = min(1.0, max(0.0, 1.0 - pos_std / max(1e-4, self.stillness_std_max * 1.5)) + compression_bonus)
        return squat_ok, still_score

    def _enter_exit_pending(self, ts: float, wall: str) -> None:
        self.state = BehaviorState.EXIT_PENDING
        self._exit_start_ts = ts
        self._exit_start_wall = wall
        self._post_frames_buf = []

    def _finalize_visit(self, exit_wall: str, exit_ts: float) -> CompletedVisit:
        total_visit_sec = max(0.0, exit_ts - self._enter_ts)
        if self._elim_confirmed_any and self._elim_start_ts is not None:
            end_b = self._elim_end_ts if self._elim_end_ts is not None else exit_ts
            end_wall = self._elim_end_wall if self._elim_end_wall is not None else exit_wall
            self._close_active_bout(end_b, end_wall)
            if self._capture.best_position is not None:
                index, x, y = self._capture.best_position
                self._completed_bouts[index].surface_xy = (x, y)
            duration_sec = max(0.0, self._accum_elim_sec)
            status = "confirmed"
            conf = float(np.mean(self._confidence_samples)) if self._confidence_samples else 0.75
            squat_frame = self._best_squat_frame if self._best_squat_frame is not None else self._enter_frame
        else:
            duration_sec = 0.0
            end_wall = None
            status = "visit_no_elimination"
            conf = 0.65
            squat_frame = None

        visit = CompletedVisit(
            event_id=f"evt_{uuid.uuid4().hex[:12]}",
            enter_time=self._enter_wall,
            elim_start_time=self._elim_start_wall if self._elim_confirmed_any else None,
            elim_end_time=end_wall,
            exit_time=exit_wall,
            duration_sec=round(duration_sec, 1),
            total_visit_sec=round(total_visit_sec, 1),
            confidence=round(min(0.99, max(0.1, conf)), 3),
            status=status,
            squat_observations=list(self._squat_obs),
            bouts=list(self._completed_bouts),
            pre_frames=list(self._pre_frames_snapshot),
            post_frames=list(self._post_frames_buf),
            enter_frame=self._enter_frame,
            squat_frame=squat_frame,
            post_squat_frame=self._capture.best_frame,
            has_compressed_squat=self._had_compressed_squat if self._elim_confirmed_any else False,
        )
        self.state = BehaviorState.IDLE
        self._reset_visit()
        return visit

    def update(
        self,
        packet: FramePacket,
        obs: Optional[PoseObservation],
        calibrator: LitterBoxCalibrator,
        anterior_flow: float = 0.0,
    ) -> Optional[CompletedVisit]:
        h, w = packet.frame.shape[:2]
        in_box = self._is_cat_in_box(obs, calibrator, w, h)
        ts = packet.timestamp
        if in_box:
            self._last_seen_in_box_ts = ts
        if self.state == BehaviorState.ELIM_CONFIRMED:
            self._capture.buffer(packet)
        elif self._elim_confirmed_any:
            self._capture.consider(packet)

        if self.state == BehaviorState.IDLE:
            if in_box and obs is not None:
                self.state = BehaviorState.ENTER_PENDING
                self._enter_ts = ts
                self._enter_wall = packet.wall_time_iso
                self._enter_frame = packet.frame
                self._pre_frames_snapshot = list(self._pre_frame_ring)
            elif obs is None:
                # Only cache truly cat-free frames for pre-entry sand baseline (never half-entered cat heads)
                self._pre_frame_ring.append(packet.frame)
            return None

        if self.state == BehaviorState.ENTER_PENDING:
            if not in_box:
                if ts - self._last_seen_in_box_ts >= self.miss_grace_sec:
                    self.state = BehaviorState.IDLE
                    self._reset_visit()
                return None
            if obs is not None:
                self._is_still_squatting(obs, calibrator, w, h, ts, anterior_flow)
            if ts - self._enter_ts >= self.enter_confirm_sec:
                self.state = BehaviorState.IN_BOX_ACTIVE
            return None

        if self.state == BehaviorState.IN_BOX_ACTIVE:
            if not in_box:
                if ts - self._last_seen_in_box_ts >= self.miss_grace_sec:
                    self._enter_exit_pending(ts, packet.wall_time_iso)
                return None
            assert obs is not None
            squat_ok, still_score = self._is_still_squatting(obs, calibrator, w, h, ts, anterior_flow)
            if squat_ok:
                self.state = BehaviorState.ELIM_CANDIDATE
                # Backdate candidate start to true stillness start so mild-compression urinations aren't double-counted
                cand_ts = self._still_since_ts if self._still_since_ts is not None else ts
                self._elim_cand_ts = cand_ts
                self._elim_cand_wall = packet.wall_time_iso
                self._last_squat_ok_ts = ts
                self._clear_candidate_buf()
                self._cand_obs.append(obs)
                self._cand_has_compressed = self._last_frame_compressed
                sc = 0.5 * obs.det_conf + 0.5 * still_score
                self._cand_best_score = sc
                self._cand_best_frame = packet.frame
                self._cand_confs.append(sc)
                if ts - self._elim_cand_ts >= self.squat_confirm_sec:
                    self.state = BehaviorState.ELIM_CONFIRMED
                    self._elim_confirmed_any = True
                    self._commit_candidate_buf()
                    if self._elim_start_ts is None:
                        self._elim_start_ts = self._elim_cand_ts
                        self._elim_start_wall = self._elim_cand_wall
                    self._bout_start_ts = self._elim_cand_ts
                    self._elim_end_ts = ts
                    self._elim_end_wall = packet.wall_time_iso
            return None

        if self.state == BehaviorState.ELIM_CANDIDATE:
            if not in_box:
                if ts - self._last_seen_in_box_ts >= self.miss_grace_sec:
                    self._clear_candidate_buf()
                    self._enter_exit_pending(ts, packet.wall_time_iso)
                return None
            assert obs is not None
            squat_ok, still_score = self._is_still_squatting(obs, calibrator, w, h, ts, anterior_flow)
            if not squat_ok:
                # Do not add up short pauses between digging strokes as a new bout.
                interrupted = bool(self._completed_bouts) and self._still_since_ts is None
                if interrupted or ts - self._last_squat_ok_ts >= self.squat_break_grace_sec:
                    self._clear_candidate_buf()
                    self.state = BehaviorState.POST_ELIM_ACTIVE if self._elim_confirmed_any else BehaviorState.IN_BOX_ACTIVE
                return None

            self._last_squat_ok_ts = ts
            self._cand_obs.append(obs)
            self._cand_has_compressed = self._cand_has_compressed or self._last_frame_compressed
            sc = 0.5 * obs.det_conf + 0.5 * still_score
            if sc >= self._cand_best_score:
                self._cand_best_score = sc
                self._cand_best_frame = packet.frame
            self._cand_confs.append(sc)

            if ts - self._elim_cand_ts >= self.squat_confirm_sec:
                self.state = BehaviorState.ELIM_CONFIRMED
                self._elim_confirmed_any = True
                self._commit_candidate_buf()
                if self._elim_start_ts is None:
                    self._elim_start_ts = self._elim_cand_ts
                    self._elim_start_wall = self._elim_cand_wall
                self._bout_start_ts = self._elim_cand_ts
                self._elim_end_ts = ts
                self._elim_end_wall = packet.wall_time_iso
            return None

        if self.state == BehaviorState.ELIM_CONFIRMED:
            if in_box:
                assert obs is not None
                squat_ok, still_score = self._is_still_squatting(obs, calibrator, w, h, ts, anterior_flow)
                if squat_ok:
                    self._last_squat_ok_ts = ts
                    self._elim_end_ts = ts
                    self._elim_end_wall = packet.wall_time_iso
                    self._squat_obs.append(obs)
                    self._active_bout_obs.append(obs)
                    self._had_compressed_squat = self._had_compressed_squat or self._last_frame_compressed
                    sc = 0.5 * obs.det_conf + 0.5 * still_score
                    if sc >= self._best_squat_score:
                        self._best_squat_score = sc
                        self._best_squat_frame = packet.frame
                    self._confidence_samples.append(sc)
                    return None
                if ts - self._last_squat_ok_ts < self.squat_break_grace_sec:
                    return None
            elif ts - self._last_seen_in_box_ts < self.miss_grace_sec:
                return None

            self._elim_end_ts = self._last_squat_ok_ts
            self._elim_end_wall = packet.wall_time_iso
            pose = LocationFusionEngine().fuse_pose_window(self._active_bout_obs, calibrator, w, h)
            before = self._pre_frames_snapshot[-1] if self._pre_frames_snapshot else None
            self._capture.start(ts, pose["pose_xy"], before, calibrator, len(self._completed_bouts))
            self._close_active_bout(self._elim_end_ts, self._elim_end_wall)
            if in_box:
                self.state = BehaviorState.POST_ELIM_ACTIVE
            else:
                self._enter_exit_pending(ts, packet.wall_time_iso)
            return None

        if self.state == BehaviorState.POST_ELIM_ACTIVE:
            if not in_box:
                if ts - self._last_seen_in_box_ts >= self.miss_grace_sec:
                    self._enter_exit_pending(ts, packet.wall_time_iso)
                return None
            # Support multi-bout visits (e.g., urination followed by defecation in one visit)
            assert obs is not None
            squat_ok, still_score = self._is_still_squatting(obs, calibrator, w, h, ts, anterior_flow)
            if squat_ok:
                self.state = BehaviorState.ELIM_CANDIDATE
                self._elim_cand_ts = ts
                self._elim_cand_wall = packet.wall_time_iso
                self._last_squat_ok_ts = ts
                self._clear_candidate_buf()
                self._cand_obs.append(obs)
                self._cand_has_compressed = self._last_frame_compressed
                sc = 0.5 * obs.det_conf + 0.5 * still_score
                self._cand_best_score = sc
                self._cand_best_frame = packet.frame
                self._cand_confs.append(sc)
            return None

        if self.state == BehaviorState.EXIT_PENDING:
            if in_box:
                self._post_frames_buf.clear()
                self._recent_hips.clear()
                self._recent_headings.clear()
                self._recent_bboxes.clear()
                self._still_since_ts = None
                self.state = (
                    BehaviorState.POST_ELIM_ACTIVE
                    if self._elim_confirmed_any
                    else BehaviorState.IN_BOX_ACTIVE
                )
                return None

            if ts - self._exit_start_ts >= 3.0 and len(self._post_frames_buf) < 5:
                self._post_frames_buf.append(packet.frame)

            if ts - self._exit_start_ts >= self.exit_grace_sec:
                return self._finalize_visit(self._exit_start_wall, self._exit_start_ts)
            return None

        return None

    def force_finalize_if_active(self, last_packet: Optional[FramePacket]) -> Optional[CompletedVisit]:
        if last_packet is None:
            return None
        if self.state in (
            BehaviorState.IN_BOX_ACTIVE,
            BehaviorState.ELIM_CANDIDATE,
            BehaviorState.ELIM_CONFIRMED,
            BehaviorState.POST_ELIM_ACTIVE,
            BehaviorState.EXIT_PENDING,
        ):
            # Only use last_packet as post-exit sand frame if the cat had actually left the box
            if self.state == BehaviorState.EXIT_PENDING and not self._post_frames_buf:
                self._post_frames_buf.append(last_packet.frame)
            return self._finalize_visit(last_packet.wall_time_iso, last_packet.timestamp)
        if self.state == BehaviorState.ENTER_PENDING:
            self.state = BehaviorState.IDLE
            self._reset_visit()
        return None

    def clear_pre_frames(self) -> None:
        self._pre_frame_ring.clear()
