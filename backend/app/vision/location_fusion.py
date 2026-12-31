from __future__ import annotations

import math
from typing import Any, Optional

import numpy as np

from app.vision.calibration import LitterBoxCalibrator
from app.vision.pose_estimator import PoseObservation
from app.vision.sand_diff import SandDiffResult


def _compute_posture_metrics(
    observations: list[PoseObservation], min_kpt_conf: float = 0.40
) -> dict[str, Optional[float]]:
    """
    Extract lightweight, scale-invariant P2 posture features from 6-keypoint squat frames:
    - body_chord_ratio: top-down chord(head -> tail_base) / articulated spine chain length (smaller = higher arch)
    - spine_bend_deg: 180 - angle(neck_shoulder, spine_mid, hip_center) in degrees (larger = hunched back)
    - tail_deflection_deg: angle between pelvic axis (spine_mid -> hip_center) and tail (tail_base -> tail_mid)
    - tail_ext_ratio: projected tail segment length / torso length (foreshortens when lifted)
    - bbox_compactness: min(w, h) / max(w, h)
    """
    chord_ratios: list[float] = []
    spine_bends: list[float] = []
    tail_deflections: list[float] = []
    tail_exts: list[float] = []
    compactnesses: list[float] = []

    chain_keys = ["head_center", "neck_shoulder", "spine_mid", "hip_center", "tail_base"]

    for obs in observations:
        bx1, by1, bx2, by2 = obs.bbox
        bw = max(1.0, float(bx2 - bx1))
        bh = max(1.0, float(by2 - by1))
        compactnesses.append(min(bw, bh) / max(bw, bh))

        kpts = obs.keypoints
        if all(k in kpts and kpts[k][2] >= min_kpt_conf for k in chain_keys):
            pts = [(float(kpts[k][0]), float(kpts[k][1])) for k in chain_keys]
            seg_sum = sum(
                math.hypot(pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1])
                for i in range(len(pts) - 1)
            )
            if seg_sum >= 12.0:
                chord = math.hypot(pts[-1][0] - pts[0][0], pts[-1][1] - pts[0][1])
                chord_ratios.append(min(1.0, chord / seg_sum))

        ns = kpts.get("neck_shoulder")
        sm = kpts.get("spine_mid")
        hc = kpts.get("hip_center")
        if ns and sm and hc and min(ns[2], sm[2], hc[2]) >= min_kpt_conf:
            v1x, v1y = float(ns[0] - sm[0]), float(ns[1] - sm[1])
            v2x, v2y = float(hc[0] - sm[0]), float(hc[1] - sm[1])
            n1, n2 = math.hypot(v1x, v1y), math.hypot(v2x, v2y)
            if n1 >= 4.0 and n2 >= 4.0:
                cos_a = max(-1.0, min(1.0, (v1x * v2x + v1y * v2y) / (n1 * n2)))
                angle_deg = math.degrees(math.acos(cos_a))
                spine_bends.append(max(0.0, 180.0 - angle_deg))

        tb = kpts.get("tail_base")
        tm = kpts.get("tail_mid")
        if sm and hc and tb and tm and min(sm[2], hc[2], tb[2], tm[2]) >= min_kpt_conf:
            px, py = float(hc[0] - sm[0]), float(hc[1] - sm[1])
            tx, ty = float(tm[0] - tb[0]), float(tm[1] - tb[1])
            np_len, nt_len = math.hypot(px, py), math.hypot(tx, ty)
            if np_len >= 4.0 and nt_len >= 2.0:
                cos_t = max(-1.0, min(1.0, (px * tx + py * ty) / (np_len * nt_len)))
                tail_deflections.append(math.degrees(math.acos(cos_t)))
            if ns and ns[2] >= min_kpt_conf:
                torso_len = math.hypot(float(hc[0] - ns[0]), float(hc[1] - ns[1]))
                if torso_len >= 8.0:
                    tail_exts.append(nt_len / torso_len)

    def _med(vals: list[float], ndigits: int = 4) -> Optional[float]:
        return round(float(np.median(vals)), ndigits) if vals else None

    def _pct(vals: list[float], q: float, ndigits: int = 4) -> Optional[float]:
        return round(float(np.percentile(vals, q)), ndigits) if vals else None

    return {
        "body_chord_ratio_med": _med(chord_ratios, 4),
        "body_chord_ratio_p15": _pct(chord_ratios, 15, 4),
        "spine_bend_deg_med": _med(spine_bends, 2),
        "tail_deflection_deg_med": _med(tail_deflections, 2),
        "tail_ext_ratio_med": _med(tail_exts, 4),
        "bbox_compactness_med": _med(compactnesses, 4),
    }


def weighted_geometric_median(
    points: np.ndarray, weights: np.ndarray, max_iter: int = 30, eps: float = 1e-4
) -> tuple[float, float]:
    """Weiszfeld robust weighted geometric median (clamped distance to avoid premature outlier snapping)."""
    w = weights / max(1e-9, float(np.sum(weights)))
    cur = np.sum(points * w[:, None], axis=0)
    for _ in range(max_iter):
        diff = points - cur[None, :]
        dist = np.maximum(np.linalg.norm(diff, axis=1), eps)
        inv_d = w / dist
        nxt = np.sum(points * inv_d[:, None], axis=0) / np.sum(inv_d)
        if float(np.linalg.norm(nxt - cur)) < eps:
            cur = nxt
            break
        cur = nxt
    return float(cur[0]), float(cur[1])


class LocationFusionEngine:
    """
    P1 Elimination Location Estimator:
    1. Projects Hip & Tail_Base via Homography H into normalized [0,1]^2 litter box plane.
    2. Applies pelvis-to-tail drop-point interpolation (drop_lambda) + radial parallax compensation (parallax_kappa).
    3. Robustly fuses multiple frames across the squat stillness window (trimmed Weiszfeld median).
    4. Cross-verifies with post-exit SandDiffResult via a 4-tier decision policy; outputs 'unknown' when uncertain.
    """

    def __init__(self, min_kpt_conf: float = 0.45, max_pose_spread: float = 0.14):
        self.min_kpt_conf = float(min_kpt_conf)
        self.max_pose_spread = float(max_pose_spread)

    def fuse_pose_window(
        self,
        observations: list[PoseObservation],
        calibrator: LitterBoxCalibrator,
        frame_width: int,
        frame_height: int,
    ) -> dict[str, Any]:
        drop_pts: list[list[float]] = []
        weights: list[float] = []
        hip_pts: list[list[float]] = []
        tail_pts: list[list[float]] = []

        # Trim first/last 15% of squat window to avoid sitting/standing transitions
        n_obs = len(observations)
        if n_obs >= 7:
            trim = max(1, int(round(n_obs * 0.15)))
            core_obs = observations[trim:-trim]
        else:
            core_obs = observations

        lam = calibrator.drop_lambda
        kappa = calibrator.parallax_kappa
        cam_cx, cam_cy = calibrator.pixel_to_norm(
            frame_width * 0.5, frame_height * 0.5, frame_width, frame_height
        )
        cam_cx = float(np.clip(cam_cx, -0.5, 1.5))
        cam_cy = float(np.clip(cam_cy, -0.5, 1.5))

        for obs in core_obs:
            hip = obs.keypoints.get("hip_center")
            tail = obs.keypoints.get("tail_base")
            if hip is None or tail is None:
                continue
            if hip[2] < self.min_kpt_conf or tail[2] < self.min_kpt_conf:
                continue
            # Scale-invariant filter for collapsed-keypoint glitches (shoulder & tail_base bunched inside bbox)
            sh = obs.keypoints.get("neck_shoulder")
            if sh is not None and sh[2] >= self.min_kpt_conf:
                bx1, by1, bx2, by2 = obs.bbox
                bbox_diag = math.hypot(max(1.0, bx2 - bx1), max(1.0, by2 - by1))
                sh_tb_px = math.hypot(sh[0] - tail[0], sh[1] - tail[1])
                if bbox_diag >= 40.0 and sh_tb_px < 0.25 * bbox_diag:
                    continue

            hx, hy = calibrator.pixel_to_norm(hip[0], hip[1], frame_width, frame_height)
            tx, ty = calibrator.pixel_to_norm(tail[0], tail[1], frame_width, frame_height)

            raw_x = (1.0 - lam) * hx + lam * tx
            raw_y = (1.0 - lam) * hy + lam * ty

            dx = cam_cx + (1.0 - kappa) * (raw_x - cam_cx)
            dy = cam_cy + (1.0 - kappa) * (raw_y - cam_cy)

            if calibrator.is_inside_box(dx, dy, margin=0.06):
                dx_c = float(np.clip(dx, 0.0, 1.0))
                dy_c = float(np.clip(dy, 0.0, 1.0))
                drop_pts.append([dx_c, dy_c])
                weights.append(0.5 * (hip[2] + tail[2]))
                hip_pts.append([hx, hy])
                tail_pts.append([tx, ty])

        pose_valid = False
        pose_xy: Optional[tuple[float, float]] = None
        pose_spread = 1.0
        pose_conf = 0.0

        if len(drop_pts) >= 3:
            pts_arr = np.array(drop_pts, dtype=np.float32)
            w_arr = np.array(weights, dtype=np.float32)
            mx, my = weighted_geometric_median(pts_arr, w_arr)
            dists = np.linalg.norm(pts_arr - np.array([[mx, my]], dtype=np.float32), axis=1)
            inlier_mask = dists <= self.max_pose_spread
            if int(np.count_nonzero(inlier_mask)) >= max(3, int(math.ceil(len(drop_pts) * 0.60))):
                in_pts = pts_arr[inlier_mask]
                in_w = w_arr[inlier_mask]
                mx, my = weighted_geometric_median(in_pts, in_w)
                in_dists = np.linalg.norm(in_pts - np.array([[mx, my]], dtype=np.float32), axis=1)
                pose_spread = float(np.sqrt(np.mean(in_dists ** 2)))
                mean_kpt_conf = float(np.mean(in_w))
            else:
                pose_spread = float(np.sqrt(np.mean(dists ** 2)))
                mean_kpt_conf = float(np.mean(w_arr))
            if pose_spread <= self.max_pose_spread:
                pose_valid = True
                pose_xy = (mx, my)
                spread_factor = max(0.0, 1.0 - pose_spread / (self.max_pose_spread * 1.3))
                pose_conf = min(0.95, mean_kpt_conf * (0.55 + 0.45 * spread_factor))

        posture = _compute_posture_metrics(core_obs, min_kpt_conf=max(0.35, self.min_kpt_conf - 0.05))
        return {
            "pose_valid": pose_valid,
            "pose_xy": pose_xy,
            "pose_spread": pose_spread,
            "pose_conf": pose_conf,
            "valid_frames": len(drop_pts),
            "total_frames": n_obs,
            "hip_pts": hip_pts,
            "tail_pts": tail_pts,
            "posture": posture,
        }

    def estimate(
        self,
        squat_observations: list[PoseObservation],
        calibrator: LitterBoxCalibrator,
        frame_width: int,
        frame_height: int,
        sand_diff: Optional[SandDiffResult] = None,
        bouts: Optional[list[Any]] = None,
        visit_timing: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        lam = calibrator.drop_lambda
        kappa = calibrator.parallax_kappa
        bout_summaries: list[dict[str, Any]] = []
        primary_surface = None

        if bouts and len(bouts) >= 1:
            best_fused: Optional[dict[str, Any]] = None
            best_rank: tuple[float, float] = (-1.0, -1.0)
            for idx, bout in enumerate(bouts, start=1):
                res = self.fuse_pose_window(bout.observations, calibrator, frame_width, frame_height)
                b_xy = bout.surface_xy or res["pose_xy"]
                b_cell = calibrator.norm_to_grid(b_xy[0], b_xy[1])[0] if b_xy else "unknown"
                bout_summaries.append(
                    {
                        "bout_index": idx,
                        "start_time": getattr(bout, "start_time", None),
                        "end_time": getattr(bout, "end_time", None),
                        "duration_sec": round(float(getattr(bout, "duration_sec", 0.0)), 1),
                        "grid_cell": b_cell,
                        "location_source": "surface" if bout.surface_xy else "pose",
                        "x": round(b_xy[0], 4) if b_xy else None,
                        "y": round(b_xy[1], 4) if b_xy else None,
                        "pose_spread": round(res["pose_spread"], 4),
                        "confidence": round(res["pose_conf"], 3),
                        "valid_frames": res["valid_frames"],
                        "posture": res["posture"],
                    }
                )
                if res["pose_valid"]:
                    rank = (float(getattr(bout, "duration_sec", 0.0)), res["pose_conf"])
                    if rank > best_rank:
                        best_rank = rank
                        best_fused = res
                        primary_surface = bout.surface_xy
            if len(bouts) >= 2 and best_fused is not None:
                primary = best_fused
            else:
                primary = self.fuse_pose_window(squat_observations, calibrator, frame_width, frame_height)
        else:
            primary = self.fuse_pose_window(squat_observations, calibrator, frame_width, frame_height)

        pose_valid = primary["pose_valid"]
        pose_xy = primary["pose_xy"]
        pose_spread = primary["pose_spread"]
        pose_conf = primary["pose_conf"]
        hip_pts = primary["hip_pts"]
        tail_pts = primary["tail_pts"]

        sand_summary = sand_diff.to_summary_dict() if sand_diff is not None else None
        kpt_summary = {
            "valid_frames": primary["valid_frames"],
            "total_squat_frames": len(squat_observations),
            "mean_hip_norm": [round(float(np.mean([p[0] for p in hip_pts])), 4), round(float(np.mean([p[1] for p in hip_pts])), 4)]
            if hip_pts
            else None,
            "mean_tail_base_norm": [round(float(np.mean([p[0] for p in tail_pts])), 4), round(float(np.mean([p[1] for p in tail_pts])), 4)]
            if tail_pts
            else None,
            "drop_lambda": lam,
            "parallax_kappa": kappa,
        }
        bout_durs = [b["duration_sec"] for b in bout_summaries]
        p2_features: dict[str, Any] = {
            "bout_count": len(bout_summaries) if bout_summaries else (1 if squat_observations else 0),
            "max_bout_sec": max(bout_durs) if bout_durs else None,
            "min_bout_sec": min(bout_durs) if bout_durs else None,
            "pose_spread": round(pose_spread, 4),
            "posture": primary.get("posture"),
            "sand_changed_area_ratio": sand_summary["changed_area_ratio"] if sand_summary else None,
            "sand_is_broad_burying": sand_summary["is_broad_burying"] if sand_summary else None,
            "sand_peak_score": sand_summary["peak_score"] if sand_summary else None,
        }
        if visit_timing:
            p2_features.update(visit_timing)

        multi_frame_stats: dict[str, Any] = {
            "fused_pose_xy": [round(pose_xy[0], 4), round(pose_xy[1], 4)] if pose_xy else None,
            "pose_spread": round(pose_spread, 4),
            "pose_confidence": round(pose_conf, 3),
            "p2_features": p2_features,
        }
        if bout_summaries:
            multi_frame_stats["bouts"] = bout_summaries

        # --------------------------------------------------------------
        # 4-tier Fusion Policy (Pose + Post-exit Sand Surface Verification)
        # --------------------------------------------------------------
        final_x: Optional[float] = None
        final_y: Optional[float] = None
        final_conf = 0.0
        method = "unknown"

        if pose_valid and pose_xy is not None:
            px, py = pose_xy
            if sand_diff is not None and sand_diff.has_change:
                local_sand_score = sand_diff.local_score_at(px, py, radius_norm=0.15)
                if local_sand_score >= 0.20 and not sand_diff.is_broad_burying:
                    # Tier 1: Pose + localized sand change agree -> highest confidence
                    if sand_diff.localized and sand_diff.centroid_norm is not None:
                        sx, sy = sand_diff.centroid_norm
                        if math.hypot(sx - px, sy - py) <= 0.22:
                            # Softly blend 80% pose + 20% localized sand centroid
                            final_x = 0.80 * px + 0.20 * sx
                            final_y = 0.80 * py + 0.20 * sy
                        else:
                            final_x, final_y = px, py
                    else:
                        final_x, final_y = px, py
                    final_conf = min(0.98, pose_conf + 0.12)
                    method = "pose_sand_verified"
                elif sand_diff.is_broad_burying and local_sand_score >= 0.12:
                    # Tier 2: Cat buried heavily across large area -> trust tight pose
                    final_x, final_y = px, py
                    final_conf = min(0.90, pose_conf)
                    method = "pose_primary_broad_sand"
                else:
                    # Sand changed elsewhere or weakly at pose site -> keep pose only if very tight
                    if pose_spread <= 0.06 and pose_conf >= 0.65:
                        final_x, final_y = px, py
                        final_conf = round(pose_conf * 0.75, 3)
                        method = "pose_only_sand_mismatch"
                    else:
                        method = "unknown"
            else:
                # Sand diff unavailable (or zero change) -> trust pose only if high quality
                if sand_diff is None and pose_conf >= 0.55:
                    final_x, final_y = px, py
                    final_conf = round(pose_conf * 0.85, 3)
                    method = "pose_only"
                elif pose_spread <= 0.055 and pose_conf >= 0.65:
                    final_x, final_y = px, py
                    final_conf = round(pose_conf * 0.70, 3)
                    method = "pose_only_no_sand_change"
                else:
                    method = "unknown"
        elif sand_diff is not None and sand_diff.localized and sand_diff.centroid_norm is not None:
            # Tier 3: Pose failed/occluded, clean compact localized sand clump -> fallback
            final_x, final_y = sand_diff.centroid_norm
            final_conf = min(0.58, 0.35 + 0.3 * sand_diff.peak_score)
            method = "sand_diff_fallback"

        if primary_surface is not None:
            final_x, final_y = primary_surface
            method = "pose_surface_verified"
            final_conf = pose_conf

        if final_x is not None and final_y is not None:
            grid_cell, row, col = calibrator.norm_to_grid(final_x, final_y)
        else:
            grid_cell, row, col = "unknown", None, None

        return {
            "x": round(final_x, 4) if final_x is not None else None,
            "y": round(final_y, 4) if final_y is not None else None,
            "grid_cell": grid_cell,
            "grid_row": row,
            "grid_col": col,
            "confidence": round(final_conf, 3),
            "method": method,
            "keypoints_summary": kpt_summary,
            "multi_frame_stats": multi_frame_stats,
            "sand_diff_result": sand_summary,
        }
