from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np


@dataclass
class MotionResult:
    triggered: bool
    motion_ratio: float          # Fraction of ROI pixels changed vs dynamic background
    frame_diff_ratio: float      # Frame-to-frame motion ratio (active movement vs stationary cat)
    foreground_mask: np.ndarray  # Binary mask in frame coordinates
    bg_luma_shift: float


class ROIMotionDetector:
    """
    Layer 1 illumination-robust ROI motion & occupancy-trigger detector.

    Key engineering safeguard:
    The adaptive background model ONLY updates when `allow_bg_update=True` (i.e. FSM is IDLE).
    This prevents a motionless squatting cat from being absorbed into the background!
    """

    def __init__(
        self,
        motion_area_ratio: float = 0.012,
        diff_threshold: int = 24,
        bg_alpha: float = 0.04,
        static_absorb_frames: int = 12,
    ):
        self.motion_area_ratio = float(motion_area_ratio)
        self.diff_threshold = int(diff_threshold)
        self.bg_alpha = float(bg_alpha)
        self.static_absorb_frames = int(static_absorb_frames)
        self._clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        self._bg_float: Optional[np.ndarray] = None
        self._prev_gray: Optional[np.ndarray] = None
        self._static_fg_count: int = 0
        self._kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    def reset(self) -> None:
        self._bg_float = None
        self._prev_gray = None
        self._static_fg_count = 0

    def reseed_background(self, frame: np.ndarray) -> None:
        """Immediately adopt the current empty-box frame as the new background (e.g. after cat leaves new sand mound)."""
        proc = self._preprocess(frame)
        self._bg_float = proc.astype(np.float32)
        self._prev_gray = proc
        self._static_fg_count = 0

    def absorb_static_if_idle(self, frame: np.ndarray, frame_diff_ratio: float, motion_ratio: float) -> bool:
        """
        Break permanent-foreground deadlock:
        If FSM is IDLE, YOLO confirmed NO cat, and the scene is completely stationary
        (frame_diff_ratio < 0.004) for `static_absorb_frames` ticks while motion_ratio stays high
        (e.g., new litter clump, scooped sand, shifted shadow/object), reseed background!
        """
        if motion_ratio >= self.motion_area_ratio and frame_diff_ratio < 0.004:
            self._static_fg_count += 1
            if self._static_fg_count >= self.static_absorb_frames:
                self.reseed_background(frame)
                return True
        else:
            self._static_fg_count = 0
        return False

    def _preprocess(self, frame: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        norm = self._clahe.apply(gray)
        return cv2.GaussianBlur(norm, (7, 7), 0)

    def detect(
        self,
        frame: np.ndarray,
        roi_mask: np.ndarray,
        allow_bg_update: bool = True,
    ) -> MotionResult:
        proc = self._preprocess(frame)
        roi_pixels = max(1, int(np.count_nonzero(roi_mask)))

        if self._bg_float is None or self._bg_float.shape != proc.shape:
            self._bg_float = proc.astype(np.float32)
            self._prev_gray = proc
            empty = np.zeros_like(proc, dtype=np.uint8)
            return MotionResult(
                triggered=False,
                motion_ratio=0.0,
                frame_diff_ratio=0.0,
                foreground_mask=empty,
                bg_luma_shift=0.0,
            )

        bg_u8 = cv2.convertScaleAbs(self._bg_float)
        # Compensate global exposure shift inside ROI before differencing
        bg_mean = float(cv2.mean(bg_u8, mask=roi_mask)[0])
        cur_mean = float(cv2.mean(proc, mask=roi_mask)[0])
        luma_shift = cur_mean - bg_mean
        proc_aligned = np.clip(proc.astype(np.float32) - luma_shift, 0, 255).astype(np.uint8)

        diff_bg = cv2.absdiff(proc_aligned, bg_u8)
        _, fg = cv2.threshold(diff_bg, self.diff_threshold, 255, cv2.THRESH_BINARY)
        fg = cv2.bitwise_and(fg, roi_mask)
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, self._kernel)
        fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, self._kernel)

        fg_pixels = int(np.count_nonzero(fg))
        motion_ratio = fg_pixels / float(roi_pixels)

        # Frame-to-frame difference (captures digging / walking vs stillness)
        diff_prev = cv2.absdiff(proc, self._prev_gray)
        _, fmask = cv2.threshold(diff_prev, 18, 255, cv2.THRESH_BINARY)
        fmask = cv2.bitwise_and(fmask, roi_mask)
        frame_diff_ratio = int(np.count_nonzero(fmask)) / float(roi_pixels)

        triggered = (motion_ratio >= self.motion_area_ratio) or (
            frame_diff_ratio >= self.motion_area_ratio * 0.8
        )

        # Only adapt background while truly idle and no strong foreground present.
        # Fast light-switch adaptation ONLY triggers if brightness shifted uniformly OUTSIDE ROI too
        # (prevents baking a motionless dark cat inside ROI into the background!).
        if allow_bg_update and not triggered:
            cv2.accumulateWeighted(proc.astype(np.float32), self._bg_float, self.bg_alpha)
        elif allow_bg_update and abs(luma_shift) > 15.0 and frame_diff_ratio < 0.005:
            outer_mask = cv2.bitwise_not(roi_mask)
            if int(np.count_nonzero(outer_mask)) > 100:
                outer_bg = float(cv2.mean(bg_u8, mask=outer_mask)[0])
                outer_cur = float(cv2.mean(proc, mask=outer_mask)[0])
                outer_shift = outer_cur - outer_bg
                if abs(outer_shift) > 10.0 and (outer_shift * luma_shift) > 0:
                    cv2.accumulateWeighted(proc.astype(np.float32), self._bg_float, 0.35)

        self._prev_gray = proc
        return MotionResult(
            triggered=triggered,
            motion_ratio=round(motion_ratio, 5),
            frame_diff_ratio=round(frame_diff_ratio, 5),
            foreground_mask=fg,
            bg_luma_shift=round(luma_shift, 2),
        )

    REF_BOX_SCALE_PX = 290.0
    REF_DT_SEC = 1.0 / 3.0

    @staticmethod
    def compute_anterior_flow(
        prev_frame: Optional[np.ndarray],
        curr_frame: np.ndarray,
        head_px: tuple[float, float],
        shoulder_px: tuple[float, float],
        radius: int = 55,
        box_scale_px: Optional[float] = None,
        dt_sec: Optional[float] = None,
    ) -> float:
        """
        Measures local motion energy in front of the cat's head/shoulder to distinguish
        active sand digging from stationary elimination squatting.

        When `box_scale_px` and `dt_sec` are provided, both the probe radius and the
        returned flow magnitude are normalized to the reference litter-box scale and
        frame interval so thresholds stay consistent across camera heights, resolutions,
        and sampling rates.
        """
        if prev_frame is None or prev_frame.shape != curr_frame.shape:
            return 0.0
        h, w = curr_frame.shape[:2]
        if w < 32 or h < 32:
            return 0.0
        scale = (box_scale_px / ROIMotionDetector.REF_BOX_SCALE_PX) if (box_scale_px and box_scale_px > 1.0) else 1.0
        scaled_r = int(round(radius * scale))
        eff_r = min(max(8, scaled_r), (w // 2) - 2, (h // 2) - 2)
        if eff_r < 8:
            return 0.0
        vx = head_px[0] - shoulder_px[0]
        vy = head_px[1] - shoulder_px[1]
        norm = max(1e-3, float(np.hypot(vx, vy)))
        # Probe center slightly in front of head/front paws
        cx = int(np.clip(head_px[0] + 0.55 * (vx / norm) * eff_r, eff_r, w - eff_r - 1))
        cy = int(np.clip(head_px[1] + 0.55 * (vy / norm) * eff_r, eff_r, h - eff_r - 1))

        x1, y1 = max(0, cx - eff_r), max(0, cy - eff_r)
        x2, y2 = min(w, cx + eff_r), min(h, cy + eff_r)
        if x2 - x1 < 12 or y2 - y1 < 12:
            return 0.0

        g1 = cv2.cvtColor(prev_frame[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
        g2 = cv2.cvtColor(curr_frame[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
        if box_scale_px and box_scale_px > 1.0:
            target = max(16, radius * 2)
            if g1.shape != (target, target):
                g1 = cv2.resize(g1, (target, target), interpolation=cv2.INTER_AREA)
                g2 = cv2.resize(g2, (target, target), interpolation=cv2.INTER_AREA)
        flow = cv2.calcOpticalFlowFarneback(
            g1, g2, None, pyr_scale=0.5, levels=2, winsize=9, iterations=2, poly_n=5, poly_sigma=1.1, flags=0
        )
        mag = np.sqrt(flow[..., 0] ** 2 + flow[..., 1] ** 2)
        mean_mag = float(np.mean(mag))
        if dt_sec is not None and dt_sec > 0.05:
            dt_factor = float(np.clip(ROIMotionDetector.REF_DT_SEC / dt_sec, 0.25, 4.0))
            mean_mag *= dt_factor
        return round(mean_mag, 3)
