from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np


@dataclass
class HealthMetrics:
    status: str  # ok | offline | dark | blurry | occluded
    fps: float
    mean_luma: float
    blur_score: float
    detail: Optional[str] = None


class CameraHealthMonitor:
    """
    Distinguishes real absence of cat visits from camera faults
    (stream drop, pitch black IR failure, lens fog/blur, or genuine lens occlusion/camera shift).

    Uses full-frame blurred edge structure (rigid litter box rim, entrance cutout, room geometry)
    rather than granular sand pixels so scooping, burying, and day<->IR transitions do not
    trigger false 'occluded' alarms.
    """

    def __init__(
        self,
        dark_luma_threshold: float = 12.0,
        blur_laplacian_threshold: float = 18.0,
        occlusion_corr_threshold: float = 0.18,
        sharp_readapt_threshold: float = 120.0,
    ):
        self.dark_luma_threshold = dark_luma_threshold
        self.blur_laplacian_threshold = blur_laplacian_threshold
        self.occlusion_corr_threshold = occlusion_corr_threshold
        self.sharp_readapt_threshold = sharp_readapt_threshold
        self._reference_edges: Optional[np.ndarray] = None
        self._low_corr_streak: int = 0

    @staticmethod
    def _edge_signature(gray: np.ndarray) -> np.ndarray:
        small = cv2.resize(gray, (96, 72))
        blur = cv2.GaussianBlur(small, (5, 5), 0).astype(np.float32)
        gx = cv2.Sobel(blur, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(blur, cv2.CV_32F, 0, 1, ksize=3)
        mag = np.sqrt(gx * gx + gy * gy)
        # Mask out top OSD timestamp bar (top 14%) so clock digits never affect correlation
        mag[:10, :] = 0.0
        return mag

    def set_reference(self, gray_frame: np.ndarray) -> None:
        self._reference_edges = self._edge_signature(gray_frame)
        self._low_corr_streak = 0

    def evaluate(
        self,
        frame: Optional[np.ndarray],
        fps: float,
        roi_patch: Optional[np.ndarray] = None,
        is_idle: bool = True,
    ) -> HealthMetrics:
        if frame is None:
            return HealthMetrics(
                status="offline",
                fps=0.0,
                mean_luma=0.0,
                blur_score=0.0,
                detail="No frame received from video source",
            )

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        mean_luma = float(np.mean(gray))
        blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())

        if mean_luma < self.dark_luma_threshold:
            return HealthMetrics(
                status="dark",
                fps=round(fps, 2),
                mean_luma=round(mean_luma, 2),
                blur_score=round(blur_score, 2),
                detail="Frame too dark (IR night vision failure or lens covered)",
            )

        if blur_score < self.blur_laplacian_threshold:
            return HealthMetrics(
                status="blurry",
                fps=round(fps, 2),
                mean_luma=round(mean_luma, 2),
                blur_score=round(blur_score, 2),
                detail="Low Laplacian sharpness (lens obstructed, foggy, or out of focus)",
            )

        if is_idle:
            sig = self._edge_signature(gray)
            if self._reference_edges is None:
                self._reference_edges = sig
            else:
                ref_std = float(np.std(self._reference_edges))
                cur_std = float(np.std(sig))
                if ref_std > 1.5 and cur_std > 1.5:
                    corr = float(np.corrcoef(self._reference_edges.flatten(), sig.flatten())[0, 1])
                else:
                    corr = 1.0

                if corr < self.occlusion_corr_threshold:
                    self._low_corr_streak += 1
                    # If the image is still razor-sharp and well-lit (typical dawn/dusk IR switch),
                    # adapt reference smoothly after a few frames instead of deadlocking forever.
                    if blur_score >= self.sharp_readapt_threshold and mean_luma >= 30.0:
                        self._reference_edges = 0.80 * self._reference_edges + 0.20 * sig
                    if self._low_corr_streak >= 6 and blur_score < self.sharp_readapt_threshold:
                        return HealthMetrics(
                            status="occluded",
                            fps=round(fps, 2),
                            mean_luma=round(mean_luma, 2),
                            blur_score=round(blur_score, 2),
                            detail=f"Frame edge correlation dropped to {corr:.2f} (camera moved or blocked)",
                        )
                else:
                    self._low_corr_streak = 0
                    self._reference_edges = 0.98 * self._reference_edges + 0.02 * sig

        return HealthMetrics(
            status="ok",
            fps=round(fps, 2),
            mean_luma=round(mean_luma, 2),
            blur_score=round(blur_score, 2),
            detail=None,
        )
