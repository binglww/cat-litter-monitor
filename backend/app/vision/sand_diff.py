from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

from app.vision.calibration import LitterBoxCalibrator


@dataclass
class SandDiffResult:
    has_change: bool
    changed_area_ratio: float
    is_broad_burying: bool
    localized: bool
    centroid_norm: Optional[tuple[float, float]]
    peak_score: float
    diff_map: np.ndarray  # [size, size] float32 in [0, 1]

    def local_score_at(self, nx: float, ny: float, radius_norm: float = 0.14) -> float:
        h, w = self.diff_map.shape[:2]
        cx = int(np.clip(round(nx * (w - 1)), 0, w - 1))
        cy = int(np.clip(round(ny * (h - 1)), 0, h - 1))
        r = max(3, int(round(radius_norm * w)))
        mask = np.zeros((h, w), dtype=np.uint8)
        cv2.circle(mask, (cx, cy), r, 255, -1)
        vals = self.diff_map[mask > 0]
        if vals.size == 0:
            return 0.0
        # Use 90th percentile inside local disk to stay robust against partial overlap
        return round(float(np.percentile(vals, 90)), 4)

    def to_summary_dict(self) -> dict:
        return {
            "has_change": self.has_change,
            "changed_area_ratio": round(self.changed_area_ratio, 4),
            "is_broad_burying": self.is_broad_burying,
            "localized": self.localized,
            "centroid_norm": [round(self.centroid_norm[0], 4), round(self.centroid_norm[1], 4)]
            if self.centroid_norm
            else None,
            "peak_score": round(self.peak_score, 4),
        }


class SandSurfaceAnalyzer:
    """
    Compares pre-entry and post-exit litter box surfaces in canonical homography-warped space.
    Uses CLAHE + local intensity/gradient fusion so auto-exposure and ambient lighting drift
    do not produce false positives.
    """

    def __init__(self, patch_size: int = 240, change_thresh: float = 0.22):
        self.patch_size = int(patch_size)
        self.change_thresh = float(change_thresh)
        self._clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))

    @staticmethod
    def median_composite(frames: list[np.ndarray]) -> Optional[np.ndarray]:
        if not frames:
            return None
        ref_shape = frames[-1].shape
        compatible = [f for f in frames[-5:] if f.shape == ref_shape]
        if len(compatible) == 1:
            return compatible[0]
        # At most five uint8 samples per channel. Avoid a full float64 image.
        stack = np.stack(compatible, axis=-1)
        stack.sort(axis=-1)
        mid = len(compatible) // 2
        if len(compatible) % 2:
            return stack[..., mid].copy()
        pair = np.add(stack[..., mid - 1], stack[..., mid], dtype=np.uint16)
        return (pair // 2).astype(np.uint8)

    def _prepare(self, patch: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY) if patch.ndim == 3 else patch
        eq = self._clahe.apply(gray)
        blur = cv2.GaussianBlur(eq, (5, 5), 0).astype(np.float32)
        # Robust median/MAD normalization prevents a large dark clump from skewing untouched areas
        med = float(np.median(blur))
        mad = max(4.0, float(np.median(np.abs(blur - med))) * 1.4826)
        norm = (blur - med) / mad
        gx = cv2.Sobel(blur, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(blur, cv2.CV_32F, 0, 1, ksize=3)
        grad = np.sqrt(gx * gx + gy * gy)
        grad_norm = grad / max(10.0, float(np.percentile(grad, 95)))
        return norm, grad_norm

    def analyze(
        self,
        pre_img: Optional[np.ndarray],
        post_img: Optional[np.ndarray],
        calibrator: LitterBoxCalibrator,
    ) -> Optional[SandDiffResult]:
        if pre_img is None or post_img is None:
            return None

        pre_patch = calibrator.warp_box_patch(pre_img, size=self.patch_size)
        post_patch = calibrator.warp_box_patch(post_img, size=self.patch_size)

        n1, g1 = self._prepare(pre_patch)
        n2, g2 = self._prepare(post_patch)

        # Combine normalized structural intensity diff + texture gradient diff
        int_diff = np.clip(np.abs(n2 - n1) / 3.0, 0.0, 1.0)
        grad_diff = np.clip(np.abs(g2 - g1), 0.0, 1.0)
        combined = cv2.GaussianBlur(0.55 * int_diff + 0.45 * grad_diff, (9, 9), 0)

        # Ignore 4% outer rim margin where wall shadows fall
        m = max(4, int(self.patch_size * 0.04))
        combined[:m, :] = 0.0
        combined[-m:, :] = 0.0
        combined[:, :m] = 0.0
        combined[:, -m:] = 0.0

        binary = (combined >= self.change_thresh).astype(np.uint8) * 255
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

        total_px = float(self.patch_size * self.patch_size)
        changed_px = int(np.count_nonzero(binary))
        changed_ratio = changed_px / total_px
        peak_score = float(np.max(combined))

        has_change = changed_ratio >= 0.008 and peak_score >= self.change_thresh
        is_broad_burying = changed_ratio >= 0.32

        centroid_norm: Optional[tuple[float, float]] = None
        localized = False

        if has_change:
            num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(binary)
            # Filter small specks
            valid_comps = [
                (i, int(stats[i, cv2.CC_STAT_AREA]))
                for i in range(1, num_labels)
                if stats[i, cv2.CC_STAT_AREA] >= total_px * 0.005
            ]
            if valid_comps:
                valid_comps.sort(key=lambda item: item[1], reverse=True)
                top_id, top_area = valid_comps[0]
                cx, cy = centroids[top_id]
                denom = float(max(1, self.patch_size - 1))
                centroid_norm = (float(cx / denom), float(cy / denom))
                # Localized if dominant patch represents most of the disturbance and isn't huge burying
                dominance = top_area / max(1.0, float(changed_px))
                localized = (not is_broad_burying) and (dominance >= 0.55) and (changed_ratio <= 0.22)

        return SandDiffResult(
            has_change=has_change,
            changed_area_ratio=changed_ratio,
            is_broad_burying=is_broad_burying,
            localized=localized,
            centroid_norm=centroid_norm,
            peak_score=peak_score,
            diff_map=combined.astype(np.float32),
        )
