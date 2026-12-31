from __future__ import annotations

from typing import Optional

import cv2
import numpy as np


class LitterBoxCalibrator:
    """Maps pixel coordinates to normalized [0, 1]x[0, 1] litter box plane and 3x3 grid."""

    def __init__(
        self,
        box_corners: list[list[float]],
        frame_width: int = 640,
        frame_height: int = 480,
        drop_lambda: float = 0.70,
        parallax_kappa: float = 0.10,
    ):
        if len(box_corners) != 4 or any(len(p) != 2 for p in box_corners):
            raise ValueError("box_corners must contain exactly 4 [x, y] points [TL, TR, BR, BL]")
        self.box_corners = np.array(box_corners, dtype=np.float32)
        if not np.all(np.isfinite(self.box_corners)):
            raise ValueError("box_corners must contain only finite coordinates")
        if frame_width < 64 or frame_height < 64:
            raise ValueError("frame_width and frame_height must be >= 64")
        if float(cv2.contourArea(self.box_corners)) < 100.0 or not cv2.isContourConvex(self.box_corners):
            raise ValueError("box_corners must form a non-degenerate convex quadrilateral")

        self.frame_width = int(frame_width)
        self.frame_height = int(frame_height)
        self.drop_lambda = float(drop_lambda)
        self.parallax_kappa = float(parallax_kappa)

        dst_norm = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype=np.float32)
        self.H = cv2.getPerspectiveTransform(self.box_corners, dst_norm)
        self.H_inv = cv2.getPerspectiveTransform(dst_norm, self.box_corners)
        if not (np.all(np.isfinite(self.H)) and np.all(np.isfinite(self.H_inv))):
            raise ValueError("Degenerate perspective transform matrix")

    def scaled_corners(self, width: int, height: int) -> np.ndarray:
        sx = width / float(self.frame_width)
        sy = height / float(self.frame_height)
        pts = self.box_corners.copy()
        pts[:, 0] *= sx
        pts[:, 1] *= sy
        return pts

    def box_pixel_scale(self, width: int, height: int) -> float:
        """Equivalent pixel side length sqrt(area) of the calibrated litter box in the current frame."""
        area = float(cv2.contourArea(self.scaled_corners(width, height)))
        return float(np.sqrt(max(1.0, area)))

    def pixel_to_norm(
        self, x: float, y: float, frame_width: Optional[int] = None, frame_height: Optional[int] = None
    ) -> tuple[float, float]:
        if frame_width and frame_height and (
            frame_width != self.frame_width or frame_height != self.frame_height
        ):
            x = x * (self.frame_width / float(frame_width))
            y = y * (self.frame_height / float(frame_height))
        pt = np.array([[[x, y]]], dtype=np.float32)
        out = cv2.perspectiveTransform(pt, self.H)[0, 0]
        return float(out[0]), float(out[1])

    def norm_to_pixel(
        self, nx: float, ny: float, frame_width: Optional[int] = None, frame_height: Optional[int] = None
    ) -> tuple[float, float]:
        pt = np.array([[[nx, ny]]], dtype=np.float32)
        out = cv2.perspectiveTransform(pt, self.H_inv)[0, 0]
        px, py = float(out[0]), float(out[1])
        if frame_width and frame_height and (
            frame_width != self.frame_width or frame_height != self.frame_height
        ):
            px *= frame_width / float(self.frame_width)
            py *= frame_height / float(self.frame_height)
        return px, py

    def is_inside_box(self, nx: float, ny: float, margin: float = 0.05) -> bool:
        return (-margin <= nx <= 1.0 + margin) and (-margin <= ny <= 1.0 + margin)

    @staticmethod
    def norm_to_grid(nx: float, ny: float) -> tuple[str, Optional[int], Optional[int]]:
        if not (0.0 <= nx <= 1.0 and 0.0 <= ny <= 1.0):
            return "unknown", None, None
        col = min(2, max(0, int(nx * 3.0)))
        row = min(2, max(0, int(ny * 3.0)))
        return f"R{row + 1}C{col + 1}", row, col

    def warp_box_patch(self, frame: np.ndarray, size: int = 240) -> np.ndarray:
        h, w = frame.shape[:2]
        src = self.scaled_corners(w, h)
        dst = np.array(
            [[0.0, 0.0], [size - 1.0, 0.0], [size - 1.0, size - 1.0], [0.0, size - 1.0]],
            dtype=np.float32,
        )
        M = cv2.getPerspectiveTransform(src, dst)
        return cv2.warpPerspective(frame, M, (size, size))

    def roi_mask(self, frame_shape: tuple[int, ...], expand_ratio: float = 0.15) -> np.ndarray:
        h, w = frame_shape[:2]
        pts = self.scaled_corners(w, h)
        center = pts.mean(axis=0, keepdims=True)
        expanded = center + (pts - center) * (1.0 + expand_ratio)
        expanded[:, 0] = np.clip(expanded[:, 0], 0, w - 1)
        expanded[:, 1] = np.clip(expanded[:, 1], 0, h - 1)
        mask = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(mask, [expanded.astype(np.int32)], 255)
        return mask

    def roi_bounding_rect(self, frame_shape: tuple[int, ...], expand_ratio: float = 0.22) -> tuple[int, int, int, int]:
        h, w = frame_shape[:2]
        pts = self.scaled_corners(w, h)
        center = pts.mean(axis=0, keepdims=True)
        expanded = center + (pts - center) * (1.0 + expand_ratio)
        x1 = max(0, int(np.floor(expanded[:, 0].min())))
        y1 = max(0, int(np.floor(expanded[:, 1].min())))
        x2 = min(w, int(np.ceil(expanded[:, 0].max())))
        y2 = min(h, int(np.ceil(expanded[:, 1].max())))
        return x1, y1, max(x1 + 1, x2), max(y1 + 1, y2)

    def draw_overlay(self, frame: np.ndarray) -> np.ndarray:
        """Draw calibrated litter box border and 3x3 grid overlay for preview/debugging."""
        out = frame.copy()
        h, w = out.shape[:2]
        corners = self.scaled_corners(w, h).astype(np.int32)
        cv2.polylines(out, [corners], isClosed=True, color=(56, 189, 248), thickness=2)

        # Draw 3x3 inner grid lines
        for t in (1.0 / 3.0, 2.0 / 3.0):
            p1 = tuple(int(v) for v in self.norm_to_pixel(t, 0.0, w, h))
            p2 = tuple(int(v) for v in self.norm_to_pixel(t, 1.0, w, h))
            cv2.line(out, p1, p2, (56, 189, 248), 1, cv2.LINE_AA)
            p3 = tuple(int(v) for v in self.norm_to_pixel(0.0, t, w, h))
            p4 = tuple(int(v) for v in self.norm_to_pixel(1.0, t, w, h))
            cv2.line(out, p3, p4, (56, 189, 248), 1, cv2.LINE_AA)

        for r in range(3):
            for c in range(3):
                cx, cy = self.norm_to_pixel((c + 0.5) / 3.0, (r + 0.5) / 3.0, w, h)
                cv2.putText(
                    out,
                    f"R{r + 1}C{c + 1}",
                    (int(cx) - 20, int(cy) + 5),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    (186, 230, 253),
                    1,
                    cv2.LINE_AA,
                )
        return out
