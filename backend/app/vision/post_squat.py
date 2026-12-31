from __future__ import annotations

from collections import deque
from math import hypot

import cv2
import numpy as np

from app.vision.calibration import LitterBoxCalibrator
from app.vision.frame_source import FramePacket


class PostSquatCapture:
    """Keep one original frame per visit. Only the scoring patch is rectified."""

    def __init__(self) -> None:
        self.best_frame: np.ndarray | None = None
        self.best_position: tuple[int, float, float] | None = None
        self._best_score = 200.0  # Skip weak, partially buried or poorly contrasted spots.
        self._recent: deque[FramePacket] = deque(maxlen=16)
        self._until = -1.0
        self._previous: list[tuple[float, float, int, float]] = []
        self._last_frame: np.ndarray | None = None

    def buffer(self, packet: FramePacket) -> None:
        # The state machine confirms standing up after a delay. Retain references only.
        while self._recent and self._recent[0].timestamp < packet.timestamp - 3.0:
            self._recent.popleft()
        if not self._recent or packet.timestamp - self._recent[-1].timestamp >= 0.19:
            self._recent.append(packet)

    def start(
        self, ts: float, position: tuple[float, float] | None,
        before: np.ndarray | None, calibrator: LitterBoxCalibrator,
        bout_index: int = 0,
    ) -> None:
        self._previous.clear()
        self._last_frame = None
        self._until = -1.0
        if position is not None:
            self._until = ts + 12.0
            self._calibrator = calibrator
            self._bout_index = bout_index
            x, y = (round(v * 319) for v in position)
            left, top = max(x - 80, 0), max(y - 80, 0)
            self._roi = np.s_[top:y + 80, left:x + 80]
            self._cx, self._cy = x - left, y - top
            self._baseline = None
            self._sand_level = 0.0
            if before is not None:
                self._baseline, _ = self._patch(before)
                self._sand_level, self._reference_level = np.percentile(self._baseline, [60, 85])
            for packet in self._recent:
                if packet.timestamp >= ts - 3.0:
                    self.consider(packet)
        self._recent.clear()

    def _patch(self, frame: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        box = self._calibrator.warp_box_patch(frame, size=320)
        gray = cv2.cvtColor(box[self._roi], cv2.COLOR_BGR2GRAY)
        return cv2.GaussianBlur(gray, (5, 5), 0), box[self._roi]

    def consider(self, packet: FramePacket) -> None:
        if packet.timestamp > self._until:
            self._previous.clear()
            self._last_frame = None
            return

        gray, color = self._patch(packet.frame)
        level = np.percentile(gray, 85)
        # Dark fur can fill most of the patch and depress the current light level.
        sand_floor = max(level, self._sand_level) - 32
        # Isolate compact, newly dark regions. A broad shadow or the cat's body
        # should not count as a new object on the sand.
        blue, red = color[:, :, 0], color[:, :, 2]
        night = cv2.absdiff(red, blue).mean() < 3
        dark = gray < level - 27
        warm = cv2.subtract(red, blue) > 8
        # In daylight, warm fur can connect to the target. Remove the broad
        # silhouette before measuring component size and matching across frames.
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (43, 43))
        local = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)
        mask = dark & (local > 20)
        if not night and np.count_nonzero(warm & dark) >= 70:
            mask &= warm
        mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        _, labels, stats, centers = cv2.connectedComponentsWithStats(mask)
        # Monochrome night frames lose color separation. Reject small sand clusters.
        min_area, max_area, max_span = (180, 1600, 60) if night else (40, 1300, 52)
        current: list[tuple[float, float, int, float]] = []
        for idx, (x, y, w, h, area) in enumerate(stats[1:], 1):
            if not min_area <= area <= max_area or min(w, h) < 4 or max(w, h) > max_span:
                continue
            cx, cy = centers[idx]
            distance = hypot(cx - self._cx, cy - self._cy)
            if distance > (50 if self._baseline is None else 62):
                continue
            pixels = labels == idx
            intensity = gray[pixels].mean()
            contrast = level - intensity
            if self._baseline is None:
                # Without a before image, insist on a dense, high-contrast outline.
                if contrast < 50 or area < 120 or area < 0.35 * w * h:
                    continue
            elif night:
                # Compare local contrast so automatic IR exposure changes cancel out.
                old_contrast = self._reference_level - self._baseline[pixels].mean()
                if contrast < 36 or contrast - old_contrast < 24:
                    continue
            elif contrast < 42 or self._baseline[pixels].mean() - intensity < 30:
                continue
            region = np.s_[max(0, y - 12):y + h + 12, max(0, x - 12):x + w + 12]
            surrounding = gray[region][~pixels[region]]
            clear = (surrounding >= sand_floor).mean()
            score = contrast * min(area, 600) ** 0.5 * clear ** 2 / (1 + distance / 60)
            min_clear = 0.55 if night else (0.48 if warm[pixels].mean() > 0.8 else 0.72)
            if clear < min_clear:
                score = 0.0
            current.append((cx, cy, area, score))
            # Require the same spot in consecutive frames. Either frame can be
            # the clearer one, especially when the cat immediately starts digging.
            for px, py, prev_area, old_score in self._previous:
                # Partial occlusion shifts a large silhouette's center, but the
                # area should stay comparable when it is the same object.
                smaller = min(area, prev_area)
                if max(area, prev_area) > 2 * smaller:
                    continue
                drift = max(4, 0.3 * smaller ** 0.5) if night else 4
                if hypot(cx - px, cy - py) < drift and max(old_score, score) > self._best_score:
                    self._best_score = max(old_score, score)
                    self.best_frame = self._last_frame if old_score > score else packet.frame
                    # A useful photo can be partly occluded. Only refine the pose
                    # location when both views are clear and the sand actually changed.
                    self.best_position = None
                    if self._baseline is not None and min(score, old_score) > 400:
                        col, row = (px, py) if old_score > score else (cx, cy)
                        self.best_position = (
                            self._bout_index,
                            float((col + self._roi[1].start) / 319),
                            float((row + self._roi[0].start) / 319),
                        )
        self._previous = current
        self._last_frame = packet.frame if current else None
