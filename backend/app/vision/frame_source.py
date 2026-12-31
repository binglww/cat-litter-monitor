from __future__ import annotations

import abc
import logging
import os
import threading
import time
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

logger = logging.getLogger(__name__)
_FFMPEG_ENV_LOCK = threading.Lock()


@dataclass
class FramePacket:
    """Decoders publish a new array per frame. Consumers must copy before drawing."""

    frame: np.ndarray
    timestamp: float          # Monotonic or video-relative seconds
    wall_time_iso: str        # ISO-8601 local timestamp
    frame_index: int


class FrameSource(abc.ABC):
    """Protocol-agnostic video input abstraction (RTSP, local video replay, USB camera)."""

    is_live: bool = False

    @abc.abstractmethod
    def open(self) -> bool:
        ...

    @abc.abstractmethod
    def read(self, timeout_sec: float = 5.0) -> Optional[FramePacket]:
        ...

    @abc.abstractmethod
    def close(self) -> None:
        ...

    @property
    @abc.abstractmethod
    def measured_fps(self) -> float:
        ...


class RTSPFrameSource(FrameSource):
    """
    Low-latency RTSP reader with dedicated drain thread + exponential-backoff reconnect watchdog.
    - Uses FFmpeg `timeout` (FFmpeg 5+ compatible, replaces deprecated `stimeout`)
    - Sliding-window FPS calculation (immune to bursty TCP packet EMA spikes)
    """

    is_live = True

    def __init__(self, url: str, transport: str = "tcp", timeout_sec: float = 5.0):
        self.url = url
        self.transport = transport
        self.timeout_sec = timeout_sec

        self._stop_event = threading.Event()
        self._lock = threading.Lock()
        self._thread: Optional[threading.Thread] = None
        self._latest_frame: Optional[np.ndarray] = None
        self._latest_ts: float = 0.0
        self._latest_idx: int = 0
        self._last_delivered_idx: int = 0
        self._connected: bool = False
        self._reconnect_count: int = 0
        self._last_error: Optional[str] = None
        self._fps_timestamps: deque[float] = deque(maxlen=120)

    @property
    def connected(self) -> bool:
        return self._connected

    @property
    def reconnect_count(self) -> int:
        return self._reconnect_count

    @property
    def last_error(self) -> Optional[str]:
        return self._last_error

    @property
    def measured_fps(self) -> float:
        now = time.monotonic()
        with self._lock:
            while self._fps_timestamps and (now - self._fps_timestamps[0]) > 4.0:
                self._fps_timestamps.popleft()
            n = len(self._fps_timestamps)
            if n < 2:
                return 0.0
            span = max(0.5, self._fps_timestamps[-1] - self._fps_timestamps[0])
            return round((n - 1) / span, 2)

    def _open_capture(self) -> Optional[cv2.VideoCapture]:
        timeout_us = int(self.timeout_sec * 1_000_000)
        opts = f"rtsp_transport;{self.transport}|timeout;{timeout_us}"
        with _FFMPEG_ENV_LOCK:
            os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = opts
            cap = cv2.VideoCapture(self.url, cv2.CAP_FFMPEG)
        if not cap.isOpened():
            cap.release()
            return None
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap

    def _grab_loop(self) -> None:
        backoff = 1.0
        max_backoff = 8.0
        cap: Optional[cv2.VideoCapture] = None
        last_wall_ts = time.time()

        while not self._stop_event.is_set():
            now_wall = time.time()
            if now_wall - last_wall_ts > max(15.0, self.timeout_sec * 3.0):
                # System resumed from sleep -> discard dead socket & stale buffered frame immediately
                logger.warning("System sleep/wake jump detected in RTSP grabber; forcing immediate reconnect")
                if cap is not None:
                    cap.release()
                    cap = None
                with self._lock:
                    self._latest_frame = None
                backoff = 1.0
            last_wall_ts = now_wall

            if cap is None or not cap.isOpened():
                self._connected = False
                cap = self._open_capture()
                last_wall_ts = time.time()
                if cap is None:
                    self._last_error = "Failed to open RTSP stream"
                    self._reconnect_count += 1
                    logger.warning("RTSP open failed; retrying in %.1fs", backoff)
                    self._stop_event.wait(backoff)
                    backoff = min(max_backoff, backoff * 1.6)
                    continue
                self._connected = True
                self._last_error = None
                backoff = 1.0
                logger.info("RTSP stream connected")

            ok, frame = cap.read()
            now = time.monotonic()
            last_wall_ts = time.time()
            if not ok or frame is None:
                self._connected = False
                self._last_error = "Frame read timeout or stream EOF"
                self._reconnect_count += 1
                logger.warning("RTSP read failed; reconnecting in %.1fs", backoff)
                cap.release()
                cap = None
                self._stop_event.wait(backoff)
                backoff = min(max_backoff, backoff * 1.6)
                continue

            with self._lock:
                self._latest_frame = frame
                self._latest_ts = now
                self._latest_idx += 1
                self._fps_timestamps.append(now)

        if cap is not None:
            cap.release()
        self._connected = False

    def open(self) -> bool:
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._grab_loop, name="rtsp-grabber", daemon=True)
        self._thread.start()
        deadline = time.monotonic() + self.timeout_sec
        while time.monotonic() < deadline:
            with self._lock:
                if self._latest_frame is not None:
                    return True
            time.sleep(0.05)
        return False

    def read(self, timeout_sec: float = 5.0) -> Optional[FramePacket]:
        deadline = time.monotonic() + timeout_sec
        while time.monotonic() < deadline:
            with self._lock:
                if self._latest_frame is not None and self._latest_idx > self._last_delivered_idx:
                    frame = self._latest_frame
                    ts = self._latest_ts
                    idx = self._latest_idx
                    self._last_delivered_idx = idx
                    return FramePacket(
                        frame=frame,
                        timestamp=ts,
                        wall_time_iso=datetime.now().astimezone().isoformat(timespec="seconds"),
                        frame_index=idx,
                    )
            time.sleep(0.02)
        return None

    def close(self) -> None:
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=3.0)
        self._connected = False


class VideoFileFrameSource(FrameSource):
    """
    Deterministic offline video file source for Phase 2 algorithm tuning,
    CI regression testing, and replaying collected RTSP clips without waiting for the cat.
    """

    is_live = False

    def __init__(
        self,
        video_path: str | Path,
        sample_fps: float = 3.0,
        base_wall_time: Optional[datetime] = None,
    ):
        self.video_path = Path(video_path)
        self.sample_fps = max(0.5, float(sample_fps))
        self.base_wall_time = base_wall_time or datetime.now().astimezone()
        self._cap: Optional[cv2.VideoCapture] = None
        self._native_fps: float = 15.0
        self._step: int = 1
        self._raw_idx: int = 0
        self._emitted_idx: int = 0

    @property
    def measured_fps(self) -> float:
        return round(min(self._native_fps, self.sample_fps), 2)

    def open(self) -> bool:
        if not self.video_path.exists():
            return False
        self._cap = cv2.VideoCapture(str(self.video_path))
        if not self._cap.isOpened():
            return False
        fps = self._cap.get(cv2.CAP_PROP_FPS)
        self._native_fps = fps if fps and fps > 0.1 else 15.0
        self._step = max(1, int(round(self._native_fps / self.sample_fps)))
        self._raw_idx = 0
        self._emitted_idx = 0
        return True

    def read(self, timeout_sec: float = 5.0) -> Optional[FramePacket]:
        if self._cap is None or not self._cap.isOpened():
            return None
        while True:
            ok, frame = self._cap.read()
            if not ok or frame is None:
                return None
            idx = self._raw_idx
            self._raw_idx += 1
            if idx % self._step != 0:
                continue
            ts = idx / self._native_fps
            wall_iso = (self.base_wall_time + timedelta(seconds=ts)).isoformat(timespec="seconds")
            self._emitted_idx += 1
            return FramePacket(
                frame=frame,
                timestamp=ts,
                wall_time_iso=wall_iso,
                frame_index=self._emitted_idx,
            )

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None


def create_frame_source(
    source: str,
    rtsp_transport: str = "tcp",
    timeout_sec: float = 5.0,
    sample_fps: float = 3.0,
) -> FrameSource:
    if not source or source.startswith(("rtsp://", "rtmp://", "http://", "https://")):
        return RTSPFrameSource(url=source, transport=rtsp_transport, timeout_sec=timeout_sec)
    return VideoFileFrameSource(video_path=source, sample_fps=sample_fps)
