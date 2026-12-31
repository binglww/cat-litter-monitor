from __future__ import annotations

import logging
import shutil
import subprocess
import uuid
from collections import deque
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from app.vision.frame_source import FramePacket

logger = logging.getLogger(__name__)


@dataclass
class FinishedClip:
    created_at: str
    ended_at: str
    duration_sec: float
    frame_count: int
    extracted_frames: int
    clip_path: str  # Stored relative to clips_dir for portable migration between macOS and Linux
    peak_motion_ratio: float


def _wall_epoch(wall_time_iso: str, fallback_ts: float) -> float:
    try:
        return datetime.fromisoformat(wall_time_iso).timestamp()
    except Exception:
        return fallback_ts


class MotionClipCollector:
    """
    Phase 1 Motion-Triggered Video Collector + Smart Dataset Frame Sampler.

    Fixes & safeguards:
    - Fixed-size memory pre-roll ring buffer (~4s before trigger)
    - Unique hex suffix on clip/sample filenames (no per-second collisions)
    - Relative clip_path persisted to SQLite (portable across macOS and Linux)
    - Automatic H.264 (`libx264` + `yuv420p` + `+faststart`) encoding via FFmpeg during capture
      so HTML5 <video> plays smoothly in Chrome/Safari/Firefox/Edge!
    - Extracts dataset frames ONLY when motion or cat is actually present (no empty-tail spam)
    """

    def __init__(
        self,
        clips_dir: Path,
        dataset_raw_dir: Path,
        preroll_seconds: float = 4.0,
        postroll_seconds: float = 8.0,
        max_clip_seconds: float = 180.0,
        nominal_fps: float = 3.0,
        auto_extract_frames: bool = True,
        sample_interval_sec: float = 1.5,
    ):
        self.clips_dir = Path(clips_dir)
        self.dataset_raw_dir = Path(dataset_raw_dir)
        self.preroll_seconds = preroll_seconds
        self.postroll_seconds = postroll_seconds
        self.max_clip_seconds = max_clip_seconds
        self.nominal_fps = max(1.0, float(nominal_fps))
        self.auto_extract_frames = auto_extract_frames
        self.sample_interval_sec = sample_interval_sec
        self._ffmpeg_bin = shutil.which("ffmpeg")

        max_preroll_frames = round(preroll_seconds * self.nominal_fps)
        # Store pre-roll frames as compressed JPEG bytes: (jpeg_bytes, packet_ts, wall_iso, wall_epoch)
        self._preroll: deque[tuple[bytes, float, str, float]] = deque(maxlen=max_preroll_frames)

        self._recording: bool = False
        self._writer: cv2.VideoWriter | subprocess.Popen | None = None
        self._clip_abs_path: Optional[Path] = None
        self._clip_rel_path: Optional[str] = None
        self._start_ts: float = 0.0
        self._start_wall: str = ""
        self._start_wall_epoch: float = 0.0
        self._last_packet: Optional[FramePacket] = None
        self._last_wall_epoch: float = -1e9
        self._last_motion_ts: float = 0.0
        self._frame_count: int = 0
        self._peak_motion: float = 0.0
        self._extracted_count: int = 0
        self._last_extract_ts: float = -1e9
        self._last_extract_thumb: Optional[np.ndarray] = None
        self._clip_uid: str = ""

    @property
    def is_recording(self) -> bool:
        return self._recording

    @property
    def active_clip_path(self) -> Optional[str]:
        return self._clip_rel_path

    def clear_preroll(self) -> None:
        self._preroll.clear()

    def _prune_stale_preroll(self, cur_wall_epoch: float) -> None:
        """Drop pre-roll frames older than max_age so sleep/RTSP gaps never splice old frames onto new clips."""
        max_age = self.preroll_seconds
        while self._preroll and abs(cur_wall_epoch - self._preroll[0][3]) > max_age:
            self._preroll.popleft()
        # Also ensure internal continuity within remaining pre-roll frames
        if len(self._preroll) >= 2:
            cleaned: list[tuple[bytes, float, str, float]] = []
            prev_ep = cur_wall_epoch
            for item in reversed(self._preroll):
                if abs(prev_ep - item[3]) > 6.0:
                    break
                cleaned.append(item)
                prev_ep = item[3]
            cleaned.reverse()
            self._preroll.clear()
            self._preroll.extend(cleaned)

    def _start_recording(self, packet: FramePacket, motion_ratio: float) -> None:
        cur_epoch = _wall_epoch(packet.wall_time_iso, packet.timestamp)
        self._prune_stale_preroll(cur_epoch)

        h, w = packet.frame.shape[:2]
        day_str = packet.wall_time_iso[:10]
        ts_tag = datetime.fromisoformat(packet.wall_time_iso).strftime("%Y%m%d_%H%M%S")
        uid = uuid.uuid4().hex[:6]
        day_dir = self.clips_dir / day_str
        day_dir.mkdir(parents=True, exist_ok=True)
        rel_path = f"{day_str}/clip_{ts_tag}_{uid}.mp4"
        abs_path = self.clips_dir / rel_path

        if self._ffmpeg_bin:
            self._writer = subprocess.Popen(
                [
                    self._ffmpeg_bin, "-nostdin", "-y", "-loglevel", "error",
                    "-f", "rawvideo", "-pix_fmt", "bgr24", "-s:v", f"{w}x{h}",
                    "-framerate", str(self.nominal_fps), "-i", "pipe:0",
                    "-an", "-filter_threads", "1", "-c:v", "libx264", "-threads", "2",
                    "-preset", "ultrafast", "-tune", "zerolatency", "-crf", "26",
                    "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(abs_path),
                ],
                stdin=subprocess.PIPE,
            )
        else:
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(str(abs_path), fourcc, self.nominal_fps, (w, h))
            if not writer.isOpened():
                return
            self._writer = writer

        self._clip_abs_path = abs_path
        self._clip_rel_path = rel_path
        self._clip_uid = uid
        self._recording = True
        self._start_ts = self._preroll[0][1] if self._preroll else packet.timestamp
        self._start_wall = self._preroll[0][2] if self._preroll else packet.wall_time_iso
        self._start_wall_epoch = self._preroll[0][3] if self._preroll else cur_epoch
        self._last_packet = packet
        self._last_wall_epoch = cur_epoch
        self._last_motion_ts = packet.timestamp
        self._frame_count = 0
        self._peak_motion = motion_ratio
        self._extracted_count = 0
        self._last_extract_ts = -1e9
        self._last_extract_thumb = None

        for jpg_bytes, _, _, _ in self._preroll:
            arr = np.frombuffer(jpg_bytes, dtype=np.uint8)
            decoded = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if decoded is not None:
                if decoded.shape[1] != w or decoded.shape[0] != h:
                    decoded = cv2.resize(decoded, (w, h))
                if not self._write_frame(decoded):
                    break
        self._preroll.clear()

    def _maybe_extract_dataset_frame(self, packet: FramePacket) -> None:
        if not self.auto_extract_frames:
            return
        if packet.timestamp - self._last_extract_ts < self.sample_interval_sec:
            return

        thumb = cv2.resize(cv2.cvtColor(packet.frame, cv2.COLOR_BGR2GRAY), (64, 48))
        if self._last_extract_thumb is not None:
            mad = float(np.mean(cv2.absdiff(thumb, self._last_extract_thumb)))
            if mad < 2.2:
                return

        day_dir = self.dataset_raw_dir / packet.wall_time_iso[:10]
        day_dir.mkdir(parents=True, exist_ok=True)
        ts_tag = datetime.fromisoformat(packet.wall_time_iso).strftime("%Y%m%d_%H%M%S")
        out_path = day_dir / f"sample_{ts_tag}_{self._clip_uid}_{self._extracted_count:03d}.jpg"
        cv2.imwrite(str(out_path), packet.frame, [cv2.IMWRITE_JPEG_QUALITY, 90])

        self._extracted_count += 1
        self._last_extract_ts = packet.timestamp
        self._last_extract_thumb = thumb

    def _write_frame(self, frame: np.ndarray) -> bool:
        writer = self._writer
        assert writer is not None
        if isinstance(writer, subprocess.Popen):
            assert writer.stdin is not None
            try:
                writer.stdin.write(memoryview(np.ascontiguousarray(frame)))
            except BrokenPipeError:
                self._close_writer()
                return False
        else:
            writer.write(frame)
        self._frame_count += 1
        return True

    def _close_writer(self) -> Optional[str]:
        writer, self._writer = self._writer, None
        rel_path, self._clip_rel_path = self._clip_rel_path, None
        abs_path, self._clip_abs_path = self._clip_abs_path, None
        self._recording = False
        self._last_packet = None
        self._last_extract_thumb = None
        if isinstance(writer, subprocess.Popen):
            assert writer.stdin is not None and abs_path is not None
            try:
                writer.stdin.close()
            except BrokenPipeError:
                logger.warning("FFmpeg closed its input early for %s", rel_path)
            if writer.wait() != 0:
                logger.error("FFmpeg failed to encode %s (exit %s)", rel_path, writer.returncode)
                abs_path.unlink(missing_ok=True)
                return None
        elif writer is not None:
            writer.release()
        return rel_path

    def _finalize(self, end_packet: FramePacket) -> Optional[FinishedClip]:
        rel_path = self._close_writer()
        if rel_path is None:
            return None

        end_epoch = _wall_epoch(end_packet.wall_time_iso, end_packet.timestamp)
        mono_dur = max(0.0, end_packet.timestamp - self._start_ts)
        wall_dur = max(0.0, end_epoch - self._start_wall_epoch) if self._start_wall_epoch > 0 else mono_dur
        duration = max(mono_dur, wall_dur)
        return FinishedClip(
            created_at=self._start_wall,
            ended_at=end_packet.wall_time_iso,
            duration_sec=round(duration, 2),
            frame_count=self._frame_count,
            extracted_frames=self._extracted_count,
            clip_path=rel_path,
            peak_motion_ratio=round(self._peak_motion, 5),
        )

    def update(
        self,
        packet: FramePacket,
        motion_triggered: bool,
        motion_ratio: float,
        cat_present: bool = False,
        force_keep_alive: bool = False,
    ) -> Optional[FinishedClip]:
        cur_epoch = _wall_epoch(packet.wall_time_iso, packet.timestamp)
        has_subject = motion_triggered or cat_present
        active_signal = has_subject or force_keep_alive

        # If an active clip encounters a large wall-clock discontinuity (system sleep / RTSP outage),
        # finalize the previous segment at its last contiguous frame instead of splicing across the gap.
        gap_cut_clip: Optional[FinishedClip] = None
        if (
            self._recording
            and self._last_packet is not None
            and self._last_wall_epoch > 0
            and abs(cur_epoch - self._last_wall_epoch) > max(15.0, self.postroll_seconds + 6.0)
        ):
            logger.warning(
                "Finalizing active clip across %.1fs stream/sleep gap before processing new frame",
                cur_epoch - self._last_wall_epoch,
            )
            gap_cut_clip = self._finalize(self._last_packet)

        if not self._recording:
            if active_signal:
                self._start_recording(packet, motion_ratio)
                if self._recording and self._write_frame(packet.frame) and has_subject:
                    self._maybe_extract_dataset_frame(packet)
            elif self._preroll.maxlen:
                self._prune_stale_preroll(cur_epoch)
                ok_enc, buf = cv2.imencode(".jpg", packet.frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
                if ok_enc:
                    self._preroll.append((buf.tobytes(), packet.timestamp, packet.wall_time_iso, cur_epoch))
            return gap_cut_clip

        if packet.frame.shape != self._last_packet.frame.shape:
            # Rawvideo has no per-frame headers. Never mix resolutions on one pipe.
            return self._finalize(self._last_packet)
        if not self._write_frame(packet.frame):
            return gap_cut_clip
        self._last_packet = packet
        self._last_wall_epoch = cur_epoch
        self._peak_motion = max(self._peak_motion, motion_ratio)

        # Only bump last_motion_ts and sample dataset frames when real motion or cat is present
        if has_subject:
            self._last_motion_ts = packet.timestamp
            self._maybe_extract_dataset_frame(packet)

        elapsed = max(packet.timestamp - self._start_ts, cur_epoch - self._start_wall_epoch)
        quiet_for = packet.timestamp - self._last_motion_ts
        if elapsed >= self.max_clip_seconds or (not force_keep_alive and quiet_for >= self.postroll_seconds):
            return self._finalize(packet)
        return gap_cut_clip

    def flush(self, last_packet: Optional[FramePacket]) -> Optional[FinishedClip]:
        if self._recording and last_packet is not None:
            return self._finalize(last_packet)
        self._close_writer()
        return None
