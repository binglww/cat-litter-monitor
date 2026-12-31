#!/usr/bin/env python3
"""
Cat Litter Monitor — Vision Worker CLI

Supports:
  1. Live RTSP full monitoring (default, uses the saved camera or .env):
       python worker.py
  2. Mac Phase 1 pure motion-triggered clip + dataset collector:
       python worker.py --mode collector
  3. Offline video replay (fast deterministic tuning & verification):
       python worker.py --source path/to/clip.mp4 --mode full
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

# Allow running directly from project root without PYTHONPATH tweaks
ROOT = Path(__file__).resolve().parent
BACKEND_DIR = ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.config import get_settings
from app.db import Database
from app.vision.frame_source import create_frame_source
from app.vision.pipeline import MonitorPipeline


def main() -> int:
    parser = argparse.ArgumentParser(description="Cat Litter Monitor Vision Worker")
    parser.add_argument("--source", type=str, default=None, help="Override RTSP URL or local video path")
    parser.add_argument(
        "--mode",
        type=str,
        choices=["collector", "full"],
        default=None,
        help="'collector' for motion-triggered recording only; 'full' for P0+P1 pipeline",
    )
    parser.add_argument(
        "--pose-backend",
        type=str,
        choices=["yolo_cat", "onnx_pose", "ncnn_pose", "contour"],
        default=None,
        help="Override pose/detection estimator backend",
    )
    parser.add_argument("--max-seconds", type=float, default=None, help="Stop after N seconds (smoke tests)")
    parser.add_argument("--max-frames", type=int, default=None, help="Stop after N processed frames")
    parser.add_argument("--sample-fps", type=float, default=None, help="Sampling FPS for offline video replay")
    parser.add_argument("--log-level", type=str, default="INFO", help="Logging level")
    args = parser.parse_args()

    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    settings = get_settings()
    if args.source:
        settings.video_source = args.source
    if args.mode:
        settings.mode = args.mode
    if args.pose_backend:
        settings.pose_backend = args.pose_backend

    db = Database(settings.db_path)
    if not args.source:
        settings = settings.model_copy(update=db.load_monitoring(settings).model_dump())
        source_url, transport = db.resolve_video_source(settings)
    else:
        source_url, transport = args.source, settings.rtsp_transport
    if not source_url:
        parser.error("请先在「砂盆与设备」配置 RTSP 地址，或指定 --source")
    source = create_frame_source(
        source=source_url,
        rtsp_transport=transport,
        timeout_sec=settings.rtsp_timeout_sec,
        sample_fps=args.sample_fps or settings.active_fps,
    )
    pipeline = MonitorPipeline(settings=settings, db=db, source=source)

    logging.info(
        "Starting worker | mode=%s | pose=%s | live=%s",
        settings.mode,
        pipeline.pose.backend_name,
        source.is_live,
    )
    try:
        summary = pipeline.run(max_seconds=args.max_seconds, max_frames=args.max_frames)
    except KeyboardInterrupt:
        logging.info("Worker stopped by user (SIGINT)")
        return 0

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
