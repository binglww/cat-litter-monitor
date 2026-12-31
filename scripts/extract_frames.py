#!/usr/bin/env python3
"""
Extract deduplicated diverse frames from collected motion MP4 clips for Phase 1 YOLO-Pose labeling.

Usage:
  python scripts/extract_frames.py --input data/clips --output data/dataset_raw/export --interval 1.5
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np


def extract_from_video(
    video_path: Path, output_dir: Path, interval_sec: float = 1.5, min_mad: float = 2.5
) -> int:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return 0

    fps = cap.get(cv2.CAP_PROP_FPS)
    fps = fps if fps and fps > 0.1 else 3.0
    step = max(1, int(round(fps * interval_sec)))

    saved = 0
    idx = 0
    last_thumb: np.ndarray | None = None
    stem = video_path.stem

    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            break
        if idx % step == 0:
            thumb = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (64, 48))
            if last_thumb is None or float(np.mean(cv2.absdiff(thumb, last_thumb))) >= min_mad:
                out_file = output_dir / f"{stem}_f{idx:05d}.jpg"
                cv2.imwrite(str(out_file), frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
                last_thumb = thumb
                saved += 1
        idx += 1

    cap.release()
    return saved


def main() -> int:
    parser = argparse.ArgumentParser(description="Deduplicated frame extractor for dataset labeling")
    parser.add_argument("--input", type=Path, required=True, help="Clip file or directory of .mp4 clips")
    parser.add_argument("--output", type=Path, required=True, help="Output directory for JPEG frames")
    parser.add_argument("--interval", type=float, default=1.5, help="Minimum sampling interval (seconds)")
    parser.add_argument("--min-mad", type=float, default=2.5, help="Min grayscale mean abs diff for dedup")
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    videos = [args.input] if args.input.is_file() else sorted(args.input.rglob("*.mp4"))
    total = 0
    for v in videos:
        n = extract_from_video(v, args.output, interval_sec=args.interval, min_mad=args.min_mad)
        print(f"{v.name}: extracted {n} frames")
        total += n
    print(f"Done. Total extracted frames: {total} -> {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
