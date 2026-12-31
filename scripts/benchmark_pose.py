#!/usr/bin/env python3
"""
Phase 0 Hardware Benchmark Utility (Mac Studio & Intel N5105).
Measures mean/p95 inference latency (ms), throughput (FPS), and peak RSS (MB)
for ONNX Runtime or NCNN pose models at target input resolution (e.g. 320x320).

Usage:
  python scripts/benchmark_pose.py --backend yolo_cat --model data/models/yolo11n_cat.onnx --imgsz 640 --runs 30
  python scripts/benchmark_pose.py --backend onnx_pose --model data/models/cat_pose_320.onnx --imgsz 320 --runs 50
  python scripts/benchmark_pose.py --backend ncnn_pose --model data/models/cat_pose_ncnn_model --imgsz 320 --runs 50
"""
from __future__ import annotations

import argparse
import resource
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.vision.pose_estimator import create_pose_estimator


def get_rss_mb() -> float:
    # ru_maxrss is bytes on macOS, KiB on Linux
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return rss / (1024.0 * 1024.0)
    return rss / 1024.0


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark pose model latency and memory")
    parser.add_argument(
        "--backend",
        choices=["yolo_cat", "onnx_pose", "ncnn_pose", "contour"],
        default="yolo_cat",
    )
    parser.add_argument("--model", type=str, default="data/models/yolo11n_cat.onnx")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--runs", type=int, default=40)
    args = parser.parse_args()

    estimator = create_pose_estimator(
        backend=args.backend,
        model_path=args.model,
        imgsz=args.imgsz,
        num_threads=args.threads,
    )
    dummy_frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    dummy_mask = np.zeros((480, 640), dtype=np.uint8)
    dummy_mask[180:300, 220:380] = 255

    for _ in range(args.warmup):
        estimator.infer(dummy_frame, foreground_mask=dummy_mask)

    latencies_ms = []
    for _ in range(args.runs):
        t0 = time.perf_counter()
        estimator.infer(dummy_frame, foreground_mask=dummy_mask)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    arr = np.array(latencies_ms)
    mean_ms = float(np.mean(arr))
    p95_ms = float(np.percentile(arr, 95))
    fps = 1000.0 / max(1e-3, mean_ms)
    actual_imgsz = getattr(estimator, "imgsz", args.imgsz)
    print(f"Backend   : {estimator.backend_name}")
    print(f"Input Size: {actual_imgsz}x{actual_imgsz} | Threads: {args.threads}")
    print(f"Mean      : {mean_ms:.2f} ms ({fps:.2f} FPS)")
    print(f"P95       : {p95_ms:.2f} ms")
    print(f"Peak RSS  : {get_rss_mb():.1f} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
