#!/usr/bin/env python3
"""
Generate a realistic synthetic top-down cat litter box visit MP4 video
for deterministic end-to-end verification of:
  - Layer 1 ROI motion detection & pre-roll clip collector
  - P0 8-state FSM (enter -> dig -> stationary compressed squat -> bury -> exit)
  - P1 Drop-point localization & post-exit sand surface clump verification (3x3 grid)

Usage:
  python scripts/generate_demo_video.py --output data/demo_visit.mp4 --cell R2C3
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import cv2
import numpy as np


def generate_synthetic_visit_video(
    output_path: Path,
    target_row: int = 1,
    target_col: int = 2,
    fps: int = 6,
) -> Path:
    """
    Timeline (at 6 fps, 640x480, box = [110..530] x [60..420]):
      0.0s - 4.0s  : Empty litter box (clean pre-entry baseline)
      4.0s - 7.5s  : Cat walks into box (stretched ellipse, moving toward target cell)
      7.5s - 10.5s : Digging & turning near target cell (moving + oscillating anterior paws)
      10.5s - 19.5s: Stationary compressed squat elimination (9s, compact body, rump over target cell)
      19.5s - 22.5s: Burying & walking out (leaving a visible dark clump/disturbance at target cell!)
      22.5s - 37.5s: Empty box after exit (15s > 12s EXIT_PENDING grace window + sand settling)
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    w, h = 640, 480
    bx1, by1, bx2, by2 = 110, 60, 530, 420

    rng = np.random.default_rng(42)
    # Textured beige cat litter base
    base = np.full((h, w, 3), (45, 52, 60), dtype=np.uint8)
    # Litter box outer rim
    cv2.rectangle(base, (bx1 - 14, by1 - 14), (bx2 + 14, by2 + 14), (190, 198, 205), -1)
    # Sand interior with realistic grain texture
    sand = np.full((by2 - by1, bx2 - bx1, 3), (185, 196, 204), dtype=np.int16)
    grain = rng.normal(0, 11, size=(by2 - by1, bx2 - bx1, 1)).astype(np.int16)
    sand = np.clip(sand + grain, 0, 255).astype(np.uint8)
    base[by1:by2, bx1:bx2] = sand

    # Target clump pixel position inside the requested 3x3 cell
    cell_nx = (target_col + 0.5) / 3.0
    cell_ny = (target_row + 0.5) / 3.0
    clump_x = int(bx1 + cell_nx * (bx2 - bx1))
    clump_y = int(by1 + cell_ny * (by2 - by1))

    # Post-elimination textured clump overlay
    post_base = base.copy()
    cv2.circle(post_base, (clump_x, clump_y), 20, (115, 120, 125), -1)
    clump_noise = rng.normal(0, 18, size=(44, 44, 1)).astype(np.int16)
    y0, y1 = max(by1, clump_y - 22), min(by2, clump_y + 22)
    x0, x1 = max(bx1, clump_x - 22), min(bx2, clump_x + 22)
    patch = post_base[y0:y1, x0:x1].astype(np.int16)
    post_base[y0:y1, x0:x1] = np.clip(patch + clump_noise[: y1 - y0, : x1 - x0], 0, 255).astype(np.uint8)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_path), fourcc, float(fps), (w, h))
    total_frames = int(38.0 * fps)

    for i in range(total_frames):
        t = i / float(fps)
        frame = (post_base if t >= 19.5 else base).copy()

        # Subtle sensor noise (realistic camera feed)
        noise = rng.normal(0, 1.8, size=frame.shape).astype(np.int16)
        frame = np.clip(frame.astype(np.int16) + noise, 0, 255).astype(np.uint8)

        if 4.0 <= t < 7.5:
            # Cat enters from left side and walks stretched toward target cell
            u = (t - 4.0) / 3.5
            cx = int(bx1 + 35 + u * (clump_x - bx1 - 10))
            cy = int(by1 + 90 + u * (clump_y - by1 - 90))
            # Stretched walking torso (semi-axes 68 x 24)
            cv2.ellipse(frame, (cx, cy), (68, 24), 0, 0, 360, (48, 56, 72), -1)
            cv2.circle(frame, (cx + 58, cy), 18, (40, 48, 64), -1)
        elif 7.5 <= t < 10.5:
            # Digging / turning near target cell
            u = (t - 7.5) / 3.0
            cx = int(clump_x + 15 + 14 * math.sin(u * 10.0))
            cy = int(clump_y + 10 * math.cos(u * 8.0))
            angle = int(28 * math.sin(u * 6.0))
            cv2.ellipse(frame, (cx, cy), (62, 26), angle, 0, 360, (48, 56, 72), -1)
            # Moving front paw digging patch
            px = int(cx + 56 + 10 * math.sin(i * 2.2))
            py = int(cy + 10 * math.cos(i * 2.2))
            cv2.circle(frame, (px, py), 14, (35, 42, 56), -1)
        elif 10.5 <= t < 19.5:
            # Stationary compressed squat: rump (left/tail side) directly over clump!
            # Body center shifted +24px in x so hip/tail_base sits right over (clump_x, clump_y)
            cx = clump_x + 24
            cy = clump_y
            # Compact hunched posture (semi-axes 44 x 31 -> significantly shorter than walking 68)
            cv2.ellipse(frame, (cx, cy), (44, 31), 0, 0, 360, (48, 56, 72), -1)
            cv2.circle(frame, (cx + 36, cy), 17, (40, 48, 64), -1)
        elif 19.5 <= t < 22.5:
            # Burying and walking out to the left
            u = (t - 19.5) / 3.0
            cx = int((clump_x + 20) * (1.0 - u) + (bx1 - 50) * u)
            cy = int(clump_y * (1.0 - u) + (by1 + 90) * u)
            cv2.ellipse(frame, (cx, cy), (65, 24), 10, 0, 360, (48, 56, 72), -1)

        writer.write(frame)

    writer.release()
    return output_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate synthetic top-down litter box demo video")
    parser.add_argument("--output", type=Path, default=Path("data/demo_visit.mp4"))
    parser.add_argument("--cell", type=str, default="R2C3", help="Target 3x3 cell, e.g. R1C1..R3C3")
    parser.add_argument("--fps", type=int, default=6)
    args = parser.parse_args()

    import re

    if not re.fullmatch(r"R[1-3]C[1-3]", args.cell):
        parser.error("--cell must match R1C1..R3C3 (e.g. R2C3)")
    row = int(args.cell[1]) - 1
    col = int(args.cell[3]) - 1
    out = generate_synthetic_visit_video(args.output, target_row=row, target_col=col, fps=args.fps)
    print(f"Generated synthetic demo video: {out} (target cell: {args.cell})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
