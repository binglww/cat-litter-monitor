#!/usr/bin/env python3
"""
Deduplicate raw collected frames and auto pre-label cat bbox + 6 dorsal midline keypoints.

Outputs:
  - data/annotations/manifest.json  (consumed by Web UI /api/annotations)
  - data/labels_yolo/<stem>.txt     (YOLO11n-pose format for negative/verified items)

Safe to re-run incrementally: preserves any item already marked `verified` or `skipped` by the user.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sqlite3
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "backend"))

from app.config import Settings, get_settings
from app.schemas import KEYPOINT_NAMES
from app.vision.calibration import LitterBoxCalibrator
from app.vision.pose_estimator import OnnxYoloPoseEstimator, YoloCatHybridPoseEstimator

SAMPLE_RE = re.compile(r"sample_(\d{8})_(\d{6})_([0-9a-fA-F]+)_(\d+)\.jpg$")


def write_yolo_pose_label(
    label_path: Path,
    status: str,
    bbox: Optional[list[float]],
    keypoints: Optional[list[list[float]]],
    width: int,
    height: int,
) -> None:
    label_path.parent.mkdir(parents=True, exist_ok=True)
    if status == "negative":
        label_path.write_text("", encoding="utf-8")
        return
    if status != "verified" or not bbox or not keypoints or len(keypoints) != len(KEYPOINT_NAMES):
        if label_path.exists():
            label_path.unlink()
        return

    w = max(1.0, float(width))
    h = max(1.0, float(height))
    x1, y1, x2, y2 = [float(v) for v in bbox]
    x1, x2 = sorted((max(0.0, min(w, x1)), max(0.0, min(w, x2))))
    y1, y2 = sorted((max(0.0, min(h, y1)), max(0.0, min(h, y2))))
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)
    cx = (x1 + x2) * 0.5 / w
    cy = (y1 + y2) * 0.5 / h

    parts = [f"0 {cx:.6f} {cy:.6f} {bw / w:.6f} {bh / h:.6f}"]
    for kp in keypoints:
        kx, ky, kv = float(kp[0]), float(kp[1]), int(round(kp[2]))
        if kv <= 0:
            parts.append("0.000000 0.000000 0")
        else:
            nx = max(0.0, min(1.0, kx / w))
            ny = max(0.0, min(1.0, ky / h))
            parts.append(f"{nx:.6f} {ny:.6f} {min(2, max(1, kv))}")
    label_path.write_text(" ".join(parts) + "\n", encoding="utf-8")


def _load_clip_metadata(db_path: Path) -> tuple[dict[str, dict[str, Any]], Optional[dict[str, Any]]]:
    clip_meta: dict[str, dict[str, Any]] = {}
    cal_row: Optional[dict[str, Any]] = None
    if not db_path.exists():
        return clip_meta, cal_row
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        for row in conn.execute(
            """
            SELECT m.id, m.clip_path, m.event_id, e.snapshot_before, e.status AS event_status
            FROM motion_clips m
            LEFT JOIN elimination_events e ON m.event_id = e.event_id
            """
        ):
            cp = str(row["clip_path"] or "")
            m = re.search(r"clip_\d{8}_\d{6}_([0-9a-fA-F]+)\.mp4$", cp)
            if m:
                clip_meta[m.group(1)] = dict(row)
        c = conn.execute("SELECT * FROM calibration_config WHERE id = 1").fetchone()
        if c:
            cal_row = {
                "box_corners": json.loads(c["box_corners_json"]),
                "frame_width": int(c["frame_width"]),
                "frame_height": int(c["frame_height"]),
                "drop_lambda": float(c["drop_lambda"]),
                "parallax_kappa": float(c["parallax_kappa"]),
            }
    finally:
        conn.close()
    return clip_meta, cal_row


def _roi_thumb(frame: np.ndarray, roi_rect: Optional[tuple[int, int, int, int]]) -> np.ndarray:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    if roi_rect is not None:
        rx1, ry1, rx2, ry2 = roi_rect
        crop = gray[max(0, ry1) : min(gray.shape[0], ry2), max(0, rx1) : min(gray.shape[1], rx2)]
        if crop.size > 0:
            gray = crop
    return cv2.resize(gray, (64, 48), interpolation=cv2.INTER_AREA).astype(np.float32)


def _foreground_mask_from_bg(
    frame: np.ndarray,
    bg_gray: Optional[np.ndarray],
    roi_mask: Optional[np.ndarray],
) -> Optional[np.ndarray]:
    if bg_gray is None:
        return None
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    if gray.shape != bg_gray.shape:
        return None
    diff = cv2.absdiff(cv2.GaussianBlur(gray, (5, 5), 0), cv2.GaussianBlur(bg_gray, (5, 5), 0))
    _, mask = cv2.threshold(diff, 22, 255, cv2.THRESH_BINARY)
    if roi_mask is not None and roi_mask.shape == mask.shape:
        # Dilate ROI slightly so tail/head near rim stay inside mask
        expanded = cv2.dilate(roi_mask, np.ones((25, 25), np.uint8), iterations=1)
        mask = cv2.bitwise_and(mask, expanded)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    return mask


def build_prelabels(
    settings: Settings,
    mad_threshold: float = 5.0,
    max_per_clip: int = 45,
    preserve_existing: bool = True,
) -> dict[str, Any]:
    raw_dir = settings.dataset_raw_dir
    ann_dir = settings.annotations_dir
    labels_dir = settings.labels_yolo_dir
    manifest_path = ann_dir / "manifest.json"

    existing_by_rel: dict[str, dict[str, Any]] = {}
    existing_clips: set[str] = set()
    if preserve_existing and manifest_path.exists():
        try:
            old = json.loads(manifest_path.read_text(encoding="utf-8"))
            for item in old.get("items", []):
                if item.get("status") in ("verified", "skipped", "negative"):
                    existing_by_rel[item["rel_path"]] = item
                    if item.get("clip_hex"):
                        existing_clips.add(item["clip_hex"])
        except Exception:
            pass

    clip_meta, cal_row = _load_clip_metadata(settings.db_path)

    calibrator: Optional[LitterBoxCalibrator] = None
    roi_mask: Optional[np.ndarray] = None
    roi_rect: Optional[tuple[int, int, int, int]] = None
    if cal_row is not None:
        calibrator = LitterBoxCalibrator(
            box_corners=cal_row["box_corners"],
            frame_width=cal_row["frame_width"],
            frame_height=cal_row["frame_height"],
            drop_lambda=cal_row["drop_lambda"],
            parallax_kappa=cal_row["parallax_kappa"],
        )
        shape = (cal_row["frame_height"], cal_row["frame_width"])
        roi_mask = calibrator.roi_mask(shape, expand_ratio=0.18)
        roi_rect = calibrator.roi_bounding_rect(shape, expand_ratio=0.22)

    use_pose_model = settings.pose_backend == "onnx_pose" and Path(settings.resolved_model_path).exists()
    if use_pose_model:
        estimator = OnnxYoloPoseEstimator(
            model_path=settings.resolved_model_path,
            imgsz=settings.model_imgsz,
            conf_thres=0.35,
            num_threads=settings.num_threads,
        )
    else:
        estimator = YoloCatHybridPoseEstimator(
            model_path=settings.resolved_model_path,
            imgsz=settings.model_imgsz,
            conf_thres=0.22,
            num_threads=settings.num_threads,
        )

    all_jpgs = sorted(raw_dir.rglob("*.jpg"))
    by_clip: dict[str, list[Path]] = defaultdict(list)
    for p in all_jpgs:
        m = SAMPLE_RE.search(p.name)
        key = m.group(3) if m else "misc"
        by_clip[key].append(p)

    items: list[dict[str, Any]] = []
    stats = {"total_scanned": len(all_jpgs), "selected": 0, "prelabeled_cat": 0, "prelabeled_neg": 0, "preserved": 0}

    for clip_hex, paths in sorted(by_clip.items(), key=lambda kv: kv[1][0].name):
        # If this clip was already processed and preserved, keep ONLY its preserved items (no re-sampling!)
        if preserve_existing and clip_hex in existing_clips:
            for p in paths:
                rel = str(p.relative_to(raw_dir))
                if rel in existing_by_rel:
                    items.append(existing_by_rel[rel])
                    stats["preserved"] += 1
                    stats["selected"] += 1
            continue

        meta = clip_meta.get(clip_hex, {})
        is_known_neg_clip = bool(meta) and (meta.get("event_id") is None)

        # Load clean empty-box background if event has snapshot_before
        bg_gray: Optional[np.ndarray] = None
        snap_before = meta.get("snapshot_before")
        if snap_before:
            snap_p = settings.snapshots_dir / snap_before
            if snap_p.exists():
                bg_img = cv2.imread(str(snap_p), cv2.IMREAD_GRAYSCALE)
                if bg_img is not None:
                    bg_gray = bg_img

        # Diversity filter within each clip
        selected_paths: list[Path] = []
        last_thumb: Optional[np.ndarray] = None
        for idx, p in enumerate(paths):
            rel = str(p.relative_to(raw_dir))
            if rel in existing_by_rel:
                selected_paths.append(p)
                continue
            if is_known_neg_clip:
                img = cv2.imread(str(p))
                if img is None:
                    continue
                thumb = _roi_thumb(img, roi_rect)
                if last_thumb is None or float(np.mean(np.abs(thumb - last_thumb))) >= mad_threshold * 1.4:
                    selected_paths.append(p)
                    last_thumb = thumb
                continue
            img = cv2.imread(str(p))
            if img is None:
                continue
            thumb = _roi_thumb(img, roi_rect)
            if last_thumb is None or idx == len(paths) - 1:
                selected_paths.append(p)
                last_thumb = thumb
            else:
                mad = float(np.mean(np.abs(thumb - last_thumb)))
                if mad >= mad_threshold:
                    selected_paths.append(p)
                    last_thumb = thumb

        # Uniformly subsample if a very long clip still has too many frames
        cap = 6 if is_known_neg_clip else max_per_clip
        if len(selected_paths) > cap:
            keep_indices = set(np.linspace(0, len(selected_paths) - 1, cap).round().astype(int).tolist())
            selected_paths = [
                p for i, p in enumerate(selected_paths)
                if i in keep_indices or str(p.relative_to(raw_dir)) in existing_by_rel
            ]

        estimator.reset()
        last_bbox: Optional[tuple[float, float, float, float]] = None

        for p in selected_paths:
            rel = str(p.relative_to(raw_dir))
            item_id = hashlib.sha1(rel.encode("utf-8")).hexdigest()[:12]

            if rel in existing_by_rel:
                preserved = existing_by_rel[rel]
                items.append(preserved)
                stats["preserved"] += 1
                stats["selected"] += 1
                continue

            frame = cv2.imread(str(p))
            if frame is None:
                continue
            fh, fw = frame.shape[:2]

            if is_known_neg_clip:
                item = {
                    "id": item_id,
                    "rel_path": rel,
                    "filename": p.name,
                    "clip_hex": clip_hex,
                    "event_id": None,
                    "width": fw,
                    "height": fh,
                    "status": "negative",
                    "source": "auto_negative_clip",
                    "det_conf": 0.0,
                    "bbox": None,
                    "keypoints": None,
                }
                write_yolo_pose_label(labels_dir / f"{p.stem}.txt", "negative", None, None, fw, fh)
                items.append(item)
                stats["prelabeled_neg"] += 1
                stats["selected"] += 1
                continue

            fg_mask = _foreground_mask_from_bg(frame, bg_gray, roi_mask)
            obs = estimator.infer(frame, foreground_mask=fg_mask, roi_rect=roi_rect)
            source = "onnx_pose_v0" if use_pose_model else "yolo_cat"
            if obs is None and not use_pose_model and last_bbox is not None and fg_mask is not None:
                obs = estimator.infer_continuity_from_mask(
                    foreground_mask=fg_mask,
                    last_bbox=last_bbox,
                    roi_rect=roi_rect,
                )
                if obs is not None:
                    source = "continuity_mask"

            if obs is not None:
                last_bbox = obs.bbox
                bbox = [round(float(v), 1) for v in obs.bbox]
                kpts = []
                for k in KEYPOINT_NAMES:
                    kx, ky, kc = obs.keypoints[k]
                    if use_pose_model:
                        vis = 2 if kc >= 0.45 else (1 if kc >= 0.25 else 0)
                        kpts.append([round(float(kx), 1) if vis > 0 else 0.0, round(float(ky), 1) if vis > 0 else 0.0, vis])
                    else:
                        kpts.append([round(float(kx), 1), round(float(ky), 1), 2])
                item = {
                    "id": item_id,
                    "rel_path": rel,
                    "filename": p.name,
                    "clip_hex": clip_hex,
                    "event_id": meta.get("event_id"),
                    "width": fw,
                    "height": fh,
                    "status": "prelabeled",
                    "source": source,
                    "det_conf": round(float(obs.det_conf), 3),
                    "bbox": bbox,
                    "keypoints": kpts,
                }
                stats["prelabeled_cat"] += 1
            else:
                # No cat detected -> default center box/keypoints for quick manual check or mark negative
                item = {
                    "id": item_id,
                    "rel_path": rel,
                    "filename": p.name,
                    "clip_hex": clip_hex,
                    "event_id": meta.get("event_id"),
                    "width": fw,
                    "height": fh,
                    "status": "prelabeled",
                    "source": "no_det",
                    "det_conf": 0.0,
                    "bbox": None,
                    "keypoints": None,
                }
                stats["prelabeled_cat"] += 1

            items.append(item)
            stats["selected"] += 1

    manifest = {
        "version": 1,
        "updated_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        "keypoint_names": list(KEYPOINT_NAMES),
        "stats": stats,
        "items": items,
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description="Deduplicate and auto pre-label cat litter frames")
    parser.add_argument("--mad", type=float, default=5.0, help="Min ROI grayscale MAD between selected frames")
    parser.add_argument("--max-per-clip", type=int, default=45, help="Max selected frames per cat clip")
    parser.add_argument("--force", action="store_true", help="Re-generate all items (ignore preserved status)")
    args = parser.parse_args()

    settings = get_settings()
    manifest = build_prelabels(
        settings=settings,
        mad_threshold=args.mad,
        max_per_clip=args.max_per_clip,
        preserve_existing=not args.force,
    )
    print(json.dumps(manifest["stats"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
