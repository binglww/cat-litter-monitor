from __future__ import annotations

import json
import os
import random
import shutil
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal, Optional

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from app.schemas import KEYPOINT_NAMES

router = APIRouter(prefix="/api/annotations", tags=["annotations"])

_MANIFEST_LOCK = threading.Lock()


class AnnotationUpdateRequest(BaseModel):
    status: Literal["verified", "negative", "skipped", "prelabeled"]
    bbox: Optional[list[float]] = Field(default=None, min_length=4, max_length=4)
    keypoints: Optional[list[list[float]]] = Field(default=None, min_length=6, max_length=6)


def _manifest_path(request: Request) -> Path:
    return request.app.state.settings.annotations_dir / "manifest.json"


def _load_manifest(path: Path) -> dict:
    if not path.exists():
        return {
            "version": 1,
            "updated_at": None,
            "keypoint_names": list(KEYPOINT_NAMES),
            "items": [],
        }
    return json.loads(path.read_text(encoding="utf-8"))


def _save_manifest_atomic(path: Path, data: dict) -> None:
    data["updated_at"] = datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _compute_counts(items: list[dict]) -> dict[str, int]:
    verified = sum(1 for x in items if x.get("status") == "verified")
    prelabeled = sum(1 for x in items if x.get("status") == "prelabeled")
    negative = sum(1 for x in items if x.get("status") == "negative")
    skipped = sum(1 for x in items if x.get("status") == "skipped")
    return {
        "total": len(items),
        "verified": verified,
        "prelabeled": prelabeled,
        "negative": negative,
        "skipped": skipped,
        "ready_for_train": verified + negative,
    }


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


@router.get("")
def list_annotations(request: Request):
    mpath = _manifest_path(request)
    with _MANIFEST_LOCK:
        manifest = _load_manifest(mpath)
    items = manifest.get("items", [])
    return {
        "updated_at": manifest.get("updated_at"),
        "keypoint_names": manifest.get("keypoint_names", list(KEYPOINT_NAMES)),
        "counts": _compute_counts(items),
        "items": items,
    }


@router.get("/image/{item_id}")
def get_annotation_image(item_id: str, request: Request):
    mpath = _manifest_path(request)
    with _MANIFEST_LOCK:
        manifest = _load_manifest(mpath)
    target = next((x for x in manifest.get("items", []) if x.get("id") == item_id), None)
    if target is None:
        raise HTTPException(status_code=404, detail="Annotation item not found")

    raw_root = request.app.state.settings.dataset_raw_dir.resolve()
    img_path = (raw_root / target["rel_path"]).resolve()
    try:
        img_path.relative_to(raw_root)
    except ValueError:
        raise HTTPException(status_code=403, detail="Image path outside dataset_raw directory")
    if not img_path.exists():
        raise HTTPException(status_code=404, detail="Image file missing on disk")
    return FileResponse(str(img_path), media_type="image/jpeg", headers={"Cache-Control": "public, max-age=3600"})


@router.put("/{item_id}")
def update_annotation(item_id: str, payload: AnnotationUpdateRequest, request: Request):
    settings = request.app.state.settings
    mpath = _manifest_path(request)

    with _MANIFEST_LOCK:
        manifest = _load_manifest(mpath)
        items = manifest.get("items", [])
        target = next((x for x in items if x.get("id") == item_id), None)
        if target is None:
            raise HTTPException(status_code=404, detail="Annotation item not found")

        fw = int(target.get("width", 640))
        fh = int(target.get("height", 480))

        if payload.status == "verified":
            if not payload.bbox or not payload.keypoints:
                raise HTTPException(status_code=400, detail="Verified annotation requires bbox and 6 keypoints")
            x1, y1, x2, y2 = [float(v) for v in payload.bbox]
            x1, x2 = sorted((max(0.0, min(float(fw), x1)), max(0.0, min(float(fw), x2))))
            y1, y2 = sorted((max(0.0, min(float(fh), y1)), max(0.0, min(float(fh), y2))))
            if x2 - x1 < 8 or y2 - y1 < 8:
                raise HTTPException(status_code=400, detail="Bounding box too small")
            cleaned_kpts: list[list[float]] = []
            for kp in payload.keypoints:
                if len(kp) < 3:
                    raise HTTPException(status_code=400, detail="Each keypoint must be [x, y, vis]")
                kx = round(max(0.0, min(float(fw), float(kp[0]))), 1)
                ky = round(max(0.0, min(float(fh), float(kp[1]))), 1)
                kv = int(max(0, min(2, round(float(kp[2])))))
                cleaned_kpts.append([kx, ky, kv])
            target["bbox"] = [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)]
            target["keypoints"] = cleaned_kpts
        elif payload.status == "negative":
            target["bbox"] = None
            target["keypoints"] = None
        elif payload.status == "prelabeled":
            if payload.bbox is not None:
                target["bbox"] = [round(float(v), 1) for v in payload.bbox]
            if payload.keypoints is not None:
                target["keypoints"] = [[round(float(k[0]), 1), round(float(k[1]), 1), int(round(k[2]))] for k in payload.keypoints]

        target["status"] = payload.status
        target["edited_at"] = datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")

        stem = Path(target["filename"]).stem
        write_yolo_pose_label(
            label_path=settings.labels_yolo_dir / f"{stem}.txt",
            status=target["status"],
            bbox=target.get("bbox"),
            keypoints=target.get("keypoints"),
            width=fw,
            height=fh,
        )
        _save_manifest_atomic(mpath, manifest)
        counts = _compute_counts(items)

    return {"item": target, "counts": counts}


@router.post("/export")
def export_yolo_dataset(request: Request):
    """Export all verified cat samples and negative samples to data/dataset_yolo/ for Ultralytics training."""
    settings = request.app.state.settings
    mpath = _manifest_path(request)
    raw_root = settings.dataset_raw_dir.resolve()
    labels_dir = settings.labels_yolo_dir
    out_dir = settings.data_path / "dataset_yolo"

    with _MANIFEST_LOCK:
        manifest = _load_manifest(mpath)
        items = list(manifest.get("items", []))

    verified_cats = [x for x in items if x.get("status") == "verified"]
    negatives = [x for x in items if x.get("status") == "negative"]
    if len(verified_cats) < 10:
        raise HTTPException(
            status_code=400,
            detail=f"至少需要确认 10 张有猫标注图才能导出训练集（当前已确认 {len(verified_cats)} 张）",
        )

    # Clean old split dirs so stale files never leak across exports
    for sub in ("images/train", "images/val", "labels/train", "labels/val"):
        d = out_dir / sub
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True, exist_ok=True)

    rng = random.Random(42)

    def _split(group: list[dict], val_ratio: float = 0.2) -> tuple[list[dict], list[dict]]:
        g = list(group)
        rng.shuffle(g)
        val_n = max(1, int(round(len(g) * val_ratio))) if len(g) >= 5 else 0
        return g[val_n:], g[:val_n]

    cat_train, cat_val = _split(verified_cats, 0.2)
    neg_train, neg_val = _split(negatives, 0.2)

    train_items = cat_train + neg_train
    val_items = cat_val + neg_val

    for split_name, subset in (("train", train_items), ("val", val_items)):
        for item in subset:
            img_src = (raw_root / item["rel_path"]).resolve()
            if not img_src.exists():
                continue
            stem = Path(item["filename"]).stem
            lbl_src = labels_dir / f"{stem}.txt"
            # Re-sync label file before copy to guarantee consistency
            write_yolo_pose_label(
                label_path=lbl_src,
                status=item["status"],
                bbox=item.get("bbox"),
                keypoints=item.get("keypoints"),
                width=int(item.get("width", 640)),
                height=int(item.get("height", 480)),
            )
            shutil.copy2(img_src, out_dir / "images" / split_name / img_src.name)
            shutil.copy2(lbl_src, out_dir / "labels" / split_name / f"{stem}.txt")

    yaml_path = out_dir / "cat_pose.yaml"
    yaml_text = f"""# Top-Down Cat Litter Box 6-Keypoint Dataset (YOLO11n-pose)
# All 6 keypoints lie along the dorsal midline -> flip_idx is identity [0, 1, 2, 3, 4, 5].
path: {out_dir.resolve()}
train: images/train
val: images/val

kpt_shape: [6, 3]
flip_idx: [0, 1, 2, 3, 4, 5]

names:
  0: cat
"""
    yaml_path.write_text(yaml_text, encoding="utf-8")

    return {
        "train_count": len(train_items),
        "val_count": len(val_items),
        "cat_count": len(verified_cats),
        "negative_count": len(negatives),
        "dataset_yaml": str(yaml_path.resolve()),
    }


poop_router = APIRouter(prefix="/api/poop-annotations", tags=["annotations"])
_POOP_LOCK = threading.Lock()


class PoopAnnotationUpdateRequest(BaseModel):
    status: Literal["verified", "negative", "skipped", "prelabeled"]
    boxes: list[list[float]] = Field(default_factory=list)


def _poop_manifest_path(request: Request) -> Path:
    return request.app.state.settings.annotations_dir / "poop_manifest.json"


def _load_poop_manifest(path: Path) -> dict:
    if not path.exists():
        return {"version": 1, "updated_at": None, "items": []}
    return json.loads(path.read_text(encoding="utf-8"))


def write_yolo_box_label(label_path: Path, status: str, boxes: list[list[float]], width: int, height: int) -> None:
    label_path.parent.mkdir(parents=True, exist_ok=True)
    if status == "negative":
        label_path.write_text("", encoding="utf-8")
        return
    if status != "verified" or not boxes:
        if label_path.exists():
            label_path.unlink()
        return
    w = max(1.0, float(width))
    h = max(1.0, float(height))
    lines = []
    for box in boxes:
        if len(box) != 4:
            continue
        x1, x2 = sorted((max(0.0, min(w, float(box[0]))), max(0.0, min(w, float(box[2])))))
        y1, y2 = sorted((max(0.0, min(h, float(box[1]))), max(0.0, min(h, float(box[3])))))
        bw, bh = x2 - x1, y2 - y1
        if bw < 2.0 or bh < 2.0:
            continue
        lines.append(f"0 {(x1 + x2) * 0.5 / w:.6f} {(y1 + y2) * 0.5 / h:.6f} {bw / w:.6f} {bh / h:.6f}")
    label_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


@poop_router.get("")
def list_poop_annotations(request: Request):
    mpath = _poop_manifest_path(request)
    with _POOP_LOCK:
        manifest = _load_poop_manifest(mpath)
    items = manifest.get("items", [])
    return {
        "updated_at": manifest.get("updated_at"),
        "counts": _compute_counts(items),
        "items": items,
    }


@poop_router.get("/image/{item_id}")
def get_poop_annotation_image(item_id: str, request: Request):
    mpath = _poop_manifest_path(request)
    with _POOP_LOCK:
        manifest = _load_poop_manifest(mpath)
    target = next((x for x in manifest.get("items", []) if x.get("id") == item_id), None)
    if target is None:
        raise HTTPException(status_code=404, detail="Poop annotation item not found")
    frames_root = (request.app.state.settings.annotations_dir / "poop_frames").resolve()
    img_path = (frames_root / target["filename"]).resolve()
    try:
        img_path.relative_to(frames_root)
    except ValueError:
        raise HTTPException(status_code=403, detail="Image path outside poop_frames directory")
    if not img_path.exists():
        raise HTTPException(status_code=404, detail="Image file missing on disk")
    return FileResponse(str(img_path), media_type="image/jpeg", headers={"Cache-Control": "public, max-age=3600"})


@poop_router.put("/{item_id}")
def update_poop_annotation(item_id: str, payload: PoopAnnotationUpdateRequest, request: Request):
    settings = request.app.state.settings
    mpath = _poop_manifest_path(request)
    with _POOP_LOCK:
        manifest = _load_poop_manifest(mpath)
        items = manifest.get("items", [])
        target = next((x for x in items if x.get("id") == item_id), None)
        if target is None:
            raise HTTPException(status_code=404, detail="Poop annotation item not found")

        fw = int(target.get("width", 390))
        fh = int(target.get("height", 390))
        cleaned: list[list[float]] = []
        if payload.status == "verified":
            for box in payload.boxes:
                if len(box) != 4:
                    continue
                x1, x2 = sorted((max(0.0, min(float(fw), float(box[0]))), max(0.0, min(float(fw), float(box[2])))))
                y1, y2 = sorted((max(0.0, min(float(fh), float(box[3]))), max(0.0, min(float(fh), float(box[1])))))
                if x2 - x1 >= 3.0 and y2 - y1 >= 3.0:
                    cleaned.append([round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)])
            if not cleaned:
                raise HTTPException(status_code=400, detail="已确认便便标注至少需要 1 个有效矩形框")

        target["status"] = payload.status
        target["boxes"] = cleaned if payload.status == "verified" else []
        target["confs"] = []
        _save_manifest_atomic(mpath, manifest)

        lbl_path = settings.annotations_dir / "poop_labels" / f"{Path(target['filename']).stem}.txt"
        write_yolo_box_label(lbl_path, payload.status, target["boxes"], fw, fh)
        return {"item": target, "counts": _compute_counts(items)}

