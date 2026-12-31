#!/usr/bin/env python3
"""
Phase 1 Dataset & Training Preparation Utility.

Generates:
  1. Ultralytics YOLO-Pose dataset YAML (`cat_pose.yaml`) for our 6 top-down spine keypoints
  2. Label Studio XML annotation config (`label_studio_config.xml`) ready to import
  3. Optional train/val (80/20) split of annotated images + YOLO .txt labels

Usage:
  # Generate config templates only
  python scripts/prepare_yolo_pose_dataset.py --out data/dataset_yolo

  # Split annotated images/labels into train/val
  python scripts/prepare_yolo_pose_dataset.py --images data/dataset_raw --labels data/labels_yolo --out data/dataset_yolo
"""
from __future__ import annotations

import argparse
import random
import shutil
from pathlib import Path

KEYPOINTS = [
    "head_center",
    "neck_shoulder",
    "spine_mid",
    "hip_center",
    "tail_base",
    "tail_mid",
]

LABEL_STUDIO_XML = """<View>
  <Header value="Top-Down Cat Litter Box 6-Keypoint Labeling (head -> tail midline)"/>
  <Image name="img" value="$image" zoom="true"/>
  <RectangleLabels name="bbox" toName="img">
    <Label value="cat" background="#22c55e"/>
  </RectangleLabels>
  <KeyPointLabels name="kpts" toName="img" strokewidth="2" opacity="0.9">
    <Label value="head_center" background="#38bdf8"/>
    <Label value="neck_shoulder" background="#60a5fa"/>
    <Label value="spine_mid" background="#a78bfa"/>
    <Label value="hip_center" background="#f59e0b"/>
    <Label value="tail_base" background="#ef4444"/>
    <Label value="tail_mid" background="#fb7185"/>
  </KeyPointLabels>
</View>
"""


def write_configs(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for sub in ("images/train", "images/val", "labels/train", "labels/val"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)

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
    (out_dir / "cat_pose.yaml").write_text(yaml_text, encoding="utf-8")
    (out_dir / "label_studio_config.xml").write_text(LABEL_STUDIO_XML, encoding="utf-8")


def split_dataset(images_dir: Path, labels_dir: Path, out_dir: Path, val_ratio: float = 0.2, seed: int = 42) -> tuple[int, int]:
    pairs: list[tuple[Path, Path]] = []
    for img_path in sorted(images_dir.rglob("*.jpg")):
        lbl_path = labels_dir / f"{img_path.stem}.txt"
        if lbl_path.exists():
            pairs.append((img_path, lbl_path))

    rng = random.Random(seed)
    rng.shuffle(pairs)
    val_cnt = max(1, int(round(len(pairs) * val_ratio))) if len(pairs) >= 5 else 0
    val_pairs = pairs[:val_cnt]
    train_pairs = pairs[val_cnt:]

    for split_name, subset in (("train", train_pairs), ("val", val_pairs)):
        for img_p, lbl_p in subset:
            shutil.copy2(img_p, out_dir / "images" / split_name / img_p.name)
            shutil.copy2(lbl_p, out_dir / "labels" / split_name / lbl_p.name)

    return len(train_pairs), len(val_pairs)


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare YOLO11n-pose 6-keypoint dataset & configs")
    parser.add_argument("--out", type=Path, default=Path("data/dataset_yolo"))
    parser.add_argument("--images", type=Path, default=None, help="Directory of collected .jpg frames")
    parser.add_argument("--labels", type=Path, default=None, help="Directory of YOLO pose .txt labels")
    parser.add_argument("--val-ratio", type=float, default=0.2)
    args = parser.parse_args()

    write_configs(args.out)
    print(f"Wrote {args.out / 'cat_pose.yaml'} and {args.out / 'label_studio_config.xml'}")

    if args.images and args.labels:
        n_train, n_val = split_dataset(args.images, args.labels, args.out, val_ratio=args.val_ratio)
        print(f"Split annotated pairs -> train: {n_train}, val: {n_val}")

    print("\nNext steps on your training machine (Mac/GPU):")
    print(f"  1) Train:  yolo pose train model=yolo11n-pose.pt data={args.out}/cat_pose.yaml imgsz=320 epochs=120 patience=35 optimizer=AdamW lr0=0.002 cos_lr=True degrees=180 fliplr=0.5 flipud=0.5 erasing=0 mosaic=0")
    print("  2) Export (ONNX): yolo export model=runs/pose/train/weights/best.pt format=onnx imgsz=320 opset=17 simplify=False")
    print("  3) Export (optional NCNN):  yolo export model=runs/pose/train/weights/best.pt format=ncnn imgsz=320 half=True")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
