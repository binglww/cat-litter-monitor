#!/usr/bin/env python3
"""Train the lightweight P2 excretion-type classifier (urine / feces / both).

Uses only human-verified events from data/litter_monitor.db and order-agnostic
behavioral features (no assumption on whether urine or feces happens first).
Exports a small JSON weights file for pure-NumPy inference.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "backend"))

from app.vision.p2_classifier import (  # noqa: E402
    CLASSES,
    FEATURE_NAMES,
    extract_feature_vector,
    fit_softmax_classifier,
)


def is_human_verified(excretion_type: str, mf: dict, manual_feedback_cell: str | None) -> bool:
    """Select only ground-truth labels confirmed by the user (avoid self-training drift)."""
    if excretion_type not in CLASSES:
        return False
    if mf.get("manual_excretion_verified") is True:
        return True
    # Legacy events recorded before P2 auto-prediction existed were all manually labeled.
    if "p2_prediction" not in mf:
        return True
    return bool(manual_feedback_cell)


def load_samples(db_path: Path) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    rows = conn.execute(
        """
        SELECT e.event_id, e.enter_time, e.duration_sec, e.total_visit_sec,
               e.excretion_type, l.manual_feedback_cell, l.multi_frame_json
        FROM elimination_events e
        LEFT JOIN location_estimates l ON l.event_id = e.event_id
        WHERE e.excretion_type IN ('urine', 'feces', 'both')
        ORDER BY e.enter_time ASC
        """
    ).fetchall()
    conn.close()

    cls_to_idx = {c: i for i, c in enumerate(CLASSES)}
    vectors: list[np.ndarray] = []
    labels: list[int] = []
    meta: list[dict] = []

    for r in rows:
        mf = json.loads(r["multi_frame_json"]) if r["multi_frame_json"] else {}
        p2 = mf.get("p2_features")
        if not isinstance(p2, dict) or not p2:
            continue
        if not is_human_verified(r["excretion_type"], mf, r["manual_feedback_cell"]):
            continue
        vec = extract_feature_vector(
            p2,
            duration_sec=r["duration_sec"],
            total_visit_sec=r["total_visit_sec"],
        )
        if np.isnan(vec).all():
            continue
        vectors.append(vec)
        labels.append(cls_to_idx[r["excretion_type"]])
        meta.append({"event_id": r["event_id"], "enter_time": r["enter_time"], "type": r["excretion_type"]})

    return np.asarray(vectors, dtype=np.float64), np.asarray(labels, dtype=np.int64), meta


def standardize(X: np.ndarray, means: np.ndarray | None = None, stds: np.ndarray | None = None):
    if means is None or stds is None:
        means = np.nanmean(X, axis=0)
        stds = np.nanstd(X, axis=0)
        stds = np.where(stds < 1e-6, 1.0, stds)
    out = X.copy()
    for j in range(out.shape[1]):
        mask = np.isnan(out[:, j])
        out[mask, j] = means[j]
    return (out - means) / stds, means, stds


def run_loocv(X_raw: np.ndarray, y: np.ndarray, reg: float, threshold: float) -> dict:
    n = len(y)
    probs_all = np.zeros((n, len(CLASSES)), dtype=np.float64)
    for i in range(n):
        X_tr, means, stds = standardize(np.delete(X_raw, i, axis=0))
        y_tr = np.delete(y, i)
        X_te, _, _ = standardize(X_raw[i : i + 1], means, stds)
        W, b = fit_softmax_classifier(X_tr, y_tr, reg=reg)
        logits = X_te @ W + b
        logits -= logits.max(axis=1, keepdims=True)
        p = np.exp(logits)
        p /= p.sum(axis=1, keepdims=True)
        probs_all[i] = p[0]

    preds = probs_all.argmax(axis=1)
    maxp = probs_all.max(axis=1)
    keep = maxp >= threshold

    cm = np.zeros((len(CLASSES), len(CLASSES)), dtype=int)
    for yt, yp in zip(y, preds):
        cm[yt, yp] += 1

    return {
        "samples": n,
        "overall_acc": float((preds == y).mean()),
        "threshold": threshold,
        "coverage": float(keep.mean()),
        "covered_count": int(keep.sum()),
        "precision_at_threshold": float((preds[keep] == y[keep]).mean()) if keep.any() else 0.0,
        "errors_at_threshold": int((preds[keep] != y[keep]).sum()),
        "confusion_matrix": cm.tolist(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train P2 urine/feces/both classifier.")
    parser.add_argument("--db", type=Path, default=PROJECT_ROOT / "data/litter_monitor.db")
    parser.add_argument("--out", type=Path, default=PROJECT_ROOT / "data/models/p2_classifier.json")
    parser.add_argument("--threshold", type=float, default=0.70)
    parser.add_argument("--reg", type=float, default=1.0)
    parser.add_argument("--version", type=str, default="p2_v1")
    args = parser.parse_args()

    X_raw, y, meta = load_samples(args.db)
    counts = Counter(m["type"] for m in meta)
    print(f"Loaded {len(y)} human-verified samples: {dict(counts)}")
    if len(y) < 15 or len(counts) < 3:
        raise SystemExit("Not enough labeled samples across all 3 classes to train.")

    cv = run_loocv(X_raw, y, reg=args.reg, threshold=args.threshold)
    print(f"LOO-CV overall acc: {cv['overall_acc']*100:.1f}% ({round(cv['overall_acc']*len(y))}/{len(y)})")
    print(
        f"LOO-CV @ p>={args.threshold:.2f}: coverage={cv['coverage']*100:.1f}% "
        f"({cv['covered_count']}/{len(y)}), precision={cv['precision_at_threshold']*100:.1f}%, "
        f"errors={cv['errors_at_threshold']}"
    )
    print("Confusion matrix [urine, feces, both]:")
    for name, row in zip(CLASSES, cv["confusion_matrix"]):
        print(f"  {name:6s}: {row}")

    X_std, means, stds = standardize(X_raw)
    W, b = fit_softmax_classifier(X_std, y, reg=args.reg)

    payload = {
        "version": args.version,
        "trained_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "classes": list(CLASSES),
        "feature_names": list(FEATURE_NAMES),
        "confidence_threshold": args.threshold,
        "sample_counts": dict(counts),
        "loocv": cv,
        "means": [round(float(v), 6) for v in means],
        "stds": [round(float(v), 6) for v in stds],
        "weights": [[round(float(v), 6) for v in row] for row in W],
        "bias": [round(float(v), 6) for v in b],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Saved P2 classifier to {args.out}")


if __name__ == "__main__":
    main()
