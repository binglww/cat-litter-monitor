from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

from app.db import Database
from app.vision.p2_classifier import (
    CLASSES,
    FEATURE_NAMES,
    P2ExcretionClassifier,
    extract_feature_vector,
    fit_softmax_classifier,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from train_p2_classifier import is_human_verified  # noqa: E402


def _write_synthetic_model(path: Path, threshold: float = 0.70, version: str = "test_v1") -> None:
    rng = np.random.default_rng(42)
    n_per = 15
    # Distinct clusters across urine / feces / both using order-agnostic stats
    x_urine = rng.normal([10, 55, 1, 10, 10, 12, 25, 0.42], [2, 8, 0.1, 2, 2, 3, 5, 0.05], (n_per, 8))
    x_feces = rng.normal([28, 130, 1, 26, 22, 35, 50, 0.62], [4, 15, 0.2, 3, 3, 6, 8, 0.05], (n_per, 8))
    x_both = rng.normal([42, 175, 2, 25, 11, 15, 60, 0.68], [5, 15, 0.1, 3, 2, 4, 10, 0.05], (n_per, 8))
    X = np.vstack([x_urine, x_feces, x_both])
    y = np.array([0] * n_per + [1] * n_per + [2] * n_per)
    means = X.mean(axis=0)
    stds = X.std(axis=0)
    W, b = fit_softmax_classifier((X - means) / stds, y, reg=1.0)
    payload = {
        "version": version,
        "classes": list(CLASSES),
        "feature_names": list(FEATURE_NAMES),
        "confidence_threshold": threshold,
        "means": means.tolist(),
        "stds": stds.tolist(),
        "weights": W.tolist(),
        "bias": b.tolist(),
    }
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_p2_classifier_predict_and_abstain(tmp_path: Path):
    model_path = tmp_path / "p2_classifier.json"
    clf = P2ExcretionClassifier(model_path)
    assert not clf.is_loaded
    assert clf.predict({"bout_count": 1}) is None

    _write_synthetic_model(model_path, threshold=0.70, version="p2_test_v1")
    pred_urine = clf.predict(
        {
            "bout_count": 1,
            "max_bout_sec": 10.5,
            "min_bout_sec": 10.5,
            "pre_dig_sec": 11.0,
            "post_bury_sec": 26.0,
            "sand_changed_area_ratio": 0.43,
        },
        duration_sec=10.5,
        total_visit_sec=52.0,
    )
    assert pred_urine is not None
    assert pred_urine.predicted_type == "urine"
    assert pred_urine.applied_type == "urine"
    assert pred_urine.confidence >= 0.70

    # Extremely high threshold forces abstain -> applied_type == "unknown"
    _write_synthetic_model(model_path, threshold=0.999999, version="p2_test_v2")
    os.utime(model_path, (model_path.stat().st_atime + 2, model_path.stat().st_mtime + 2))
    pred_abstain = clf.predict(
        {
            "bout_count": 2,
            "max_bout_sec": 24.0,
            "min_bout_sec": 12.0,
            "pre_dig_sec": 18.0,
            "post_bury_sec": 55.0,
            "sand_changed_area_ratio": 0.65,
        },
        duration_sec=36.0,
        total_visit_sec=165.0,
    )
    assert pred_abstain is not None
    assert pred_abstain.model_version == "p2_test_v2"
    assert pred_abstain.applied_type == "unknown"


def test_extract_feature_vector_missing_values():
    vec = extract_feature_vector({"bout_count": 2, "sand_changed_area_ratio": 0.6}, duration_sec=30.0)
    assert vec[0] == 30.0
    assert np.isnan(vec[1])
    assert vec[2] == 2.0
    assert vec[7] == 0.6


def test_feedback_marks_manual_verified_and_prevents_self_training_drift(tmp_path: Path):
    db = Database(tmp_path / "test.db")
    db.insert_event(
        {
            "event_id": "evt-p2-1",
            "enter_time": "2026-12-31T10:00:00+08:00",
            "elim_start_time": "2026-12-31T10:00:10+08:00",
            "elim_end_time": "2026-12-31T10:00:25+08:00",
            "exit_time": "2026-12-31T10:01:00+08:00",
            "duration_sec": 15.0,
            "total_visit_sec": 60.0,
            "confidence": 0.9,
            "status": "confirmed",
            "excretion_type": "urine",
        },
        {
            "x": 0.5,
            "y": 0.5,
            "grid_cell": "R2C2",
            "grid_row": 1,
            "grid_col": 1,
            "confidence": 0.9,
            "method": "pose_primary",
            "multi_frame_stats": {
                "p2_prediction": {"predicted_type": "urine", "applied_type": "urine", "confidence": 0.92}
            },
        },
    )

    ev_before = db.get_event("evt-p2-1")
    assert ev_before is not None
    mf_before = ev_before["location"]["multi_frame_stats"]
    assert not is_human_verified("urine", mf_before, ev_before["location"]["manual_feedback_cell"])

    ev_after = db.update_event_feedback("evt-p2-1", grid_cell="R2C2", excretion_type="feces")
    assert ev_after is not None
    mf_after = ev_after["location"]["multi_frame_stats"]
    assert mf_after["manual_excretion_verified"] is True
    assert is_human_verified("feces", mf_after, ev_after["location"]["manual_feedback_cell"])
