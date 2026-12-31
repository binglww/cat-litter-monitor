from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np

logger = logging.getLogger(__name__)

CLASSES: tuple[str, ...] = ("urine", "feces", "both")

# Order-agnostic behavioral features: makes no assumption about bout ordering
# (e.g. whether urine or feces happens first in a multi-bout visit).
FEATURE_NAMES: tuple[str, ...] = (
    "duration_sec",
    "total_visit_sec",
    "bout_count",
    "max_bout_sec",
    "min_bout_sec",
    "pre_dig_sec",
    "post_bury_sec",
    "sand_changed_area_ratio",
)


@dataclass(frozen=True)
class P2Prediction:
    predicted_type: str
    applied_type: str
    confidence: float
    probabilities: dict[str, float]
    threshold: float
    model_version: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "predicted_type": self.predicted_type,
            "applied_type": self.applied_type,
            "confidence": round(self.confidence, 4),
            "probabilities": {k: round(v, 4) for k, v in self.probabilities.items()},
            "threshold": round(self.threshold, 4),
            "model_version": self.model_version,
        }


def extract_feature_vector(
    p2_features: dict[str, Any],
    *,
    duration_sec: Optional[float] = None,
    total_visit_sec: Optional[float] = None,
    feature_names: tuple[str, ...] = FEATURE_NAMES,
) -> np.ndarray:
    """Build a 1-D float64 feature vector from p2_features (NaN for missing entries)."""
    dur = duration_sec if duration_sec is not None else p2_features.get("elim_duration_sec")
    total = total_visit_sec if total_visit_sec is not None else p2_features.get("total_visit_sec")
    mapping: dict[str, Any] = {
        "duration_sec": dur,
        "total_visit_sec": total,
        "bout_count": p2_features.get("bout_count"),
        "max_bout_sec": p2_features.get("max_bout_sec", dur),
        "min_bout_sec": p2_features.get("min_bout_sec", dur),
        "pre_dig_sec": p2_features.get("pre_dig_sec"),
        "post_bury_sec": p2_features.get("post_bury_sec"),
        "sand_changed_area_ratio": p2_features.get("sand_changed_area_ratio"),
    }
    vec = np.empty(len(feature_names), dtype=np.float64)
    for i, name in enumerate(feature_names):
        val = mapping.get(name)
        vec[i] = float(val) if isinstance(val, (int, float)) and not isinstance(val, bool) else np.nan
    return vec


def fit_softmax_classifier(
    X: np.ndarray,
    y: np.ndarray,
    *,
    num_classes: int = len(CLASSES),
    reg: float = 1.0,
    lr: float = 0.1,
    steps: int = 800,
    balanced: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit L2-regularized multinomial logistic regression using batch gradient descent."""
    n, d = X.shape
    W = np.zeros((d, num_classes), dtype=np.float64)
    b = np.zeros(num_classes, dtype=np.float64)
    Y = np.eye(num_classes, dtype=np.float64)[y]

    if balanced:
        counts = np.bincount(y, minlength=num_classes).astype(np.float64)
        sample_w = (n / (num_classes * np.maximum(counts, 1.0)))[y]
        sample_w /= sample_w.mean()
    else:
        sample_w = np.ones(n, dtype=np.float64)

    for _ in range(steps):
        logits = X @ W + b
        logits -= logits.max(axis=1, keepdims=True)
        probs = np.exp(logits)
        probs /= probs.sum(axis=1, keepdims=True)
        diff = (probs - Y) * sample_w[:, None] / n
        W -= lr * (X.T @ diff + reg * W / n)
        b -= lr * diff.sum(axis=0)
    return W, b


class P2ExcretionClassifier:
    """Lightweight JSON-backed softmax classifier for urine / feces / both."""

    def __init__(self, model_path: Path) -> None:
        self.model_path = Path(model_path)
        self._mtime: Optional[float] = None
        self._classes: tuple[str, ...] = CLASSES
        self._feature_names: tuple[str, ...] = FEATURE_NAMES
        self._means: Optional[np.ndarray] = None
        self._stds: Optional[np.ndarray] = None
        self._weights: Optional[np.ndarray] = None
        self._bias: Optional[np.ndarray] = None
        self._threshold: float = 0.70
        self._version: str = "unknown"
        self._maybe_reload()

    @property
    def is_loaded(self) -> bool:
        return self._weights is not None

    def _maybe_reload(self) -> None:
        if not self.model_path.is_file():
            self._weights = None
            self._mtime = None
            return
        mtime = self.model_path.stat().st_mtime
        if self._mtime == mtime and self._weights is not None:
            return
        try:
            payload = json.loads(self.model_path.read_text(encoding="utf-8"))
            self._classes = tuple(payload["classes"])
            self._feature_names = tuple(payload["feature_names"])
            self._means = np.asarray(payload["means"], dtype=np.float64)
            self._stds = np.asarray(payload["stds"], dtype=np.float64)
            self._stds = np.where(self._stds < 1e-6, 1.0, self._stds)
            self._weights = np.asarray(payload["weights"], dtype=np.float64)
            self._bias = np.asarray(payload["bias"], dtype=np.float64)
            self._threshold = float(payload.get("confidence_threshold", 0.70))
            self._version = str(payload.get("version", "p2_v1"))
            self._mtime = mtime
            logger.info("Loaded P2 excretion classifier: %s (%s)", self.model_path, self._version)
        except (OSError, ValueError, KeyError) as exc:
            logger.warning("Failed to load P2 classifier %s: %s", self.model_path, exc)
            self._weights = None

    def predict(
        self,
        p2_features: dict[str, Any],
        *,
        duration_sec: Optional[float] = None,
        total_visit_sec: Optional[float] = None,
    ) -> Optional[P2Prediction]:
        self._maybe_reload()
        if self._weights is None or self._means is None or self._stds is None or self._bias is None:
            return None

        vec = extract_feature_vector(
            p2_features,
            duration_sec=duration_sec,
            total_visit_sec=total_visit_sec,
            feature_names=self._feature_names,
        )
        missing = np.isnan(vec)
        if missing.all():
            return None
        vec[missing] = self._means[missing]
        z = (vec - self._means) / self._stds

        logits = z @ self._weights + self._bias
        logits -= logits.max()
        probs = np.exp(logits)
        probs /= probs.sum()

        best_idx = int(np.argmax(probs))
        best_cls = self._classes[best_idx]
        best_prob = float(probs[best_idx])
        applied = best_cls if best_prob >= self._threshold else "unknown"
        return P2Prediction(
            predicted_type=best_cls,
            applied_type=applied,
            confidence=best_prob,
            probabilities={cls: float(probs[i]) for i, cls in enumerate(self._classes)},
            threshold=self._threshold,
            model_version=self._version,
        )
