import cv2
import numpy as np

from app.vision.calibration import LitterBoxCalibrator
from app.vision.sand_diff import SandSurfaceAnalyzer


def _base_litter_frame(seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = np.full((480, 640, 3), 180, dtype=np.int16)
    grain = rng.normal(0, 10, size=(480, 640, 1)).astype(np.int16)
    return np.clip(img + grain, 0, 255).astype(np.uint8)


def test_illumination_shift_alone_produces_no_sand_change():
    cal = LitterBoxCalibrator([[100, 60], [540, 60], [540, 420], [100, 420]], 640, 480)
    analyzer = SandSurfaceAnalyzer()
    pre = _base_litter_frame()
    # Uniform exposure increase (+32 brightness) with zero sand change
    post = np.clip(pre.astype(np.int16) + 32, 0, 255).astype(np.uint8)

    res = analyzer.analyze(analyzer.median_composite([pre, pre]), analyzer.median_composite([post, post]), cal)
    assert res is not None
    assert res.has_change is False


def test_localized_clump_detected_in_correct_cell():
    cal = LitterBoxCalibrator([[100, 60], [540, 60], [540, 420], [100, 420]], 640, 480)
    analyzer = SandSurfaceAnalyzer()
    pre = _base_litter_frame()
    post = pre.copy()

    # Paint a distinct dark textured clump at center of R2C3 (nx=0.833, ny=0.50)
    px, py = cal.norm_to_pixel(0.833, 0.50)
    cv2.circle(post, (int(px), int(py)), 22, (95, 98, 102), -1)

    res = analyzer.analyze(pre, post, cal)
    assert res is not None
    assert res.has_change is True
    assert res.localized is True
    assert res.centroid_norm is not None
    cell, _, _ = cal.norm_to_grid(*res.centroid_norm)
    assert cell == "R2C3"
    assert res.local_score_at(0.833, 0.50) >= 0.25


def test_composite_matches_median_for_even_and_odd_windows():
    rng = np.random.default_rng(56)
    frames = [rng.integers(0, 256, (12, 16, 3), dtype=np.uint8) for _ in range(6)]
    for n in range(1, 7):
        expected = np.median(frames[:n][-5:], axis=0).astype(np.uint8)
        np.testing.assert_array_equal(SandSurfaceAnalyzer.median_composite(frames[:n]), expected)
    assert SandSurfaceAnalyzer.median_composite([]) is None
