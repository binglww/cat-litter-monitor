import numpy as np

from app.vision.calibration import LitterBoxCalibrator
from app.vision.location_fusion import LocationFusionEngine
from app.vision.pose_estimator import PoseObservation
from app.vision.sand_diff import SandDiffResult


def _obs_at_norm(cal: LitterBoxCalibrator, hx: float, hy: float, tx: float, ty: float, conf: float = 0.88):
    hpx, hpy = cal.norm_to_pixel(hx, hy)
    tpx, tpy = cal.norm_to_pixel(tx, ty)
    return PoseObservation(
        bbox=(hpx - 40, hpy - 40, hpx + 40, hpy + 40),
        det_conf=conf,
        keypoints={
            "head_center": (hpx + 50, hpy, conf),
            "neck_shoulder": (hpx + 30, hpy, conf),
            "spine_mid": (hpx + 15, hpy, conf),
            "hip_center": (hpx, hpy, conf),
            "tail_base": (tpx, tpy, conf),
            "tail_mid": (tpx - 15, tpy, conf),
        },
        body_length_px=60.0,
        heading_rad=0.0,
        backend_name="test",
    )


def test_pose_and_localized_sand_verified():
    cal = LitterBoxCalibrator([[100, 60], [540, 60], [540, 420], [100, 420]], 640, 480, drop_lambda=0.7, parallax_kappa=0.0)
    engine = LocationFusionEngine()
    # Hip around (0.85, 0.50), tail_base around (0.80, 0.50) -> drop ~ (0.815, 0.50) in R2C3
    obs_list = [_obs_at_norm(cal, 0.85, 0.50, 0.80, 0.50) for _ in range(10)]

    diff_map = np.zeros((240, 240), dtype=np.float32)
    diff_map[100:140, 180:215] = 0.65
    sand = SandDiffResult(
        has_change=True,
        changed_area_ratio=0.05,
        is_broad_burying=False,
        localized=True,
        centroid_norm=(0.82, 0.50),
        peak_score=0.65,
        diff_map=diff_map,
    )

    out = engine.estimate(obs_list, cal, 640, 480, sand_diff=sand)
    assert out["grid_cell"] == "R2C3"
    assert out["method"] == "pose_sand_verified"
    assert out["confidence"] >= 0.85


def test_uncertain_pose_and_no_sand_returns_unknown():
    cal = LitterBoxCalibrator([[100, 60], [540, 60], [540, 420], [100, 420]], 640, 480)
    engine = LocationFusionEngine()
    # Only 1 low-confidence frame + no sand change -> must output 'unknown'
    obs_list = [_obs_at_norm(cal, 0.5, 0.5, 0.48, 0.5, conf=0.2)]
    sand = SandDiffResult(
        has_change=False,
        changed_area_ratio=0.0,
        is_broad_burying=False,
        localized=False,
        centroid_norm=None,
        peak_score=0.05,
        diff_map=np.zeros((240, 240), dtype=np.float32),
    )

    out = engine.estimate(obs_list, cal, 640, 480, sand_diff=sand)
    assert out["grid_cell"] == "unknown"
    assert out["method"] == "unknown"


def test_multi_bout_pee_and_poop_estimates_each_cell_cleanly():
    from app.vision.state_machine import EliminationBout

    cal = LitterBoxCalibrator([[100, 60], [540, 60], [540, 420], [100, 420]], 640, 480, drop_lambda=0.7, parallax_kappa=0.0)
    engine = LocationFusionEngine()
    # Bout 1 (pee, 8s) in R1C1; Bout 2 (poop, 16s) in R3C3 -> previously mixed together -> spread > 0.4 -> unknown
    b1_obs = [_obs_at_norm(cal, 0.22, 0.18, 0.18, 0.18) for _ in range(10)]
    b2_obs = [_obs_at_norm(cal, 0.85, 0.82, 0.80, 0.82) for _ in range(12)]
    bouts = [
        EliminationBout(start_time="t1", end_time="t2", duration_sec=8.0, observations=b1_obs),
        EliminationBout(start_time="t3", end_time="t4", duration_sec=16.0, observations=b2_obs),
    ]
    out = engine.estimate(b1_obs + b2_obs, cal, 640, 480, sand_diff=None, bouts=bouts)
    assert out["grid_cell"] == "R3C3"  # Primary is longer bout (16s)
    bout_list = out["multi_frame_stats"]["bouts"]
    assert len(bout_list) == 2
    assert bout_list[0]["grid_cell"] == "R1C1"
    assert bout_list[1]["grid_cell"] == "R3C3"
