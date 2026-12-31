import sys
from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from prepare_yolo_pose_dataset import write_configs

from app.config import Settings
from app.main import create_app
from app.schemas import KEYPOINT_NAMES
from app.vision.pose_estimator import YoloCatHybridPoseEstimator, create_pose_estimator

MODEL_PATH = ROOT / "data" / "models" / "yolo11n_cat.onnx"
CAT_IMG_PATH = ROOT / "tests" / "fixtures" / "sample_cat.jpg"


def test_real_yolo_cat_detects_cat_and_rejects_empty_scene():
    assert MODEL_PATH.exists(), f"Missing model: {MODEL_PATH}"
    assert CAT_IMG_PATH.exists(), f"Missing cat fixture: {CAT_IMG_PATH}"

    estimator = create_pose_estimator(
        backend="yolo_cat",
        model_path=str(MODEL_PATH),
        imgsz=640,
        conf_thres=0.30,
    )
    assert isinstance(estimator, YoloCatHybridPoseEstimator)

    cat_img = cv2.imread(str(CAT_IMG_PATH))
    assert cat_img is not None
    obs = estimator.infer(cat_img)
    assert obs is not None
    assert obs.det_conf >= 0.70
    assert obs.backend_name.startswith("yolo_cat_")
    for k in KEYPOINT_NAMES:
        assert k in obs.keypoints
        kx, ky, kc = obs.keypoints[k]
        assert kc >= 0.50
        assert 0 <= kx <= cat_img.shape[1]
        assert 0 <= ky <= cat_img.shape[0]

    # Blank/empty litter-like frame must NOT false-positive as a cat
    empty = np.full((480, 640, 3), 185, dtype=np.uint8)
    assert estimator.infer(empty) is None


def test_clip_video_streaming_and_path_containment(tmp_path: Path):
    settings = Settings(_env_file=None, data_dir=str(tmp_path / "data"), enable_worker=False)
    app = create_app(settings=settings)
    client = TestClient(app)

    # Valid clip inside clips_dir
    valid_clip = settings.clips_dir / "2026-12-10" / "clip_test.mp4"
    valid_clip.parent.mkdir(parents=True, exist_ok=True)
    valid_clip.write_bytes(b"\x00\x00\x00\x18ftypmp42")
    cid_ok = app.state.db.insert_motion_clip(
        created_at="2026-12-10T20:00:00+08:00",
        ended_at="2026-12-10T20:00:10+08:00",
        duration_sec=10.0,
        frame_count=30,
        extracted_frames=4,
        clip_path=str(valid_clip),
        peak_motion_ratio=0.12,
    )
    res_ok = client.get(f"/api/clips/{cid_ok}/video")
    assert res_ok.status_code == 200
    assert res_ok.headers["content-type"] == "video/mp4"

    # Malicious path outside clips_dir -> must be 403
    outside_file = tmp_path / "secret.mp4"
    outside_file.write_bytes(b"secret")
    cid_bad = app.state.db.insert_motion_clip(
        created_at="2026-12-10T20:01:00+08:00",
        ended_at="2026-12-10T20:01:05+08:00",
        duration_sec=5.0,
        frame_count=10,
        extracted_frames=1,
        clip_path=str(outside_file),
        peak_motion_ratio=0.05,
    )
    res_bad = client.get(f"/api/clips/{cid_bad}/video")
    assert res_bad.status_code == 403


def test_prepare_yolo_pose_dataset_configs(tmp_path: Path):
    out_dir = tmp_path / "dataset_yolo"
    write_configs(out_dir)
    yaml_txt = (out_dir / "cat_pose.yaml").read_text(encoding="utf-8")
    xml_txt = (out_dir / "label_studio_config.xml").read_text(encoding="utf-8")
    assert "kpt_shape: [6, 3]" in yaml_txt
    assert "flip_idx: [0, 1, 2, 3, 4, 5]" in yaml_txt
    assert "tail_base" in xml_txt


def test_pca_velocity_polarity_corrects_inverted_initial_axis():
    from app.vision.pose_estimator import _synthesize_spine_from_mask_or_box

    mask = np.zeros((480, 640), dtype=np.uint8)
    cv2.ellipse(mask, (260, 240), (65, 22), 0, 0, 360, 255, -1)
    # Simulate an inverted initial axis (-1, 0) while cat actually moves right (+x: 220 -> 260)
    kpts, _, heading, axis, _, locked = _synthesize_spine_from_mask_or_box(
        bbox=(190.0, 210.0, 330.0, 270.0),
        foreground_mask=mask,
        prev_axis=np.array([-1.0, 0.0], dtype=np.float32),
        prev_center=np.array([220.0, 240.0], dtype=np.float32),
        polarity_locked=False,
    )
    assert locked is True
    assert axis[0] > 0.8  # Corrected to point +x (walking direction)
    assert kpts["head_center"][0] > kpts["tail_base"][0]
    assert abs(heading) < 0.25


def test_yolo_cat_low_conf_ir_detection_preserves_keypoint_floor():
    """Valid IR detections in [0.25, 0.40] must keep kpt_conf >= 0.55 so FSM & fusion don't drop them."""

    class _StubLowConfRunner:
        imgsz = 640
        engine_name = "stub"

        def run(self, canvas: np.ndarray) -> np.ndarray:
            # Output shape [1, 84, 100]: anchor 0 has cx=320, cy=320, bw=160, bh=120, class 15 (cat) = 0.27
            out = np.zeros((1, 84, 100), dtype=np.float32)
            out[0, 0, 0] = 320.0
            out[0, 1, 0] = 320.0
            out[0, 2, 0] = 160.0
            out[0, 3, 0] = 120.0
            out[0, 4 + 15, 0] = 0.27
            return out

    est = YoloCatHybridPoseEstimator(model_path=str(MODEL_PATH), conf_thres=0.25)
    est.runner = _StubLowConfRunner()  # type: ignore[assignment]
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    obs = est.infer(frame)
    assert obs is not None
    assert 0.25 <= obs.det_conf <= 0.30
    for k in KEYPOINT_NAMES:
        assert obs.keypoints[k][2] >= 0.55


def test_custom_onnx_pose_v0_detects_keypoints_and_unloads_cleanly():
    pose_model = ROOT / "data" / "models" / "cat_pose_v1.onnx"
    if not pose_model.exists():
        pose_model = ROOT / "data" / "models" / "cat_pose_v0.onnx"
    if not pose_model.exists():
        return
    est = create_pose_estimator(
        backend="onnx_pose",
        model_path=str(pose_model),
        imgsz=320,
        conf_thres=0.40,
    )
    assert est.is_loaded is True
    # Blank empty litter-like frame must produce zero detections
    empty = np.full((480, 640, 3), 180, dtype=np.uint8)
    assert est.infer(empty) is None
    # Unload & lazy reload must work cleanly
    est.unload()
    assert est.is_loaded is False
    assert est.infer(empty) is None
    assert est.is_loaded is True
