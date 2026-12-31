import shutil
import sys
from types import SimpleNamespace

import cv2
import numpy as np

from app.vision.collector import MotionClipCollector
from app.vision.frame_source import FramePacket
from app.vision.pose_estimator import OnnxRunner
from app.vision.post_squat import PostSquatCapture


def test_ort_reuses_rgb_input_and_disables_spin(tmp_path, monkeypatch):
    entries = {}
    options = SimpleNamespace(add_session_config_entry=entries.__setitem__)
    session = SimpleNamespace(
        get_inputs=lambda: [SimpleNamespace(name="image", shape=[1, 3, 4, 4])],
        run=lambda outputs, feed: [feed["image"]],
    )
    monkeypatch.setitem(sys.modules, "onnxruntime", SimpleNamespace(
        SessionOptions=lambda: options,
        GraphOptimizationLevel=SimpleNamespace(ORT_ENABLE_ALL=True),
        InferenceSession=lambda *args, **kwargs: session,
    ))
    monkeypatch.setattr(cv2, "setNumThreads", lambda n: None)
    model = tmp_path / "test.onnx"
    model.touch()
    runner = OnnxRunner(model)
    assert options.intra_op_num_threads == 2 and options.inter_op_num_threads == 1
    assert entries == {"session.intra_op.allow_spinning": "0", "session.inter_op.allow_spinning": "0"}
    frame = np.arange(48, dtype=np.uint8).reshape(4, 4, 3)
    blob = runner.run(frame)
    reference = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    np.testing.assert_array_equal(blob[0], reference.transpose(2, 0, 1))
    assert blob.flags.c_contiguous and runner.run(frame) is blob


def test_recent_frames_retain_only_scoring_window():
    capture = PostSquatCapture()
    for i in range(12):
        capture.buffer(FramePacket(np.zeros((8, 8, 3), np.uint8), i / 2, "", i))
    assert [p.frame_index for p in capture._recent] == list(range(5, 12))


def test_opencv_recorder_without_ffmpeg(tmp_path):
    collector = MotionClipCollector(tmp_path, tmp_path, auto_extract_frames=False)
    collector._ffmpeg_bin = None
    for i in range(4):
        packet = FramePacket(np.full((48, 64, 3), 30 * i, np.uint8), i, f"2026-01-01T01:00:0{i}", i)
        collector.update(packet, i >= 2, 0.1)
    clip = collector.flush(packet)
    assert clip.frame_count == 4
    cap = cv2.VideoCapture(str(tmp_path / clip.clip_path))
    assert all(cap.read()[0] for _ in range(4))
    cap.release()
    assert not collector.is_recording and collector._last_packet is None


def test_failed_encoder_never_publishes_a_partial_clip(tmp_path):
    collector = MotionClipCollector(tmp_path, tmp_path, auto_extract_frames=False)
    collector._ffmpeg_bin = shutil.which("false")
    packet = FramePacket(np.zeros((48, 64, 3), np.uint8), 0, "2026-01-01T01:00:00", 0)
    collector.update(packet, True, 0.5)
    assert collector.flush(packet) is None
    assert not collector.is_recording and collector.active_clip_path is None
    assert not list(tmp_path.rglob("*.mp4"))
