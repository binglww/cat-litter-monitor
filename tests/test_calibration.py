import numpy as np

from app.vision.calibration import LitterBoxCalibrator


def test_homography_roundtrip_and_grid_mapping():
    cal = LitterBoxCalibrator(
        box_corners=[[100.0, 60.0], [520.0, 70.0], [540.0, 420.0], [90.0, 410.0]],
        frame_width=640,
        frame_height=480,
    )
    for nx, ny in [(0.15, 0.2), (0.5, 0.5), (0.85, 0.88)]:
        px, py = cal.norm_to_pixel(nx, ny)
        nx2, ny2 = cal.pixel_to_norm(px, py)
        assert abs(nx2 - nx) < 1e-3
        assert abs(ny2 - ny) < 1e-3

    assert cal.norm_to_grid(0.1, 0.1) == ("R1C1", 0, 0)
    assert cal.norm_to_grid(0.5, 0.5) == ("R2C2", 1, 1)
    assert cal.norm_to_grid(0.95, 0.95) == ("R3C3", 2, 2)
    assert cal.norm_to_grid(-0.1, 0.5) == ("unknown", None, None)
    assert cal.norm_to_grid(0.5, 1.1) == ("unknown", None, None)


def test_warp_and_roi_mask():
    cal = LitterBoxCalibrator([[100, 60], [500, 60], [500, 420], [100, 420]], 640, 480)
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    patch = cal.warp_box_patch(frame, size=240)
    assert patch.shape == (240, 240, 3)

    mask = cal.roi_mask(frame.shape, expand_ratio=0.1)
    assert mask.shape == (480, 640)
    assert mask[240, 300] == 255
    assert mask[5, 5] == 0
