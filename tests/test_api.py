from pathlib import Path

from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app


def test_shared_box_ruler(tmp_path: Path):
    settings = Settings(data_dir=str(tmp_path / "data"), enable_worker=False, auth_enabled=False)
    desktop = TestClient(create_app(settings))
    mobile = TestClient(create_app(settings))
    path = "/api/calibration/ruler"
    corners = desktop.get("/api/calibration").json()
    assert desktop.get("/api/summary").json()["box_ruler"] is None
    old = {"width_cm": 72, "depth_cm": 50, "entrance_side": "left"}
    new = {"width_cm": 90, "depth_cm": 65, "entrance_side": "bottom"}
    assert desktop.put(path + "?initialize=true", json=old).json() == old
    assert mobile.get("/api/summary").json()["box_ruler"] == old
    assert mobile.put(path + "?initialize=true", json=new).json() == old
    assert mobile.put(path, json=new).json() == new
    assert desktop.get("/api/calibration").json() == corners
    assert desktop.put("/api/calibration", json=corners).status_code == 200
    for invalid in ({"width_cm": 29}, {"depth_cm": 151}, {"entrance_side": "upper"}):
        assert desktop.put(path, json={**new, **invalid}).status_code == 422
    restarted = TestClient(create_app(settings))
    assert restarted.get("/api/summary").json()["box_ruler"] == new


def test_api_calibration_feedback_alerts_and_security(tmp_path: Path):
    settings = Settings(_env_file=None, data_dir=str(tmp_path / "data"), enable_worker=False)
    app = create_app(settings=settings)
    client = TestClient(app)

    assert client.get("/api/health").json() == {"status": "ok"}

    # Update calibration
    cal_payload = {
        "box_corners": [[100, 50], [500, 55], [510, 410], [95, 405]],
        "frame_width": 640,
        "frame_height": 480,
        "drop_lambda": 0.75,
        "parallax_kappa": 0.12,
    }
    res_cal = client.put("/api/calibration", json=cal_payload)
    assert res_cal.status_code == 200
    assert res_cal.json()["drop_lambda"] == 0.75
    assert client.get("/api/calibration").json()["parallax_kappa"] == 0.12

    # Insert an event and test manual ground-truth feedback
    db = app.state.db
    db.insert_event(
        {
            "event_id": "evt_test001",
            "enter_time": "2026-12-10T20:00:00+08:00",
            "elim_start_time": "2026-12-10T20:00:10+08:00",
            "elim_end_time": "2026-12-10T20:00:25+08:00",
            "exit_time": "2026-12-10T20:00:40+08:00",
            "duration_sec": 15.0,
            "total_visit_sec": 40.0,
            "confidence": 0.88,
            "status": "confirmed",
        },
        {"x": 0.2, "y": 0.2, "grid_cell": "R1C1", "grid_row": 0, "grid_col": 0, "confidence": 0.8, "method": "pose_sand_verified"},
    )

    fb = client.post(
        "/api/events/evt_test001/feedback",
        json={"grid_cell": "R1C2", "excretion_type": "urine", "notes": "靠近上沿"},
    )
    assert fb.status_code == 200
    body = fb.json()
    assert body["excretion_type"] == "urine"
    assert body["location"]["manual_feedback_cell"] == "R1C2"

    # Both urine + feces feedback with two separate cells must both count in heatmap
    fb_both = client.post(
        "/api/events/evt_test001/feedback",
        json={"grid_cell": "R3C2", "secondary_grid_cell": "R2C3", "excretion_type": "both", "notes": "先尿后拉"},
    )
    assert fb_both.status_code == 200
    b_body = fb_both.json()
    assert b_body["excretion_type"] == "both"
    assert len(b_body["location"]["multi_frame_stats"]["manual_feedback"]) == 2
    hm = client.get("/api/analytics/heatmap?days=30").json()
    assert hm["total_located"] == 2
    assert {c["grid_cell"]: c["count"] for c in hm["cells"] if c["count"] > 0} == {"R3C2": 1, "R2C3": 1}

    # Alerts lifecycle
    aid = db.insert_alert("critical", "frequent_litter_visits", "测试告警")
    alerts = client.get("/api/alerts?only_unacked=true").json()
    assert len(alerts) == 1 and alerts[0]["id"] == aid
    assert client.post(f"/api/alerts/{aid}/ack").status_code == 200
    assert client.get("/api/alerts?only_unacked=true").json() == []

    # Degenerate calibration corners (duplicate/collinear points) must be rejected with 422
    bad_cal = {
        "box_corners": [[100, 100], [100, 100], [200, 200], [200, 200]],
        "frame_width": 640,
        "frame_height": 480,
    }
    assert client.put("/api/calibration", json=bad_cal).status_code == 422

    # When worker is disabled, /api/worker-status reports running=False, fsm_state='stopped'
    ws_res = client.get("/api/worker-status").json()
    assert ws_res["running"] is False
    assert ws_res["fsm_state"] == "stopped"

    # Path traversal protection on snapshot endpoint
    assert client.get("/api/snapshots/..%2F..%2Fetc%2Fpasswd").status_code in (400, 404)


def test_annotations_crud_yolo_label_sync_and_export(tmp_path: Path):
    import json

    settings = Settings(_env_file=None, data_dir=str(tmp_path / "data"), enable_worker=False)
    app = create_app(settings=settings)
    client = TestClient(app)

    # Seed 10 prelabeled cat images + 2 negatives in manifest
    img_dir = settings.dataset_raw_dir / "2026-12-11"
    img_dir.mkdir(parents=True, exist_ok=True)
    items = []
    for i in range(12):
        fname = f"sample_20261211_12000{i:02d}_abc123_{i:03d}.jpg"
        (img_dir / fname).write_bytes(b"\xff\xd8\xff\xe0testjpeg")
        is_neg = i >= 10
        items.append(
            {
                "id": f"id_{i:02d}",
                "rel_path": f"2026-12-11/{fname}",
                "filename": fname,
                "clip_hex": "abc123",
                "event_id": None if is_neg else "evt_demo",
                "width": 640,
                "height": 480,
                "status": "negative" if is_neg else "prelabeled",
                "source": "auto_negative_clip" if is_neg else "yolo_cat",
                "det_conf": 0.0 if is_neg else 0.72,
                "bbox": None if is_neg else [100.0, 100.0, 300.0, 340.0],
                "keypoints": None
                if is_neg
                else [
                    [200.0, 130.0, 2],
                    [200.0, 160.0, 2],
                    [200.0, 200.0, 2],
                    [200.0, 250.0, 2],
                    [200.0, 290.0, 2],
                    [200.0, 320.0, 2],
                ],
            }
        )
    (settings.annotations_dir / "manifest.json").write_text(
        json.dumps({"version": 1, "items": items}), encoding="utf-8"
    )

    res = client.get("/api/annotations")
    assert res.status_code == 200
    assert res.json()["counts"]["prelabeled"] == 10
    assert res.json()["counts"]["negative"] == 2

    # Image streaming works
    img_res = client.get("/api/annotations/image/id_00")
    assert img_res.status_code == 200
    assert img_res.headers["content-type"] == "image/jpeg"

    # Verify all 10 cat frames and check YOLO pose .txt format (1 class + 4 box + 6*3 kpts = 23 tokens)
    for i in range(10):
        upd = client.put(
            f"/api/annotations/id_{i:02d}",
            json={
                "status": "verified",
                "bbox": [128.0, 96.0, 320.0, 336.0],
                "keypoints": [
                    [224.0, 120.0, 2],
                    [224.0, 156.0, 2],
                    [224.0, 192.0, 2],
                    [224.0, 240.0, 2],
                    [224.0, 288.0, 1],
                    [0.0, 0.0, 0],
                ],
            },
        )
        assert upd.status_code == 200

    lbl_file = settings.labels_yolo_dir / "sample_20261211_1200000_abc123_000.txt"
    tokens = lbl_file.read_text(encoding="utf-8").strip().split()
    assert len(tokens) == 23
    assert tokens[0] == "0"
    assert tokens[-3:] == ["0.000000", "0.000000", "0"]

    # Export dataset split
    exp = client.post("/api/annotations/export")
    assert exp.status_code == 200
    exp_data = exp.json()
    assert exp_data["cat_count"] == 10
    assert exp_data["negative_count"] == 2
    assert exp_data["train_count"] + exp_data["val_count"] == 12
    assert Path(exp_data["dataset_yaml"]).exists()
