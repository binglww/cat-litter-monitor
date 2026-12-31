from datetime import datetime, timedelta

import cv2
import numpy as np
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app


def test_keys_and_widget(tmp_path):
    cfg = Settings(_env_file=None, data_dir=str(tmp_path), enable_worker=False,
                   auth_enabled=True, admin_password="widget-admin")
    app = create_app(cfg)
    db = app.state.db
    with TestClient(app) as admin:
        assert admin.get("/api/keys").status_code == 401
        admin.post("/api/auth/login", json={"password": "widget-admin"})
        assert admin.get("/api/widget/summary").status_code == 401
        assert admin.post("/api/keys", json={"name": "  "}).status_code == 422
        created = admin.post("/api/keys", json={"name": "  客厅  "})
        assert created.status_code == 201
        assert created.headers["cache-control"] == "no-store"
        info = created.json()
        token = info.pop("key")
        assert info["name"] == "客厅"
        assert set(info) == {"name", "created_at", "id"}
        assert admin.get("/api/keys").json() == [info]
        assert not db.has_api_key(token)

        phone = TestClient(app)
        assert phone.get("/api/widget/summary", headers={"X-API-Key": "invalid"}).status_code == 401
        phone.headers["X-API-Key"] = token
        assert phone.get("/api/keys").status_code == 401
        assert phone.get("/api/preview/raw.jpg").status_code == 401
        assert phone.post("/api/alerts/1/ack").status_code == 401
        assert phone.get("/api/widget/latest.jpg").status_code == 404
        empty = phone.get("/api/widget/summary").json()
        assert empty["recent"] == [] and empty["last_excretion_type"] is None
        assert empty["thumbnail_url"] is None and empty["hours_since_last_elim"] is None

        now = datetime.now().astimezone()
        yesterday = (now - timedelta(days=1)).isoformat()
        db.insert_event({"event_id": "old", "enter_time": yesterday, "exit_time": yesterday,
                         "status": "confirmed"})
        db.insert_event({"event_id": "new", "enter_time": now.isoformat(), "exit_time": now.isoformat(),
                         "status": "confirmed", "snapshot_squat": "test.jpg", "notes": "private"})
        db.update_event_feedback("new", "R1C2", "urine")
        db.insert_event({"event_id": "visit", "enter_time": now.isoformat(), "exit_time": now.isoformat(),
                         "status": "visit_no_elimination"})
        db.insert_alert("warning", "offline", "摄像头断流")
        cv2.imwrite(str(cfg.snapshots_dir / "test.jpg"), np.zeros((480, 640, 3), np.uint8))
        result = phone.get("/api/widget/summary?limit=1").json()
        assert result["today_confirmed_count"] == 1 and result["active_alerts_count"] == 1
        assert result["last_excretion_type"] == "urine" and result["last_elim_time"] == now.isoformat()
        assert result["recent"] == [{"excretion_type": "urine", "grid_cell": "R1C2", "exit_time": now.isoformat()}]
        assert len(phone.get("/api/widget/summary").json()["recent"]) == 2
        assert phone.get("/api/widget/summary?limit=21").status_code == 422
        assert phone.get("/api/widget/heatmap").json()["total_located"] == 1
        image = phone.get(result["thumbnail_url"])
        assert image.headers["content-type"] == "image/jpeg"
        assert cv2.imdecode(np.frombuffer(image.content, np.uint8), 1).shape == (240, 320, 3)
        assert phone.get("/api/snapshots/test.jpg").status_code == 401
        del phone.headers["X-API-Key"]
        phone.headers["Authorization"] = f"Bearer {token}"
        assert phone.get("/api/widget/summary").status_code == 200

    with TestClient(create_app(cfg)) as client:
        client.headers["Authorization"] = f"Bearer {token}"
        assert client.get("/api/widget/summary").status_code == 200
        url = f"/api/keys/{info['id']}"
        assert client.delete(url).status_code == 401
        client.post("/api/auth/login", json={"password": "widget-admin"})
        assert client.delete(url).status_code == 200
        assert client.get("/api/keys").json() == []
        for path in ("summary", "latest.jpg", "heatmap"):
            assert client.get("/api/widget/" + path).status_code == 401


def test_no_anonymous_key_management(tmp_path):
    cfg = Settings(_env_file=None, data_dir=str(tmp_path), enable_worker=False)
    with TestClient(create_app(cfg)) as client:
        assert client.get("/api/summary").status_code == 200
        assert client.post("/api/keys", json={"name": "no login"}).status_code == 403
        assert client.get("/api/widget/summary").status_code == 401
