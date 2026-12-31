import time

from fastapi.testclient import TestClient

from app.api.auth import COOKIE
from app.config import Settings
from app.main import create_app


def test_auth_sessions_and_password_reset(tmp_path):
    cfg = Settings(_env_file=None, data_dir=str(tmp_path), enable_worker=False,
                   auth_enabled=True, admin_password="first-password")
    app = create_app(cfg)
    with TestClient(app, base_url="https://testserver") as client:
        assert client.get("/api/health").status_code == 200
        assert client.get("/api/auth/status").json() == {"enabled": True, "authenticated": False, "site_name": "史记"}
        for path in ("summary", "events", "preview/stream.mjpg", "snapshots/a.jpg", "clips",
                     "annotations", "calibration", "alerts"):
            assert client.get("/api/" + path).status_code == 401
        assert client.post("/api/alerts/1/ack").status_code == 401
        assert client.post("/api/auth/login", json={"password": "wrong"}).status_code == 403
        credentials = {"password": "first-password"}
        assert credentials["password"] not in app.state.db.get_password_hash()
        login = client.post("/api/auth/login", json=credentials)
        cookie = login.headers["set-cookie"].lower()
        assert "httponly" in cookie and "secure" in cookie and "samesite=strict" in cookie
        assert client.get("/api/summary").status_code == 200
        token = client.cookies[COOKIE]
        app.state.sessions[token] = time.monotonic() - 1
        assert client.get("/api/summary").status_code == 401
        client.post("/api/auth/login", json=credentials)
        token = client.cookies[COOKIE]
        assert client.post("/api/auth/logout").status_code == 200
        assert token not in app.state.sessions
        assert client.get("/api/summary").status_code == 401

        client.post("/api/auth/login", json=credentials)
        change = {"password": "wrong", "new_password": "new-password"}
        assert client.put("/api/auth/password", json=change).status_code == 403
        assert client.put("/api/auth/password", json=change | credentials).status_code == 200
        assert not app.state.sessions

    with TestClient(create_app(cfg)) as client:
        assert client.post("/api/auth/login", json=credentials).status_code == 403
        assert client.post("/api/auth/login", json={"password": "new-password"}).status_code == 200
    cfg.reset_admin_password = True
    with TestClient(create_app(cfg)) as client:
        assert client.post("/api/auth/login", json=credentials).status_code == 200


def test_random_initial_password_logged_once(tmp_path, caplog):
    cfg = Settings(_env_file=None, data_dir=str(tmp_path), enable_worker=False, auth_enabled=True)
    with TestClient(create_app(cfg)) as client:
        generated = caplog.messages[-1].split()[-1]
        assert client.post("/api/auth/login", json={"password": generated}).status_code == 200
    caplog.clear()
    with TestClient(create_app(cfg)):
        assert generated not in caplog.text


def test_site_name_is_public_but_only_admin_can_edit(tmp_path):
    cfg = Settings(_env_file=None, data_dir=str(tmp_path), enable_worker=False,
                   auth_enabled=True, admin_password="site-password")
    app = create_app(cfg)
    db = app.state.db
    db.set_system_settings("史记", "https://home.example.org")
    with db.connect() as conn:
        conn.execute("ALTER TABLE system_settings DROP COLUMN site_name")
    with TestClient(create_app(cfg)) as client:
        assert client.get("/api/auth/status").json()["site_name"] == "史记"
        path = "/api/system/settings"
        initial = {"site_name": "史记", "address": "https://home.example.org"}
        updated = {"site_name": "猫咪日记", "address": "https://cats.example.org"}
        assert client.get(path).status_code == 401
        assert client.put(path, json=updated).status_code == 401
        client.post("/api/auth/login", json={"password": "site-password"})
        assert client.get(path).json() == initial
        for bad in ({"site_name": "   "}, {"site_name": "猫" * 33}, {"address": "ftp://cats.example.org"}):
            assert client.put(path, json=updated | bad).status_code == 422
            assert client.get(path).json() == initial
        payload = {"site_name": "  猫咪日记  ", "address": "https://cats.example.org/"}
        assert client.put(path, json=payload).json() == updated
        assert client.get(path).json() == updated
    with TestClient(create_app(cfg)) as client:
        status = client.get("/api/auth/status").json()
        assert status == {"enabled": True, "authenticated": False, "site_name": "猫咪日记"}
