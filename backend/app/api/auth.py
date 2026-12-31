import hashlib
import logging
import secrets
import time

from fastapi import APIRouter, HTTPException, Request, Response

from app.config import Settings
from app.db import Database
from app.schemas import LoginRequest, PasswordChange

router = APIRouter(prefix="/api/auth", tags=["auth"])
COOKIE = "clm_session"
SESSION_SECONDS = 7 * 24 * 3600


def password_hash(password: str, salt: str) -> str:
    digest = hashlib.pbkdf2_hmac("sha256", password.encode(), bytes.fromhex(salt), 600_000)
    return f"{salt}:{digest.hex()}"


def initialize_password(cfg: Settings, db: Database) -> None:
    if not cfg.reset_admin_password and db.get_password_hash():
        return
    password = cfg.admin_password.get_secret_value()
    if not password:
        password = secrets.token_urlsafe(16)
        logging.getLogger(__name__).warning("砂盆监测初始密码（请登录后修改） %s", password)
    elif len(password) < 8:
        raise ValueError("CLM_ADMIN_PASSWORD 至少需要 8 位")
    db.set_password_hash(password_hash(password, secrets.token_hex(16)))


def logged_in(request: Request) -> bool:
    token = request.cookies.get(COOKIE)
    return request.app.state.sessions.get(token, 0) > time.monotonic()


def require_login(request: Request) -> None:
    if request.app.state.settings.auth_enabled and not logged_in(request):
        raise HTTPException(401, "请先登录")


def require_admin(request: Request) -> None:
    if not request.app.state.settings.auth_enabled:
        raise HTTPException(403, "请先开启登录鉴权")
    require_login(request)


def check_password(request: Request, password: str) -> None:
    if not request.app.state.settings.auth_enabled:
        raise HTTPException(403, "未开启登录鉴权")
    stored = request.app.state.db.get_password_hash()
    salt, _ = stored.split(":")
    if not secrets.compare_digest(password_hash(password, salt), stored):
        raise HTTPException(403, "密码错误")


@router.get("/status")
def status(request: Request):
    enabled = request.app.state.settings.auth_enabled
    return {
        "enabled": enabled,
        "authenticated": enabled and logged_in(request),
        "site_name": request.app.state.db.get_system_settings().site_name,
    }


@router.post("/login")
def login(body: LoginRequest, request: Request, response: Response):
    check_password(request, body.password)
    sessions = request.app.state.sessions
    now = time.monotonic()
    for token, expiry in list(sessions.items()):
        if expiry <= now:
            sessions.pop(token, None)
    token = secrets.token_urlsafe(32)
    sessions[token] = now + SESSION_SECONDS
    response.set_cookie(
        COOKIE, token, max_age=SESSION_SECONDS, httponly=True, samesite="strict",
        secure=request.url.scheme == "https", path="/api",
    )
    return {"ok": True}


@router.post("/logout")
def logout(request: Request, response: Response):
    request.app.state.sessions.pop(request.cookies.get(COOKIE), None)
    response.delete_cookie(COOKIE, path="/api")
    return {"ok": True}


@router.put("/password")
def change_password(body: PasswordChange, request: Request, response: Response):
    require_login(request)
    check_password(request, body.password)
    if len(body.new_password) < 8:
        raise HTTPException(422, "新密码至少需要 8 位")
    request.app.state.db.set_password_hash(password_hash(body.new_password, secrets.token_hex(16)))
    request.app.state.sessions.clear()
    response.delete_cookie(COOKIE, path="/api")
    return {"ok": True}
