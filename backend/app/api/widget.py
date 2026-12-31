import hashlib
import secrets

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response
from fastapi.security import APIKeyHeader, HTTPAuthorizationCredentials, HTTPBearer

from app.api import auth, events, system
from app.schemas import ApiKeyCreate, HeatmapResponse, WidgetSummary
from app.thumbnails import thumbnail_jpeg


def require_key(
    request: Request,
    api_key: str | None = Depends(APIKeyHeader(name="X-API-Key", auto_error=False)),
    bearer: HTTPAuthorizationCredentials | None = Depends(HTTPBearer(auto_error=False)),
) -> None:
    token = api_key or (bearer.credentials if bearer else None)
    if not token or not request.app.state.db.has_api_key(hashlib.sha256(token.encode()).hexdigest()):
        raise HTTPException(401, "API Key 无效或已吊销")


keys = APIRouter(prefix="/api/keys", tags=["keys"], dependencies=[Depends(auth.require_admin)])
router = APIRouter(prefix="/api/widget", tags=["widget"], dependencies=[Depends(require_key)])


@keys.get("")
def list_keys(request: Request):
    return request.app.state.db.list_api_keys()


@keys.post("", status_code=201)
def create_key(body: ApiKeyCreate, request: Request, response: Response):
    token = "clm_" + secrets.token_urlsafe(32)
    info = request.app.state.db.create_api_key(body.name, hashlib.sha256(token.encode()).hexdigest())
    response.headers["Cache-Control"] = "no-store"
    return {**info, "key": token}


@keys.delete("/{key_id}")
def revoke_key(key_id: int, request: Request):
    if not request.app.state.db.revoke_api_key(key_id):
        raise HTTPException(404, "API Key 不存在")
    return {"ok": True}


@router.get("/summary", response_model=WidgetSummary)
def summary(request: Request, response: Response, limit: int = Query(5, ge=1, le=20)):
    stats = system.get_summary(request)
    recent = request.app.state.db.widget_events(limit)
    latest = recent[0] if recent else None
    response.headers["Cache-Control"] = "no-store"
    return {
        **stats,
        "last_excretion_type": latest["excretion_type"] if latest else None,
        "recent": recent,
        "camera_online": stats["camera_status"] in ("ok", "blurry", "dark", "occluded"),
        "thumbnail_url": "/api/widget/latest.jpg" if latest and latest["snapshot"] else None,
    }


@router.get("/latest.jpg")
def latest_thumbnail(request: Request):
    latest = request.app.state.db.widget_events(1)
    if not latest or not latest[0]["snapshot"]:
        raise HTTPException(404, "最近一次排泄没有快照")
    path = system.snapshot_path(request, latest[0]["snapshot"])
    jpeg = thumbnail_jpeg(path)
    if jpeg is None:
        raise HTTPException(404, "快照不可读")
    return Response(jpeg, media_type="image/jpeg", headers={"Cache-Control": "no-store"})


router.get("/heatmap", response_model=HeatmapResponse)(events.get_heatmap)
