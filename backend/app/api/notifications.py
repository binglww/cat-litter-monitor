import time

from fastapi import APIRouter, Depends, HTTPException, Request, Response

from app.api.auth import require_admin
from app.db import utc_now_iso
from app.notifications.channels import send
from app.notifications.templates import previews, test_notice
from app.schemas import PushChannel

router = APIRouter(prefix="/api/notifications", tags=["notifications"], dependencies=[Depends(require_admin)])
images = APIRouter(prefix="/api/notifications", tags=["notifications"])


@images.get("/thumbnail/{token}")
def thumbnail(token: str, request: Request):
    # Only a random, short-lived capability can retrieve this single resized image.
    service = request.app.state.notifications
    with service.image_lock:
        item = service.images.get(token)
    if not item or item[0] <= time.monotonic():
        raise HTTPException(404, "缩略图已失效")
    return Response(item[1], media_type="image/jpeg", headers={"Cache-Control": "no-store"})


@router.get("")
def list_channels(request: Request, response: Response):
    response.headers["Cache-Control"] = "no-store"
    result = []
    for row in request.app.state.db.list_push_channels():
        channel = PushChannel.model_validate_json(row["config"])
        result.append({
            **channel.model_dump(exclude={"endpoint"}),
            "id": row["id"],
            "last_sent_at": row["last_sent_at"],
            "last_error": row["last_error"],
        })
    return result


def resolve_channel(body: PushChannel, request: Request) -> PushChannel:
    if body.id is None:
        return body
    config = request.app.state.db.get_push_config(body.id)
    if not config:
        raise HTTPException(404, "没有找到该渠道")
    saved = PushChannel.model_validate_json(config)
    if body.kind != saved.kind:
        raise HTTPException(422, "请新建其他类型的渠道")
    if not body.endpoint:
        body.endpoint = saved.endpoint
    return body


@router.put("")
def save_channel(request: Request, channel: PushChannel = Depends(resolve_channel)):
    channel_id = request.app.state.db.save_push_channel(channel.id, channel.model_dump_json(exclude={"id"}))
    return {"id": channel_id}


@router.delete("/{channel_id}")
def delete_channel(channel_id: int, request: Request):
    if not request.app.state.db.delete_push_channel(channel_id):
        raise HTTPException(404, "没有找到该渠道")
    return {"ok": True}


@router.get("/preview")
def preview(request: Request):
    cfg = request.app.state.monitoring
    return [
        {"event": n.event, "title": n.title, "body": n.body, "priority": n.priority, "path": n.path}
        for n in previews(cfg)
    ]


@router.post("/test")
def test_channel(request: Request, channel: PushChannel = Depends(resolve_channel)):
    settings = request.app.state.db.get_system_settings()
    notice = test_notice(utc_now_iso(), channel.name, settings.site_name)
    error = send(channel, notice, settings)
    if error:
        raise HTTPException(502, error)
    return {"ok": True}
