from __future__ import annotations

import asyncio
import sqlite3
from pathlib import Path
from typing import Optional
from urllib.parse import urlsplit

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import FileResponse, Response, StreamingResponse
from pydantic import ValidationError

from app.api.auth import require_admin
from app.schemas import AlertOut, CameraHealthOut, CameraStreamInput, DashboardSummary, MonitoringSettings, SystemSettingsInput
from app.vision.frame_source import RTSPFrameSource

router = APIRouter(prefix="/api", tags=["system"])


def _get_worker_status(request: Request) -> dict:
    pipeline = getattr(request.app.state, "pipeline", None)
    if pipeline is None:
        return {"running": False, "fsm_state": "stopped", "model_loaded": False}
    return pipeline.get_live_status()


def api_health():
    return {"status": "ok"}


@router.get("/system/settings", dependencies=[Depends(require_admin)])
def get_settings(request: Request):
    return request.app.state.db.get_system_settings()._asdict()


@router.put("/system/settings", dependencies=[Depends(require_admin)])
def save_settings(request: Request, payload: SystemSettingsInput):
    address = str(payload.address).rstrip("/") if payload.address else None
    request.app.state.db.set_system_settings(payload.site_name, address)
    return {"site_name": payload.site_name, "address": address}


@router.get("/system/models", dependencies=[Depends(require_admin)])
def list_models(request: Request):
    models_dir = (request.app.state.settings.data_path / "models").resolve()
    pose_models = []
    if models_dir.exists():
        for p in sorted(models_dir.glob("*.onnx"), key=lambda x: x.stat().st_mtime, reverse=True):
            if p.name.startswith("cat_poop"):
                continue
            st = p.stat()
            pose_models.append(
                {
                    "name": p.name,
                    "path": f"models/{p.name}",
                    "size_mb": round(st.st_size / (1024 * 1024), 1),
                }
            )
    return {
        "current_model_path": request.app.state.monitoring.model_path,
        "current_pose_backend": request.app.state.monitoring.pose_backend,
        "pose_models": pose_models,
    }


@router.get("/system/monitoring", dependencies=[Depends(require_admin)])
def get_monitoring(request: Request) -> MonitoringSettings:
    return request.app.state.monitoring


@router.patch("/system/monitoring", dependencies=[Depends(require_admin)])
def update_monitoring(request: Request, changes: dict) -> MonitoringSettings:
    state = request.app.state
    try:
        options = MonitoringSettings.model_validate(state.monitoring.model_dump() | changes)
    except ValidationError as exc:
        error = exc.errors()[0]
        message = str(error["ctx"]["error"]) if error["type"] == "value_error" else "请检查输入的数值和范围。"
        raise HTTPException(422, message) from exc
    if "model_path" in changes and options.pose_backend != "contour":
        if not options.model_path:
            raise HTTPException(422, "请选择有效的模型文件。")
        models_root = (state.settings.data_path / "models").resolve()
        candidate = (state.settings.data_path / options.model_path).resolve()
        try:
            candidate.relative_to(models_root)
        except ValueError as exc:
            raise HTTPException(422, "模型路径必须位于 data/models/ 目录内。") from exc
        if not candidate.is_file():
            raise HTTPException(422, f"模型文件不存在：{options.model_path}")
    state.db.save_monitoring(options)
    state.monitoring = options
    state.settings = state.settings.model_copy(update=options.model_dump())
    if state.pipeline is not None:
        state.pipeline.requested_settings = state.settings
    return options


@router.get("/summary", response_model=DashboardSummary)
def get_summary(request: Request):
    db = request.app.state.db
    stats = db.get_summary_stats()
    ws = _get_worker_status(request)
    stats["worker_state"] = ws.get("fsm_state", "stopped")
    if ws.get("running") and ws.get("camera_status") not in (None, "starting", "stopped"):
        stats["camera_status"] = ws["camera_status"]
    return stats


@router.get("/worker-status")
def get_worker_status(request: Request):
    return _get_worker_status(request)


@router.get("/camera/stream", dependencies=[Depends(require_admin)])
def get_camera_stream(request: Request):
    state = request.app.state
    url, transport = state.db.resolve_video_source(state.settings)
    if url and not url.startswith("rtsp://"):
        return {"host": None, "transport": transport, "editable": False}
    host = urlsplit(url).netloc.rsplit("@", 1)[-1] if url else None
    return {"host": host, "transport": transport, "editable": state.pipeline is not None}


@router.put("/camera/stream", dependencies=[Depends(require_admin)])
def save_camera_stream(request: Request, payload: CameraStreamInput):
    state = request.app.state
    pipeline = state.pipeline
    if pipeline is None or not isinstance(pipeline.source, RTSPFrameSource) or (
        pipeline.source.url and not pipeline.source.url.startswith("rtsp://")
    ):
        raise HTTPException(409, "请在实时监测模式下配置摄像头")
    current_url, current_transport = state.db.resolve_video_source(state.settings)
    url = payload.url.get_secret_value().strip() if payload.url is not None else current_url
    transport = payload.transport or current_transport
    try:
        parts = urlsplit(url)
        valid = (url.startswith("rtsp://") and parts.hostname and parts.port != 0
                 and not parts.fragment and not any(c.isspace() for c in url))
    except ValueError:
        valid = False
    if not valid:
        raise HTTPException(422, "请填写完整的 rtsp:// 地址，检查主机、端口和特殊字符")

    candidate = RTSPFrameSource(url, transport, state.settings.rtsp_timeout_sec)
    if not candidate.open():
        candidate.close()
        raise HTTPException(502, "未收到画面，请检查传输协议、地址和登录信息。原配置未更改。")
    try:
        state.db.set_camera_stream(url, transport)
    except sqlite3.Error:
        candidate.close()
        raise
    pipeline.source_changes.put(candidate)
    return {"host": parts.netloc.rsplit("@", 1)[-1], "transport": transport, "editable": True}


@router.get("/camera/health", response_model=CameraHealthOut | dict)
def get_camera_health(request: Request):
    latest = request.app.state.db.get_latest_camera_health()
    return latest if latest else {"status": "unknown"}


@router.get("/alerts", response_model=list[AlertOut])
def list_alerts(
    request: Request,
    only_unacked: bool = Query(False),
    limit: int = Query(50, ge=1, le=200),
):
    return request.app.state.db.list_alerts(only_unacked=only_unacked, limit=limit)


@router.post("/alerts/{alert_id}/ack")
def ack_alert(request: Request, alert_id: int):
    ok = request.app.state.db.ack_alert(alert_id)
    if not ok:
        raise HTTPException(status_code=404, detail="Alert not found")
    return {"acknowledged": True, "id": alert_id}


@router.get("/preview/stream.mjpg")
async def stream_mjpeg_preview(
    request: Request,
    overlay: bool = Query(True, description="Draw AI boxes, 3x3 grid and HUD"),
    fps: float = Query(4.0, ge=1.0, le=10.0),
):
    """
    Pure in-memory on-demand MJPEG preview stream.
    - Zero disk writes
    - Zero extra RTSP connections
    - Stops encoding the moment the browser tab closes or switches away
    """
    pipeline = getattr(request.app.state, "pipeline", None)
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Vision worker is not running")

    interval = 1.0 / fps

    async def frame_generator():
        last_seq: Optional[int] = None
        idle_ticks = 0
        while True:
            if await request.is_disconnected():
                break
            encoded = await asyncio.to_thread(pipeline.get_live_jpeg, overlay, 78)
            if encoded is not None:
                jpg_bytes, seq = encoded
                # Emit when new frame arrives or periodically to keep browser stream alive
                if seq != last_seq or idle_ticks >= 4:
                    last_seq = seq
                    idle_ticks = 0
                    yield (
                        b"--frame\r\n"
                        b"Content-Type: image/jpeg\r\n"
                        + f"Content-Length: {len(jpg_bytes)}\r\n\r\n".encode("ascii")
                        + jpg_bytes
                        + b"\r\n"
                    )
                else:
                    idle_ticks += 1
            await asyncio.sleep(interval)

    return StreamingResponse(
        frame_generator(),
        media_type="multipart/x-mixed-replace; boundary=frame",
        headers={"Cache-Control": "no-store, no-cache, must-revalidate"},
    )


@router.get("/preview/latest.jpg")
def get_latest_preview(request: Request):
    pipeline = getattr(request.app.state, "pipeline", None)
    if pipeline is None:
        raise HTTPException(status_code=404, detail="No live preview available")
    encoded = pipeline.get_live_jpeg(overlay=True, quality=82)
    if encoded is None:
        raise HTTPException(status_code=404, detail="No preview frame available yet")
    return Response(
        content=encoded[0],
        media_type="image/jpeg",
        headers={"Cache-Control": "no-store"},
    )


@router.get("/preview/raw.jpg")
def get_latest_raw_preview(request: Request):
    pipeline = getattr(request.app.state, "pipeline", None)
    if pipeline is None:
        raise HTTPException(status_code=404, detail="No live preview available")
    encoded = pipeline.get_live_jpeg(overlay=False, quality=85)
    if encoded is None:
        raise HTTPException(status_code=404, detail="No preview frame available yet")
    return Response(
        content=encoded[0],
        media_type="image/jpeg",
        headers={"Cache-Control": "no-store"},
    )


@router.post("/preview/capture-once")
def capture_once(request: Request):
    """Return latest in-memory frame metadata without touching disk or opening extra RTSP streams."""
    pipeline = getattr(request.app.state, "pipeline", None)
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Vision worker is not running")
    meta = pipeline.get_live_frame_meta()
    if meta is None:
        raise HTTPException(status_code=503, detail="Waiting for first frame from camera")
    return {"ok": True, **meta}


def snapshot_path(request: Request, filename: str) -> Path:
    safe_name = Path(filename).name
    if safe_name != filename or not safe_name.lower().endswith((".jpg", ".jpeg", ".png")):
        raise HTTPException(status_code=400, detail="Invalid snapshot filename")
    root = request.app.state.settings.snapshots_dir.resolve()
    path = (root / safe_name).resolve()
    try:
        path.relative_to(root)
    except ValueError:
        raise HTTPException(status_code=403, detail="Snapshot path outside allowed directory")
    if not path.exists():
        raise HTTPException(status_code=404, detail="Snapshot not found")
    return path


@router.get("/snapshots/{filename}")
def get_snapshot(request: Request, filename: str):
    path = snapshot_path(request, filename)
    media_type = "image/png" if path.suffix.lower() == ".png" else "image/jpeg"
    return FileResponse(str(path), media_type=media_type)
