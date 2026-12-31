from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import FileResponse

from app.schemas import MotionClipOut

router = APIRouter(prefix="/api/clips", tags=["clips"])


@router.get("", response_model=list[MotionClipOut])
def list_clips(request: Request, limit: int = Query(50, ge=1, le=200)):
    return request.app.state.db.list_motion_clips(limit=limit)


@router.get("/{clip_id}/video")
def stream_clip_video(request: Request, clip_id: int):
    clip = request.app.state.db.get_motion_clip(clip_id)
    if clip is None:
        raise HTTPException(status_code=404, detail="Clip not found")

    clips_root = request.app.state.settings.clips_dir.resolve()
    raw_path = Path(clip["clip_path"])
    # Support portable relative paths (preferred) and legacy absolute paths inside clips_root
    clip_path = raw_path.resolve() if raw_path.is_absolute() else (clips_root / raw_path).resolve()
    try:
        clip_path.relative_to(clips_root)
    except ValueError:
        raise HTTPException(status_code=403, detail="Clip path outside allowed clips directory")

    if not clip_path.exists() or clip_path.suffix.lower() != ".mp4":
        raise HTTPException(status_code=404, detail="Clip video file missing")
    return FileResponse(str(clip_path), media_type="video/mp4")
