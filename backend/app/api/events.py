from __future__ import annotations

from typing import Literal, Optional

from fastapi import APIRouter, HTTPException, Query, Request

from app.schemas import (
    DailyTrendPoint,
    EventOut,
    HeatmapResponse,
    ManualFeedbackPayload,
)

router = APIRouter(prefix="/api", tags=["events"])


@router.get("/events", response_model=list[EventOut])
def list_events(
    request: Request,
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
    status: Optional[Literal["confirmed", "visit_no_elimination", "suspected_straining", "interrupted"]] = Query(None),
):
    return request.app.state.db.list_events(limit=limit, offset=offset, status=status)


@router.get("/events/{event_id}", response_model=EventOut)
def get_event(request: Request, event_id: str):
    ev = request.app.state.db.get_event(event_id)
    if ev is None:
        raise HTTPException(status_code=404, detail="Event not found")
    return ev


@router.post("/events/{event_id}/feedback", response_model=EventOut)
def submit_feedback(request: Request, event_id: str, payload: ManualFeedbackPayload):
    updated = request.app.state.db.update_event_feedback(
        event_id=event_id,
        grid_cell=payload.grid_cell,
        secondary_grid_cell=payload.secondary_grid_cell,
        excretion_type=payload.excretion_type,
        notes=payload.notes,
        x=payload.x,
        y=payload.y,
        secondary_x=payload.secondary_x,
        secondary_y=payload.secondary_y,
    )
    if updated is None:
        raise HTTPException(status_code=404, detail="Event not found")
    return updated


@router.get("/analytics/heatmap", response_model=HeatmapResponse)
def get_heatmap(request: Request, days: int = Query(30, ge=1, le=365)):
    return request.app.state.db.get_heatmap(days=days)


@router.get("/analytics/trends", response_model=list[DailyTrendPoint])
def get_daily_trends(request: Request, days: int = Query(14, ge=1, le=180)):
    return request.app.state.db.get_daily_trends(days=days)
