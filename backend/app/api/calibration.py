from __future__ import annotations

from fastapi import APIRouter, Request

from app.schemas import BoxRuler, CalibrationPayload, CalibrationResponse

router = APIRouter(prefix="/api/calibration", tags=["calibration"])


@router.put("/ruler", response_model=BoxRuler)
def update_ruler(request: Request, payload: BoxRuler, initialize: bool = False):
    # Import old browser settings only when no device has saved a ruler yet.
    return request.app.state.db.save_box_ruler(**payload.model_dump(), initialize=initialize)


@router.get("", response_model=CalibrationResponse)
def get_calibration(request: Request):
    return request.app.state.db.get_calibration()


@router.put("", response_model=CalibrationResponse)
def update_calibration(request: Request, payload: CalibrationPayload):
    saved = request.app.state.db.save_calibration(
        box_corners=payload.box_corners,
        frame_width=payload.frame_width,
        frame_height=payload.frame_height,
        drop_lambda=payload.drop_lambda,
        parallax_kappa=payload.parallax_kappa,
    )
    # Trigger immediate calibration reload in the in-process vision worker
    pipeline = getattr(request.app.state, "pipeline", None)
    if pipeline is not None:
        pipeline._last_cal_check_ts = -1e9
    return saved
