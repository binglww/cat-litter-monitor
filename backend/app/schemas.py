from __future__ import annotations

import math
from typing import Annotated, Any, Literal, Optional

from pydantic import AnyHttpUrl, BaseModel, ConfigDict, Field, SecretStr, field_validator, model_validator

KEYPOINT_NAMES = [
    "head_center",
    "neck_shoulder",
    "spine_mid",
    "hip_center",
    "tail_base",
    "tail_mid",
]


def _polygon_area_and_convex(pts: list[list[float]]) -> tuple[float, bool]:
    """Pure-Python shoelace area + cross-product convexity check (avoids loading cv2/numpy in web-api)."""
    n = len(pts)
    if n < 3:
        return 0.0, False
    area2 = 0.0
    sign = 0
    for i in range(n):
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % n]
        x3, y3 = pts[(i + 2) % n]
        area2 += x1 * y2 - x2 * y1
        cross = (x2 - x1) * (y3 - y2) - (y2 - y1) * (x3 - x2)
        if abs(cross) <= 1e-6:
            return 0.0, False
        cur_sign = 1 if cross > 0 else -1
        if sign == 0:
            sign = cur_sign
        elif cur_sign != sign:
            return abs(area2) * 0.5, False
    return abs(area2) * 0.5, True


class ApiKeyCreate(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)
    name: str = Field(min_length=1, max_length=64)


class WidgetEvent(BaseModel):
    exit_time: str
    excretion_type: str
    grid_cell: str


class WidgetSummary(BaseModel):
    today_confirmed_count: int
    hours_since_last_elim: float | None
    last_elim_time: str | None
    last_excretion_type: str | None
    recent: list[WidgetEvent]
    camera_status: str
    camera_online: bool
    active_alerts_count: int
    thumbnail_url: str | None


class LoginRequest(BaseModel):
    password: str


class PasswordChange(LoginRequest):
    new_password: str


class Point2D(BaseModel):
    x: float
    y: float
    conf: float = 1.0


class CalibrationPayload(BaseModel):
    # 4 inner sand-surface corners in pixel coordinates: [TL, TR, BR, BL]
    box_corners: list[list[float]] = Field(
        ..., min_length=4, max_length=4, description="4 corners [TL, TR, BR, BL] in pixels"
    )
    frame_width: int = Field(640, ge=64, le=7680)
    frame_height: int = Field(480, ge=64, le=4320)
    drop_lambda: float = Field(0.70, ge=0.0, le=1.2)
    parallax_kappa: float = Field(0.10, ge=0.0, le=0.35)

    @field_validator("box_corners")
    @classmethod
    def validate_corners_shape(cls, v: list[list[float]]) -> list[list[float]]:
        if len(v) != 4:
            raise ValueError("box_corners must contain exactly 4 points [TL, TR, BR, BL]")
        for pt in v:
            if len(pt) != 2 or not (math.isfinite(pt[0]) and math.isfinite(pt[1])):
                raise ValueError("Each corner must be a finite [x, y] pair")
        return v

    @model_validator(mode="after")
    def validate_convex_quad(self) -> "CalibrationPayload":
        for x, y in self.box_corners:
            if x < -self.frame_width or x > self.frame_width * 2:
                raise ValueError("Corner x coordinate out of reasonable frame bounds")
            if y < -self.frame_height or y > self.frame_height * 2:
                raise ValueError("Corner y coordinate out of reasonable frame bounds")
        area, convex = _polygon_area_and_convex(self.box_corners)
        if area < 100.0 or not convex:
            raise ValueError("box_corners must form a non-degenerate convex quadrilateral (area >= 100px)")
        return self


class CalibrationResponse(CalibrationPayload):
    updated_at: Optional[str] = None


class LocationEstimateOut(BaseModel):
    x: Optional[float] = None
    y: Optional[float] = None
    grid_cell: str = "unknown"
    grid_row: Optional[int] = None
    grid_col: Optional[int] = None
    confidence: float = 0.0
    method: str = "unknown"
    keypoints_summary: Optional[dict[str, Any]] = None
    multi_frame_stats: Optional[dict[str, Any]] = None
    sand_diff_result: Optional[dict[str, Any]] = None
    manual_feedback_cell: Optional[str] = None


class EventOut(BaseModel):
    event_id: str
    enter_time: str
    elim_start_time: Optional[str] = None
    elim_end_time: Optional[str] = None
    exit_time: str
    duration_sec: float
    total_visit_sec: float
    confidence: float
    status: str  # confirmed | visit_no_elimination | suspected_straining | interrupted
    excretion_type: str = "unknown"  # unknown | urine | feces
    snapshot_enter: Optional[str] = None
    snapshot_squat: Optional[str] = None
    snapshot_post_squat: Optional[str] = None
    snapshot_before: Optional[str] = None
    snapshot_after: Optional[str] = None
    clip_path: Optional[str] = None
    notes: Optional[str] = None
    location: Optional[LocationEstimateOut] = None


class ManualFeedbackPayload(BaseModel):
    grid_cell: str = Field(..., pattern=r"^(R[1-3]C[1-3]|unknown)$")
    secondary_grid_cell: Optional[str] = Field(None, pattern=r"^(R[1-3]C[1-3]|unknown)$")
    excretion_type: Optional[str] = Field(None, pattern=r"^(unknown|urine|feces|both)$")
    notes: Optional[str] = None
    x: Optional[float] = Field(None, ge=0.0, le=1.0)
    y: Optional[float] = Field(None, ge=0.0, le=1.0)
    secondary_x: Optional[float] = Field(None, ge=0.0, le=1.0)
    secondary_y: Optional[float] = Field(None, ge=0.0, le=1.0)


class AlertOut(BaseModel):
    id: int
    created_at: str
    severity: str  # info | warning | critical
    alert_type: str
    message: str
    acknowledged: bool = False


class CameraHealthOut(BaseModel):
    id: int
    recorded_at: str
    status: str  # ok | offline | dark | blurry | occluded
    fps: float
    mean_luma: float
    blur_score: float
    detail: Optional[str] = None


class MotionClipOut(BaseModel):
    id: int
    created_at: str
    ended_at: str
    duration_sec: float
    frame_count: int
    extracted_frames: int
    clip_path: str
    peak_motion_ratio: float
    event_id: Optional[str] = None


class HeatmapCell(BaseModel):
    grid_cell: str
    row: int
    col: int
    count: int
    ratio: float


class HeatmapResponse(BaseModel):
    days: int
    total_located: int
    unknown_count: int
    cells: list[HeatmapCell]


class DailyTrendPoint(BaseModel):
    date: str
    confirmed_count: int
    urine_count: int
    feces_count: int
    visit_count: int
    avg_duration_sec: float


class BoxRuler(BaseModel):
    width_cm: int = Field(ge=30, le=150)
    depth_cm: int = Field(ge=30, le=150)
    entrance_side: Literal["none", "top", "bottom", "left", "right"]


class DashboardSummary(BaseModel):
    box_ruler: BoxRuler | None
    today_confirmed_count: int
    today_urine_count: int
    today_feces_count: int
    today_visit_count: int
    today_avg_duration_sec: float
    last_elim_time: Optional[str] = None
    hours_since_last_elim: Optional[float] = None
    camera_status: str
    camera_uptime_24h_pct: float
    active_alerts_count: int
    worker_state: str
    total_clips_collected: int
    total_dataset_frames: int


PushEvent = Literal["visit", "frequent", "no_elimination", "offline", "online", "camera"]
ClockTime = Annotated[str, Field(pattern=r"^([01]\d|2[0-3]):[0-5]\d$")]


class MonitoringSettings(BaseModel):
    model_config = ConfigDict(from_attributes=True, extra="forbid", allow_inf_nan=False, strict=True)

    record_clips: bool
    motion_area_ratio: float = Field(gt=0, le=1)
    preroll_seconds: float = Field(ge=0, le=60)
    postroll_seconds: float = Field(ge=0)
    max_clip_seconds: float = Field(gt=0)
    clip_retention_days: int = Field(ge=1, le=36500)
    snapshot_retention_days: int = Field(ge=1, le=36500)
    health_log_retention_days: int = Field(ge=1, le=36500)

    frequent_visit_window_min: int = Field(ge=1, le=525600)
    frequent_visit_threshold: int = Field(ge=2)
    no_elim_alert_hours: float = Field(gt=0, le=8760)
    camera_health_interval_sec: float = Field(ge=1)
    camera_offline_alert_sec: int = Field(ge=1, le=86400)

    idle_fps: float = Field(ge=0.5, le=60)
    active_fps: float = Field(ge=1, le=60)
    auto_extract_dataset_frames: bool
    dataset_sample_interval_sec: float = Field(gt=0)

    enter_confirm_sec: float = Field(gt=0)
    squat_confirm_sec: float = Field(gt=0)
    exit_grace_sec: float = Field(ge=0)
    stillness_std_max: float = Field(gt=0)
    spine_compression_ratio: float = Field(gt=0, le=1)
    anterior_flow_dig_threshold: float = Field(gt=0)

    pose_backend: Literal["onnx_pose", "yolo_cat", "ncnn_pose", "contour"] = "onnx_pose"
    model_path: str = ""
    cat_conf_thres: float = Field(default=0.35, gt=0, lt=1)

    @model_validator(mode="after")
    def check_clip_length(self):
        if self.max_clip_seconds <= self.preroll_seconds:
            raise ValueError("单段最长时长必须大于预录时长")
        return self


class CameraStreamInput(BaseModel):
    url: SecretStr | None = None
    transport: Literal["tcp", "udp"] | None = None


class SystemSettingsInput(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)
    site_name: str = Field(min_length=1, max_length=32)
    address: AnyHttpUrl | None

    @field_validator("address")
    @classmethod
    def check_address(cls, url: AnyHttpUrl | None) -> AnyHttpUrl | None:
        if url and (url.username or url.password or url.port == 0 or url.query is not None or url.fragment is not None):
            raise ValueError("系统地址不能包含登录信息、查询参数、片段或无效端口")
        return url


class PushChannel(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    id: int | None = Field(None, gt=0)
    name: str = Field(min_length=1, max_length=48)
    kind: Literal["bark", "webhook"]
    endpoint: AnyHttpUrl | None = Field(None, repr=False)
    format: Literal["json", "wecom", "feishu", "dingtalk", "serverchan", "gotify", "ntfy", "telegram"] = "json"
    chat_id: str | None = Field(None, max_length=128)
    enabled: bool = True
    events: list[PushEvent] = Field(min_length=1)
    quiet_start: ClockTime | None = None
    quiet_end: ClockTime | None = None
    thumbnail: bool = False
    include_link: bool = True
    allow_important: bool = False

    @model_validator(mode="after")
    def check_channel(self):
        if self.id is None and not self.endpoint:
            raise ValueError("请填写推送地址")
        url = self.endpoint
        if url and (url.username or url.password or url.fragment or url.port == 0):
            raise ValueError("地址不能包含登录信息、片段或无效端口")
        if self.kind == "bark" and self.endpoint:
            if not self.endpoint.path.strip("/") or self.endpoint.query:
                raise ValueError("请填写包含设备密钥的 Bark 地址")
        if self.format == "telegram" and not self.chat_id:
            raise ValueError("请填写 Telegram 会话 ID")
        if self.format != "json" and (self.kind != "webhook" or self.thumbnail):
            raise ValueError("机器人文本格式不支持配图")
        if (self.quiet_start or self.quiet_end) and (
            not self.quiet_start or not self.quiet_end or self.quiet_start == self.quiet_end
        ):
            raise ValueError("请设置不同的免打扰开始和结束时间")
        return self
