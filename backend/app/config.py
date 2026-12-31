from pathlib import Path
from typing import Literal, Optional
from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


def _detect_project_root() -> Path:
    here = Path(__file__).resolve()
    # Inside Docker (/app/app/config.py), worker.py sits at parents[1] (/app)
    if len(here.parents) > 1 and (here.parents[1] / "worker.py").exists():
        return here.parents[1]
    if len(here.parents) > 2:
        return here.parents[2]
    return here.parent


PROJECT_ROOT = _detect_project_root()


def _default_static_dir() -> str:
    docker_static = PROJECT_ROOT / "static"
    if docker_static.exists():
        return str(docker_static)
    return str(PROJECT_ROOT / "frontend" / "dist")


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="CLM_",
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Video input
    video_source: str = ""
    rtsp_transport: Literal["tcp", "udp"] = "tcp"
    rtsp_timeout_sec: float = 5.0

    # Runtime mode: "collector" | "full"
    mode: str = "full"
    enable_worker: bool = True  # Unified single-process mode: runs vision worker inside FastAPI lifespan

    # Storage paths
    data_dir: str = str(PROJECT_ROOT / "data")
    static_dir: str = _default_static_dir()

    # Pose / Detection backend: "yolo_cat" | "onnx_pose" | "ncnn_pose" | "contour"
    pose_backend: str = "yolo_cat"
    model_path: str = "models/yolo11n_cat.onnx"
    model_imgsz: int = 640
    cat_conf_thres: float = 0.30
    num_threads: int = 2
    model_idle_unload_sec: float = 180.0  # Unload AI model after 3 min idle to save ~80-120MB RAM

    # Sampling rates
    idle_fps: float = 2.0
    active_fps: float = 3.0

    # Motion detection & clip collector (Phase 1)
    motion_area_ratio: float = 0.012
    preroll_seconds: float = 4.0
    postroll_seconds: float = 8.0
    max_clip_seconds: float = 360.0
    record_clips: bool = True
    auto_extract_dataset_frames: bool = True
    dataset_sample_interval_sec: float = 1.5

    # P0 FSM thresholds
    enter_confirm_sec: float = 2.0
    squat_confirm_sec: float = 5.0
    exit_grace_sec: float = 12.0
    stillness_std_max: float = 0.045
    spine_compression_ratio: float = 0.86
    anterior_flow_dig_threshold: float = 1.6

    # Alerts & medical safety
    frequent_visit_window_min: int = 60
    frequent_visit_threshold: int = 3
    no_elim_alert_hours: float = 20.0
    camera_health_interval_sec: float = 60.0
    camera_offline_alert_sec: int = 30

    # Disk retention policies (protect 8GB eMMC / TF card)
    clip_retention_days: int = 30
    snapshot_retention_days: int = 180
    health_log_retention_days: int = 30

    auth_enabled: bool = False
    admin_password: SecretStr = SecretStr("")
    reset_admin_password: bool = False

    # Web API & CORS
    api_host: str = "0.0.0.0"
    api_port: int = 8080
    cors_origins: str = "http://127.0.0.1:5173,http://localhost:5173,http://127.0.0.1:8080,http://localhost:8080"

    @property
    def cors_origins_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    @property
    def data_path(self) -> Path:
        raw = Path(self.data_dir)
        p = raw if raw.is_absolute() else (PROJECT_ROOT / raw).resolve()
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def resolved_model_path(self) -> str:
        if not self.model_path:
            return ""
        raw = Path(self.model_path)
        if raw.is_absolute():
            return str(raw)
        # Prefer data_path / model_path, fallback to PROJECT_ROOT / model_path
        in_data = self.data_path / raw
        if in_data.exists():
            return str(in_data)
        in_root = (PROJECT_ROOT / raw).resolve()
        if in_root.exists():
            return str(in_root)
        return str(in_data)

    @property
    def db_path(self) -> Path:
        return self.data_path / "litter_monitor.db"

    @property
    def clips_dir(self) -> Path:
        p = self.data_path / "clips"
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def snapshots_dir(self) -> Path:
        p = self.data_path / "snapshots"
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def dataset_raw_dir(self) -> Path:
        p = self.data_path / "dataset_raw"
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def annotations_dir(self) -> Path:
        p = self.data_path / "annotations"
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def labels_yolo_dir(self) -> Path:
        p = self.data_path / "labels_yolo"
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def models_dir(self) -> Path:
        p = self.data_path / "models"
        p.mkdir(parents=True, exist_ok=True)
        return p


def get_settings() -> Settings:
    return Settings()
