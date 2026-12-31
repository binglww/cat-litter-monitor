from __future__ import annotations

import fcntl
import logging
import os
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import IO, Optional

from fastapi import Depends, FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app.api import annotations, auth, calibration, clips, events, notifications, system, widget
from app.config import Settings, get_settings
from app.db import Database
from app.notifications import Notifications
from app.vision.frame_source import create_frame_source
from app.vision.pipeline import MonitorPipeline

logger = logging.getLogger(__name__)


def create_app(settings: Optional[Settings] = None, pipeline: Optional[MonitorPipeline] = None) -> FastAPI:
    cfg = settings or get_settings()
    db = Database(cfg.db_path)
    monitoring = db.load_monitoring(cfg)
    cfg = cfg.model_copy(update=monitoring.model_dump())

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.sessions = {}
        if cfg.auth_enabled:
            auth.initialize_password(cfg, db)

        pushes = Notifications(db, cfg.snapshots_dir)
        app.state.notifications = pushes
        stop_event = threading.Event()
        worker_thread: Optional[threading.Thread] = None
        lock_file: Optional[IO[str]] = None

        if pipeline is not None:
            app.state.pipeline = pipeline
        elif cfg.enable_worker:
            lock_path = Path(cfg.data_dir) / ".worker.lock"
            lock_path.parent.mkdir(parents=True, exist_ok=True)
            acquired = False
            try:
                lock_file = open(lock_path, "a+", encoding="utf-8")
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                lock_file.seek(0)
                lock_file.truncate()
                lock_file.write(f"{os.getpid()}\n")
                lock_file.flush()
                acquired = True
            except OSError:
                logger.error(
                    "Another vision worker instance already holds %s; skipping duplicate worker startup.",
                    lock_path,
                )
                if lock_file is not None:
                    lock_file.close()
                    lock_file = None

            if acquired:
                url, transport = db.resolve_video_source(cfg)
                source = create_frame_source(
                    source=url,
                    rtsp_transport=transport,
                    timeout_sec=cfg.rtsp_timeout_sec,
                    sample_fps=cfg.active_fps,
                )
                pl = MonitorPipeline(settings=cfg, db=db, source=source)
                if source.is_live and cfg.auth_enabled:
                    pl.notifications = pushes
                app.state.pipeline = pl

                def _run_worker() -> None:
                    try:
                        logger.info(
                            "Starting in-process vision worker | mode=%s | pose=%s | live=%s",
                            cfg.mode,
                            pl.pose.backend_name,
                            source.is_live,
                        )
                        pl.run(stop_event=stop_event)
                    except Exception as exc:
                        logger.exception("Vision worker stopped with error: %s", exc)

                worker_thread = threading.Thread(target=_run_worker, name="vision-worker", daemon=True)
                worker_thread.start()
            else:
                app.state.pipeline = None
        else:
            app.state.pipeline = None

        try:
            yield
        finally:
            stop_event.set()
            if worker_thread is not None and worker_thread.is_alive():
                worker_thread.join(timeout=5.0)
            pushes.pool.shutdown(wait=True)
            if lock_file is not None:
                try:
                    fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)
                except OSError:
                    pass
                lock_file.close()

    app = FastAPI(
        title="Cat Litter Monitor API",
        version="0.2.0",
        description="Unified single-process cat litter monitor (zero disk preview + on-demand MJPEG).",
        lifespan=lifespan,
    )
    app.state.settings = cfg
    app.state.monitoring = monitoring
    app.state.db = db
    app.state.pipeline = pipeline

    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origins_list,
        allow_credentials=False,
        allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE"],
        allow_headers=["Content-Type", "X-API-Key", "Authorization"],
    )

    app.include_router(auth.router)
    app.include_router(notifications.router)
    app.include_router(notifications.images)
    app.include_router(widget.keys)
    app.include_router(widget.router)
    app.get("/api/health", tags=["system"])(system.api_health)
    for router in (events.router, calibration.router, clips.router, annotations.router, annotations.poop_router, system.router):
        app.include_router(router, dependencies=[Depends(auth.require_login)])

    static_dir = Path(cfg.static_dir)
    if static_dir.exists() and (static_dir / "index.html").exists():
        app.mount("/", StaticFiles(directory=str(static_dir), html=True), name="frontend")

    return app


app = create_app()
