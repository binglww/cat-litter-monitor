from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterator, NamedTuple, Optional

from app.config import Settings
from app.schemas import MonitoringSettings


def utc_now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


class SystemSettings(NamedTuple):
    site_name: str
    address: str | None


class Database:
    """SQLite WAL-mode local persistence layer designed for concurrent worker + API access on Linux and macOS."""

    def __init__(self, db_path: Path | str):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.init_schema()

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA synchronous=NORMAL;")
            conn.execute("PRAGMA foreign_keys=ON;")
            conn.execute("PRAGMA busy_timeout=5000;")
            conn.execute("PRAGMA temp_store=MEMORY;")
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def init_schema(self) -> None:
        with self.connect() as conn:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS admin_password (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    password_hash TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS push_channels (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    config TEXT NOT NULL,
                    last_sent_at TEXT,
                    last_error TEXT
                );

                CREATE TABLE IF NOT EXISTS system_settings (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    address TEXT
                );

                -- Seed once, including a null row so clearing the address survives restarts.
                INSERT OR IGNORE INTO system_settings (id, address)
                SELECT 1, CASE WHEN COUNT(DISTINCT base) = 1 THEN MIN(base) END
                FROM (SELECT rtrim(json_extract(config, '$.image_base'), '/') AS base
                      FROM push_channels WHERE json_extract(config, '$.kind') = 'bark');

                CREATE TABLE IF NOT EXISTS api_keys (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL,
                    key_hash TEXT NOT NULL UNIQUE,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS elimination_events (
                    event_id TEXT PRIMARY KEY,
                    enter_time TEXT NOT NULL,
                    elim_start_time TEXT,
                    elim_end_time TEXT,
                    exit_time TEXT NOT NULL,
                    duration_sec REAL NOT NULL DEFAULT 0.0,
                    total_visit_sec REAL NOT NULL DEFAULT 0.0,
                    confidence REAL NOT NULL DEFAULT 0.0,
                    status TEXT NOT NULL,
                    excretion_type TEXT NOT NULL DEFAULT 'unknown',
                    snapshot_enter TEXT,
                    snapshot_squat TEXT,
                    snapshot_post_squat TEXT,
                    snapshot_before TEXT,
                    snapshot_after TEXT,
                    clip_path TEXT,
                    notes TEXT,
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_events_enter_time
                    ON elimination_events(enter_time DESC);
                CREATE INDEX IF NOT EXISTS idx_events_status
                    ON elimination_events(status);

                CREATE TABLE IF NOT EXISTS location_estimates (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    event_id TEXT NOT NULL UNIQUE,
                    x REAL,
                    y REAL,
                    grid_cell TEXT NOT NULL DEFAULT 'unknown',
                    grid_row INTEGER,
                    grid_col INTEGER,
                    confidence REAL NOT NULL DEFAULT 0.0,
                    method TEXT NOT NULL DEFAULT 'unknown',
                    keypoints_json TEXT,
                    multi_frame_json TEXT,
                    sand_diff_json TEXT,
                    manual_feedback_cell TEXT,
                    FOREIGN KEY (event_id) REFERENCES elimination_events(event_id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_loc_grid_cell
                    ON location_estimates(grid_cell);

                CREATE TABLE IF NOT EXISTS box_ruler (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    width_cm INTEGER NOT NULL,
                    depth_cm INTEGER NOT NULL,
                    entrance_side TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS calibration_config (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    box_corners_json TEXT NOT NULL,
                    frame_width INTEGER NOT NULL DEFAULT 640,
                    frame_height INTEGER NOT NULL DEFAULT 480,
                    drop_lambda REAL NOT NULL DEFAULT 0.70,
                    parallax_kappa REAL NOT NULL DEFAULT 0.10,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS camera_health_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    recorded_at TEXT NOT NULL,
                    status TEXT NOT NULL,
                    fps REAL NOT NULL DEFAULT 0.0,
                    mean_luma REAL NOT NULL DEFAULT 0.0,
                    blur_score REAL NOT NULL DEFAULT 0.0,
                    detail TEXT
                );

                CREATE INDEX IF NOT EXISTS idx_health_time
                    ON camera_health_log(recorded_at DESC);

                CREATE TABLE IF NOT EXISTS alert_records (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    severity TEXT NOT NULL,
                    alert_type TEXT NOT NULL,
                    message TEXT NOT NULL,
                    acknowledged INTEGER NOT NULL DEFAULT 0
                );

                CREATE INDEX IF NOT EXISTS idx_alerts_ack
                    ON alert_records(acknowledged, created_at DESC);

                CREATE TABLE IF NOT EXISTS motion_clips (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    ended_at TEXT NOT NULL,
                    duration_sec REAL NOT NULL,
                    frame_count INTEGER NOT NULL,
                    extracted_frames INTEGER NOT NULL DEFAULT 0,
                    clip_path TEXT NOT NULL,
                    peak_motion_ratio REAL NOT NULL DEFAULT 0.0,
                    event_id TEXT
                );

                CREATE INDEX IF NOT EXISTS idx_clips_time
                    ON motion_clips(created_at DESC);
                """
            )
            event_columns = {row["name"] for row in conn.execute("PRAGMA table_info(elimination_events)")}
            if "snapshot_post_squat" not in event_columns:
                conn.execute("ALTER TABLE elimination_events ADD COLUMN snapshot_post_squat TEXT")

            columns = {row["name"] for row in conn.execute("PRAGMA table_info(system_settings)")}
            if "monitoring" not in columns:
                conn.execute("ALTER TABLE system_settings ADD COLUMN monitoring TEXT")
            if "rtsp_url" not in columns:
                conn.execute("ALTER TABLE system_settings ADD COLUMN rtsp_url TEXT")
            if "rtsp_transport" not in columns:
                conn.execute("ALTER TABLE system_settings ADD COLUMN rtsp_transport TEXT")
            if "site_name" not in columns:
                conn.execute("ALTER TABLE system_settings ADD COLUMN site_name TEXT NOT NULL DEFAULT '史记'")

    # ------------------------------------------------------------------
    # Single administrator
    # ------------------------------------------------------------------
    def get_password_hash(self) -> str | None:
        with self.connect() as conn:
            row = conn.execute("SELECT password_hash FROM admin_password").fetchone()
            return row[0] if row else None

    def set_password_hash(self, password_hash: str) -> None:
        with self.connect() as conn:
            conn.execute("INSERT OR REPLACE INTO admin_password VALUES (1, ?)", (password_hash,))

    def get_system_settings(self) -> SystemSettings:
        with self.connect() as conn:
            row = conn.execute("SELECT site_name, address FROM system_settings WHERE id = 1").fetchone()
            return SystemSettings(*row)

    def set_system_settings(self, site_name: str, address: str | None) -> None:
        with self.connect() as conn:
            conn.execute("UPDATE system_settings SET site_name = ?, address = ? WHERE id = 1", (site_name, address))

    def load_monitoring(self, defaults: Settings) -> MonitoringSettings:
        with self.connect() as conn:
            saved = conn.execute("SELECT monitoring FROM system_settings WHERE id = 1").fetchone()[0]
            if saved is not None:
                merged = MonitoringSettings.model_validate(defaults).model_dump() | json.loads(saved)
                return MonitoringSettings.model_validate(merged)
            initial = MonitoringSettings.model_validate(defaults)
            conn.execute("UPDATE system_settings SET monitoring = ? WHERE id = 1", (initial.model_dump_json(),))
            return initial

    def save_monitoring(self, options: MonitoringSettings) -> None:
        with self.connect() as conn:
            conn.execute("UPDATE system_settings SET monitoring = ? WHERE id = 1", (options.model_dump_json(),))

    def resolve_video_source(self, settings: Settings) -> tuple[str, str]:
        # Keep explicit offline replay paths and other protocols independent of the camera.
        if settings.video_source and not settings.video_source.startswith("rtsp://"):
            return settings.video_source, settings.rtsp_transport
        with self.connect() as conn:
            url, transport = conn.execute("SELECT rtsp_url, rtsp_transport FROM system_settings WHERE id = 1").fetchone()
            return url or settings.video_source, transport or settings.rtsp_transport

    def set_camera_stream(self, url: str, transport: str) -> None:
        with self.connect() as conn:
            conn.execute("UPDATE system_settings SET rtsp_url = ?, rtsp_transport = ? WHERE id = 1", (url, transport))

    def list_push_channels(self) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute("SELECT * FROM push_channels ORDER BY id")
            return [dict(row) for row in rows]

    def get_push_config(self, channel_id: int) -> str | None:
        with self.connect() as conn:
            row = conn.execute("SELECT config FROM push_channels WHERE id = ?", (channel_id,)).fetchone()
            return row["config"] if row else None

    def save_push_channel(self, channel_id: int | None, config: str) -> int:
        with self.connect() as conn:
            if channel_id is None:
                return conn.execute("INSERT INTO push_channels (config) VALUES (?)", (config,)).lastrowid
            conn.execute("UPDATE push_channels SET config = ? WHERE id = ?", (config, channel_id))
            return channel_id

    def record_push_result(self, channel_id: int, error: str | None) -> None:
        with self.connect() as conn:
            conn.execute("UPDATE push_channels SET last_sent_at = ?, last_error = ? WHERE id = ?",
                         (utc_now_iso(), error, channel_id))

    def delete_push_channel(self, channel_id: int) -> bool:
        with self.connect() as conn:
            return conn.execute("DELETE FROM push_channels WHERE id = ?", (channel_id,)).rowcount == 1

    # ------------------------------------------------------------------
    # Read-only widget keys
    # ------------------------------------------------------------------
    def create_api_key(self, name: str, key_hash: str) -> dict[str, Any]:
        created_at = utc_now_iso()
        with self.connect() as conn:
            cursor = conn.execute(
                "INSERT INTO api_keys (name, key_hash, created_at) VALUES (?, ?, ?)",
                (name, key_hash, created_at),
            )
            return {"id": cursor.lastrowid, "name": name, "created_at": created_at}

    def list_api_keys(self) -> list[dict[str, Any]]:
        with self.connect() as conn:
            return [dict(row) for row in conn.execute("SELECT id, name, created_at FROM api_keys ORDER BY id DESC")]

    def revoke_api_key(self, key_id: int) -> bool:
        with self.connect() as conn:
            return conn.execute("DELETE FROM api_keys WHERE id = ?", (key_id,)).rowcount == 1

    def has_api_key(self, key_hash: str) -> bool:
        with self.connect() as conn:
            return conn.execute("SELECT 1 FROM api_keys WHERE key_hash = ?", (key_hash,)).fetchone() is not None

    def widget_events(self, limit: int) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                """
                SELECT e.exit_time, e.excretion_type,
                       COALESCE(l.manual_feedback_cell, l.grid_cell, 'unknown') AS grid_cell,
                       COALESCE(e.snapshot_squat, e.snapshot_after, e.snapshot_enter) AS snapshot
                FROM elimination_events e
                LEFT JOIN location_estimates l ON l.event_id = e.event_id
                WHERE e.status = 'confirmed'
                ORDER BY e.exit_time DESC LIMIT ?
                """, (limit,),
            )
            return [dict(row) for row in rows]

    # ------------------------------------------------------------------
    # Calibration
    # ------------------------------------------------------------------
    def save_box_ruler(self, width_cm: int, depth_cm: int, entrance_side: str, initialize: bool) -> dict:
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO box_ruler (id, width_cm, depth_cm, entrance_side) VALUES (1, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    width_cm = excluded.width_cm,
                    depth_cm = excluded.depth_cm,
                    entrance_side = excluded.entrance_side
                WHERE NOT ?
                """,
                (width_cm, depth_cm, entrance_side, initialize),
            )
            return dict(conn.execute("SELECT width_cm, depth_cm, entrance_side FROM box_ruler").fetchone())

    def get_calibration(self) -> dict[str, Any]:
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM calibration_config WHERE id = 1").fetchone()
            if row is None:
                # Default centered litter box ROI for 640x480
                return {
                    "box_corners": [[110.0, 60.0], [530.0, 60.0], [530.0, 420.0], [110.0, 420.0]],
                    "frame_width": 640,
                    "frame_height": 480,
                    "drop_lambda": 0.70,
                    "parallax_kappa": 0.10,
                    "updated_at": None,
                }
            return {
                "box_corners": json.loads(row["box_corners_json"]),
                "frame_width": row["frame_width"],
                "frame_height": row["frame_height"],
                "drop_lambda": row["drop_lambda"],
                "parallax_kappa": row["parallax_kappa"],
                "updated_at": row["updated_at"],
            }

    def save_calibration(
        self,
        box_corners: list[list[float]],
        frame_width: int,
        frame_height: int,
        drop_lambda: float = 0.70,
        parallax_kappa: float = 0.10,
    ) -> dict[str, Any]:
        now = utc_now_iso()
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO calibration_config
                    (id, box_corners_json, frame_width, frame_height, drop_lambda, parallax_kappa, updated_at)
                VALUES (1, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    box_corners_json = excluded.box_corners_json,
                    frame_width = excluded.frame_width,
                    frame_height = excluded.frame_height,
                    drop_lambda = excluded.drop_lambda,
                    parallax_kappa = excluded.parallax_kappa,
                    updated_at = excluded.updated_at
                """,
                (json.dumps(box_corners), frame_width, frame_height, drop_lambda, parallax_kappa, now),
            )
        return self.get_calibration()

    # ------------------------------------------------------------------
    # Events + Location (decoupled so location failure never blocks event)
    # ------------------------------------------------------------------
    def insert_event(self, event: dict[str, Any], location: Optional[dict[str, Any]] = None) -> str:
        now = utc_now_iso()
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO elimination_events (
                    event_id, enter_time, elim_start_time, elim_end_time, exit_time,
                    duration_sec, total_visit_sec, confidence, status, excretion_type,
                    snapshot_enter, snapshot_squat, snapshot_post_squat, snapshot_before, snapshot_after,
                    clip_path, notes, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    event["event_id"],
                    event["enter_time"],
                    event.get("elim_start_time"),
                    event.get("elim_end_time"),
                    event["exit_time"],
                    float(event.get("duration_sec", 0.0)),
                    float(event.get("total_visit_sec", 0.0)),
                    float(event.get("confidence", 0.0)),
                    event["status"],
                    event.get("excretion_type", "unknown"),
                    event.get("snapshot_enter"),
                    event.get("snapshot_squat"),
                    event.get("snapshot_post_squat"),
                    event.get("snapshot_before"),
                    event.get("snapshot_after"),
                    event.get("clip_path"),
                    event.get("notes"),
                    now,
                ),
            )
            if location is not None:
                conn.execute(
                    """
                    INSERT INTO location_estimates (
                        event_id, x, y, grid_cell, grid_row, grid_col,
                        confidence, method, keypoints_json, multi_frame_json, sand_diff_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        event["event_id"],
                        location.get("x"),
                        location.get("y"),
                        location.get("grid_cell", "unknown"),
                        location.get("grid_row"),
                        location.get("grid_col"),
                        float(location.get("confidence", 0.0)),
                        location.get("method", "unknown"),
                        json.dumps(location["keypoints_summary"]) if location.get("keypoints_summary") else None,
                        json.dumps(location["multi_frame_stats"]) if location.get("multi_frame_stats") else None,
                        json.dumps(location["sand_diff_result"]) if location.get("sand_diff_result") else None,
                    ),
                )
        return event["event_id"]

    def _row_to_event(self, row: sqlite3.Row) -> dict[str, Any]:
        loc = None
        if row["loc_id"] is not None:
            loc = {
                "x": row["loc_x"],
                "y": row["loc_y"],
                "grid_cell": row["grid_cell"],
                "grid_row": row["grid_row"],
                "grid_col": row["grid_col"],
                "confidence": row["loc_confidence"],
                "method": row["loc_method"],
                "keypoints_summary": json.loads(row["keypoints_json"]) if row["keypoints_json"] else None,
                "multi_frame_stats": json.loads(row["multi_frame_json"]) if row["multi_frame_json"] else None,
                "sand_diff_result": json.loads(row["sand_diff_json"]) if row["sand_diff_json"] else None,
                "manual_feedback_cell": row["manual_feedback_cell"],
            }
        return {
            "event_id": row["event_id"],
            "enter_time": row["enter_time"],
            "elim_start_time": row["elim_start_time"],
            "elim_end_time": row["elim_end_time"],
            "exit_time": row["exit_time"],
            "duration_sec": row["duration_sec"],
            "total_visit_sec": row["total_visit_sec"],
            "confidence": row["confidence"],
            "status": row["status"],
            "excretion_type": row["excretion_type"],
            "snapshot_enter": row["snapshot_enter"],
            "snapshot_squat": row["snapshot_squat"],
            "snapshot_post_squat": row["snapshot_post_squat"],
            "snapshot_before": row["snapshot_before"],
            "snapshot_after": row["snapshot_after"],
            "clip_path": row["clip_path"],
            "notes": row["notes"],
            "location": loc,
        }

    def list_events(self, limit: int = 50, offset: int = 0, status: Optional[str] = None) -> list[dict[str, Any]]:
        query = """
            SELECT
                e.*,
                l.id AS loc_id, l.x AS loc_x, l.y AS loc_y, l.grid_cell, l.grid_row, l.grid_col,
                l.confidence AS loc_confidence, l.method AS loc_method,
                l.keypoints_json, l.multi_frame_json, l.sand_diff_json, l.manual_feedback_cell
            FROM elimination_events e
            LEFT JOIN location_estimates l ON e.event_id = l.event_id
        """
        params: list[Any] = []
        if status:
            query += " WHERE e.status = ?"
            params.append(status)
        query += " ORDER BY e.enter_time DESC LIMIT ? OFFSET ?"
        params.extend([limit, offset])
        with self.connect() as conn:
            rows = conn.execute(query, params).fetchall()
            return [self._row_to_event(r) for r in rows]

    def get_event(self, event_id: str) -> Optional[dict[str, Any]]:
        query = """
            SELECT
                e.*,
                l.id AS loc_id, l.x AS loc_x, l.y AS loc_y, l.grid_cell, l.grid_row, l.grid_col,
                l.confidence AS loc_confidence, l.method AS loc_method,
                l.keypoints_json, l.multi_frame_json, l.sand_diff_json, l.manual_feedback_cell
            FROM elimination_events e
            LEFT JOIN location_estimates l ON e.event_id = l.event_id
            WHERE e.event_id = ?
        """
        with self.connect() as conn:
            row = conn.execute(query, (event_id,)).fetchone()
            return self._row_to_event(row) if row else None

    def update_event_feedback(
        self,
        event_id: str,
        grid_cell: str,
        excretion_type: Optional[str] = None,
        notes: Optional[str] = None,
        secondary_grid_cell: Optional[str] = None,
        x: Optional[float] = None,
        y: Optional[float] = None,
        secondary_x: Optional[float] = None,
        secondary_y: Optional[float] = None,
    ) -> Optional[dict[str, Any]]:
        with self.connect() as conn:
            exists = conn.execute(
                "SELECT 1 FROM elimination_events WHERE event_id = ?", (event_id,)
            ).fetchone()
            if not exists:
                return None
            if excretion_type is not None or notes is not None:
                promote_status = excretion_type in ("urine", "feces", "both")
                conn.execute(
                    """
                    UPDATE elimination_events
                    SET excretion_type = COALESCE(?, excretion_type),
                        notes = COALESCE(?, notes),
                        status = CASE
                            WHEN ? AND status = 'visit_no_elimination' THEN 'confirmed'
                            ELSE status
                        END
                    WHERE event_id = ?
                    """,
                    (excretion_type, notes, int(promote_status), event_id),
                )
            loc_row = conn.execute(
                "SELECT x, y, multi_frame_json FROM location_estimates WHERE event_id = ?", (event_id,)
            ).fetchone()
            mf = json.loads(loc_row["multi_frame_json"]) if (loc_row and loc_row["multi_frame_json"]) else {}
            if excretion_type in ("urine", "feces", "both"):
                mf["manual_excretion_verified"] = True
            elif excretion_type == "unknown":
                mf.pop("manual_excretion_verified", None)
            if excretion_type == "both":
                fb_items = []
                if grid_cell != "unknown":
                    item: dict[str, Any] = {"type": "urine", "cell": grid_cell}
                    if x is not None and y is not None:
                        item["x"] = round(float(x), 4)
                        item["y"] = round(float(y), 4)
                    fb_items.append(item)
                if secondary_grid_cell and secondary_grid_cell != "unknown":
                    item2: dict[str, Any] = {"type": "feces", "cell": secondary_grid_cell}
                    if secondary_x is not None and secondary_y is not None:
                        item2["x"] = round(float(secondary_x), 4)
                        item2["y"] = round(float(secondary_y), 4)
                    fb_items.append(item2)
                mf["manual_feedback"] = fb_items
            else:
                mf.pop("manual_feedback", None)
            mf_json = json.dumps(mf) if mf else None

            new_x = round(float(x), 4) if x is not None else (loc_row["x"] if loc_row else None)
            new_y = round(float(y), 4) if y is not None else (loc_row["y"] if loc_row else None)

            if loc_row:
                conn.execute(
                    """
                    UPDATE location_estimates
                    SET manual_feedback_cell = ?, multi_frame_json = ?, x = ?, y = ?
                    WHERE event_id = ?
                    """,
                    (grid_cell, mf_json, new_x, new_y, event_id),
                )
            else:
                conn.execute(
                    """
                    INSERT INTO location_estimates (event_id, x, y, grid_cell, method, multi_frame_json, manual_feedback_cell)
                    VALUES (?, ?, ?, 'unknown', 'manual_only', ?, ?)
                    """,
                    (event_id, new_x, new_y, mf_json, grid_cell),
                )
        return self.get_event(event_id)

    def update_event_clip_path(self, event_id: str, clip_path: str) -> None:
        with self.connect() as conn:
            conn.execute(
                "UPDATE elimination_events SET clip_path = ? WHERE event_id = ?",
                (clip_path, event_id),
            )

    def prune_old_health_logs(self, keep_days: int = 30) -> int:
        cutoff = (datetime.now().astimezone() - timedelta(days=keep_days)).isoformat(timespec="seconds")
        with self.connect() as conn:
            cur = conn.execute("DELETE FROM camera_health_log WHERE recorded_at < ?", (cutoff,))
            return cur.rowcount

    def visit_context(self, started: str) -> tuple[int, str | None, str]:
        with self.connect() as conn:
            count, previous = conn.execute(
                """
                SELECT COUNT(*) FILTER (WHERE started >= ?), MAX(started) FILTER (WHERE started < ?)
                FROM (SELECT COALESCE(elim_start_time, enter_time) AS started
                      FROM elimination_events WHERE status = 'confirmed')
                WHERE started <= ?
                """, (started[:10], started, started),
            ).fetchone()
            ruler = conn.execute("SELECT entrance_side FROM box_ruler").fetchone()
        return count, previous, ruler[0] if ruler else "none"

    def count_recent_visits(self, window_minutes: int) -> int:
        cutoff = (datetime.now().astimezone() - timedelta(minutes=window_minutes)).isoformat(timespec="seconds")
        with self.connect() as conn:
            row = conn.execute(
                "SELECT COUNT(*) AS c FROM elimination_events WHERE enter_time >= ?",
                (cutoff,),
            ).fetchone()
            return int(row["c"]) if row else 0

    # ------------------------------------------------------------------
    # Analytics: Heatmap & Daily Trends
    # ------------------------------------------------------------------
    def get_heatmap(self, days: int = 30) -> dict[str, Any]:
        cutoff = (datetime.now().astimezone() - timedelta(days=days)).isoformat(timespec="seconds")
        counts = {f"R{r}C{c}": 0 for r in range(1, 4) for c in range(1, 4)}
        unknown_count = 0
        with self.connect() as conn:
            rows = conn.execute(
                """
                SELECT l.manual_feedback_cell, l.grid_cell, l.multi_frame_json
                FROM elimination_events e
                LEFT JOIN location_estimates l ON e.event_id = l.event_id
                WHERE e.enter_time >= ?
                  AND e.status = 'confirmed'
                """,
                (cutoff,),
            ).fetchall()
            for r in rows:
                mf = json.loads(r["multi_frame_json"]) if r["multi_frame_json"] else {}
                fb_items = mf.get("manual_feedback") if isinstance(mf, dict) else None
                if isinstance(fb_items, list) and fb_items:
                    hit_any = False
                    for item in fb_items:
                        c = item.get("cell") if isinstance(item, dict) else None
                        if c in counts:
                            counts[c] += 1
                            hit_any = True
                    if not hit_any:
                        unknown_count += 1
                    continue

                if r["manual_feedback_cell"] in counts:
                    counts[r["manual_feedback_cell"]] += 1
                    continue

                bouts = mf.get("bouts") if isinstance(mf, dict) else None
                if isinstance(bouts, list) and len(bouts) >= 2:
                    # Count distinct valid bout cells so pee+poop in different spots both show on heatmap
                    seen_cells: list[str] = []
                    for b in bouts:
                        bc = b.get("grid_cell") if isinstance(b, dict) else None
                        if bc in counts and bc not in seen_cells:
                            seen_cells.append(bc)
                    if seen_cells:
                        for bc in seen_cells:
                            counts[bc] += 1
                        continue

                cell = r["grid_cell"] or "unknown"
                if cell in counts:
                    counts[cell] += 1
                else:
                    unknown_count += 1
        total_located = sum(counts.values())
        cells = []
        for r in range(1, 4):
            for c in range(1, 4):
                key = f"R{r}C{c}"
                cnt = counts[key]
                cells.append(
                    {
                        "grid_cell": key,
                        "row": r - 1,
                        "col": c - 1,
                        "count": cnt,
                        "ratio": round(cnt / total_located, 4) if total_located > 0 else 0.0,
                    }
                )
        return {
            "days": days,
            "total_located": total_located,
            "unknown_count": unknown_count,
            "cells": cells,
        }

    def get_daily_trends(self, days: int = 14) -> list[dict[str, Any]]:
        today = datetime.now().astimezone().date()
        start_date = today - timedelta(days=days - 1)
        buckets: dict[str, dict[str, Any]] = {}
        for i in range(days):
            d = (start_date + timedelta(days=i)).isoformat()
            buckets[d] = {
                "date": d,
                "confirmed_count": 0,
                "urine_count": 0,
                "feces_count": 0,
                "visit_count": 0,
                "durations": [],
            }
        cutoff = start_date.isoformat()
        with self.connect() as conn:
            rows = conn.execute(
                """
                SELECT substr(enter_time, 1, 10) AS day, status, excretion_type, duration_sec
                FROM elimination_events
                WHERE substr(enter_time, 1, 10) >= ?
                """,
                (cutoff,),
            ).fetchall()
            for row in rows:
                day = row["day"]
                if day not in buckets:
                    continue
                buckets[day]["visit_count"] += 1
                if row["status"] == "confirmed":
                    buckets[day]["confirmed_count"] += 1
                    excretion = row["excretion_type"]
                    if excretion in ("urine", "both"):
                        buckets[day]["urine_count"] += 1
                    if excretion in ("feces", "both"):
                        buckets[day]["feces_count"] += 1
                    buckets[day]["durations"].append(float(row["duration_sec"]))
        result = []
        for d in sorted(buckets.keys()):
            b = buckets[d]
            durs = b["durations"]
            avg_dur = round(sum(durs) / len(durs), 1) if durs else 0.0
            result.append(
                {
                    "date": d,
                    "confirmed_count": b["confirmed_count"],
                    "urine_count": b["urine_count"],
                    "feces_count": b["feces_count"],
                    "visit_count": b["visit_count"],
                    "avg_duration_sec": avg_dur,
                }
            )
        return result

    # ------------------------------------------------------------------
    # Camera Health & Alerts
    # ------------------------------------------------------------------
    def record_camera_health(
        self, status: str, fps: float, mean_luma: float, blur_score: float, detail: Optional[str] = None
    ) -> int:
        now = utc_now_iso()
        with self.connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO camera_health_log (recorded_at, status, fps, mean_luma, blur_score, detail)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (now, status, float(fps), float(mean_luma), float(blur_score), detail),
            )
            return int(cur.lastrowid)

    def get_latest_camera_health(self) -> Optional[dict[str, Any]]:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT * FROM camera_health_log ORDER BY recorded_at DESC, id DESC LIMIT 1"
            ).fetchone()
            return dict(row) if row else None

    def get_camera_uptime_pct(self, hours: float = 24.0) -> float:
        cutoff = (datetime.now().astimezone() - timedelta(hours=hours)).isoformat(timespec="seconds")
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT status FROM camera_health_log WHERE recorded_at >= ?", (cutoff,)
            ).fetchall()
            if not rows:
                return 0.0
            ok_cnt = sum(1 for r in rows if r["status"] == "ok")
            return round(100.0 * ok_cnt / len(rows), 1)

    def insert_alert(self, severity: str, alert_type: str, message: str) -> int:
        now = utc_now_iso()
        with self.connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO alert_records (created_at, severity, alert_type, message, acknowledged)
                VALUES (?, ?, ?, ?, 0)
                """,
                (now, severity, alert_type, message),
            )
            return int(cur.lastrowid)

    def list_alerts(self, only_unacked: bool = False, limit: int = 50) -> list[dict[str, Any]]:
        query = "SELECT * FROM alert_records"
        if only_unacked:
            query += " WHERE acknowledged = 0"
        query += " ORDER BY created_at DESC, id DESC LIMIT ?"
        with self.connect() as conn:
            rows = conn.execute(query, (limit,)).fetchall()
            return [
                {
                    "id": r["id"],
                    "created_at": r["created_at"],
                    "severity": r["severity"],
                    "alert_type": r["alert_type"],
                    "message": r["message"],
                    "acknowledged": bool(r["acknowledged"]),
                }
                for r in rows
            ]

    def ack_alert(self, alert_id: int) -> bool:
        with self.connect() as conn:
            cur = conn.execute("UPDATE alert_records SET acknowledged = 1 WHERE id = ?", (alert_id,))
            return cur.rowcount > 0

    # ------------------------------------------------------------------
    # Motion Clips (Phase 1 Dataset Collector)
    # ------------------------------------------------------------------
    def insert_motion_clip(
        self,
        created_at: str,
        ended_at: str,
        duration_sec: float,
        frame_count: int,
        extracted_frames: int,
        clip_path: str,
        peak_motion_ratio: float,
        event_id: Optional[str] = None,
    ) -> int:
        with self.connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO motion_clips (
                    created_at, ended_at, duration_sec, frame_count, extracted_frames,
                    clip_path, peak_motion_ratio, event_id
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    created_at,
                    ended_at,
                    float(duration_sec),
                    int(frame_count),
                    int(extracted_frames),
                    clip_path,
                    float(peak_motion_ratio),
                    event_id,
                ),
            )
            return int(cur.lastrowid)

    def list_motion_clips(self, limit: int = 50) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM motion_clips ORDER BY created_at DESC, id DESC LIMIT ?", (limit,)
            ).fetchall()
            return [dict(r) for r in rows]

    def get_motion_clip(self, clip_id: int) -> Optional[dict[str, Any]]:
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM motion_clips WHERE id = ?", (clip_id,)).fetchone()
            return dict(row) if row else None

    def link_clip_to_event(self, clip_id: int, event_id: str) -> None:
        with self.connect() as conn:
            conn.execute("UPDATE motion_clips SET event_id = ? WHERE id = ?", (event_id, clip_id))

    def get_clip_totals(self) -> tuple[int, int]:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT COUNT(*) AS c, COALESCE(SUM(extracted_frames), 0) AS f FROM motion_clips"
            ).fetchone()
            return (int(row["c"]), int(row["f"])) if row else (0, 0)

    def get_summary_stats(self) -> dict[str, Any]:
        today_prefix = datetime.now().astimezone().date().isoformat()
        with self.connect() as conn:
            ruler = conn.execute("SELECT width_cm, depth_cm, entrance_side FROM box_ruler").fetchone()
            today_rows = conn.execute(
                """
                SELECT status, excretion_type, duration_sec FROM elimination_events
                WHERE substr(enter_time, 1, 10) = ?
                """,
                (today_prefix,),
            ).fetchall()
            last_confirmed = conn.execute(
                """
                SELECT exit_time FROM elimination_events
                WHERE status = 'confirmed'
                ORDER BY exit_time DESC LIMIT 1
                """
            ).fetchone()
            active_alerts = conn.execute(
                "SELECT COUNT(*) AS c FROM alert_records WHERE acknowledged = 0"
            ).fetchone()

        confirmed_rows = [r for r in today_rows if r["status"] == "confirmed"]
        confirmed_durs = [float(r["duration_sec"]) for r in confirmed_rows]
        today_urine_count = sum(1 for r in confirmed_rows if r["excretion_type"] in ("urine", "both"))
        today_feces_count = sum(1 for r in confirmed_rows if r["excretion_type"] in ("feces", "both"))
        nonzero_durs = [d for d in confirmed_durs if d > 0.0]
        last_elim_time = last_confirmed["exit_time"] if last_confirmed else None
        hours_since = None
        if last_elim_time:
            try:
                dt = datetime.fromisoformat(last_elim_time)
                now = datetime.now(dt.tzinfo) if dt.tzinfo else datetime.now()
                hours_since = round(max(0.0, (now - dt).total_seconds() / 3600.0), 2)
            except ValueError:
                hours_since = None

        latest_health = self.get_latest_camera_health()
        clips_cnt, frames_cnt = self.get_clip_totals()
        return {
            "box_ruler": dict(ruler) if ruler else None,
            "today_confirmed_count": len(confirmed_durs),
            "today_urine_count": today_urine_count,
            "today_feces_count": today_feces_count,
            "today_visit_count": len(today_rows),
            "today_avg_duration_sec": round(sum(nonzero_durs) / len(nonzero_durs), 1)
            if nonzero_durs
            else 0.0,
            "last_elim_time": last_elim_time,
            "hours_since_last_elim": hours_since,
            "camera_status": latest_health["status"] if latest_health else "unknown",
            "camera_uptime_24h_pct": self.get_camera_uptime_pct(24.0),
            "active_alerts_count": int(active_alerts["c"]) if active_alerts else 0,
            "total_clips_collected": clips_cnt,
            "total_dataset_frames": frames_cnt,
        }
