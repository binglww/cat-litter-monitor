from __future__ import annotations

import abc
import ctypes
import gc
import logging
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from app.schemas import KEYPOINT_NAMES

logger = logging.getLogger(__name__)

COCO_CAT_CLASS_ID = 15
# In monochrome IR top-down views, fluffy cats occasionally score close to dog/sheep/bear/teddy
# while remaining strictly distinct from person(0) and household objects.
COCO_FELINE_CONFUSABLE_IDS = (15, 16, 17, 21, 77)


@dataclass
class PoseObservation:
    bbox: tuple[float, float, float, float]  # x1, y1, x2, y2 in frame pixels
    det_conf: float
    keypoints: dict[str, tuple[float, float, float]]  # name -> (px_x, px_y, conf)
    body_length_px: float
    heading_rad: float
    backend_name: str


class PoseEstimator(abc.ABC):
    """Pluggable single-stage cat detection + 6-keypoint top-down pose estimator."""

    backend_name: str = "base"

    def reset(self) -> None:
        """Reset per-visit temporal tracking state when FSM returns to IDLE."""
        return None

    @property
    def is_loaded(self) -> bool:
        return True

    def unload(self) -> None:
        """Optional hook to release neural model weights during prolonged IDLE periods."""
        return None

    @abc.abstractmethod
    def infer(
        self,
        frame: np.ndarray,
        foreground_mask: Optional[np.ndarray] = None,
        roi_rect: Optional[tuple[int, int, int, int]] = None,
    ) -> Optional[PoseObservation]:
        ...


def _letterbox(img: np.ndarray, imgsz: int) -> tuple[np.ndarray, float, tuple[int, int]]:
    h, w = img.shape[:2]
    scale = min(imgsz / float(h), imgsz / float(w))
    nw, nh = int(round(w * scale)), int(round(h * scale))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    pad_w = (imgsz - nw) // 2
    pad_h = (imgsz - nh) // 2
    canvas = np.full((imgsz, imgsz, 3), 114, dtype=np.uint8)
    canvas[pad_h : pad_h + nh, pad_w : pad_w + nw] = resized
    return canvas, scale, (pad_w, pad_h)


def _safe_crop(
    frame: np.ndarray, roi_rect: Optional[tuple[int, int, int, int]]
) -> tuple[np.ndarray, int, int]:
    if roi_rect is None:
        return frame, 0, 0
    h, w = frame.shape[:2]
    x1 = max(0, min(w - 1, int(roi_rect[0])))
    y1 = max(0, min(h - 1, int(roi_rect[1])))
    x2 = max(x1 + 1, min(w, int(roi_rect[2])))
    y2 = max(y1 + 1, min(h, int(roi_rect[3])))
    crop = frame[y1:y2, x1:x2]
    if crop.size == 0 or crop.shape[0] < 8 or crop.shape[1] < 8:
        return frame, 0, 0
    return crop, x1, y1


def _synthesize_spine_from_mask_or_box(
    bbox: tuple[float, float, float, float],
    foreground_mask: Optional[np.ndarray],
    prev_axis: Optional[np.ndarray],
    prev_center: Optional[np.ndarray],
    polarity_locked: bool,
    kpt_conf: float = 0.78,
) -> tuple[dict[str, tuple[float, float, float]], float, float, np.ndarray, np.ndarray, bool]:
    """
    Estimate the 6 top-down spine keypoints inside a verified cat bounding box.
    - Uses ALL foreground pixels (not perimeter vertices) for unbiased PCA major axis.
    - Resolves 180-deg PCA sign ambiguity using cat walking velocity vector when moving,
      locking polarity once walking direction is observed.
    """
    x1, y1, x2, y2 = bbox
    bx1, by1 = int(max(0, math.floor(x1))), int(max(0, math.floor(y1)))
    bx2, by2 = int(math.ceil(x2)), int(math.ceil(y2))
    pts: Optional[np.ndarray] = None

    if foreground_mask is not None and bx2 > bx1 + 4 and by2 > by1 + 4:
        h, w = foreground_mask.shape[:2]
        cx1, cy1 = max(0, bx1), max(0, by1)
        cx2, cy2 = min(w, bx2), min(h, by2)
        sub = foreground_mask[cy1:cy2, cx1:cx2]
        if sub.size > 0 and int(np.count_nonzero(sub)) >= 180:
            ys, xs = np.where(sub > 0)
            # Subsample densely populated masks to limit PCA work
            step = max(1, len(xs) // 800)
            pts = np.column_stack((xs[::step] + cx1, ys[::step] + cy1)).astype(np.float32)

    if pts is not None and len(pts) > 5:
        mean = pts.mean(axis=0)
        centered = pts - mean
        cov = np.cov(centered.T)
        eigvals, eigvecs = np.linalg.eigh(cov)
        major_idx = int(np.argmax(eigvals))
        axis = eigvecs[:, major_idx].astype(np.float32)
        axis_norm = float(np.linalg.norm(axis))
        axis = axis / axis_norm if axis_norm > 1e-6 else np.array([1.0, 0.0], dtype=np.float32)
    else:
        mean = np.array([(x1 + x2) * 0.5, (y1 + y2) * 0.5], dtype=np.float32)
        bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
        axis = np.array([1.0, 0.0], dtype=np.float32) if bw >= bh else np.array([0.0, 1.0], dtype=np.float32)

    # First align to previous axis for temporal continuity
    if prev_axis is not None and float(np.dot(axis, prev_axis)) < 0:
        axis = -axis

    # Resolve/correct 180-deg head-vs-tail polarity using clear walking displacement
    new_locked = polarity_locked
    if prev_center is not None:
        vel = mean - prev_center
        speed = float(np.linalg.norm(vel))
        if speed >= 6.0:
            vel_unit = vel / speed
            alignment = float(np.dot(axis, vel_unit))
            # If cat clearly walks forward along axis and polarity isn't locked yet (or strong reversal)
            if (not polarity_locked and alignment < -0.35) or (speed >= 18.0 and alignment < -0.6):
                axis = -axis
            if abs(alignment) >= 0.45:
                new_locked = True

    if pts is not None and len(pts) > 5:
        proj = (pts - mean) @ axis
        # Use 2nd/98th percentiles to stay immune to isolated mask specks
        p_min, p_max = float(np.percentile(proj, 2)), float(np.percentile(proj, 98))
        span = max(20.0, p_max - p_min)
    else:
        bw, bh = max(20.0, x2 - x1), max(20.0, y2 - y1)
        span = max(20.0, abs(axis[0]) * bw + abs(axis[1]) * bh)
        p_min = -0.5 * span

    def pt_at(frac_from_tail: float) -> tuple[float, float, float]:
        pos = mean + axis * (p_min + frac_from_tail * span)
        return (float(pos[0]), float(pos[1]), kpt_conf)

    kpts = {
        "head_center": pt_at(0.88),
        "neck_shoulder": pt_at(0.72),
        "spine_mid": pt_at(0.50),
        "hip_center": pt_at(0.28),
        "tail_base": pt_at(0.14),
        "tail_mid": pt_at(0.03),
    }
    body_len = float(
        math.hypot(
            kpts["neck_shoulder"][0] - kpts["tail_base"][0],
            kpts["neck_shoulder"][1] - kpts["tail_base"][1],
        )
    )
    heading = float(math.atan2(axis[1], axis[0]))
    return kpts, body_len, heading, axis.copy(), mean.copy(), new_locked


class OnnxRunner:
    """
    Dual-engine ONNX inference wrapper:
    - Uses `onnxruntime` if installed
    - Automatically falls back to OpenCV `cv2.dnn.readNetFromONNX` (zero extra deps on Python 3.15 / Mac)
    - Auto-probes static input resolution if the exported model is fixed-shape (e.g. 640 vs 320).
    """

    def __init__(self, model_path: str | Path, imgsz: int = 640, num_threads: int = 2):
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"ONNX model not found: {self.model_path}")

        self.imgsz = int(imgsz)
        cv2.setNumThreads(max(1, int(num_threads)))
        self.engine_name = "opencv_dnn"
        self._ort_session = None
        self._ort_input_name = ""
        self._cv_net = None

        try:
            import onnxruntime as ort

            opts = ort.SessionOptions()
            opts.intra_op_num_threads = int(num_threads)
            opts.inter_op_num_threads = 1
            # Frames are hundreds of milliseconds apart. Sleep between jobs.
            opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
            opts.add_session_config_entry("session.inter_op.allow_spinning", "0")
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            self._ort_session = ort.InferenceSession(
                str(self.model_path), sess_options=opts, providers=["CPUExecutionProvider"]
            )
            inp = self._ort_session.get_inputs()[0]
            self._ort_input_name = inp.name
            if len(inp.shape) == 4 and isinstance(inp.shape[2], int) and inp.shape[2] > 0:
                self.imgsz = int(inp.shape[2])
            self._input = np.empty((1, 3, self.imgsz, self.imgsz), dtype=np.float32)
            self.engine_name = "onnxruntime"
        except ImportError:
            self._cv_net = cv2.dnn.readNetFromONNX(str(self.model_path))
            self._cv_net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
            self._cv_net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
            self._probe_cv_imgsz()

        logger.info("Loaded ONNX model %s via %s (imgsz=%d)", self.model_path.name, self.engine_name, self.imgsz)

    def _probe_cv_imgsz(self) -> None:
        assert self._cv_net is not None
        candidates = []
        for sz in (self.imgsz, 640, 320):
            if sz not in candidates:
                candidates.append(sz)
        last_err: Optional[Exception] = None
        for sz in candidates:
            try:
                blob = np.zeros((1, 3, sz, sz), dtype=np.float32)
                self._cv_net.setInput(blob)
                _ = self._cv_net.forward()
                self.imgsz = sz
                return
            except Exception as exc:
                last_err = exc
        raise RuntimeError(f"Failed to probe ONNX input size for {self.model_path}: {last_err}")

    def run(self, canvas_bgr: np.ndarray) -> np.ndarray:
        if self._ort_session is not None:
            # Reuse a contiguous NCHW input in this worker's synchronous session.
            np.divide(canvas_bgr[:, :, ::-1].transpose(2, 0, 1), 255, out=self._input[0], dtype=np.float32)
            return self._ort_session.run(None, {self._ort_input_name: self._input})[0]
        assert self._cv_net is not None
        blob = cv2.dnn.blobFromImage(
            canvas_bgr, 1.0 / 255.0, (self.imgsz, self.imgsz), swapRB=True, crop=False
        )
        self._cv_net.setInput(blob)
        return self._cv_net.forward()


class ContourFallbackPoseEstimator(PoseEstimator):
    """
    Zero-weight top-down contour + PCA spine fallback estimator.
    Used for offline synthetic replay tests or when no neural model is configured.
    """

    backend_name = "contour_fallback"

    def __init__(self, min_area_px: int = 1800):
        self.min_area_px = int(min_area_px)
        self._prev_axis: Optional[np.ndarray] = None
        self._prev_center: Optional[np.ndarray] = None
        self._polarity_locked: bool = False

    def reset(self) -> None:
        self._prev_axis = None
        self._prev_center = None
        self._polarity_locked = False

    def infer(
        self,
        frame: np.ndarray,
        foreground_mask: Optional[np.ndarray] = None,
        roi_rect: Optional[tuple[int, int, int, int]] = None,
    ) -> Optional[PoseObservation]:
        if foreground_mask is None:
            return None

        contours, _ = cv2.findContours(foreground_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None

        largest = max(contours, key=cv2.contourArea)
        area = float(cv2.contourArea(largest))
        if area < self.min_area_px:
            return None

        x, y, bw, bh = cv2.boundingRect(largest)
        bbox = (float(x), float(y), float(x + bw), float(y + bh))
        kpts, body_len, heading, axis, center, locked = _synthesize_spine_from_mask_or_box(
            bbox=bbox,
            foreground_mask=foreground_mask,
            prev_axis=self._prev_axis,
            prev_center=self._prev_center,
            polarity_locked=self._polarity_locked,
            kpt_conf=0.78,
        )
        self._prev_axis = axis
        self._prev_center = center
        self._polarity_locked = locked
        det_conf = min(0.92, 0.55 + min(0.37, area / 20000.0))

        return PoseObservation(
            bbox=bbox,
            det_conf=round(det_conf, 3),
            keypoints=kpts,
            body_length_px=round(body_len, 2),
            heading_rad=round(heading, 4),
            backend_name=self.backend_name,
        )


class YoloCatHybridPoseEstimator(PoseEstimator):
    """
    Real AI Cat Detector (COCO-pretrained YOLO11n/YOLOv8n ONNX, class 15 = cat ONLY)
    + Hybrid Foreground/Box PCA Spine Keypoints.
    Supports lazy reload & idle unload to cut standby RAM by ~80-120MB.
    """

    def __init__(
        self,
        model_path: str | Path,
        imgsz: int = 640,
        conf_thres: float = 0.30,
        iou_thres: float = 0.45,
        num_threads: int = 2,
        lazy_load: bool = False,
    ):
        self.model_path = Path(model_path)
        self._requested_imgsz = int(imgsz)
        self.imgsz = int(imgsz)
        self.conf_thres = float(conf_thres)
        self.iou_thres = float(iou_thres)
        self.num_threads = int(num_threads)
        self.runner: Optional[OnnxRunner] = None
        self.backend_name = "yolo_cat_lazy"
        self._prev_axis: Optional[np.ndarray] = None
        self._prev_center: Optional[np.ndarray] = None
        self._polarity_locked: bool = False
        if not lazy_load:
            self._ensure_runner()

    @property
    def is_loaded(self) -> bool:
        return self.runner is not None

    def _ensure_runner(self) -> OnnxRunner:
        if self.runner is None:
            self.runner = OnnxRunner(
                model_path=self.model_path,
                imgsz=self._requested_imgsz,
                num_threads=self.num_threads,
            )
            self.imgsz = self.runner.imgsz
            self.backend_name = f"yolo_cat_{self.runner.engine_name}"
        return self.runner

    def unload(self) -> None:
        if self.runner is not None:
            self.runner = None
            gc.collect()
            if sys.platform.startswith("linux"):
                try:
                    ctypes.CDLL("libc.so.6").malloc_trim(0)
                except Exception:
                    pass
            logger.info("Unloaded idle ONNX model %s to reclaim RAM", self.model_path.name)

    def reset(self) -> None:
        self._prev_axis = None
        self._prev_center = None
        self._polarity_locked = False

    def infer_continuity_from_mask(
        self,
        foreground_mask: Optional[np.ndarray],
        last_bbox: Optional[tuple[float, float, float, float]],
        roi_rect: Optional[tuple[int, int, int, int]] = None,
        min_area_px: int = 2200,
        max_center_jump_px: float = 150.0,
    ) -> Optional[PoseObservation]:
        """
        In-visit silhouette continuity tracker:
        ONLY called after YOLO11n already confirmed a real cat inside the litter box.
        Bridges monochrome IR hunched-squat dropouts without ever allowing non-cats to initiate a visit.
        """
        if foreground_mask is None or last_bbox is None:
            return None
        contours, _ = cv2.findContours(foreground_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None

        lcx = 0.5 * (last_bbox[0] + last_bbox[2])
        lcy = 0.5 * (last_bbox[1] + last_bbox[3])

        best_cnt = None
        best_area = 0.0
        for cnt in contours:
            area = float(cv2.contourArea(cnt))
            if area < min_area_px:
                continue
            x, y, bw, bh = cv2.boundingRect(cnt)
            cx, cy = x + 0.5 * bw, y + 0.5 * bh
            if math.hypot(cx - lcx, cy - lcy) > max_center_jump_px:
                continue
            if roi_rect is not None:
                rx1, ry1, rx2, ry2 = roi_rect
                if min(x + bw, rx2) <= max(x, rx1) or min(y + bh, ry2) <= max(y, ry1):
                    continue
            if area > best_area:
                best_area = area
                best_cnt = cnt

        if best_cnt is None:
            return None

        x, y, bw, bh = cv2.boundingRect(best_cnt)
        bbox = (float(x), float(y), float(x + bw), float(y + bh))
        kpts, body_len, heading, axis, center, locked = _synthesize_spine_from_mask_or_box(
            bbox=bbox,
            foreground_mask=foreground_mask,
            prev_axis=self._prev_axis,
            prev_center=self._prev_center,
            polarity_locked=self._polarity_locked,
            kpt_conf=0.68,
        )
        self._prev_axis = axis
        self._prev_center = center
        self._polarity_locked = locked
        return PoseObservation(
            bbox=bbox,
            det_conf=0.58,
            keypoints=kpts,
            body_length_px=round(body_len, 2),
            heading_rad=round(heading, 4),
            backend_name=f"{self.backend_name}_continuity",
        )

    def infer(
        self,
        frame: np.ndarray,
        foreground_mask: Optional[np.ndarray] = None,
        roi_rect: Optional[tuple[int, int, int, int]] = None,
    ) -> Optional[PoseObservation]:
        runner = self._ensure_runner()
        canvas, scale, (pad_w, pad_h) = _letterbox(frame, self.imgsz)
        raw = runner.run(canvas)
        if raw.ndim < 2:
            return None
        preds = raw[0] if raw.ndim == 3 else raw
        if preds.ndim == 2 and preds.shape[0] < preds.shape[1]:
            preds = preds.T  # [num_anchors, 4 + 80]

        if preds.ndim != 2 or preds.shape[0] == 0 or preds.shape[1] < 4 + COCO_CAT_CLASS_ID + 1:
            return None

        cls_scores = preds[:, 4:]
        best_cls = np.argmax(cls_scores, axis=1)
        cat_scores = cls_scores[:, COCO_CAT_CLASS_ID]
        person_scores = cls_scores[:, 0]
        # Accept anchor if cat(15) is above conf_thres, beats person(0), and winning class is cat or a
        # closely confusable furry animal class in monochrome IR night vision (never person/chair/etc.).
        is_feline_cls = np.isin(best_cls, COCO_FELINE_CONFUSABLE_IDS)
        keep = np.where(is_feline_cls & (cat_scores >= self.conf_thres) & (cat_scores > person_scores))[0]
        if keep.size == 0:
            return None

        h_img, w_img = frame.shape[:2]
        boxes_xywh: list[list[float]] = []
        scores_list: list[float] = []
        boxes_xyxy: list[tuple[float, float, float, float]] = []

        for idx in keep:
            cx, cy, bw, bh = preds[idx, :4]
            x1 = float(np.clip((cx - bw * 0.5 - pad_w) / scale, 0, w_img))
            y1 = float(np.clip((cy - bh * 0.5 - pad_h) / scale, 0, h_img))
            x2 = float(np.clip((cx + bw * 0.5 - pad_w) / scale, 0, w_img))
            y2 = float(np.clip((cy + bh * 0.5 - pad_h) / scale, 0, h_img))
            if x2 - x1 < 12 or y2 - y1 < 12:
                continue
            boxes_xywh.append([x1, y1, x2 - x1, y2 - y1])
            boxes_xyxy.append((x1, y1, x2, y2))
            scores_list.append(float(cat_scores[idx]))

        if not boxes_xywh:
            return None

        nms_indices = cv2.dnn.NMSBoxes(boxes_xywh, scores_list, self.conf_thres, self.iou_thres)
        if len(nms_indices) == 0:
            return None

        best_i: Optional[int] = None
        best_score = -1.0
        for raw_i in np.array(nms_indices).flatten().tolist():
            sc = scores_list[raw_i]
            bx1, by1, bx2, by2 = boxes_xyxy[raw_i]
            if roi_rect is not None:
                rx1, ry1, rx2, ry2 = roi_rect
                inter_w = max(0.0, min(bx2, rx2) - max(bx1, rx1))
                inter_h = max(0.0, min(by2, ry2) - max(by1, ry1))
                if inter_w * inter_h <= 0.0:
                    continue
            if sc > best_score:
                best_score = sc
                best_i = raw_i

        if best_i is None:
            return None

        bbox = boxes_xyxy[best_i]
        # Keypoints are synthesized from a validated cat bbox + foreground mask (not per-keypoint heatmaps),
        # so floor kpt_conf >= 0.55 to prevent valid IR detections in [0.25, 0.50] from being dropped downstream.
        kpt_conf = round(max(0.55, min(0.88, best_score)), 3)
        kpts, body_len, heading, axis, center, locked = _synthesize_spine_from_mask_or_box(
            bbox=bbox,
            foreground_mask=foreground_mask,
            prev_axis=self._prev_axis,
            prev_center=self._prev_center,
            polarity_locked=self._polarity_locked,
            kpt_conf=kpt_conf,
        )
        self._prev_axis = axis
        self._prev_center = center
        self._polarity_locked = locked

        return PoseObservation(
            bbox=bbox,
            det_conf=round(best_score, 3),
            keypoints=kpts,
            body_length_px=round(body_len, 2),
            heading_rad=round(heading, 4),
            backend_name=self.backend_name,
        )


def _decode_yolo_pose_predictions(
    preds: np.ndarray,
    frame_w: int,
    frame_h: int,
    ox: int,
    oy: int,
    scale: float,
    pad_w: int,
    pad_h: int,
    conf_thres: float,
    iou_thres: float,
    backend_name: str,
    roi_rect: Optional[tuple[int, int, int, int]] = None,
) -> Optional[PoseObservation]:
    if preds.ndim == 3:
        preds = preds[0]
    if preds.ndim == 2 and preds.shape[0] < preds.shape[1]:
        preds = preds.T
    if preds.ndim != 2 or preds.shape[0] == 0 or preds.shape[1] < 8:
        return None

    scores = preds[:, 4]
    keep = np.where(scores >= conf_thres)[0]
    if keep.size == 0:
        return None

    boxes_xywh = [
        [
            float(preds[i, 0] - preds[i, 2] * 0.5),
            float(preds[i, 1] - preds[i, 3] * 0.5),
            float(preds[i, 2]),
            float(preds[i, 3]),
        ]
        for i in keep
    ]
    scores_list = [float(scores[i]) for i in keep]
    nms_indices = cv2.dnn.NMSBoxes(boxes_xywh, scores_list, conf_thres, iou_thres)
    if len(nms_indices) == 0:
        return None

    def unmap(px: float, py: float) -> tuple[float, float]:
        ux = float(np.clip((px - pad_w) / scale + ox, 0.0, float(frame_w)))
        uy = float(np.clip((py - pad_h) / scale + oy, 0.0, float(frame_h)))
        return ux, uy

    best_local: Optional[int] = None
    best_sc = -1.0
    for idx_i in np.array(nms_indices).flatten().tolist():
        cand = preds[keep[idx_i]]
        c_cx, c_cy, c_bw, c_bh = float(cand[0]), float(cand[1]), float(cand[2]), float(cand[3])
        c_x1, c_y1 = unmap(c_cx - c_bw * 0.5, c_cy - c_bh * 0.5)
        c_x2, c_y2 = unmap(c_cx + c_bw * 0.5, c_cy + c_bh * 0.5)
        if roi_rect is not None:
            rx1, ry1, rx2, ry2 = roi_rect
            if min(c_x2, rx2) <= max(c_x1, rx1) or min(c_y2, ry2) <= max(c_y1, ry1):
                continue
        if scores_list[idx_i] > best_sc:
            best_sc = scores_list[idx_i]
            best_local = idx_i

    if best_local is None:
        return None

    row = preds[keep[best_local]]
    best_conf = float(row[4])
    cx, cy, bw, bh = float(row[0]), float(row[1]), float(row[2]), float(row[3])

    bx1, by1 = unmap(cx - bw * 0.5, cy - bh * 0.5)
    bx2, by2 = unmap(cx + bw * 0.5, cy + bh * 0.5)
    ucx, ucy = unmap(cx, cy)

    kpt_vals = row[5:]
    num_kpts = min(len(KEYPOINT_NAMES), len(kpt_vals) // 3)
    kpts: dict[str, tuple[float, float, float]] = {}
    for i in range(num_kpts):
        kc = float(kpt_vals[3 * i + 2])
        kx, ky = unmap(float(kpt_vals[3 * i]), float(kpt_vals[3 * i + 1]))
        kpts[KEYPOINT_NAMES[i]] = (kx, ky, kc)

    sh = kpts.get("neck_shoulder", (ucx, ucy, 0.0))
    tb = kpts.get("tail_base", (ucx, ucy, 0.0))
    if sh[2] >= 0.35 and tb[2] >= 0.35:
        body_len = float(math.hypot(sh[0] - tb[0], sh[1] - tb[1]))
        heading = float(math.atan2(sh[1] - tb[1], sh[0] - tb[0]))
    else:
        body_len = 0.0
        heading = 0.0

    return PoseObservation(
        bbox=(bx1, by1, bx2, by2),
        det_conf=round(best_conf, 3),
        keypoints=kpts,
        body_length_px=round(body_len, 2),
        heading_rad=round(heading, 4),
        backend_name=backend_name,
    )


class OnnxYoloPoseEstimator(PoseEstimator):
    """
    Production custom-trained 6-keypoint Ultralytics YOLO11n-pose / YOLOv8n-pose ONNX wrapper.
    Expects shape [1, 4+1+6*3, num_anchors] trained on full camera frames with KEYPOINT_NAMES.
    Supports idle model unloading to reduce memory use between visits.
    """

    def __init__(
        self,
        model_path: str | Path,
        imgsz: int = 320,
        conf_thres: float = 0.35,
        iou_thres: float = 0.45,
        num_threads: int = 2,
    ):
        self.model_path = Path(model_path)
        self._requested_imgsz = int(imgsz)
        self.num_threads = int(num_threads)
        self.runner: Optional[OnnxRunner] = OnnxRunner(
            model_path=self.model_path, imgsz=imgsz, num_threads=num_threads
        )
        self.imgsz = self.runner.imgsz
        self.conf_thres = float(conf_thres)
        self.iou_thres = float(iou_thres)
        self.backend_name = f"onnx_yolo_pose_{self.runner.engine_name}"

    @property
    def is_loaded(self) -> bool:
        return self.runner is not None

    def _ensure_runner(self) -> OnnxRunner:
        if self.runner is None:
            self.runner = OnnxRunner(
                model_path=self.model_path,
                imgsz=self._requested_imgsz,
                num_threads=self.num_threads,
            )
            self.imgsz = self.runner.imgsz
            self.backend_name = f"onnx_yolo_pose_{self.runner.engine_name}"
        return self.runner

    def unload(self) -> None:
        if self.runner is not None:
            self.runner = None
            gc.collect()
            if sys.platform.startswith("linux"):
                try:
                    ctypes.CDLL("libc.so.6").malloc_trim(0)
                except Exception:
                    pass
            logger.info("Unloaded idle ONNX pose model %s to reclaim RAM", self.model_path.name)

    def infer(
        self,
        frame: np.ndarray,
        foreground_mask: Optional[np.ndarray] = None,
        roi_rect: Optional[tuple[int, int, int, int]] = None,
    ) -> Optional[PoseObservation]:
        runner = self._ensure_runner()
        h_img, w_img = frame.shape[:2]
        canvas, scale, (pad_w, pad_h) = _letterbox(frame, self.imgsz)
        raw = runner.run(canvas)
        return _decode_yolo_pose_predictions(
            preds=raw,
            frame_w=w_img,
            frame_h=h_img,
            ox=0,
            oy=0,
            scale=scale,
            pad_w=pad_w,
            pad_h=pad_h,
            conf_thres=self.conf_thres,
            iou_thres=self.iou_thres,
            backend_name=self.backend_name,
            roi_rect=roi_rect,
        )


class NcnnYoloPoseEstimator(PoseEstimator):
    """
    Optional NCNN YOLO-Pose inference wrapper.
    Expects `model.ncnn.param` and `model.ncnn.bin` exported via `yolo export format=ncnn half=True imgsz=320`.
    """

    backend_name = "ncnn_yolo_pose"

    def __init__(
        self,
        model_dir_or_param: str | Path,
        imgsz: int = 320,
        conf_thres: float = 0.35,
        iou_thres: float = 0.45,
        num_threads: int = 2,
    ):
        import ncnn  # Lazy import for the optional backend

        p = Path(model_dir_or_param)
        if p.is_dir():
            param_path = p / "model.ncnn.param"
            bin_path = p / "model.ncnn.bin"
        else:
            param_path = p
            bin_path = p.with_suffix(".bin")

        self.imgsz = int(imgsz)
        self.conf_thres = float(conf_thres)
        self.iou_thres = float(iou_thres)
        self.ncnn = ncnn
        self.net = ncnn.Net()
        self.net.opt.use_vulkan_compute = False
        self.net.opt.num_threads = int(num_threads)
        if self.net.load_param(str(param_path)) != 0 or self.net.load_model(str(bin_path)) != 0:
            raise RuntimeError(f"Failed to load NCNN model from {param_path}")

    def infer(
        self,
        frame: np.ndarray,
        foreground_mask: Optional[np.ndarray] = None,
        roi_rect: Optional[tuple[int, int, int, int]] = None,
    ) -> Optional[PoseObservation]:
        h_img, w_img = frame.shape[:2]
        crop, ox, oy = _safe_crop(frame, roi_rect)
        canvas, scale, (pad_w, pad_h) = _letterbox(crop, self.imgsz)

        mat_in = self.ncnn.Mat.from_pixels(
            canvas, self.ncnn.Mat.PixelType.PIXEL_BGR2RGB, self.imgsz, self.imgsz
        )
        mat_in.substract_mean_normalize([], [1.0 / 255.0, 1.0 / 255.0, 1.0 / 255.0])

        ex = self.net.create_extractor()
        ex.input("in0", mat_in)
        ret, mat_out = ex.extract("out0")
        if ret != 0:
            return None
        preds = np.array(mat_out)
        return _decode_yolo_pose_predictions(
            preds=preds,
            frame_w=w_img,
            frame_h=h_img,
            ox=ox,
            oy=oy,
            scale=scale,
            pad_w=pad_w,
            pad_h=pad_h,
            conf_thres=self.conf_thres,
            iou_thres=self.iou_thres,
            backend_name=self.backend_name,
        )


def create_pose_estimator(
    backend: str = "yolo_cat",
    model_path: str = "",
    imgsz: int = 640,
    conf_thres: float = 0.30,
    num_threads: int = 2,
) -> PoseEstimator:
    b = backend.lower().strip()
    if b == "yolo_cat":
        if model_path and Path(model_path).exists():
            return YoloCatHybridPoseEstimator(
                model_path=model_path,
                imgsz=imgsz,
                conf_thres=conf_thres,
                num_threads=num_threads,
            )
        logger.warning(
            "Model file '%s' missing for backend 'yolo_cat'; falling back to contour_fallback",
            model_path,
        )
        return ContourFallbackPoseEstimator()

    if b in ("onnx_pose", "onnx") and model_path and Path(model_path).exists():
        return OnnxYoloPoseEstimator(
            model_path=model_path,
            imgsz=imgsz,
            conf_thres=conf_thres,
            num_threads=num_threads,
        )
    if b in ("ncnn_pose", "ncnn") and model_path and Path(model_path).exists():
        return NcnnYoloPoseEstimator(
            model_dir_or_param=model_path,
            imgsz=imgsz,
            conf_thres=conf_thres,
            num_threads=num_threads,
        )
    return ContourFallbackPoseEstimator()
