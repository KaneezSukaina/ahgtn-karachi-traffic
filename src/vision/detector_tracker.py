"""Privacy-preserving CCTV vehicle detection and multi-object tracking adapter.

Supports authorized Karachi traffic video via YOLOv8 + ByteTrack (optional deps:
`ultralytics`, `opencv-python`, `supervision`). Implements privacy-by-design safeguards:
- No facial recognition or Automatic Number Plate Recognition (ANPR)
- Optional Gaussian blurring of lower-plate/face regions in exported frames
- Explicit omission of speed estimates unless homography calibration is provided
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple


# Target heterogeneous Karachi vehicle taxonomy
KARACHI_CLASS_MAP: Dict[str, str] = {
    "motorcycle": "motorcycle",
    "motorbike": "motorcycle",
    "car": "car",
    "bus": "bus_minibus",
    "minibus": "bus_minibus",
    "truck": "truck",
    "rickshaw": "rickshaw",
    "auto-rickshaw": "rickshaw",
    "qingqi": "rickshaw",
}


@dataclass
class TrackedDetection:
    """Single tracked road-user observation within a video frame."""

    frame_idx: int
    timestamp_sec: float
    track_id: int
    vehicle_class: str
    bbox_xyxy: Tuple[float, float, float, float]
    confidence: float
    speed_kmh: Optional[float] = None  # Populated ONLY when camera calibration is enabled


class PrivacyFilter:
    """Applies irreversible spatial anonymization to frames saved for reporting."""

    def __init__(self, blur_kernel: int = 31) -> None:
        self.blur_kernel = blur_kernel if blur_kernel % 2 == 1 else blur_kernel + 1

    def anonymize_frame(self, frame, detections: List[TrackedDetection]):
        """Blur upper cabin/rider regions (faces) and lower bumpers (number plates)."""
        try:
            import cv2  # type: ignore
        except ImportError as exc:
            raise RuntimeError("Install opencv-python to run frame anonymization.") from exc

        out = frame.copy()
        h, w = out.shape[:2]
        for det in detections:
            x1, y1, x2, y2 = [int(v) for v in det.bbox_xyxy]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)
            box_h = y2 - y1
            if box_h < 16 or (x2 - x1) < 16:
                continue

            # Blur top 32% (rider/windshield face area) and bottom 24% (plate area)
            top_y2 = y1 + int(0.32 * box_h)
            bot_y1 = y2 - int(0.24 * box_h)
            for ry1, ry2 in ((y1, top_y2), (bot_y1, y2)):
                roi = out[ry1:ry2, x1:x2]
                if roi.size > 0:
                    out[ry1:ry2, x1:x2] = cv2.GaussianBlur(
                        roi, (self.blur_kernel, self.blur_kernel), 0
                    )
        return out


class KarachiCCTVDetectorTracker:
    """Thin adapter around Ultralytics YOLO + ByteTrack for authorized footage."""

    def __init__(
        self,
        weights_path: str = "yolov8n.pt",
        conf_threshold: float = 0.28,
        iou_threshold: float = 0.45,
        homography_matrix=None,
    ) -> None:
        self.weights_path = weights_path
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.homography_matrix = homography_matrix
        self._model = None

    def _load_model(self) -> None:
        try:
            from ultralytics import YOLO  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "Optional dependency 'ultralytics' is not installed. "
                "Install it to process authorized CCTV MP4 clips."
            ) from exc
        self._model = YOLO(self.weights_path)

    def process_video(
        self,
        video_path: str | Path,
        sample_stride: int = 3,
        max_frames: Optional[int] = None,
    ) -> List[TrackedDetection]:
        """Run detection + ByteTrack across sampled frames and emit anonymized tracks."""
        if self._model is None:
            self._load_model()

        tracks: List[TrackedDetection] = []
        results = self._model.track(
            source=str(video_path),
            stream=True,
            tracker="bytetrack.yaml",
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            vid_stride=sample_stride,
            verbose=False,
        )

        for idx, res in enumerate(results):
            if max_frames is not None and idx >= max_frames:
                break
            if res.boxes is None or res.boxes.id is None:
                continue

            names = res.names
            ids = res.boxes.id.int().cpu().tolist()
            cls_ids = res.boxes.cls.int().cpu().tolist()
            confs = res.boxes.conf.cpu().tolist()
            xyxys = res.boxes.xyxy.cpu().tolist()

            for tid, cid, conf, xyxy in zip(ids, cls_ids, confs, xyxys):
                raw_label = str(names.get(cid, "")).lower()
                mapped = KARACHI_CLASS_MAP.get(raw_label)
                if mapped is None:
                    continue
                tracks.append(
                    TrackedDetection(
                        frame_idx=idx * sample_stride,
                        timestamp_sec=(idx * sample_stride) / 25.0,
                        track_id=int(tid),
                        vehicle_class=mapped,
                        bbox_xyxy=tuple(float(v) for v in xyxy),
                        confidence=float(conf),
                        speed_kmh=None,  # Omitted unless homography calibrated
                    )
                )
        return tracks
