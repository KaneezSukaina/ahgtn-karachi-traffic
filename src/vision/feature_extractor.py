"""Aggregates tracked vehicle detections into fixed time-window traffic features."""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, Tuple

import numpy as np

from src.data.corridor_simulator import PCU_WEIGHTS, VEHICLE_CLASSES
from src.vision.detector_tracker import TrackedDetection


def aggregate_tracks_to_windows(
    detections: List[TrackedDetection],
    window_sec: float = 300.0,
    frame_area_px: float = 1280.0 * 720.0,
    context_by_bin: Dict[int, Tuple[float, float, float, float, float]] | None = None,
) -> np.ndarray:
    """Convert raw TrackedDetection list to shape (T_bins, 14) feature matrix.

    Computes class-wise unique track counts, total flow, PCU flow, bounding-box
    occupancy ratio, and queue-length proxy (density inside lower approach ROI).
    """
    if not detections:
        return np.zeros((0, 14), dtype=np.float32)

    bins_tracks: Dict[int, Dict[str, set]] = defaultdict(lambda: defaultdict(set))
    bins_area: Dict[int, List[float]] = defaultdict(list)
    bins_queue: Dict[int, List[float]] = defaultdict(list)

    for det in detections:
        b = int(det.timestamp_sec // window_sec)
        bins_tracks[b][det.vehicle_class].add(det.track_id)
        x1, y1, x2, y2 = det.bbox_xyxy
        area = max(0.0, (x2 - x1) * (y2 - y1)) / max(frame_area_px, 1.0)
        bins_area[b].append(area)
        # Queue proxy weights lower-frame stopped/dense boxes more heavily
        y_center_norm = min(1.0, max(0.0, ((y1 + y2) * 0.5) / 720.0))
        bins_queue[b].append(area * (0.5 + y_center_norm))

    max_bin = max(bins_tracks.keys())
    out = np.zeros((max_bin + 1, 14), dtype=np.float32)

    for b in range(max_bin + 1):
        counts = np.array([len(bins_tracks[b].get(c, set())) for c in VEHICLE_CLASSES], dtype=np.float32)
        total_flow = float(counts.sum())
        pcu_flow = float(np.dot(counts, PCU_WEIGHTS))
        occ = float(np.clip(np.mean(bins_area.get(b, [0.0])) * 12.0, 0.0, 1.0))
        queue = float(np.clip(np.mean(bins_queue.get(b, [0.0])) * 14.0, 0.0, 1.0))

        out[b, 0:5] = counts
        out[b, 5] = total_flow
        out[b, 6] = pcu_flow
        out[b, 7] = occ
        out[b, 8] = queue
        if context_by_bin and b in context_by_bin:
            out[b, 9:14] = np.array(context_by_bin[b], dtype=np.float32)

    return out
