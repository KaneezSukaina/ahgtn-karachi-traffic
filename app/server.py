"""Lightweight HTTP server and JSON API for the AHGTN Karachi Traffic MVP Portal.

Uses only Python standard library + NumPy — runs immediately after cloning with zero
extra framework installation:

    python app/server.py
    # Open http://localhost:8000
"""

from __future__ import annotations

import json
import math
import mimetypes
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Dict
from urllib.parse import urlparse

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.corridor_simulator import PCU_WEIGHTS  # noqa: E402
from src.explainability.explainer import explain_single_prediction  # noqa: E402
from src.models.ahgtn_numpy import AHGTNNumPy  # noqa: E402


STATIC_DIR = Path(__file__).resolve().parent / "static"
RESULTS_PATH = ROOT / "outputs" / "results.json"
TIMELINE_PATH = ROOT / "outputs" / "sample_timeline.json"
CKPT_PATH = ROOT / "outputs" / "checkpoints" / "ahgtn_best.npz"
CONFIG_PATH = ROOT / "configs" / "corridor_config.json"


class AppState:
    def __init__(self) -> None:
        self.cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
        self.results = json.loads(RESULTS_PATH.read_text(encoding="utf-8")) if RESULTS_PATH.exists() else {}
        self.timeline = json.loads(TIMELINE_PATH.read_text(encoding="utf-8")) if TIMELINE_PATH.exists() else {}
        self.model, self.meta = AHGTNNumPy.load(CKPT_PATH)
        self.feat_mean = np.array(self.meta["feat_mean"], dtype=np.float32)
        self.feat_std = np.array(self.meta["feat_std"], dtype=np.float32)
        self.flow_mean = float(self.meta["flow_mean"])
        self.flow_std = float(self.meta["flow_std"])
        self.physical_adj = np.array(self.meta["physical_adj"], dtype=np.float32)
        self.adaptive_adj = self.model.adaptive_adjacency()

    def build_scenario_window(self, payload: Dict) -> np.ndarray:
        """Synthesize a realistic 12-step (60 min) observation window from UI controls."""
        hour = float(payload.get("hour", 18.0))
        is_weekend = 1.0 if payload.get("is_weekend", False) else 0.0
        rain = float(np.clip(payload.get("rain_intensity", 0.0), 0.0, 1.0))
        inc_node = int(payload.get("incident_node", 3))
        inc_sev = float(np.clip(payload.get("incident_severity", 0.0), 0.0, 1.0))
        demand_scale = float(np.clip(payload.get("demand_scale", 1.0), 0.3, 1.8))
        moto_share = float(np.clip(payload.get("motorcycle_share", 0.40), 0.15, 0.65))

        cameras = self.cfg["cameras"]
        n_nodes = len(cameras)
        t_len = int(self.cfg["window_steps"])
        bin_min = int(self.cfg["time_bin_minutes"])
        x_raw = np.zeros((1, t_len, n_nodes, 14), dtype=np.float32)

        # Remaining class shares scaled proportionally around baseline Karachi mix
        rem = max(0.05, 1.0 - moto_share)
        base_rem = np.array([0.27, 0.11, 0.04, 0.18], dtype=np.float32)
        base_rem = base_rem / base_rem.sum() * rem
        p_mix = np.array([moto_share, base_rem[0], base_rem[1], base_rem[2], base_rem[3]], dtype=np.float32)

        capacities = np.array([c["capacity_vpm"] * bin_min for c in cameras], dtype=np.float32)

        for t in range(t_len):
            h_cur = (hour - (t_len - 1 - t) * (bin_min / 60.0)) % 24.0
            sin_tod = math.sin(2.0 * math.pi * h_cur / 24.0)
            cos_tod = math.cos(2.0 * math.pi * h_cur / 24.0)
            ramp = 0.72 + 0.28 * (t / max(t_len - 1, 1))

            for i in range(n_nodes):
                node_bias = 1.0 + 0.08 * math.sin(i * 1.1)
                inc_i = inc_sev * ramp if i == inc_node else (0.18 * inc_sev * ramp if abs(i - inc_node) == 1 else 0.0)
                cap_eff = capacities[i] * max(0.4, 1.0 - 0.16 * rain - 0.36 * inc_i)
                base_ratio = float(np.clip(0.62 * demand_scale * node_bias * (0.94 + 0.06 * ramp), 0.15, 1.32))
                occ = float(np.clip(math.tanh(1.12 * base_ratio) + 0.16 * inc_i + 0.08 * rain, 0.08, 0.98))
                queue = float(np.clip(0.85 * max(0.0, occ - 0.28) + 0.32 * inc_i + 0.14 * rain, 0.04, 1.0))
                cong_pen = 1.0 - 0.38 * (occ - 0.72) / 0.28 if occ > 0.72 else 1.0
                total_flow = float(np.clip(base_ratio * cap_eff * cong_pen, 18.0, capacities[i] * 1.12))
                counts = total_flow * p_mix
                pcu_flow = float(np.dot(counts, PCU_WEIGHTS))

                x_raw[0, t, i, 0:5] = counts
                x_raw[0, t, i, 5] = total_flow
                x_raw[0, t, i, 6] = pcu_flow
                x_raw[0, t, i, 7] = occ
                x_raw[0, t, i, 8] = queue
                x_raw[0, t, i, 9] = sin_tod
                x_raw[0, t, i, 10] = cos_tod
                x_raw[0, t, i, 11] = is_weekend
                x_raw[0, t, i, 12] = rain
                x_raw[0, t, i, 13] = inc_i
        return x_raw

    def predict_scenario(self, payload: Dict) -> Dict:
        x_raw = self.build_scenario_window(payload)
        x_norm = (x_raw - self.feat_mean) / self.feat_std
        flow_norm, probs = self.model.predict(x_norm, self.physical_adj)
        flow_vpm5 = flow_norm[0] * self.flow_std + self.flow_mean  # (H, N)
        probs0 = probs[0]  # (H, N, 3)

        focus_node = int(np.clip(payload.get("focus_node", 3), 0, len(self.cfg["cameras"]) - 1))
        focus_horizon = int(np.clip(payload.get("focus_horizon", 1), 0, 2))
        explanation = explain_single_prediction(
            self.model,
            x_norm,
            self.physical_adj,
            focus_node,
            focus_horizon,
            self.cfg["cameras"],
            self.flow_mean,
            self.flow_std,
        )

        # Latest observed class mix at focus node
        latest_counts = x_raw[0, -1, focus_node, 0:5]
        nodes_out = []
        for i, cam in enumerate(self.cfg["cameras"]):
            horizons_out = []
            for h_idx, h_min in enumerate(self.cfg["horizons_minutes"]):
                cls_id = int(np.argmax(probs0[h_idx, i]))
                horizons_out.append(
                    {
                        "horizon_minutes": h_min,
                        "predicted_flow": round(float(max(0.0, flow_vpm5[h_idx, i])), 1),
                        "predicted_class": cls_id,
                        "label": ["Free Flow", "Moderate", "Severe"][cls_id],
                        "probs": [round(float(v), 4) for v in probs0[h_idx, i]],
                    }
                )
            nodes_out.append(
                {
                    "index": i,
                    "id": cam["id"],
                    "name": cam["name"],
                    "x": cam["x"],
                    "y": cam["y"],
                    "lanes": cam["lanes"],
                    "current_flow": round(float(x_raw[0, -1, i, 5]), 1),
                    "current_occupancy": round(float(x_raw[0, -1, i, 7]), 3),
                    "current_queue": round(float(x_raw[0, -1, i, 8]), 3),
                    "horizons": horizons_out,
                }
            )

        return {
            "nodes": nodes_out,
            "focus_node": focus_node,
            "focus_horizon": focus_horizon,
            "focus_class_mix": {
                "motorcycle": round(float(latest_counts[0]), 1),
                "car": round(float(latest_counts[1]), 1),
                "bus_minibus": round(float(latest_counts[2]), 1),
                "truck": round(float(latest_counts[3]), 1),
                "rickshaw": round(float(latest_counts[4]), 1),
            },
            "explanation": explanation,
            "physical_adj": np.round(self.physical_adj, 4).tolist(),
            "adaptive_adj": np.round(self.adaptive_adj, 4).tolist(),
        }


STATE: AppState | None = None


class Handler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args) -> None:  # quiet logs
        return

    def _send_json(self, obj: Dict, status: int = 200) -> None:
        raw = json.dumps(obj).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(raw)

    def _send_file(self, path: Path) -> None:
        if not path.exists() or not path.is_file():
            self.send_error(404, "Not found")
            return
        mime, _ = mimetypes.guess_type(str(path))
        raw = path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", f"{mime or 'application/octet-stream'}; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_OPTIONS(self) -> None:
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        p = parsed.path
        if p == "/api/health":
            self._send_json({"status": "ok", "model": "AHGTN-NumPy", "corridor": STATE.cfg["corridor"]})
        elif p == "/api/results":
            self._send_json(STATE.results)
        elif p == "/api/timeline":
            self._send_json(STATE.timeline)
        elif p == "/api/config":
            self._send_json(STATE.cfg)
        elif p == "/" or p == "/index.html":
            self._send_file(STATIC_DIR / "index.html")
        else:
            candidate = (STATIC_DIR / p.lstrip("/")).resolve()
            if str(candidate).startswith(str(STATIC_DIR.resolve())):
                self._send_file(candidate)
            else:
                self.send_error(403, "Forbidden")

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path != "/api/predict":
            self.send_error(404, "Endpoint not found")
            return
        length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(length).decode("utf-8") if length > 0 else "{}"
        try:
            payload = json.loads(body)
            out = STATE.predict_scenario(payload)
            self._send_json(out)
        except Exception as exc:
            self._send_json({"error": str(exc)}, status=400)


def main(host: str = "127.0.0.1", port: int = 8000) -> None:
    global STATE
    STATE = AppState()
    server = ThreadingHTTPServer((host, port), Handler)
    print(f"AHGTN Karachi Traffic Portal running at http://{host}:{port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down portal server.")
        server.server_close()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    main(args.host, args.port)
