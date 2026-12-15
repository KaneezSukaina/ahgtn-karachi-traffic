"""Unit tests verifying AHGTN shapes, numerical gradient sanity, and feature pipeline."""

from __future__ import annotations

import unittest
from pathlib import Path
import numpy as np

from src.data.corridor_simulator import generate_corridor_dataset, create_windowed_splits
from src.models.ahgtn_numpy import AHGTNConfig, AHGTNNumPy
from src.vision.detector_tracker import TrackedDetection
from src.vision.feature_extractor import aggregate_tracks_to_windows


ROOT = Path(__file__).resolve().parent.parent


class TestAHGTNPipeline(unittest.TestCase):
    def test_corridor_dataset_and_chronological_splits(self) -> None:
        ds = generate_corridor_dataset(ROOT / "configs" / "corridor_config.json", save_npz=False)
        self.assertEqual(ds.features.shape[1], 6)
        self.assertEqual(ds.features.shape[2], 14)
        self.assertEqual(ds.physical_adj.shape, (6, 6))
        np.testing.assert_allclose(ds.physical_adj.sum(axis=1), np.ones(6), atol=1e-4)

        splits = create_windowed_splits(ds, window_steps=12, horizons=[1, 2, 3])
        # Verify strict chronological separation with horizon gap
        self.assertLess(splits["train"]["sample_t"].max(), splits["val"]["sample_t"].min())
        self.assertLess(splits["val"]["sample_t"].max(), splits["test"]["sample_t"].min())

    def test_ahgtn_forward_backward_shapes(self) -> None:
        cfg = AHGTNConfig(num_nodes=6, num_features=14, window_steps=12, num_horizons=3, hidden_dim=12)
        model = AHGTNNumPy(cfg)
        x = np.random.default_rng(0).normal(size=(4, 12, 6, 14)).astype(np.float32)
        adj = np.eye(6, dtype=np.float32)
        y_f = np.zeros((4, 3, 6), dtype=np.float32)
        y_c = np.zeros((4, 3, 6), dtype=np.int64)
        cw = np.array([1.0, 1.0, 1.0], dtype=np.float32)

        fp, cl, cache = model.forward(x, adj, return_cache=True)
        self.assertEqual(fp.shape, (4, 3, 6))
        self.assertEqual(cl.shape, (4, 3, 6, 3))
        loss, grads = model.backward_and_loss(cache, fp, cl, y_f, y_c, cw)
        self.assertTrue(np.isfinite(loss))
        for k, g in grads.items():
            self.assertEqual(g.shape, model.params[k].shape, f"Gradient shape mismatch for {k}")
            self.assertTrue(np.all(np.isfinite(g)), f"Non-finite gradient for {k}")

    def test_vision_feature_aggregation(self) -> None:
        dets = [
            TrackedDetection(0, 10.0, 1, "motorcycle", (100, 300, 160, 420), 0.9),
            TrackedDetection(1, 20.0, 2, "rickshaw", (200, 360, 320, 500), 0.85),
            TrackedDetection(2, 310.0, 3, "bus_minibus", (50, 200, 300, 480), 0.88),
        ]
        mat = aggregate_tracks_to_windows(dets, window_sec=300.0)
        self.assertEqual(mat.shape, (2, 14))
        self.assertEqual(mat[0, 0], 1.0)  # 1 motorcycle in bin 0
        self.assertEqual(mat[0, 4], 1.0)  # 1 rickshaw in bin 0
        self.assertEqual(mat[1, 2], 1.0)  # 1 bus/minibus in bin 1


if __name__ == "__main__":
    unittest.main()
