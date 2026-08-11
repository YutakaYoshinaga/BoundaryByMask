from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT.parent / "Experiment" / "code"))

from bbm.calibration import calibrate_tau
from bbm.data import find_training_pairs
from bbm.decoder import reconstruct_instances
from bbm.sdf import normalized_sdf, signed_distance
try:
    from SDFHead.distance_images import compute_sdf_from_color_parts
except ImportError:
    compute_sdf_from_color_parts = None


class CoreBehaviorTest(unittest.TestCase):
    def _mask(self) -> np.ndarray:
        mask = np.zeros((160, 200, 3), np.uint8)
        cv2.circle(mask, (55, 80), 28, (0, 0, 255), -1)
        cv2.circle(mask, (140, 80), 25, (0, 255, 0), -1)
        return mask

    def test_sdf_matches_experiment_implementation(self) -> None:
        if compute_sdf_from_color_parts is None:
            self.skipTest("Experiment reference implementation is not available")
        mask = self._mask()
        expected = compute_sdf_from_color_parts(mask)
        actual = signed_distance(mask)
        np.testing.assert_allclose(actual, expected, rtol=0, atol=0)

    def test_sdf_sign_and_range(self) -> None:
        sdf = normalized_sdf(self._mask(), 50.0)
        self.assertGreater(float(sdf[80, 55]), 0.0)
        self.assertLess(float(sdf[0, 0]), 0.0)
        self.assertLessEqual(float(np.abs(sdf).max()), 1.0)

    def test_tau_calibration_prefers_separated_components(self) -> None:
        mask = self._mask()
        prediction = normalized_sdf(mask, 50.0)
        tau = calibrate_tau([(prediction, mask)], reference_count=1, min_area=100)
        self.assertGreaterEqual(tau, 0.30)
        self.assertLessEqual(tau, 0.91)

    def test_decoder_returns_two_instances(self) -> None:
        mask = self._mask()
        sdf = normalized_sdf(mask, 50.0)
        image = np.full_like(mask, 180)
        labels = reconstruct_instances(
            sdf,
            image,
            tau_object=0.10,
            min_instance_area=100,
            tau_grow=0.0,
            expand_px=0,
            edge_weight=0.0,
        )
        self.assertEqual(sum(value != 0 for value in np.unique(labels)), 2)

    def test_pairing_accepts_part_prefix(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "train/images").mkdir(parents=True)
            (root / "train/masks").mkdir(parents=True)
            cv2.imwrite(str(root / "train/images/sample.png"), np.zeros((8, 8, 3), np.uint8))
            cv2.imwrite(str(root / "train/masks/part_sample.png"), np.zeros((8, 8, 3), np.uint8))
            pairs = find_training_pairs(root)
            self.assertEqual(pairs[0].stem, "sample")


if __name__ == "__main__":
    unittest.main()

