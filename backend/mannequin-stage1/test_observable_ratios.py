import unittest
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from observable_ratios import extract_observable_ratios


POINT_INDICES = {
    "shoulders": (11, 12),
    "elbows": (13, 14),
    "wrists": (15, 16),
    "arms": ((11, 13, 15), (12, 14, 16)),
    "hips": (23, 24),
    "knees": (25, 26),
    "ankles": (27, 28),
}


class ObservableRatioTests(unittest.TestCase):
    def setUp(self):
        self.mask = np.zeros((240, 160), dtype=bool)
        self.mask[48:180, 60:100] = True
        self.mask[70:90, 38:62] = True
        self.mask[70:90, 98:122] = True
        self.points = [None] * 33
        for index, point in {
            11: (0.4, 0.2),
            12: (0.6, 0.2),
            13: (0.25, 0.34),
            14: (0.75, 0.34),
            15: (0.2, 0.42),
            16: (0.8, 0.42),
            23: (0.45, 0.5),
            24: (0.55, 0.5),
            25: (0.45, 0.72),
            26: (0.55, 0.72),
            27: (0.45, 0.95),
            28: (0.55, 0.95),
        }.items():
            self.points[index] = point

    def test_extracts_observable_ratios_and_strips_real_image_arm_corridors(self):
        result = extract_observable_ratios(
            self.mask,
            self.points,
            point_indices=POINT_INDICES,
            strip_arms=True,
        )

        self.assertAlmostEqual(result["torsoToLeg"], 0.3 / ((0.22 + 0.23) / 2))
        self.assertGreater(result["outerShoulderToHip"], 0)
        self.assertGreater(result["outerWaistToHip"], 0)
        self.assertGreater(result["torsoMassIndex"], 0)
        self.assertLessEqual(result["torsoMassIndex"], 1)

    def test_world_depth_yaw_compensation_is_bounded(self):
        world = [(0.0, 0.0, 0.0)] * 33
        world[11] = (0.0, 0.0, 0.0)
        world[12] = (1.0, 0.0, 1.0)
        world[23] = (0.0, 0.0, 0.0)
        world[24] = (1.0, 0.0, 1.0)

        result = extract_observable_ratios(
            self.mask,
            self.points,
            point_indices=POINT_INDICES,
            world=world,
        )

        self.assertEqual(result["yawCorrection"], {"shoulder": 1.25, "hip": 1.25})


if __name__ == "__main__":
    unittest.main()
