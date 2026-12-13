import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eva.geometry_3d import compute_safe_corridor
from eva.prompt_builder import build_schema_payload


class CorridorTests(unittest.TestCase):
    def test_obstacles_use_the_depth_at_their_pixels(self):
        depth = np.full((100, 90), 8.0)
        elevation = np.zeros_like(depth)
        elevation[66:71] = 0.6
        depth[66:71, :30] = 5
        depth[66:71, 30:] = 1
        # With or without a crosswalk, elevated pixels remain obstacles.
        for crosswalk in (True, False):
            with self.subTest(crosswalk=crosswalk):
                corridor = compute_safe_corridor(depth, elevation, has_crosswalk_ahead=crosswalk)
                self.assertEqual(corridor["sector_clearance_m"], {"left": 5, "center": 1, "right": 1})
                self.assertEqual(corridor["clearer_side"], "left")

    def test_all_sectors_blocked_produces_explicit_abstention(self):
        depth = np.full((100, 90), 4.0)
        road = np.ones(depth.shape, dtype=bool)
        corridor = compute_safe_corridor(depth, np.zeros_like(depth), roadway_mask=road)
        self.assertEqual(set(corridor["blocked_roadway_sides"]), {"left", "center", "right"})
        self.assertIsNone(corridor["clearer_side"])
        self.assertIn("No walking direction could be verified", corridor["guidance_en"])
        self.assertIn("진행 방향을 권고하지", corridor["guidance_ko"])
        for lang in ("en", "ko"):
            with self.subTest(lang=lang):
                slot = build_schema_payload({}, {"safe_corridor": corridor}, "M3_full", lang)
                self.assertTrue(slot["safe_sidewalk_corridor"])
                self.assertEqual(slot["safe_sidewalk_corridor"], corridor[f"guidance_{lang}"])

    def test_crosswalk_reopens_flat_roadway(self):
        depth = np.full((100, 90), 4.0)
        road = np.ones(depth.shape, dtype=bool)
        corridor = compute_safe_corridor(depth, np.zeros_like(depth), roadway_mask=road, has_crosswalk_ahead=True)
        self.assertEqual(corridor["blocked_roadway_sides"], [])
        self.assertEqual(corridor["clearer_side"], "center")
