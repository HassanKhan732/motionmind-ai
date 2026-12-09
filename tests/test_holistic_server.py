"""
MotionMind AI - Unit Tests: Holistic WebSocket Payload Builder
"""

import os
import sys
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.tracking.holistic_server import build_holistic_payload


class TestHolisticServer(unittest.TestCase):

    def test_minimal_payload(self):
        p = build_holistic_payload(is_tracking=False, fps=29.94)
        self.assertFalse(p["is_tracking"])
        self.assertEqual(p["fps"], 29.9)
        self.assertNotIn("holistic", p)

    def test_full_holistic_payload(self):
        p = build_holistic_payload(
            is_tracking=True,
            fps=60.0,
            hand_transform={"position": {"x": 0, "y": 0, "z": 0}},
            gesture_info={"name": "Peace", "confidence": 0.99, "stable": True},
            holistic_data={"head_pose": {"pitch": 0.1, "yaw": -0.2, "roll": 0.0}},
        )
        self.assertTrue(p["is_tracking"])
        self.assertIn("transform", p)
        self.assertIn("gesture", p)
        self.assertIn("holistic", p)


if __name__ == "__main__":
    unittest.main()
