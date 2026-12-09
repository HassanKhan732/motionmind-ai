"""
MotionMind AI - Integration Tests: Level 4 Holistic & 3D Avatar Pipeline
"""

import os
import sys
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.features.ik_solver import solve_two_bone_ik
from src.features.expression_classifier import classify_expression
from src.ml.psl_avatar_poses import get_psl_avatar_pose
from src.tracking.holistic_server import build_holistic_payload


class TestLevel4Integration(unittest.TestCase):

    def test_holistic_to_avatar_payload_pipeline(self):
        pose = get_psl_avatar_pose("PSL_SALAAM")
        self.assertIsNotNone(pose)

        sh, el = solve_two_bone_ik(0.45, 0.15)
        expr = classify_expression({"mouthSmileLeft": 0.7, "mouthSmileRight": 0.7})
        self.assertEqual(expr, "Smiling")

        payload = build_holistic_payload(
            is_tracking=True,
            fps=60.0,
            gesture_info={"name": "PSL Salaam", "confidence": 0.98, "stable": True},
            holistic_data={
                "head_pose": pose["head_pose"],
                "pose_ik": pose["pose_ik"],
                "ik_angles": {"shoulder": sh, "elbow": el},
                "expression": expr,
            },
        )
        self.assertTrue(payload["is_tracking"])
        self.assertEqual(payload["holistic"]["expression"], "Smiling")


if __name__ == "__main__":
    unittest.main()
