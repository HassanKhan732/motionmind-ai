"""
MotionMind AI - Unit Tests: 2-Bone Analytical IK Solver
"""

import os
import sys
import math
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.features.ik_solver import solve_two_bone_ik


class TestIKSolver(unittest.TestCase):

    def test_full_extension_returns_near_zero_elbow(self):
        shoulder, elbow = solve_two_bone_ik(1.05, 0.0, upper_len=0.55, lower_len=0.50)
        self.assertAlmostEqual(elbow, 0.0, places=1)
        self.assertTrue(math.isfinite(shoulder))

    def test_clamped_out_of_reach_target(self):
        shoulder, elbow = solve_two_bone_ik(5.0, 5.0)
        self.assertTrue(math.isfinite(shoulder))
        self.assertTrue(math.isfinite(elbow))

    def test_bent_arm_positive_elbow(self):
        shoulder, elbow = solve_two_bone_ik(0.5, -0.3)
        self.assertGreater(elbow, 0.5)


if __name__ == "__main__":
    unittest.main()
