"""
MotionMind AI - Unit Tests: PSL 3D Avatar Sign Keyframes
"""

import os
import sys
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.ml.psl_avatar_poses import PSL_AVATAR_KEYFRAMES, get_psl_avatar_pose


class TestPSLAvatarPoses(unittest.TestCase):

    def test_keyframes_present(self):
        self.assertIn("PSL_SALAAM", PSL_AVATAR_KEYFRAMES)
        self.assertIn("PSL_SHUKRIYA", PSL_AVATAR_KEYFRAMES)
        self.assertIn("PSL_MADAD", PSL_AVATAR_KEYFRAMES)

    def test_get_pose_returns_ik_and_head(self):
        pose = get_psl_avatar_pose("PSL_SALAAM")
        self.assertIsNotNone(pose)
        self.assertIn("head_pose", pose)
        self.assertIn("pose_ik", pose)

    def test_unknown_pose_returns_none(self):
        self.assertIsNone(get_psl_avatar_pose("UNKNOWN_SIGN"))


if __name__ == "__main__":
    unittest.main()
