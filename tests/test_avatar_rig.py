"""
MotionMind AI - Level 4 Unit Tests: Avatar Skeletal Rig & Facial Blendshapes
Tests pose-to-IK coordinate normalization, facial blendshape mapping, and rig smoothing.
"""

import os
import sys
import unittest
from types import SimpleNamespace

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.features.avatar_rig_features import (
    extract_pose_rig,
    extract_face_rig,
    AvatarRigSmoother,
    POSE_NOSE,
    POSE_LEFT_SHOULDER,
    POSE_RIGHT_SHOULDER,
    POSE_LEFT_ELBOW,
    POSE_RIGHT_ELBOW,
    POSE_LEFT_WRIST,
    POSE_RIGHT_WRIST,
)


def make_lm(x=0.5, y=0.5, z=0.0):
    return SimpleNamespace(x=x, y=y, z=z)


def make_mock_pose():
    lms = [make_lm(0.5, 0.5, 0.0) for _ in range(33)]
    lms[POSE_NOSE] = make_lm(0.5, 0.25, -0.05)
    lms[POSE_LEFT_SHOULDER] = make_lm(0.65, 0.45, 0.0)
    lms[POSE_RIGHT_SHOULDER] = make_lm(0.35, 0.45, 0.0)
    lms[POSE_LEFT_ELBOW] = make_lm(0.72, 0.60, -0.05)
    lms[POSE_RIGHT_ELBOW] = make_lm(0.28, 0.60, -0.05)
    lms[POSE_LEFT_WRIST] = make_lm(0.75, 0.40, -0.15)
    lms[POSE_RIGHT_WRIST] = make_lm(0.25, 0.40, -0.15)
    return lms


class TestAvatarRigFeatures(unittest.TestCase):

    def test_pose_rig_outputs_normalized_ik_targets(self):
        pose = make_mock_pose()
        rig = extract_pose_rig(pose)

        self.assertIn("torso", rig)
        self.assertIn("head_pose", rig)
        self.assertIn("ik_targets", rig)

        lw = rig["ik_targets"]["left_wrist"]
        rw = rig["ik_targets"]["right_wrist"]
        # Left shoulder x=0.65 -> left wrist x=0.75 is positive relative to shoulder mid (0.50)
        self.assertGreater(lw["x"], 0.0)
        self.assertLess(rw["x"], 0.0)
        # Wrists raised above shoulder_y (0.45 -> 0.40) yield positive 3D Y
        self.assertGreater(lw["y"], 0.0)

    def test_face_rig_with_blendshapes(self):
        blendshapes = [
            SimpleNamespace(category_name="eyeBlinkLeft", score=0.82),
            SimpleNamespace(category_name="eyeBlinkRight", score=0.10),
            SimpleNamespace(category_name="jawOpen", score=0.65),
            SimpleNamespace(category_name="mouthSmileLeft", score=0.70),
            SimpleNamespace(category_name="mouthSmileRight", score=0.80),
        ]
        face_rig = extract_face_rig(face_landmarks=None, face_blendshapes=blendshapes)
        expr = face_rig["expressions"]

        self.assertAlmostEqual(expr["blink_left"], 0.82, places=2)
        self.assertAlmostEqual(expr["mouth_open"], 0.65, places=2)
        self.assertAlmostEqual(expr["smile"], 0.75, places=2)

    def test_face_rig_geometric_fallback(self):
        face_lms = [make_lm(0.5, 0.5, 0.0) for _ in range(468)]
        face_lms[10] = make_lm(0.5, 0.30, 0.0)   # Forehead
        face_lms[152] = make_lm(0.5, 0.70, 0.0)  # Chin
        face_lms[234] = make_lm(0.35, 0.50, 0.0) # Left cheek
        face_lms[454] = make_lm(0.65, 0.50, 0.0) # Right cheek
        face_lms[1] = make_lm(0.56, 0.50, -0.05) # Nose shifted right -> positive yaw
        face_lms[13] = make_lm(0.5, 0.58, 0.0)   # Upper lip
        face_lms[14] = make_lm(0.5, 0.62, 0.0)   # Lower lip

        face_rig = extract_face_rig(face_landmarks=face_lms, face_blendshapes=None)
        self.assertGreater(face_rig["head"]["yaw"], 0.0)
        self.assertGreater(face_rig["expressions"]["mouth_open"], 0.0)

    def test_avatar_rig_smoother(self):
        smoother = AvatarRigSmoother(alpha=0.5)
        p1 = {"torso": {"roll": 0.0}, "expressions": {"smile": 0.0}}
        p2 = {"torso": {"roll": 0.4}, "expressions": {"smile": 1.0}}

        out1 = smoother.update(p1)
        self.assertEqual(out1["torso"]["roll"], 0.0)

        out2 = smoother.update(p2)
        self.assertAlmostEqual(out2["torso"]["roll"], 0.2, places=2)
        self.assertAlmostEqual(out2["expressions"]["smile"], 0.5, places=2)


if __name__ == "__main__":
    unittest.main()
