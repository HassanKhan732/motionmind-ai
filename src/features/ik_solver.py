"""
MotionMind AI - Level 4: 2-Bone Analytical Inverse Kinematics (IK) Solver
Computes shoulder and elbow joint angles from a 3D target wrist position.
"""

import math
from typing import Tuple


def solve_two_bone_ik(
    target_x: float,
    target_y: float,
    upper_len: float = 0.55,
    lower_len: float = 0.50,
) -> Tuple[float, float]:
    """
    Solve 2D/planar 2-bone IK using the Law of Cosines.

    Returns:
        (shoulder_angle_rad, elbow_angle_rad)
    """
    dist = math.sqrt(target_x * target_x + target_y * target_y)
    max_reach = upper_len + lower_len - 1e-4
    min_reach = abs(upper_len - lower_len) + 1e-4
    dist = max(min_reach, min(max_reach, dist))

    # Law of cosines for elbow interior angle
    cos_elbow = (upper_len**2 + lower_len**2 - dist**2) / (2.0 * upper_len * lower_len)
    cos_elbow = max(-1.0, min(1.0, cos_elbow))
    elbow_angle = math.pi - math.acos(cos_elbow)

    # Shoulder angle
    cos_alpha = (upper_len**2 + dist**2 - lower_len**2) / (2.0 * upper_len * dist)
    cos_alpha = max(-1.0, min(1.0, cos_alpha))
    alpha = math.acos(cos_alpha)
    base_angle = math.atan2(target_y, target_x)
    shoulder_angle = base_angle + alpha

    return round(shoulder_angle, 4), round(elbow_angle, 4)
