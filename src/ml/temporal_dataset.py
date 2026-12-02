"""
MotionMind AI - Level 3: Temporal Motion Sequence Dataset Generator
Synthesizes realistic 24-frame 3D motion trajectories (swipe, circle, wave, push, PSL signs)
with speed warping, spatial scale, orientation tilt, and sensor jitter augmentations.
"""

import math
import random
from typing import Tuple, List
import numpy as np

from src.ml.dataset_generator import get_base_hand_skeleton, curl_finger, apply_3d_rotation
from src.ml.temporal_gestures import TEMPORAL_GESTURE_CLASSES
from src.features.sequence_buffer import TemporalSequenceBuffer
from src.features.temporal_feature_extractor import extract_sequence_features, TEMPORAL_FEATURE_DIM

SEQUENCE_LENGTH = 24


def _build_hand_for_motion(gesture_name: str, progress: float) -> List[List[float]]:
    """
    Generate a single frame of 21 hand landmarks at normalized progress t in [0.0, 1.0]
    for the requested dynamic gesture trajectory.
    """
    pts = [list(pt) for pt in get_base_hand_skeleton()]

    # Smooth easing curve (ease-in-out)
    ease = 0.5 - 0.5 * math.cos(math.pi * progress)
    dx, dy, dz = 0.0, 0.0, 0.0

    if gesture_name == "Idle":
        # Tiny natural breathing micro-jitter
        dx = 0.005 * math.sin(2.0 * math.pi * progress)
        dy = 0.005 * math.cos(2.0 * math.pi * progress)

    elif gesture_name == "Swipe Left":
        dx = 0.25 - 0.50 * ease
        dy = 0.02 * math.sin(math.pi * progress)

    elif gesture_name == "Swipe Right":
        dx = -0.25 + 0.50 * ease
        dy = 0.02 * math.sin(math.pi * progress)

    elif gesture_name == "Swipe Up":
        # Open palm sweeping upward (-Y in image space)
        dy = 0.22 - 0.44 * ease
        dx = 0.015 * math.sin(math.pi * progress)

    elif gesture_name == "Swipe Down":
        # Open palm sweeping downward (+Y in image space)
        dy = -0.22 + 0.44 * ease
        dx = 0.015 * math.sin(math.pi * progress)

    elif gesture_name == "Circle CW":
        # Index pointing or open hand drawing a clockwise circle in XY
        curl_finger(pts, 9, 10, 11, 12, 0.9)
        curl_finger(pts, 13, 14, 15, 16, 0.9)
        curl_finger(pts, 17, 18, 19, 20, 0.9)
        theta = 2.0 * math.pi * progress
        radius = 0.18
        dx = radius * math.cos(theta)
        dy = radius * math.sin(theta)

    elif gesture_name == "Wave":
        # Oscillating left-right wave (2.5 cycles) with upper hand arc
        angle = 2.5 * math.pi * progress
        dx = 0.16 * math.sin(angle)
        dy = -0.05 * abs(math.cos(angle))

    elif gesture_name == "Push Forward":
        # Open palm thrusting along -Z (closer to camera) and expanding slightly
        dz = -0.22 * ease
        curl_finger(pts, 5, 6, 7, 8, 0.15 * (1.0 - ease))

    elif gesture_name == "PSL Assalam-o-Alaikum":
        # Hand rises toward forehead/temple (-Y, -X) then sweeps forward/right (+X, -Z)
        if progress < 0.45:
            p = progress / 0.45
            dx = -0.08 * p
            dy = -0.18 * p
            dz = -0.02 * p
        else:
            p = (progress - 0.45) / 0.55
            dx = -0.08 + 0.20 * p
            dy = -0.18 + 0.08 * p
            dz = -0.02 - 0.10 * p

    elif gesture_name == "PSL Madad":
        # Flat palm cupped upward lifting steadily along -Y (upward) with slight forward arc
        curl_finger(pts, 5, 6, 7, 8, 0.20)
        curl_finger(pts, 9, 10, 11, 12, 0.20)
        curl_finger(pts, 13, 14, 15, 16, 0.20)
        curl_finger(pts, 17, 18, 19, 20, 0.20)
        dy = 0.14 - 0.30 * ease
        dz = -0.06 * ease

    for i in range(len(pts)):
        pts[i][0] += dx
        pts[i][1] += dy
        pts[i][2] += dz

    return pts


def synthesize_sequence_sample(gesture_name: str, seq_len: int = SEQUENCE_LENGTH) -> np.ndarray:
    """
    Generate a single augmented (seq_len, TEMPORAL_FEATURE_DIM) tensor for a gesture class.
    Applies speed/phase warping, 3D tilt, scale variation, and frame jitter.
    """
    buf = TemporalSequenceBuffer(sequence_length=seq_len)

    # Random trajectory speed & phase shift
    speed_scale = random.uniform(0.80, 1.20)
    phase_offset = random.uniform(-0.08, 0.08)

    # Consistent per-sample 3D orientation & hand scale
    yaw = random.uniform(-18.0, 18.0)
    pitch = random.uniform(-15.0, 15.0)
    roll = random.uniform(-18.0, 18.0)
    hand_scale = random.uniform(0.80, 1.25)
    traj_scale = random.uniform(0.80, 1.25)

    base_offset = np.array([
        random.uniform(-0.12, 0.12),
        random.uniform(-0.12, 0.12),
        random.uniform(-0.05, 0.05),
    ], dtype=np.float32)

    for frame_idx in range(seq_len):
        raw_t = frame_idx / max(1, seq_len - 1)
        warped_t = min(1.0, max(0.0, raw_t * speed_scale + phase_offset))

        frame_pts = np.array(_build_hand_for_motion(gesture_name, warped_t), dtype=np.float32)
        # Apply trajectory scale around resting origin
        frame_pts = frame_pts * traj_scale
        # Apply 3D camera-angle rotation around frame 0 wrist
        frame_pts = apply_3d_rotation(frame_pts, yaw, pitch, roll)
        # Apply hand size variation
        wrist = frame_pts[0].copy()
        frame_pts = wrist + (frame_pts - wrist) * hand_scale
        # Apply global screen offset + sensor noise
        frame_pts += base_offset
        frame_pts += np.random.normal(0.0, 0.004, frame_pts.shape).astype(np.float32)

        buf.add_frame(frame_pts.tolist(), timestamp=frame_idx * 0.033)

    norm_seq = buf.get_normalized_sequence()
    return extract_sequence_features(norm_seq)


def generate_temporal_dataset(
    samples_per_class: int = 240,
    seq_len: int = SEQUENCE_LENGTH,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate balanced dataset (X, y) across all dynamic temporal gesture classes.
    Returns:
        X: float32 array of shape (N, seq_len, TEMPORAL_FEATURE_DIM)
        y: int64 array of shape (N,)
    """
    random.seed(seed)
    np.random.seed(seed)

    X_list = []
    y_list = []

    for class_idx, gesture_name in enumerate(TEMPORAL_GESTURE_CLASSES):
        for _ in range(samples_per_class):
            seq_feats = synthesize_sequence_sample(gesture_name, seq_len=seq_len)
            X_list.append(seq_feats)
            y_list.append(class_idx)

    X = np.stack(X_list, axis=0).astype(np.float32)
    y = np.array(y_list, dtype=np.int64)
    return X, y
