"""
MotionMind AI - Level 3: Temporal Kinematic Feature Extractor
Converts a (T, 21, 3) normalized landmark sequence into a (T, 48) sequence feature tensor
combining trajectory positions, frame-to-frame velocities, accelerations, and internal hand shape.
"""

import numpy as np

# Key landmarks representing overall trajectory and finger articulation
KEY_JOINT_INDICES = [0, 4, 8, 9, 12, 20]  # Wrist, ThumbTip, IndexTip, MiddleMCP, MiddleTip, PinkyTip
FINGERTIP_INDICES = [4, 8, 12, 16, 20]
TEMPORAL_FEATURE_DIM = 48


def extract_sequence_features(norm_seq: np.ndarray) -> np.ndarray:
    """
    Extract per-timestep kinematic features from a normalized sequence of shape (T, 21, 3).

    Per-frame feature layout (48 dims):
      - 18 dims: Normalized 3D positions of 6 key joints relative to sequence root
      - 18 dims: Instantaneous 3D velocities of the 6 key joints
      -  6 dims: Instantaneous 3D accelerations of Wrist (0) and IndexTip (8)
      -  5 dims: Fingertip-to-wrist distances (internal hand pose shape)
      -  1 dim : Thumb-to-index pinch distance
    """
    if norm_seq.ndim != 3 or norm_seq.shape[1:] != (21, 3):
        raise ValueError(f"Expected sequence shape (T, 21, 3), got {norm_seq.shape}")

    num_frames = norm_seq.shape[0]
    if num_frames == 0:
        return np.zeros((0, TEMPORAL_FEATURE_DIM), dtype=np.float32)

    # 1. Key joint positions: (T, 6, 3) -> (T, 18)
    key_pos = norm_seq[:, KEY_JOINT_INDICES, :]
    pos_flat = key_pos.reshape(num_frames, -1)

    # 2. Frame-to-frame velocity: (T, 6, 3) -> (T, 18)
    vel = np.zeros_like(key_pos)
    if num_frames > 1:
        vel[1:] = key_pos[1:] - key_pos[:-1]
    vel_flat = vel.reshape(num_frames, -1)

    # 3. Acceleration of Wrist (index 0 in key_pos) and IndexTip (index 2 in key_pos): (T, 2, 3) -> (T, 6)
    accel_joints = vel[:, [0, 2], :]
    accel = np.zeros_like(accel_joints)
    if num_frames > 2:
        accel[1:] = accel_joints[1:] - accel_joints[:-1]
    accel_flat = accel.reshape(num_frames, -1)

    # 4. Internal hand shape: distances from wrist (0) to 5 fingertips -> (T, 5)
    wrist_pos = norm_seq[:, 0:1, :]  # (T, 1, 3)
    tips_pos = norm_seq[:, FINGERTIP_INDICES, :]  # (T, 5, 3)
    tip_dists = np.linalg.norm(tips_pos - wrist_pos, axis=2)  # (T, 5)

    # 5. Thumb-to-index pinch distance -> (T, 1)
    pinch_dist = np.linalg.norm(norm_seq[:, 4, :] - norm_seq[:, 8, :], axis=1, keepdims=True)

    features = np.concatenate(
        [pos_flat, vel_flat, accel_flat, tip_dists, pinch_dist],
        axis=1,
    ).astype(np.float32)

    return features
