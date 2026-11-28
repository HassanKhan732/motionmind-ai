"""
MotionMind AI - Temporal Sequence Buffer: Multi-Frame Sliding Window
Captures and buffers sequential 3D hand landmark frames for dynamic gesture recognition.
Applies temporal coordinate normalization, delta velocities, and motion energy tracking.
"""

import collections
import time
from typing import List, Tuple, Optional, Any
import numpy as np

from src.features.hand_features import _get_xyz


class TemporalSequenceBuffer:
    """
    Fixed-length sliding window buffer that stores recent hand landmark poses (T frames x 21 landmarks x 3 coords).
    Computes normalized sequence matrices and temporal kinematic dynamics.
    """

    def __init__(self, sequence_length: int = 24, min_motion_threshold: float = 0.04):
        self.sequence_length = sequence_length
        self.min_motion_threshold = min_motion_threshold
        # Stores frames of shape (21, 3)
        self.frames = collections.deque(maxlen=sequence_length)
        self.timestamps = collections.deque(maxlen=sequence_length)

    def reset(self):
        """Clear all historical sequence frames."""
        self.frames.clear()
        self.timestamps.clear()

    def is_full(self) -> bool:
        """Return True if sequence buffer contains a full temporal window."""
        return len(self.frames) >= self.sequence_length

    def add_frame(self, landmarks: List[Any], timestamp: Optional[float] = None) -> bool:
        """
        Extract (21, 3) coordinates from MediaPipe or synthetic landmarks and append to buffer.
        """
        t = timestamp if timestamp is not None else time.time()
        coords = np.zeros((21, 3), dtype=np.float32)

        for i in range(min(21, len(landmarks))):
            x, y, z = _get_xyz(landmarks[i])
            coords[i] = [x, y, z]

        self.frames.append(coords)
        self.timestamps.append(t)
        return self.is_full()

    def get_raw_sequence(self) -> np.ndarray:
        """
        Return raw temporal array of shape (N, 21, 3), where N <= sequence_length.
        """
        if not self.frames:
            return np.empty((0, 21, 3), dtype=np.float32)
        return np.array(self.frames, dtype=np.float32)

    def get_normalized_sequence(self) -> np.ndarray:
        """
        Produce a normalized temporal tensor of shape (sequence_length, 21, 3):
        - Centered relative to the sequence's root wrist position.
        - Normalized by the palm scale across the temporal window.
        """
        seq = self.get_raw_sequence()
        if len(seq) == 0:
            return np.zeros((self.sequence_length, 21, 3), dtype=np.float32)

        # Pad sequence with earliest frame if not yet full
        if len(seq) < self.sequence_length:
            pad_count = self.sequence_length - len(seq)
            first_frame = seq[0:1]
            padding = np.repeat(first_frame, pad_count, axis=0)
            seq = np.vstack([padding, seq])

        # Sequence-level root origin (Wrist landmark 0 of median frame)
        root_origin = seq[len(seq) // 2, 0, :].copy()
        centered = seq - root_origin

        # Palm scale factor (distance between wrist 0 and middle MCP 9)
        palm_dist = np.linalg.norm(seq[len(seq) // 2, 9, :] - seq[len(seq) // 2, 0, :])
        scale_factor = palm_dist if palm_dist > 1e-4 else 1.0

        normalized = centered / scale_factor
        return normalized

    def compute_temporal_displacement(self) -> Tuple[float, float, float]:
        """
        Compute net 3D displacement vector of the wrist from start to end of sequence window.
        """
        if len(self.frames) < 2:
            return (0.0, 0.0, 0.0)

        start_wrist = self.frames[0][0]
        end_wrist = self.frames[-1][0]
        dx = float(end_wrist[0] - start_wrist[0])
        dy = float(end_wrist[1] - start_wrist[1])
        dz = float(end_wrist[2] - start_wrist[2])
        return (dx, dy, dz)

    def compute_motion_energy(self) -> float:
        """
        Compute total kinetic motion energy across the sequence window (cumulative frame-to-frame delta).
        """
        if len(self.frames) < 2:
            return 0.0

        seq = np.array(self.frames, dtype=np.float32)
        # Delta between consecutive frames for landmark 0 (wrist) and landmark 9 (middle)
        wrist_deltas = np.diff(seq[:, 0, :], axis=0)
        dist_deltas = np.linalg.norm(wrist_deltas, axis=1)
        total_energy = float(np.sum(dist_deltas))
        return total_energy

    def is_in_motion(self) -> bool:
        """Return True if sequence motion energy exceeds the movement threshold."""
        return self.compute_motion_energy() >= self.min_motion_threshold
