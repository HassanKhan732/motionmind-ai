"""
MotionMind AI - Level 3: Temporal Dataset Generation Entrypoint
Generates and saves balanced 3D motion gesture sequences to data/temporal_gestures.npz.
"""

import os
import sys
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.ml.temporal_dataset import generate_temporal_dataset, SEQUENCE_LENGTH
from src.ml.temporal_gestures import TEMPORAL_GESTURE_CLASSES


def main():
    os.makedirs("data", exist_ok=True)
    samples_per_class = 240
    print(f"Generating temporal dataset ({len(TEMPORAL_GESTURE_CLASSES)} classes x {samples_per_class} sequences)...")
    X, y = generate_temporal_dataset(samples_per_class=samples_per_class, seq_len=SEQUENCE_LENGTH)

    output_path = "data/temporal_gestures.npz"
    np.savez_compressed(output_path, X=X, y=y, classes=np.array(TEMPORAL_GESTURE_CLASSES))
    size_kb = os.path.getsize(output_path) / 1024.0
    print(f"Saved temporal dataset: shape={X.shape}, labels={y.shape}, file={output_path} ({size_kb:.1f} KB)")


if __name__ == "__main__":
    main()
