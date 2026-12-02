"""
MotionMind AI - Level 3: Temporal Sequence Training, Benchmarking & ONNX Export
Trains both Bidirectional LSTM and Transformer models on 24-frame kinematic sequences,
evaluates test metrics, saves the winning PyTorch checkpoint, and exports a verified ONNX graph.
"""

import os
import sys
import json
import time
from typing import Dict, Tuple
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import onnx

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from src.ml.temporal_gestures import TEMPORAL_GESTURE_CLASSES
from src.ml.temporal_model import TemporalLSTMClassifier, TemporalTransformerClassifier
from src.ml.temporal_dataset import generate_temporal_dataset, SEQUENCE_LENGTH
from src.features.temporal_feature_extractor import TEMPORAL_FEATURE_DIM


def load_or_generate_temporal_data(npz_path: str = "data/temporal_gestures.npz") -> Tuple[np.ndarray, np.ndarray]:
    """Load cached temporal dataset or synthesize a fresh one."""
    if os.path.exists(npz_path):
        data = np.load(npz_path)
        return data["X"].astype(np.float32), data["y"].astype(np.int64)
    return generate_temporal_dataset(samples_per_class=240, seq_len=SEQUENCE_LENGTH)


def train_single_model(
    model: nn.Module,
    train_loader: DataLoader,
    X_val: torch.Tensor,
    y_val: torch.Tensor,
    epochs: int = 25,
    lr: float = 2e-3,
) -> Tuple[nn.Module, float, float]:
    """Train a PyTorch sequence classifier and restore its best validation checkpoint."""
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss()

    best_val_acc = 0.0
    best_state = None
    t0 = time.time()

    for _epoch in range(epochs):
        model.train()
        for xb, yb in train_loader:
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
        scheduler.step()

        model.eval()
        with torch.no_grad():
            val_logits = model(X_val)
            val_preds = torch.argmax(val_logits, dim=1)
            val_acc = float((val_preds == y_val).float().mean().item())
            if val_acc >= best_val_acc:
                best_val_acc = val_acc
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    elapsed = time.time() - t0
    return model, best_val_acc, elapsed


def export_to_onnx(
    model: nn.Module,
    seq_len: int,
    feature_dim: int,
    onnx_path: str = "models/temporal_gesture.onnx",
) -> None:
    """Export trained PyTorch sequence model to ONNX and verify graph validity."""
    model.eval()
    dummy_input = torch.randn(1, seq_len, feature_dim, dtype=torch.float32)

    torch.onnx.export(
        model,
        dummy_input,
        onnx_path,
        input_names=["sequence"],
        output_names=["logits"],
        dynamic_axes={"sequence": {0: "batch_size"}, "logits": {0: "batch_size"}},
        opset_version=17,
        dynamo=False,
    )
    onnx_model = onnx.load(onnx_path)
    onnx.checker.check_model(onnx_model)


def run_temporal_training(epochs: int = 25) -> Dict:
    """Execute end-to-end training, benchmarking, ONNX export, and metric logging."""
    torch.manual_seed(42)
    np.random.seed(42)

    os.makedirs("models", exist_ok=True)
    os.makedirs("docs", exist_ok=True)

    X, y = load_or_generate_temporal_data()
    print(f"Loaded temporal dataset: X={X.shape}, y={y.shape}, classes={len(TEMPORAL_GESTURE_CLASSES)}")

    # Stratified 70% Train / 15% Val / 15% Test
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X, y, test_size=0.15, stratify=y, random_state=42
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val, y_train_val, test_size=0.1765, stratify=y_train_val, random_state=42
    )

    # Compute feature standardization from training split only
    feat_mean = X_train.mean(axis=(0, 1), keepdims=True).astype(np.float32)
    feat_std = (X_train.std(axis=(0, 1), keepdims=True) + 1e-6).astype(np.float32)

    X_train_norm = (X_train - feat_mean) / feat_std
    X_val_norm = (X_val - feat_mean) / feat_std
    X_test_norm = (X_test - feat_mean) / feat_std

    train_ds = TensorDataset(torch.from_numpy(X_train_norm), torch.from_numpy(y_train))
    train_loader = DataLoader(train_ds, batch_size=64, shuffle=True)

    X_val_t = torch.from_numpy(X_val_norm)
    y_val_t = torch.from_numpy(y_val)
    X_test_t = torch.from_numpy(X_test_norm)

    num_classes = len(TEMPORAL_GESTURE_CLASSES)
    candidates = {
        "TemporalLSTM": TemporalLSTMClassifier(
            input_dim=TEMPORAL_FEATURE_DIM,
            hidden_dim=64,
            num_layers=2,
            num_classes=num_classes,
        ),
        "TemporalTransformer": TemporalTransformerClassifier(
            input_dim=TEMPORAL_FEATURE_DIM,
            d_model=64,
            nhead=4,
            num_layers=2,
            num_classes=num_classes,
        ),
    }

    benchmarks = {}
    best_name = None
    best_model = None
    best_val_acc = -1.0

    for name, model in candidates.items():
        trained, val_acc, elapsed = train_single_model(
            model, train_loader, X_val_t, y_val_t, epochs=epochs
        )
        benchmarks[name] = {
            "val_accuracy": round(val_acc, 4),
            "train_time_sec": round(elapsed, 2),
            "param_count": sum(p.numel() for p in trained.parameters()),
        }
        print(f"[{name}] Val Acc: {val_acc*100:.2f}% | Params: {benchmarks[name]['param_count']} | Time: {elapsed:.2f}s")
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_name = name
            best_model = trained

    # Evaluate winner on test set
    best_model.eval()
    with torch.no_grad():
        test_logits = best_model(X_test_t)
        y_pred = torch.argmax(test_logits, dim=1).numpy()

    test_acc = float(accuracy_score(y_test, y_pred))
    report = classification_report(
        y_test, y_pred, target_names=TEMPORAL_GESTURE_CLASSES, output_dict=True
    )
    cm = confusion_matrix(y_test, y_pred)

    print(f"\nWinner: {best_name} | Test Accuracy: {test_acc*100:.2f}%")

    # Save PyTorch checkpoint with normalization stats
    pt_path = "models/temporal_gesture.pt"
    torch.save(
        {
            "arch": best_name,
            "state_dict": best_model.state_dict(),
            "input_dim": TEMPORAL_FEATURE_DIM,
            "seq_len": SEQUENCE_LENGTH,
            "num_classes": num_classes,
            "classes": TEMPORAL_GESTURE_CLASSES,
            "feat_mean": feat_mean.squeeze(0),
            "feat_std": feat_std.squeeze(0),
        },
        pt_path,
    )
    print(f"Saved PyTorch checkpoint to {pt_path}")

    # Export ONNX model and validate
    onnx_path = "models/temporal_gesture.onnx"
    export_to_onnx(best_model, SEQUENCE_LENGTH, TEMPORAL_FEATURE_DIM, onnx_path=onnx_path)
    print(f"Exported & verified ONNX model at {onnx_path}")

    metrics = {
        "best_model": best_name,
        "test_accuracy": round(test_acc, 4),
        "val_accuracy": round(best_val_acc, 4),
        "sequence_length": SEQUENCE_LENGTH,
        "feature_dim": TEMPORAL_FEATURE_DIM,
        "benchmarks": benchmarks,
        "classification_report": report,
        "confusion_matrix": cm.tolist(),
    }
    with open("docs/temporal_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    return metrics


if __name__ == "__main__":
    run_temporal_training()
