"""Print exact values for missed falls."""
from pathlib import Path
import numpy as np

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "csi_dataset"
train_data = np.load(DATA_DIR / "train.npz")

from test_fast_pipeline import evaluate_sample_fast

fall_indices = np.where(train_data["labels"] == 1)[0]
for idx in fall_indices:
    det, sc, st, lat = evaluate_sample_fast(train_data["i_data"][idx], train_data["q_data"][idx], confirm_frames=40)
    if not det:
        act = train_data["activities"][idx]
        dist = train_data["distances"][idx]
        print(f"MISSED FALL: {act:15s} (dist={dist:.1f}m) -> Final State: {st}, MaxScore: {sc:.1f}")
