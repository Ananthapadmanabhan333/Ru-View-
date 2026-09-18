"""Test relative baseline normalization and post-impact settling."""
from pathlib import Path
import sys
import numpy as np

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

DATA_DIR = BACKEND_DIR / "data" / "csi_dataset"
train_data = np.load(DATA_DIR / "train.npz")
fall_indices = np.where(train_data["labels"] == 1)[0]
nonfall_indices = np.where(train_data["labels"] == 0)[0]

print(f"Falls: {len(fall_indices)}, Non-falls: {len(nonfall_indices)}")

# Test a fall sample at 5.2m
idx_5m = [i for i in fall_indices if train_data["distances"][i] > 4.5][0]
print(f"Sample at {train_data['distances'][idx_5m]}m: {train_data['activities'][idx_5m]}")

i_f = train_data["i_data"][idx_5m]
q_f = train_data["q_data"][idx_5m]
amps = np.sqrt(i_f ** 2 + q_f ** 2)
mean_amps = np.mean(amps, axis=1)

base_mean = np.mean(mean_amps[:40])
base_std = np.std(mean_amps[:40])
print(f"Baseline: mean={base_mean:.2f}, std={base_std:.3f}")

# Relative change
rel_dev = np.abs(mean_amps - base_mean) / base_mean
z_score = np.abs(mean_amps - base_mean) / max(0.01, base_std)

print(f"Max absolute dev: {np.max(np.abs(mean_amps - base_mean)):.2f}")
print(f"Max relative dev: {np.max(rel_dev) * 100:.1f}%")
print(f"Max Z-score:      {np.max(z_score):.1f} sigma")
