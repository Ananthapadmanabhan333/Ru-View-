"""Diagnostic test on a single fall sample to trace features and state transitions."""
from pathlib import Path
import sys
import numpy as np

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.services.csi_fall_engine import CSIFallDetector, STATE_NAMES

DATA_DIR = BACKEND_DIR / "data" / "csi_dataset"
train_data = np.load(DATA_DIR / "train.npz")

# Find first fall sample
fall_indices = np.where(train_data["labels"] == 1)[0]
idx = fall_indices[0]
act = train_data["activities"][idx]
print(f"Testing sample {idx} (activity: {act})...")

i_frames = train_data["i_data"][idx]
q_frames = train_data["q_data"][idx]
rssi = int(train_data["rssis"][idx])

# Initialize detector with 1.0s calibration time for short traces
detector = CSIFallDetector(config={"calibration_time_s": 1.0})

for f_idx in range(len(i_frames)):
    res = detector.process_csi_frame(i_frames[f_idx], q_frames[f_idx], rssi)
    if f_idx % 20 == 0 or res["state"] > 1 or res["fall_score"] > 40:
        feats = [round(x, 3) for x in res["features"]]
        print(f"Frame {f_idx:3d} (t={f_idx/40.0:.2f}s): State={res['state_name']:14s} Score={res['fall_score']:5.1f} Fall={res['fall_detected']} | feats={feats[:6]}")

print(f"Final Outcome: Fall Detected = {detector.fall_detected}")
