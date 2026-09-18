"""Diagnostic test on ADL samples (Walking, Jumping, Bending) to verify false-positive rejection."""
from pathlib import Path
import sys
import numpy as np

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.services.csi_fall_engine import CSIFallDetector

DATA_DIR = BACKEND_DIR / "data" / "csi_dataset"
train_data = np.load(DATA_DIR / "train.npz")

for target_act in ["walking", "jumping", "bending", "running", "sitting"]:
    indices = np.where(train_data["activities"] == target_act)[0]
    if len(indices) == 0:
        continue
    idx = indices[0]
    i_frames = train_data["i_data"][idx]
    q_frames = train_data["q_data"][idx]
    rssi = int(train_data["rssis"][idx])

    detector = CSIFallDetector(config={"calibration_time_s": 1.0})
    detected = False
    max_score = 0.0

    for f_idx in range(len(i_frames)):
        res = detector.process_csi_frame(i_frames[f_idx], q_frames[f_idx], rssi)
        if res["fall_score"] > max_score:
            max_score = res["fall_score"]
        if res["fall_detected"]:
            detected = True

    from app.services.csi_fall_engine import STATE_NAMES
    print(f"ADL: {target_act:18s} | Peak Score: {max_score:5.1f} | Final State: {STATE_NAMES[detector.state]:14s} | Fall Triggered: {detected}")
