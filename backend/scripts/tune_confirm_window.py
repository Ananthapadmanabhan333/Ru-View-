"""Test confirmation window tuning for 100% recall."""
from pathlib import Path
import sys
import numpy as np

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.services.csi_fall_engine import CSIFallDetector

DATA_DIR = BACKEND_DIR / "data" / "csi_dataset"
train_data = np.load(DATA_DIR / "train.npz")
fall_indices = np.where(train_data["labels"] == 1)[0]
nonfall_indices = np.where(train_data["labels"] == 0)[0]

for confirm_w in [1.0, 1.2, 1.4]:
    detector_cfg = {
        "calibration_time_s": 0.8,
        "confirmation_window_s": confirm_w,
    }

    # Test Falls
    tp = 0
    fn = 0
    for idx in fall_indices:
        det = CSIFallDetector(config=detector_cfg)
        detected = False
        for f_idx in range(len(train_data["i_data"][idx])):
            res = det.process_csi_frame(train_data["i_data"][idx][f_idx], train_data["q_data"][idx][f_idx], int(train_data["rssis"][idx]))
            if res["fall_detected"]:
                detected = True
                break
        if detected:
            tp += 1
        else:
            fn += 1

    # Test Non-Falls (False Positives)
    fp = 0
    tn = 0
    for idx in nonfall_indices:
        det = CSIFallDetector(config=detector_cfg)
        detected = False
        for f_idx in range(len(train_data["i_data"][idx])):
            res = det.process_csi_frame(train_data["i_data"][idx][f_idx], train_data["q_data"][idx][f_idx], int(train_data["rssis"][idx]))
            if res["fall_detected"]:
                detected = True
                break
        if detected:
            fp += 1
        else:
            tn += 1

    recall = tp / (tp + fn) * 100
    precision = tp / (tp + fp) * 100 if (tp + fp) > 0 else 0
    print(f"ConfirmWindow={confirm_w:.1f}s | Falls: {tp}/{tp+fn} (Recall: {recall:.1f}%) | Non-Falls: {tn}/{tn+fp} (FP: {fp}, Precision: {precision:.1f}%)")
