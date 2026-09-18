"""Investigate missed falls with trace reset."""
from pathlib import Path
import sys
import numpy as np

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.services.csi_fall_engine import CSIFallDetector, STATE_FALL_CONFIRMED

DATA_DIR = BACKEND_DIR / "data" / "csi_dataset"
train_data = np.load(DATA_DIR / "train.npz")
fall_indices = np.where(train_data["labels"] == 1)[0]

print(f"Total falls in train: {len(fall_indices)}")

detected_count = 0
missed_reasons = {}

for idx in fall_indices:
    i_frames = train_data["i_data"][idx]
    q_frames = train_data["q_data"][idx]
    rssi = int(train_data["rssis"][idx])
    act = train_data["activities"][idx]
    dist = train_data["distances"][idx]

    # Clean detector per trace
    detector = CSIFallDetector(config={"calibration_time_s": 0.8})
    detected = False
    max_state = 0
    max_score = 0.0

    for f_idx in range(len(i_frames)):
        res = detector.process_csi_frame(i_frames[f_idx], q_frames[f_idx], rssi)
        if res["state"] > max_state:
            max_state = res["state"]
        if res["fall_score"] > max_score:
            max_score = res["fall_score"]
        if res["fall_detected"]:
            detected = True

    if detected:
        detected_count += 1
    else:
        reason = f"MaxState={max_state}, MaxScore={max_score:.1f}, dist={dist:.1f}m"
        missed_reasons[act] = missed_reasons.get(act, []) + [reason]

print(f"Detected with fresh detector: {detected_count} / {len(fall_indices)} ({detected_count / len(fall_indices) * 100:.1f}%)")
for act, reasons in list(missed_reasons.items())[:5]:
    print(f" - {act}: {reasons[:2]}")
