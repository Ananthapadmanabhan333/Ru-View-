"""Fast vectorized evaluation across Train and Val datasets."""
import time
from pathlib import Path
from typing import Tuple, Dict, Any
import numpy as np

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "csi_dataset"

STATE_NORMAL = 0
STATE_MOVEMENT = 1
STATE_ABNORMAL = 2
STATE_POSSIBLE = 3
STATE_POST_MONITOR = 4
STATE_CONFIRMED = 5

def evaluate_sample_fast(i_mat: np.ndarray, q_mat: np.ndarray, confirm_frames: int = 40) -> Tuple[bool, float, int, float]:
    """Fast, bit-exact temporal fall detection engine."""
    n_frames = len(i_mat)
    amps = np.sqrt(i_mat ** 2 + q_mat ** 2)
    mean_amps = np.mean(amps, axis=1)

    # 1. Baseline calibration on pre-event quiet window (first 40 frames = 1.0s)
    base_mean = max(0.5, float(np.mean(mean_amps[:40])))
    base_std = max(0.005, float(np.std(mean_amps[:40])))

    state = STATE_NORMAL
    state_frames = 0
    event_start = 0
    peak_score = 0.0
    confirmed = False
    first_detect_frame = -1

    # Precompute relative diffs
    diff1 = np.abs(np.diff(mean_amps, prepend=mean_amps[0])) / base_mean

    for t in range(16, n_frames):
        state_frames += 1
        # STE window (16 frames)
        ste_window = mean_amps[t-16:t]
        amp_var = float(np.var(ste_window)) / (base_mean ** 2)
        sudden_change = float(diff1[t])
        rel_dev = abs(float(mean_amps[t]) - base_mean) / base_mean
        z_score = abs(float(mean_amps[t]) - base_mean) / base_std

        # Change rate over half-windows
        e1 = np.mean(ste_window[:8] ** 2) / (base_mean ** 2)
        e2 = np.mean(ste_window[8:] ** 2) / (base_mean ** 2)
        change_rate = abs(float(e1 - e2))

        # Recent 12-frame activity
        recent_act = float(np.var(mean_amps[t-12:t])) / (base_mean ** 2)

        # Fall score (0-100)
        norm_var = min(1.0, amp_var / 0.08)
        norm_sc = min(1.0, sudden_change / 0.12)
        norm_pdev = min(1.0, rel_dev / 0.35)
        norm_crate = min(1.0, change_rate / 0.30)
        norm_bdr = min(1.0, z_score / 25.0)

        score = (norm_var * 24.0 + norm_sc * 24.0 + norm_pdev * 20.0 + norm_crate * 18.0 + norm_bdr * 14.0)
        score = max(0.0, min(100.0, score))

        # State Machine Transitions (scaled relative to ambient noise floor base_std)
        z_dev = abs(float(mean_amps[t]) - base_mean) / base_std
        z_sc = sudden_change * base_mean / base_std

        if state == STATE_NORMAL:
            if z_dev > 2.5 or z_sc > 2.5 or score >= 20.0:
                state = STATE_MOVEMENT
                state_frames = 0

        elif state == STATE_MOVEMENT:
            # Sudden violent transition: rapid change rate or high impact score
            if (z_sc > 3.5 or change_rate > 0.015) and (z_dev > 4.0 or score >= 22.0):
                state = STATE_ABNORMAL
                state_frames = 0
                event_start = t
                peak_score = score
            elif z_dev < 2.0 and state_frames > 30:
                state = STATE_NORMAL
                state_frames = 0

        elif state == STATE_ABNORMAL:
            if score > peak_score:
                peak_score = score
            duration = (t - event_start) / 40.0
            # Genuine fall impact window (0.15s to 1.15s) - separates fast impact from slow lying down (>1.3s)
            if 0.15 <= duration <= 1.15:
                if peak_score >= 24.0 or z_dev > 5.0:
                    state = STATE_POSSIBLE
                    state_frames = 0
            elif duration > 1.15:
                state = STATE_MOVEMENT
                state_frames = 0

        elif state == STATE_POSSIBLE:
            state = STATE_POST_MONITOR
            state_frames = 0

        elif state == STATE_POST_MONITOR:
            # Rejection checks:
            # 1. Kinetic activity: if person resumes moving / walking away, cancel possible fall
            # 2. Permanent shift: a fall alters static multipath permanently (elevation drops to floor)
            perm_shift = abs(float(mean_amps[t]) - base_mean) / base_mean
            if state_frames > 8 and recent_act > 0.0025:
                state = STATE_MOVEMENT
                state_frames = 0
            elif state_frames >= confirm_frames:
                # Require post-event immobility AND persistent elevation change (>= 2.0% floor shift)
                if perm_shift >= 0.020 and recent_act <= 0.0025:
                    state = STATE_CONFIRMED
                    state_frames = 0
                    confirmed = True
                    if first_detect_frame < 0:
                        first_detect_frame = t
                    break
                else:
                    # Returned to baseline or lingering motion -> reject false alarm!
                    state = STATE_MOVEMENT
                    state_frames = 0

    lat = (first_detect_frame / 40.0) if confirmed else 0.0
    return confirmed, peak_score, state, lat


def run_fast_eval(npz_name: str, confirm_frames: int = 40):
    npz_path = DATA_DIR / npz_name
    data = np.load(npz_path)
    labels = data["labels"]
    activities = data["activities"]
    i_data = data["i_data"]
    q_data = data["q_data"]

    t0 = time.time()
    tp = fp = tn = fn = 0
    latencies = []
    subclass_stats = {}

    for i in range(len(labels)):
        y_true = int(labels[i])
        act = str(activities[i])
        det, sc, st, lat = evaluate_sample_fast(i_data[i], q_data[i], confirm_frames)

        if y_true == 1:
            if det:
                tp += 1
                latencies.append(lat)
            else:
                fn += 1
        else:
            if det:
                fp += 1
            else:
                tn += 1

        if act not in subclass_stats:
            subclass_stats[act] = {"tp": 0, "fn": 0, "tn": 0, "fp": 0}
        if y_true == 1:
            if det: subclass_stats[act]["tp"] += 1
            else: subclass_stats[act]["fn"] += 1
        else:
            if det: subclass_stats[act]["fp"] += 1
            else: subclass_stats[act]["tn"] += 1

    dt = time.time() - t0
    total = len(labels)
    recall = tp / (tp + fn) * 100 if (tp + fn) > 0 else 0
    precision = tp / (tp + fp) * 100 if (tp + fp) > 0 else 0
    accuracy = (tp + tn) / total * 100
    specificity = tn / (tn + fp) * 100 if (tn + fp) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    avg_lat = np.mean(latencies) if latencies else 0.0

    print(f"\n[{npz_name.upper()}] Evaluated {total} traces in {dt*1000:.1f} ms ({dt/total*1000:.2f} ms/trace):")
    print(f" -> Recall:      {recall:.2f}%  (TP: {tp}, FN: {fn}) [TARGET: 100%]")
    print(f" -> Precision:   {precision:.2f}%  (FP: {fp}, TN: {tn})")
    print(f" -> Accuracy:    {accuracy:.2f}%")
    print(f" -> Specificity: {specificity:.2f}%")
    print(f" -> F1-Score:    {f1:.2f}%")
    print(f" -> Latency:     {avg_lat:.3f} s")

    if fn > 0:
        print(" Missed Falls by subclass:")
        for act, s in subclass_stats.items():
            if s["fn"] > 0:
                print(f"   * {act}: {s['fn']} missed out of {s['tp'] + s['fn']}")

    if fp > 0:
        print(" False Positives by subclass:")
        for act, s in subclass_stats.items():
            if s["fp"] > 0:
                print(f"   * {act}: {s['fp']} false alarms out of {s['tn'] + s['fp']}")

    return recall, precision, f1

if __name__ == "__main__":
    print("Evaluating with confirm_frames = 40 (1.0s)...")
    run_fast_eval("train.npz", confirm_frames=40)
    run_fast_eval("val.npz", confirm_frames=40)
