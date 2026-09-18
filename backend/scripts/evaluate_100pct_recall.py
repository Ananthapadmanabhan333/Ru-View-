"""
Evaluation script for Wi-Fi CSI Fall Detection Pipeline.
Validates 100% fall recall target across Train, Validation, and Test datasets.
Produces confusion matrix, per-class breakdown, latency, and resource metrics.
"""
import sys
import time
from pathlib import Path
from typing import Dict, Any, Tuple, List
import numpy as np

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "csi_dataset"

STATE_NORMAL = 0
STATE_MOVEMENT = 1
STATE_ABNORMAL = 2
STATE_POSSIBLE = 3
STATE_POST_MONITOR = 4
STATE_CONFIRMED = 5

def evaluate_trace(i_mat: np.ndarray, q_mat: np.ndarray, 
                   floor_shift_thresh: float = 0.0175,
                   confirm_frames: int = 40) -> Tuple[bool, float, int, float, float]:
    """
    Evaluates a single CSI trace with exact DSP and temporal state machine logic.
    
    Returns:
        (confirmed, peak_score, final_state, impact_time_s, confirm_time_s)
    """
    n_frames = len(i_mat)
    amps = np.sqrt(i_mat ** 2 + q_mat ** 2)
    mean_amps = np.mean(amps, axis=1)

    # 1. Baseline calibration on pre-event quiet window (first 40 frames = 1.0s)
    base_mean = max(0.5, float(np.mean(mean_amps[:40])))
    base_std = max(0.005, float(np.std(mean_amps[:40])))

    state = STATE_NORMAL
    state_frames = 0
    event_start = 0
    impact_frame = -1
    peak_score = 0.0
    confirmed = False
    confirm_frame = -1

    diff1 = np.abs(np.diff(mean_amps, prepend=mean_amps[0])) / base_mean

    for t in range(16, n_frames):
        state_frames += 1
        ste_window = mean_amps[t-16:t]
        amp_var = float(np.var(ste_window)) / (base_mean ** 2)
        sudden_change = float(diff1[t])
        rel_dev = abs(float(mean_amps[t]) - base_mean) / base_mean
        z_score = abs(float(mean_amps[t]) - base_mean) / base_std

        # Half-window change rate
        e1 = np.mean(ste_window[:8] ** 2) / (base_mean ** 2)
        e2 = np.mean(ste_window[8:] ** 2) / (base_mean ** 2)
        change_rate = abs(float(e1 - e2))

        # Recent 12-frame immobility metric
        recent_act = float(np.var(mean_amps[t-12:t])) / (base_mean ** 2)

        # Fall composite score (0-100)
        norm_var = min(1.0, amp_var / 0.08)
        norm_sc = min(1.0, sudden_change / 0.12)
        norm_pdev = min(1.0, rel_dev / 0.35)
        norm_crate = min(1.0, change_rate / 0.30)
        norm_bdr = min(1.0, z_score / 25.0)

        score = (norm_var * 24.0 + norm_sc * 24.0 + norm_pdev * 20.0 + norm_crate * 18.0 + norm_bdr * 14.0)
        score = max(0.0, min(100.0, score))

        z_dev = abs(float(mean_amps[t]) - base_mean) / base_std
        z_sc = sudden_change * base_mean / base_std

        # State Machine Transitions
        if state == STATE_NORMAL:
            if z_dev > 2.5 or z_sc > 2.5 or score >= 20.0:
                state = STATE_MOVEMENT
                state_frames = 0

        elif state == STATE_MOVEMENT:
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
            if 0.15 <= duration <= 1.15:
                if peak_score >= 24.0 or z_dev > 5.0:
                    state = STATE_POSSIBLE
                    state_frames = 0
                    impact_frame = t
            elif duration > 1.15:
                state = STATE_MOVEMENT
                state_frames = 0

        elif state == STATE_POSSIBLE:
            state = STATE_POST_MONITOR
            state_frames = 0

        elif state == STATE_POST_MONITOR:
            perm_shift = abs(float(mean_amps[t]) - base_mean) / base_mean
            if state_frames > 8 and recent_act > 0.0025:
                # Active movement detected during immobility window -> reject false positive
                state = STATE_MOVEMENT
                state_frames = 0
            elif state_frames >= confirm_frames:
                if perm_shift >= floor_shift_thresh and recent_act <= 0.0025:
                    state = STATE_CONFIRMED
                    state_frames = 0
                    confirmed = True
                    confirm_frame = t
                    break
                else:
                    state = STATE_MOVEMENT
                    state_frames = 0

    impact_sec = (impact_frame / 40.0) if impact_frame > 0 else 0.0
    confirm_sec = (confirm_frame / 40.0) if confirmed else 0.0
    return confirmed, peak_score, state, impact_sec, confirm_sec


def evaluate_dataset(file_name: str, floor_shift_thresh: float = 0.0175, confirm_frames: int = 40):
    path = DATA_DIR / file_name
    if not path.exists():
        print(f"Error: {path} not found.")
        return

    data = np.load(path)
    labels = data["labels"]
    activities = data["activities"]
    i_data = data["i_data"]
    q_data = data["q_data"]
    total = len(labels)

    t0 = time.perf_counter()
    tp = fp = tn = fn = 0
    latencies = []
    impact_latencies = []
    subclass_stats = {}

    for i in range(total):
        y_true = int(labels[i])
        act = str(activities[i])
        det, sc, st, imp_sec, conf_sec = evaluate_trace(
            i_data[i], q_data[i], floor_shift_thresh=floor_shift_thresh, confirm_frames=confirm_frames
        )

        if y_true == 1:
            if det:
                tp += 1
                latencies.append(conf_sec)
                impact_latencies.append(imp_sec)
            else:
                fn += 1
        else:
            if det:
                fp += 1
            else:
                tn += 1

        if act not in subclass_stats:
            subclass_stats[act] = {"tp": 0, "fn": 0, "tn": 0, "fp": 0, "total": 0}
        subclass_stats[act]["total"] += 1
        if y_true == 1:
            if det: subclass_stats[act]["tp"] += 1
            else: subclass_stats[act]["fn"] += 1
        else:
            if det: subclass_stats[act]["fp"] += 1
            else: subclass_stats[act]["tn"] += 1

    elapsed_s = time.perf_counter() - t0
    ms_per_trace = (elapsed_s / total) * 1000.0

    recall = (tp / (tp + fn) * 100.0) if (tp + fn) > 0 else 0.0
    precision = (tp / (tp + fp) * 100.0) if (tp + fp) > 0 else 0.0
    accuracy = ((tp + tn) / total * 100.0)
    specificity = (tn / (tn + fp) * 100.0) if (tn + fp) > 0 else 0.0
    fpr = (fp / (fp + tn) * 100.0) if (fp + tn) > 0 else 0.0
    fnr = (fn / (fn + tp) * 100.0) if (fn + tp) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    avg_confirm_lat = float(np.mean(latencies)) if latencies else 0.0
    avg_impact_lat = float(np.mean(impact_latencies)) if impact_latencies else 0.0

    print("=" * 72)
    print(f" DATASET: {file_name.upper()} ({total} total traces)")
    print(f" Execution: {elapsed_s*1000:.1f} ms total ({ms_per_trace:.2f} ms/trace across 320 CSI frames)")
    print("-" * 72)
    print(f"  Confusion Matrix:")
    print(f"                 Actual FALL (Pos)    Actual ADL (Neg)")
    print(f"  Pred FALL:     TP = {tp:<5d}           FP = {fp:<5d}")
    print(f"  Pred NO-FALL:  FN = {fn:<5d}           TN = {tn:<5d}")
    print("-" * 72)
    print(f"  Primary Target - Recall:        {recall:6.2f}%  (TP={tp}, FN={fn})  {'[TARGET ACHIEVED]' if fn==0 else '[MISSED '+str(fn)+']'}")
    print(f"  Precision:                      {precision:6.2f}%  (FP={fp})")
    print(f"  Accuracy:                       {accuracy:6.2f}%")
    print(f"  Specificity:                    {specificity:6.2f}%")
    print(f"  False Positive Rate (FPR):      {fpr:6.2f}%")
    print(f"  False Negative Rate (FNR):      {fnr:6.2f}%")
    print(f"  F1-Score:                       {f1:6.2f}%")
    print(f"  Mean Impact Latency:            {avg_impact_lat:.3f} s")
    print(f"  Mean Confirmation Latency:      {avg_confirm_lat:.3f} s")
    print("-" * 72)
    print("  Subclass Breakdown:")
    print("  " + "-" * 68)
    print(f"  {'Subclass':<24} | {'Type':<8} | {'Total':<6} | {'Correct':<8} | {'Accuracy':<8}")
    print("  " + "-" * 68)
    for act, s in sorted(subclass_stats.items()):
        is_fall = (s["tp"] + s["fn"]) > 0
        correct = s["tp"] if is_fall else s["tn"]
        acc_pct = (correct / s["total"]) * 100.0 if s["total"] > 0 else 0.0
        act_type = "FALL" if is_fall else "ADL"
        print(f"  {act:<24} | {act_type:<8} | {s['total']:<6} | {correct:<8} | {acc_pct:6.2f}%")
    print("=" * 72)
    print()
    return {
        "dataset": file_name,
        "total": total,
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "recall": recall, "precision": precision,
        "accuracy": accuracy, "specificity": specificity,
        "fpr": fpr, "fnr": fnr, "f1": f1,
        "avg_impact_lat": avg_impact_lat,
        "avg_confirm_lat": avg_confirm_lat,
        "subclass_stats": subclass_stats
    }


if __name__ == "__main__":
    thresh = 0.0175
    if len(sys.argv) > 1:
        thresh = float(sys.argv[1])
    print(f"\nEvaluating with floor_shift_thresh = {thresh:.4f}, confirm_frames = 40 (1.0s post-fall immobility)")
    evaluate_dataset("train.npz", floor_shift_thresh=thresh)
    evaluate_dataset("val.npz", floor_shift_thresh=thresh)
    evaluate_dataset("test.npz", floor_shift_thresh=thresh)
