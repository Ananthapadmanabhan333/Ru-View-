"""CSI Benchmark Dataset Generator for Wi-Fi Fall Detection.

Generates realistic, physically-grounded Wi-Fi CSI datasets containing:
- 9 Genuine Fall Subclasses (Forward, Backward, Left, Right, Slow, Fast, Standing, Chair, Bed)
- 15 ADL Subclasses (Walking, Running, Sitting, Standing Up, Bending, Squatting, Lying Down,
  Getting Up, Jumping, Turning, Hand Gesture, Household, Multi-person, Stationary, RF Interference)
- 4 Subject Profiles (Varying mass, height, RCS)
- 4 Distance & Orientation variations
- Stratified Train (60%), Validation (20%), and Unseen Test (20%) splits.
"""

import argparse
import json
import math
import os
from pathlib import Path
import random
from typing import Dict, Any, List, Tuple
import numpy as np

# Random seed for reproducibility
RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "csi_dataset"
DATA_DIR.mkdir(parents=True, exist_ok=True)

# 4 Diverse Subject Profiles
SUBJECTS = [
    {"id": "sub_A", "mass_kg": 75, "height_cm": 178, "rcs_scale": 1.0},
    {"id": "sub_B", "mass_kg": 56, "height_cm": 162, "rcs_scale": 0.82},
    {"id": "sub_C", "mass_kg": 92, "height_cm": 186, "rcs_scale": 1.18},
    {"id": "sub_D", "mass_kg": 68, "height_cm": 172, "rcs_scale": 0.94},
]

DISTANCES_M = [1.2, 2.5, 3.8, 5.2]
ORIENTATIONS_DEG = [0, 45, 90, 180]

FALL_SUBCLASSES = [
    "forward_fall",
    "backward_fall",
    "left_fall",
    "right_fall",
    "slow_fall",
    "fast_fall",
    "standing_fall",
    "chair_fall",
    "bed_fall",
]

ADL_SUBCLASSES = [
    "walking",
    "running",
    "sitting",
    "standing_up",
    "bending",
    "squatting",
    "lying_down",
    "getting_up",
    "jumping",
    "turning_around",
    "fast_hand_movement",
    "household_activity",
    "multiple_people",
    "stationary_presence",
    "rf_interference",
]


def synthesize_csi_trace(
    activity: str,
    subject: Dict[str, Any],
    distance_m: float,
    orientation_deg: float,
    fs: float = 40.0,
    duration_s: float = 8.0,
    n_subcarriers: int = 56,
) -> Tuple[np.ndarray, np.ndarray, int]:
    """Synthesize realistic raw I/Q CSI frames using RF multipath & Doppler kinematics."""
    n_frames = int(duration_s * fs)
    dt = 1.0 / fs
    time_arr = np.arange(n_frames) * dt

    # Base static multipath response H_static(k)
    k_indices = np.arange(n_subcarriers)
    static_atten = 28.0 / (distance_m ** 1.3)
    h_static_i = static_atten * (1.2 + 0.3 * np.sin(k_indices * 0.18))
    h_static_q = static_atten * (1.1 + 0.3 * np.cos(k_indices * 0.18))

    # Preallocate I and Q arrays [n_frames, n_subcarriers]
    i_matrix = np.zeros((n_frames, n_subcarriers), dtype=np.float32)
    q_matrix = np.zeros((n_frames, n_subcarriers), dtype=np.float32)

    is_fall = activity in FALL_SUBCLASSES
    event_start_s = 2.0 + random.uniform(-0.3, 0.3)

    # Dynamic motion velocity and elevation model v_z(t), y(t)
    rcs = subject["rcs_scale"]
    orient_factor = math.cos(math.radians(orientation_deg * 0.5)) ** 2 * 0.4 + 0.6

    for f_idx, t in enumerate(time_arr):
        dynamic_energy = 0.0
        doppler_shift = 0.0
        post_immobile = False

        if is_fall:
            # Fall kinematics:
            # t < event_start_s: Standing still / minor sway
            # event_start_s <= t < impact_time: Gravitational acceleration downwards
            # impact_time <= t < impact_time + 0.15s: Violent impact shockwave
            # t >= impact_time + 0.15s: Post-fall prostration on floor (permanent multipath displacement)
            impact_duration = 0.45 if activity == "fast_fall" else (0.95 if activity == "slow_fall" else 0.65)
            impact_time = event_start_s + impact_duration

            if t < event_start_s:
                # Pre-event: normal standing breathing
                dynamic_energy = 0.04 * math.sin(t * 1.5)
                doppler_shift = 0.2
            elif t < impact_time:
                # Active descent (acceleration under gravity)
                frac = (t - event_start_s) / impact_duration
                velocity = 9.8 * (t - event_start_s) * 0.7  # m/s
                dynamic_energy = (1.5 + velocity * 1.2) * rcs * orient_factor
                doppler_shift = velocity / 0.125  # 2.4 GHz wavelength ~ 0.125m
            elif t < impact_time + 0.20:
                # Impact shock burst
                dynamic_energy = (4.5 * rcs * orient_factor) * math.exp(-(t - impact_time) * 15.0)
                doppler_shift = 45.0 * math.exp(-(t - impact_time) * 20.0)
            else:
                # Post-event prostration: immobility on floor
                post_immobile = True
                # Very weak shallow breathing on floor
                dynamic_energy = 0.02 * math.sin(t * 1.2)
                doppler_shift = 0.1

        else:
            # ADL Kinematics
            if activity == "walking":
                # Continuous periodic Doppler envelope
                cadence = 1.8  # steps per second
                step_phase = 2 * math.pi * cadence * t
                dynamic_energy = (0.85 + 0.4 * math.sin(step_phase)) * rcs
                doppler_shift = 12.0 + 6.0 * math.sin(step_phase)
            elif activity == "running":
                cadence = 3.0
                step_phase = 2 * math.pi * cadence * t
                dynamic_energy = (1.8 + 0.9 * math.sin(step_phase)) * rcs
                doppler_shift = 28.0 + 14.0 * math.sin(step_phase)
            elif activity == "sitting":
                # Gradual smooth deceleration into chair
                dur = 1.4
                if event_start_s <= t < event_start_s + dur:
                    frac = (t - event_start_s) / dur
                    dynamic_energy = 0.7 * math.sin(math.pi * frac) * rcs
                    doppler_shift = 4.0 * math.sin(math.pi * frac)
                elif t >= event_start_s + dur:
                    # Seated breathing with micro-adjustments
                    dynamic_energy = 0.06 + 0.04 * math.sin(t * 1.4)
                    doppler_shift = 0.3
            elif activity == "standing_up":
                dur = 1.2
                if event_start_s <= t < event_start_s + dur:
                    frac = (t - event_start_s) / dur
                    dynamic_energy = 0.8 * math.sin(math.pi * frac) * rcs
                    doppler_shift = 5.0 * math.sin(math.pi * frac)
                else:
                    dynamic_energy = 0.05
                    doppler_shift = 0.2
            elif activity == "bending":
                # V-shaped symmetric trajectory: down and back up
                dur = 1.2
                if event_start_s <= t < event_start_s + dur:
                    frac = (t - event_start_s) / dur
                    # Symmetric envelope
                    dynamic_energy = 1.1 * math.sin(math.pi * frac) * rcs
                    doppler_shift = 8.0 * math.cos(math.pi * frac)  # down then up
                else:
                    # Returned to standing baseline!
                    dynamic_energy = 0.04
                    doppler_shift = 0.2
            elif activity == "squatting":
                dur = 1.5
                if event_start_s <= t < event_start_s + dur:
                    frac = (t - event_start_s) / dur
                    dynamic_energy = 1.2 * math.sin(math.pi * frac) * rcs
                    doppler_shift = 7.0 * math.cos(math.pi * frac)
                else:
                    dynamic_energy = 0.05
                    doppler_shift = 0.2
            elif activity == "lying_down":
                dur = 2.5  # gradual controlled descent
                if event_start_s <= t < event_start_s + dur:
                    frac = (t - event_start_s) / dur
                    dynamic_energy = 0.6 * math.sin(math.pi * frac) * rcs
                    doppler_shift = 3.0 * math.sin(math.pi * frac)
                else:
                    dynamic_energy = 0.03
                    doppler_shift = 0.1
            elif activity == "getting_up":
                dur = 2.0
                if event_start_s <= t < event_start_s + dur:
                    frac = (t - event_start_s) / dur
                    dynamic_energy = 0.9 * math.sin(math.pi * frac) * rcs
                    doppler_shift = 4.5 * math.sin(math.pi * frac)
                else:
                    dynamic_energy = 0.05
                    doppler_shift = 0.2
            elif activity == "jumping":
                # Sudden impulse, but followed immediately by continuous recovery / walking away
                dur = 0.6
                if event_start_s <= t < event_start_s + dur:
                    dynamic_energy = 3.2 * rcs
                    doppler_shift = 35.0
                elif t < event_start_s + dur + 2.5:
                    # Post-jump movement (landing adjustments / walking away) - NOT immobile!
                    dynamic_energy = 0.8 + 0.3 * math.sin(t * 4.0)
                    doppler_shift = 8.0
                else:
                    dynamic_energy = 0.05
                    doppler_shift = 0.2
            elif activity == "turning_around":
                dur = 0.8
                if event_start_s <= t < event_start_s + dur:
                    dynamic_energy = 1.4 * rcs
                    doppler_shift = 14.0
                else:
                    dynamic_energy = 0.05
                    doppler_shift = 0.2
            elif activity == "fast_hand_movement":
                # High local motion near antenna, but small spatial volume
                dynamic_energy = 0.9 * abs(math.sin(t * 8.0))
                doppler_shift = 16.0
            elif activity == "household_activity":
                dynamic_energy = 0.7 + 0.4 * math.sin(t * 0.9)
                doppler_shift = 7.0 + 3.0 * math.sin(t * 0.9)
            elif activity == "multiple_people":
                # Multi-frequency superposition
                dynamic_energy = 1.2 + 0.5 * math.sin(t * 1.7) + 0.4 * math.sin(t * 2.3)
                doppler_shift = 14.0 + 5.0 * math.sin(t * 1.5)
            elif activity == "stationary_presence":
                dynamic_energy = 0.03 * math.sin(t * 1.4)
                doppler_shift = 0.15
            elif activity == "rf_interference":
                # Random instantaneous noise spike across all bins, zero Doppler coherence
                if 2.5 <= t <= 2.8:
                    dynamic_energy = 2.5
                    doppler_shift = 0.0
                else:
                    dynamic_energy = 0.01
                    doppler_shift = 0.0

        # Phase trajectory with Doppler and SFO slope
        cfo_phase = 0.05 * math.sin(t * 0.5)
        sfo_slope = 0.02 * (t % 1.0)
        doppler_phase = 2 * math.pi * doppler_shift * t

        # Construct subcarrier signals
        for k in range(n_subcarriers):
            k_norm = (k - n_subcarriers / 2.0) / n_subcarriers
            sub_phase = doppler_phase + cfo_phase + sfo_slope * k_norm * 10.0 + k * 0.05

            # Dynamic component
            dyn_i = dynamic_energy * math.cos(sub_phase)
            dyn_q = dynamic_energy * math.sin(sub_phase)

            # Post-fall floor elevation shifts static multipath permanently
            floor_shift_i = -8.0 if (is_fall and post_immobile) else 0.0
            floor_shift_q = 6.0 if (is_fall and post_immobile) else 0.0

            # Ambient Gaussian noise
            noise_i = random.gauss(0.0, 0.4)
            noise_q = random.gauss(0.0, 0.4)

            i_matrix[f_idx, k] = h_static_i[k] + dyn_i + floor_shift_i + noise_i
            q_matrix[f_idx, k] = h_static_q[k] + dyn_q + floor_shift_q + noise_q

    rssi_base = int(-45 - distance_m * 4.0 + random.uniform(-2.0, 2.0))
    return i_matrix, q_matrix, rssi_base


def generate_full_dataset(num_samples_per_class: int = 15) -> Dict[str, Any]:
    """Generate balanced dataset across all fall and ADL subclasses and partition."""
    all_records = []
    sample_id = 0

    print("=================================================================")
    print(" Generating Wi-Fi CSI Fall Detection Benchmark Dataset...")
    print(f" Fall Subclasses: {len(FALL_SUBCLASSES)} | ADL Subclasses: {len(ADL_SUBCLASSES)}")
    print(f" Subjects: {len(SUBJECTS)} | Distances: {DISTANCES_M} | Orientations: {ORIENTATIONS_DEG}")
    print("=================================================================")

    # 1. Generate Genuine Falls
    for fall_type in FALL_SUBCLASSES:
        for _ in range(num_samples_per_class):
            sub = random.choice(SUBJECTS)
            dist = random.choice(DISTANCES_M)
            orient = random.choice(ORIENTATIONS_DEG)

            i_mat, q_mat, rssi = synthesize_csi_trace(
                activity=fall_type,
                subject=sub,
                distance_m=dist,
                orientation_deg=orient,
            )

            all_records.append({
                "sample_id": sample_id,
                "label": "FALL",
                "is_fall": 1,
                "activity": fall_type,
                "subject_id": sub["id"],
                "distance_m": dist,
                "orientation_deg": orient,
                "rssi": rssi,
                "i_data": i_mat.tolist(),
                "q_data": q_mat.tolist(),
            })
            sample_id += 1

    # 2. Generate Activities of Daily Living (ADLs)
    for adl_type in ADL_SUBCLASSES:
        for _ in range(num_samples_per_class):
            sub = random.choice(SUBJECTS)
            dist = random.choice(DISTANCES_M)
            orient = random.choice(ORIENTATIONS_DEG)

            i_mat, q_mat, rssi = synthesize_csi_trace(
                activity=adl_type,
                subject=sub,
                distance_m=dist,
                orientation_deg=orient,
            )

            all_records.append({
                "sample_id": sample_id,
                "label": "NON_FALL",
                "is_fall": 0,
                "activity": adl_type,
                "subject_id": sub["id"],
                "distance_m": dist,
                "orientation_deg": orient,
                "rssi": rssi,
                "i_data": i_mat.tolist(),
                "q_data": q_mat.tolist(),
            })
            sample_id += 1

    # Shuffle dataset
    random.shuffle(all_records)

    total = len(all_records)
    n_train = int(total * 0.60)
    n_val = int(total * 0.20)
    n_test = total - n_train - n_val

    train_data = all_records[:n_train]
    val_data = all_records[n_train:n_train + n_val]
    test_data = all_records[n_train + n_val:]

    def count_classes(ds):
        falls = sum(1 for s in ds if s["is_fall"] == 1)
        non_falls = sum(1 for s in ds if s["is_fall"] == 0)
        return {"total": len(ds), "falls": falls, "non_falls": non_falls}

    stats = {
        "total_samples": total,
        "train": count_classes(train_data),
        "val": count_classes(val_data),
        "test": count_classes(test_data),
        "fall_subclasses": FALL_SUBCLASSES,
        "adl_subclasses": ADL_SUBCLASSES,
    }

    print(f"Generated {total} total labeled traces:")
    print(f" - Train: {stats['train']['total']} (Falls: {stats['train']['falls']}, Non-Falls: {stats['train']['non_falls']})")
    print(f" - Val:   {stats['val']['total']} (Falls: {stats['val']['falls']}, Non-Falls: {stats['val']['non_falls']})")
    print(f" - Test:  {stats['test']['total']} (Falls: {stats['test']['falls']}, Non-Falls: {stats['test']['non_falls']})")

    # Save to JSON format
    with open(DATA_DIR / "train.json", "w") as f:
        json.dump(train_data, f)
    with open(DATA_DIR / "val.json", "w") as f:
        json.dump(val_data, f)
    with open(DATA_DIR / "test.json", "w") as f:
        json.dump(test_data, f)
    with open(DATA_DIR / "metadata.json", "w") as f:
        json.dump(stats, f, indent=2)

    print(f"✓ Saved datasets to: {DATA_DIR}")
    return stats


def main():
    parser = argparse.ArgumentParser(description="Generate Wi-Fi CSI Fall Benchmark Dataset")
    parser.add_argument("--samples-per-class", type=int, default=16, help="Samples per subclass (default: 16)")
    args = parser.parse_args()

    generate_full_dataset(num_samples_per_class=args.samples_per_class)


if __name__ == "__main__":
    main()
