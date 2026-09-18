"""Compare relative dev and post-activity between Falls and ADLs."""
from pathlib import Path
import numpy as np

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "csi_dataset"
train_data = np.load(DATA_DIR / "train.npz")
fall_indices = np.where(train_data["labels"] == 1)[0]
nonfall_indices = np.where(train_data["labels"] == 0)[0]

def analyze_sample(idx):
    i_f = train_data["i_data"][idx]
    q_f = train_data["q_data"][idx]
    amps = np.sqrt(i_f ** 2 + q_f ** 2)
    mean_amps = np.mean(amps, axis=1)

    base_mean = np.mean(mean_amps[:40])
    base_std = np.std(mean_amps[:40])

    rel_dev = np.abs(mean_amps - base_mean) / base_mean
    peak_rel_dev = np.max(rel_dev)

    # Rate of change: max diff over 5 frames (125ms)
    diff5 = np.abs(mean_amps[5:] - mean_amps[:-5]) / base_mean
    max_rate = np.max(diff5)

    # Post-event activity (frames 180 to 280, t=4.5s to 7.0s)
    post_amps = mean_amps[180:280]
    post_std = np.std(post_amps) / base_mean

    # Baseline shift: mean of post vs initial baseline
    post_shift = abs(np.mean(post_amps) - base_mean) / base_mean

    return peak_rel_dev, max_rate, post_std, post_shift

print("=== Genuine Falls (first 6 samples) ===")
for idx in fall_indices[:6]:
    prd, mr, ps, pshift = analyze_sample(idx)
    act = train_data["activities"][idx]
    dist = train_data["distances"][idx]
    print(f"FALL {act:15s} ({dist:.1f}m): PeakRelDev={prd*100:5.1f}% | MaxRate={mr*100:5.1f}% | PostStd={ps*100:4.2f}% | Shift={pshift*100:4.1f}%")

print("\n=== Activities of Daily Living (ADLs) ===")
for target_act in ["walking", "running", "sitting", "standing_up", "bending", "squatting", "jumping"]:
    idxs = [i for i in nonfall_indices if train_data["activities"][i] == target_act]
    if idxs:
        prd, mr, ps, pshift = analyze_sample(idxs[0])
        dist = train_data["distances"][idxs[0]]
        print(f"ADL  {target_act:15s} ({dist:.1f}m): PeakRelDev={prd*100:5.1f}% | MaxRate={mr*100:5.1f}% | PostStd={ps*100:4.2f}% | Shift={pshift*100:4.1f}%")
