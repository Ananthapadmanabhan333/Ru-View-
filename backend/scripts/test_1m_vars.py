"""Inspect subcarrier variance and phase variance for 1.2m fall."""
from pathlib import Path
import numpy as np

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "csi_dataset"
train_data = np.load(DATA_DIR / "train.npz")
fall_indices = np.where(train_data["labels"] == 1)[0]
idx_1m = [i for i in fall_indices if train_data["distances"][i] < 1.5 and train_data["activities"][i] == "forward_fall"][0]

i_f = train_data["i_data"][idx_1m]
q_f = train_data["q_data"][idx_1m]
amps = np.sqrt(i_f ** 2 + q_f ** 2)
phases = np.unwrap(np.arctan2(q_f, i_f), axis=1)

# Variance across subcarriers at each frame
sc_var = np.var(amps, axis=1)
phase_var = np.var(phases, axis=1)

base_sc_var = np.mean(sc_var[:40])
base_phase_var = np.mean(phase_var[:40])

print(f"Base SC Var: {base_sc_var:.3f}, Base Phase Var: {base_phase_var:.3f}")
print(f"Peak SC Var: {np.max(sc_var):.3f} ({np.max(sc_var)/base_sc_var:.1f}x)")
print(f"Peak Phase Var: {np.max(phase_var):.3f} ({np.max(phase_var)/base_phase_var:.1f}x)")
