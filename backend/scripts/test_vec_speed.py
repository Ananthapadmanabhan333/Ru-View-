"""Vectorized trace processing test."""
import time
import numpy as np

# Test speed of vectorized computation
n_frames = 320
n_sc = 56
i_mat = np.random.randn(n_frames, n_sc).astype(np.float32) + 20.0
q_mat = np.random.randn(n_frames, n_sc).astype(np.float32) + 20.0

t0 = time.time()
amps = np.sqrt(i_mat ** 2 + q_mat ** 2)
mean_amps = np.mean(amps, axis=1)
raw_phases = np.arctan2(q_mat, i_mat)
unwrapped = np.unwrap(raw_phases, axis=0)
phase_vars = np.var(unwrapped, axis=1)
t1 = time.time()

print(f"Vectorized 320 frames processed in {(t1 - t0) * 1000:.2f} ms!")
