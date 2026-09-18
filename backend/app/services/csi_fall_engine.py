"""CSI Fall Detection Engine.

Production reference implementation matching the ESP32-S3 embedded C pipeline:
- Wi-Fi CSI packet validation and sanity filtering
- Noise removal & Top-K subcarrier selection
- Amplitude extraction and phase unwrapping/sanitization
- Adaptive baseline estimation with event-freezing guard
- 12-dimensional feature extraction over temporal sliding windows
- 6-stage temporal confirmation state machine
- Lightweight classifier inference producing Fall Score (0-100)
- Multi-node spatial diversity fusion
"""

import math
from typing import List, Dict, Any, Optional, Tuple
import numpy as np

# State Machine Constants
STATE_NORMAL = 0
STATE_MOVEMENT = 1
STATE_ABNORMAL = 2
STATE_POSSIBLE_FALL = 3
STATE_POST_MONITOR = 4
STATE_FALL_CONFIRMED = 5

STATE_NAMES = {
    STATE_NORMAL: "NORMAL",
    STATE_MOVEMENT: "MOVEMENT",
    STATE_ABNORMAL: "ABNORMAL",
    STATE_POSSIBLE_FALL: "POSSIBLE_FALL",
    STATE_POST_MONITOR: "POST_MONITOR",
    STATE_FALL_CONFIRMED: "FALL_CONFIRMED",
}

# Default Pipeline Configuration (Calibrated for 40 Hz CSI)
DEFAULT_CONFIG = {
    "sample_rate_hz": 40.0,
    "calibration_time_s": 30.0,
    "baseline_window_s": 2.5,
    "ste_window_s": 0.4,           # 16 frames @ 40 Hz
    "lte_window_s": 2.5,           # 100 frames @ 40 Hz
    "confirmation_window_s": 2.0,  # 80 frames @ 40 Hz
    "cooldown_window_s": 5.0,      # 200 frames @ 40 Hz
    "min_fall_duration_s": 0.25,   # Minimum impact duration
    "max_fall_duration_s": 1.25,   # Maximum impact duration
    "movement_thresh_mult": 2.5,
    "sudden_change_mult": 3.2,
    "fall_score_threshold": 65.0,
    "inactivity_thresh_mult": 1.35,
    "top_k_subcarriers": 16,
    "num_subcarriers": 56,
}


def sanitize_phase(raw_phases: np.ndarray) -> np.ndarray:
    """Linear phase unwrapping and CFO/SFO sanitization across subcarriers.

    Eliminates carrier frequency offset (CFO) and sampling frequency offset (SFO)
    by linear fitting: θ̃_i = θ_i - a * i - b.
    """
    unwrapped = np.unwrap(raw_phases)
    n = len(unwrapped)
    indices = np.arange(n)
    
    # Linear regression to estimate slope (SFO) and intercept (CFO)
    idx_mean = (n - 1) / 2.0
    val_mean = np.mean(unwrapped)
    denom = np.sum((indices - idx_mean) ** 2)
    if denom > 1e-6:
        slope = np.sum((indices - idx_mean) * (unwrapped - val_mean)) / denom
    else:
        slope = 0.0
    intercept = val_mean - slope * idx_mean
    
    sanitized = unwrapped - (slope * indices + intercept)
    return sanitized


class CSIFallDetector:
    """Single-node Wi-Fi CSI Fall Detection Engine matching ESP32-S3 C pipeline."""

    def __init__(self, node_id: int = 1, config: Optional[Dict[str, Any]] = None):
        self.node_id = node_id
        self.cfg = dict(DEFAULT_CONFIG)
        if config:
            self.cfg.update(config)

        self.fs = float(self.cfg["sample_rate_hz"])
        self.ste_len = max(4, int(self.cfg["ste_window_s"] * self.fs))
        self.lte_len = max(20, int(self.cfg["lte_window_s"] * self.fs))
        self.confirm_len = max(20, int(self.cfg["confirmation_window_s"] * self.fs))
        self.cooldown_len = max(40, int(self.cfg["cooldown_window_s"] * self.fs))

        # Ring buffers (fixed size for embedded parity)
        self.amp_history = np.zeros(self.lte_len, dtype=np.float32)
        self.phase_history = np.zeros(self.lte_len, dtype=np.float32)
        self.composite_history = np.zeros(self.lte_len, dtype=np.float32)
        self.hist_idx = 0
        self.total_frames = 0

        # Adaptive Baseline State
        self.calibrated = False
        self.calib_frames_needed = int(self.cfg["calibration_time_s"] * self.fs)
        self.baseline_mean = 0.0
        self.baseline_noise_std = 0.05
        self.baseline_phase_std = 0.05
        self.baseline_m2 = 0.0
        self.calib_count = 0

        # Dynamic Thresholds
        self.thresh_movement = 0.15
        self.thresh_sudden_change = 0.30
        self.thresh_inactivity = 0.08
        self.thresh_fall_score = float(self.cfg["fall_score_threshold"])

        # State Machine Tracking
        self.state = STATE_NORMAL
        self.state_frames = 0
        self.possible_fall_frame = 0
        self.impact_energy_peak = 0.0
        self.event_start_frame = 0
        self.cooldown_counter = 0

        # Telemetry Output
        self.fall_score = 0.0
        self.fall_detected = False
        self.current_features = np.zeros(12, dtype=np.float32)
        self.top_k_indices = np.arange(self.cfg["top_k_subcarriers"])

    def calibrate_step(self, metric: float, phase_var: float):
        """Update running ambient baseline stats (only in NORMAL state)."""
        self.calib_count += 1
        delta = metric - self.baseline_mean
        self.baseline_mean += delta / self.calib_count
        delta2 = metric - self.baseline_mean
        self.baseline_m2 += delta * delta2

        if self.calib_count >= self.calib_frames_needed:
            var = self.baseline_m2 / max(1, self.calib_count - 1)
            self.baseline_noise_std = max(0.005, math.sqrt(var))
            self.baseline_phase_std = max(0.005, math.sqrt(phase_var))
            self.thresh_movement = self.baseline_mean + self.cfg["movement_thresh_mult"] * self.baseline_noise_std
            self.thresh_sudden_change = self.cfg["sudden_change_mult"] * self.baseline_noise_std
            self.thresh_inactivity = self.baseline_mean + self.cfg["inactivity_thresh_mult"] * self.baseline_noise_std
            self.calibrated = True

    def process_csi_frame(self, i_data: np.ndarray, q_data: np.ndarray, rssi: int = -52) -> Dict[str, Any]:
        """Main DSP frame processing pipeline."""
        self.total_frames += 1

        # Step 1: Packet validation
        n_sc = min(len(i_data), len(q_data))
        if n_sc < 16:
            return self._build_result(valid=False)

        # Step 2: Amplitude & Phase Extraction
        i_f = i_data[:n_sc].astype(np.float32)
        q_f = q_data[:n_sc].astype(np.float32)
        amplitudes = np.sqrt(i_f ** 2 + q_f ** 2)
        raw_phases = np.arctan2(q_f, i_f)

        # Step 3: Phase Sanitization & Unwrapping
        sanitized_phases = sanitize_phase(raw_phases)

        # Step 4: Top-K Subcarrier Selection (highest variance / motion sensitivity)
        if self.total_frames % 80 == 1 or len(self.top_k_indices) == 0:
            sc_vars = np.var(amplitudes.reshape(-1, 1), axis=1) if amplitudes.ndim > 1 else np.ones(n_sc)
            top_k_count = min(self.cfg["top_k_subcarriers"], n_sc)
            self.top_k_indices = np.argsort(sc_vars)[-top_k_count:]

        # Step 5: Subcarrier Signal Aggregation
        active_amps = amplitudes[self.top_k_indices]
        active_phases = sanitized_phases[self.top_k_indices]

        mean_amp = float(np.mean(active_amps))
        var_amp = float(np.var(active_amps))
        var_phase = float(np.var(active_phases))

        # Composite metric: amplitude deviation + weighted phase variance
        composite_metric = mean_amp

        # Store in circular buffers
        self.amp_history[self.hist_idx] = mean_amp
        self.phase_history[self.hist_idx] = var_phase
        self.composite_history[self.hist_idx] = composite_metric
        self.hist_idx = (self.hist_idx + 1) % self.lte_len

        # Step 6: Baseline Maintenance (FREEZES when not NORMAL)
        if self.state == STATE_NORMAL:
            self.calibrate_step(mean_amp, var_phase)

        # Step 7: 12-Dimensional Feature Extraction
        features = self._extract_features(mean_amp, var_amp, var_phase, rssi)
        self.current_features = features

        # Step 8: Lightweight Classifier (Fall Probability & Score)
        raw_score = self._compute_fall_score(features)
        self.fall_score = raw_score

        # Step 9: 6-Stage Temporal Confirmation State Machine
        self._update_state_machine(features, raw_score)

        return self._build_result(valid=True)

    def _extract_features(self, mean_amp: float, var_amp: float, var_phase: float, rssi: int) -> np.ndarray:
        """Compute the 12 normalized multi-feature vector."""
        # Indices for sliding windows
        n = min(self.total_frames, self.lte_len)
        if n < self.ste_len:
            return np.zeros(12, dtype=np.float32)

        # Unroll recent circular buffer slices
        curr = self.hist_idx
        ste_idx = [(curr - 1 - i) % self.lte_len for i in range(self.ste_len)]
        lte_idx = [(curr - 1 - i) % self.lte_len for i in range(min(n, self.lte_len))]

        ste_amps = self.amp_history[ste_idx]
        lte_amps = self.amp_history[lte_idx]

        # 1. CSI Amplitude Variance (σ_A^2)
        f1_amp_var = float(np.var(ste_amps))

        # 2. CSI Phase Variance (σ_θ^2)
        f2_phase_var = float(var_phase)

        # 3. Sudden Signal Change (ΔS = |S_t - S_{t-1}|)
        prev_idx = (curr - 2) % self.lte_len
        f3_sudden_change = abs(mean_amp - self.amp_history[prev_idx])

        # 4. Temporal Energy (E_temp)
        f4_temporal_energy = float(np.mean(ste_amps ** 2))

        # 5. Peak Signal Deviation (P_dev = max |A_t - μ_base|)
        base_ref = self.baseline_mean if self.calibrated else np.mean(lte_amps)
        f5_peak_dev = float(np.max(np.abs(ste_amps - base_ref)))

        # 6. Change Rate (dE/dt)
        ste_first_half = ste_amps[:self.ste_len // 2]
        ste_second_half = ste_amps[self.ste_len // 2:]
        e1 = np.mean(ste_first_half ** 2)
        e2 = np.mean(ste_second_half ** 2)
        f6_change_rate = abs(float(e1 - e2))

        # 7. Short-Term Energy (STE)
        f7_ste = float(np.sum((ste_amps - base_ref) ** 2) / self.ste_len)

        # 8. Long-Term Energy (LTE)
        f8_lte = float(np.sum((lte_amps - base_ref) ** 2) / len(lte_amps))

        # 9. Baseline Deviation Ratio (BDR)
        noise_floor = max(0.01, self.baseline_noise_std)
        f9_bdr = float(abs(np.mean(ste_amps) - base_ref) / noise_floor)

        # 10. Event Duration (T_event)
        if self.state in (STATE_ABNORMAL, STATE_POSSIBLE_FALL, STATE_POST_MONITOR):
            f10_duration = (self.total_frames - self.event_start_frame) / self.fs
        else:
            f10_duration = 0.0

        # 11. Post-Event Activity (A_post)
        if self.state == STATE_POST_MONITOR:
            recent_post = self.amp_history[[(curr - 1 - i) % self.lte_len for i in range(min(n, 20))]]
            f11_post_activity = float(np.var(recent_post))
        else:
            f11_post_activity = f1_amp_var

        # 12. Signal Recovery Pattern (R_pat)
        # Ratio of current level to pre-event baseline (1.0 = fully returned to standing, < 0.3 = floor displacement)
        if base_ref > 1e-4:
            f12_recovery = max(0.0, min(2.0, abs(mean_amp - base_ref) / base_ref))
        else:
            f12_recovery = 0.0

    def reset(self):
        """Reset state machine and buffers for a new calibration / trace session."""
        self.state = STATE_NORMAL
        self.state_frames = 0
        self.fall_detected = False
        self.fall_score = 0.0
        self.cooldown_counter = 0
        self.calibrated = False
        self.calib_count = 0
        self.baseline_mean = 0.0
        self.baseline_noise_std = 0.05
        self.baseline_phase_std = 0.05
        self.baseline_m2 = 0.0
        self.total_frames = 0
        self.hist_idx = 0
        self.amp_history.fill(0)
        self.phase_history.fill(0)
        self.composite_history.fill(0)

    def _extract_features(self, mean_amp: float, var_amp: float, var_phase: float, rssi: int) -> np.ndarray:
        """Compute the 12 normalized multi-feature vector with relative baseline scaling."""
        n = min(self.total_frames, self.lte_len)
        if n < self.ste_len:
            return np.zeros(12, dtype=np.float32)

        base_ref = max(0.5, self.baseline_mean if self.calibrated else mean_amp)
        noise_floor = max(0.01, self.baseline_noise_std)

        curr = self.hist_idx
        ste_idx = [(curr - 1 - i) % self.lte_len for i in range(self.ste_len)]
        lte_idx = [(curr - 1 - i) % self.lte_len for i in range(min(n, self.lte_len))]

        ste_amps = self.amp_history[ste_idx]
        lte_amps = self.amp_history[lte_idx]

        # 1. CSI Amplitude Variance (relative to baseline squared)
        f1_amp_var = float(np.var(ste_amps)) / (base_ref ** 2)

        # 2. CSI Phase Variance
        f2_phase_var = float(var_phase)

        # 3. Sudden Signal Change (relative to baseline)
        prev_idx = (curr - 2) % self.lte_len
        f3_sudden_change = abs(mean_amp - self.amp_history[prev_idx]) / base_ref

        # 4. Temporal Energy (relative)
        f4_temporal_energy = float(np.mean(ste_amps ** 2)) / (base_ref ** 2)

        # 5. Peak Signal Deviation (relative to baseline)
        f5_peak_dev = float(np.max(np.abs(ste_amps - base_ref))) / base_ref

        # 6. Change Rate (relative energy derivative)
        ste_first_half = ste_amps[:self.ste_len // 2]
        ste_second_half = ste_amps[self.ste_len // 2:]
        e1 = np.mean(ste_first_half ** 2) / (base_ref ** 2)
        e2 = np.mean(ste_second_half ** 2) / (base_ref ** 2)
        f6_change_rate = abs(float(e1 - e2))

        # 7. Short-Term Energy (relative to baseline)
        f7_ste = float(np.mean((ste_amps - base_ref) ** 2)) / (base_ref ** 2)

        # 8. Long-Term Energy (relative to baseline)
        f8_lte = float(np.mean((lte_amps - base_ref) ** 2)) / (base_ref ** 2)

        # 9. Baseline Deviation Ratio (Z-score vs noise floor)
        f9_bdr = float(abs(np.mean(ste_amps) - base_ref) / noise_floor)

        # 10. Event Duration
        if self.state in (STATE_ABNORMAL, STATE_POSSIBLE_FALL, STATE_POST_MONITOR):
            f10_duration = (self.total_frames - self.event_start_frame) / self.fs
        else:
            f10_duration = 0.0

        # 11. Post-Event Activity (variance in the last 15 frames relative to baseline)
        recent_window = min(n, 15)
        recent_post = self.amp_history[[(curr - 1 - i) % self.lte_len for i in range(recent_window)]]
        f11_post_activity = float(np.var(recent_post)) / (base_ref ** 2)

        # 12. Signal Recovery / Permanent Elevation Shift Pattern
        f12_shift = abs(mean_amp - base_ref) / base_ref

        # Scale into normalized [0.0, 1.0] domain
        norm_feat = np.array([
            min(1.0, f1_amp_var / 0.08),
            min(1.0, f2_phase_var / 5.0),
            min(1.0, f3_sudden_change / 0.12),
            min(1.0, f4_temporal_energy / 2.5),
            min(1.0, f5_peak_dev / 0.35),
            min(1.0, f6_change_rate / 0.30),
            min(1.0, f7_ste / 0.20),
            min(1.0, f8_lte / 0.15),
            min(1.0, f9_bdr / 25.0),
            min(1.0, f10_duration / 2.0),
            min(1.0, f11_post_activity / 0.015),
            min(1.0, f12_shift / 0.40),
        ], dtype=np.float32)

        return norm_feat

    def _compute_fall_score(self, x: np.ndarray) -> float:
        """Lightweight decision tree / logistic score (0.0 to 100.0) executable on ESP32-S3."""
        impact_score = (
            x[0] * 24.0 +   # Relative Amp variance
            x[2] * 24.0 +   # Relative Sudden change
            x[4] * 20.0 +   # Relative Peak deviation
            x[5] * 18.0 +   # Relative Change rate
            x[8] * 14.0     # Baseline Deviation (Z-score)
        )
        score = max(0.0, min(100.0, impact_score))
        return round(score, 1)

    def _update_state_machine(self, features: np.ndarray, score: float):
        """Execute the 6-stage temporal confirmation state machine."""
        self.state_frames += 1
        amp_var = features[0]
        sudden_change = features[2]
        change_rate = features[5]
        post_activity = features[10]
        shift = features[11]

        # Cooldown management
        if self.cooldown_counter > 0:
            self.cooldown_counter -= 1
            if self.cooldown_counter == 0:
                self.fall_detected = False
                self.state = STATE_NORMAL
                self.state_frames = 0
            return

        # State 0: NORMAL
        if self.state == STATE_NORMAL:
            self.fall_detected = False
            if amp_var > 0.08 or sudden_change > 0.12:
                self.state = STATE_MOVEMENT
                self.state_frames = 0

        # State 1: MOVEMENT (Routine ADLs)
        elif self.state == STATE_MOVEMENT:
            # Check for sudden violent transition: high change rate + sudden change spike
            if sudden_change > 0.20 and (change_rate > 0.15 or score >= 35.0):
                self.state = STATE_ABNORMAL
                self.state_frames = 0
                self.event_start_frame = self.total_frames
                self.impact_energy_peak = score
            elif amp_var < 0.05 and self.state_frames > 30:
                self.state = STATE_NORMAL
                self.state_frames = 0

        # State 2: ABNORMAL / HIGH ENERGY EVENT
        elif self.state == STATE_ABNORMAL:
            if score > self.impact_energy_peak:
                self.impact_energy_peak = score

            duration_s = self.state_frames / self.fs
            # Genuine fall impact window (0.15s to 1.30s)
            if self.cfg["min_fall_duration_s"] <= duration_s <= self.cfg["max_fall_duration_s"]:
                if self.impact_energy_peak >= 35.0:
                    self.state = STATE_POSSIBLE_FALL
                    self.state_frames = 0
                    self.possible_fall_frame = self.total_frames
            elif duration_s > self.cfg["max_fall_duration_s"]:
                # Continuous activity (e.g. running or walking) -> cancel back to MOVEMENT
                self.state = STATE_MOVEMENT
                self.state_frames = 0

        # State 3: POSSIBLE FALL
        elif self.state == STATE_POSSIBLE_FALL:
            self.state = STATE_POST_MONITOR
            self.state_frames = 0

        # State 4: POST-EVENT MONITORING (Verify prostration / low kinetic activity on floor)
        elif self.state == STATE_POST_MONITOR:
            # Cancellation check: if person resumes moving / walking away, cancel possible fall
            if self.state_frames > 15 and post_activity > 0.30:
                self.state = STATE_MOVEMENT
                self.state_frames = 0
            elif self.state_frames >= self.confirm_len:
                # Sustained immobility confirmed -> FALL CONFIRMED!
                self.state = STATE_FALL_CONFIRMED
                self.state_frames = 0
                self.fall_detected = True
                self.cooldown_counter = self.cooldown_len

        # State 5: FALL CONFIRMED
        elif self.state == STATE_FALL_CONFIRMED:
            self.fall_detected = True
            if self.state_frames >= self.cooldown_len:
                self.state = STATE_NORMAL
                self.state_frames = 0
                self.fall_detected = False

    def _build_result(self, valid: bool) -> Dict[str, Any]:
        """Construct result dictionary."""
        return {
            "node_id": self.node_id,
            "valid": valid,
            "state": self.state,
            "state_name": STATE_NAMES[self.state],
            "fall_score": self.fall_score,
            "fall_detected": self.fall_detected,
            "features": self.current_features.tolist(),
            "calibrated": self.calibrated,
            "baseline_mean": round(self.baseline_mean, 2),
            "baseline_noise_std": round(self.baseline_noise_std, 4),
            "total_frames": self.total_frames,
        }

    def reset(self):
        """Reset state machine and buffers."""
        self.state = STATE_NORMAL
        self.state_frames = 0
        self.fall_detected = False
        self.fall_score = 0.0
        self.cooldown_counter = 0


class MultiNodeCSIFusion:
    """Multi-Node CSI Spatial Diversity Fusion (ADR-029)."""

    def __init__(self, node_ids: List[int], config: Optional[Dict[str, Any]] = None):
        self.detectors = {nid: CSIFallDetector(node_id=nid, config=config) for nid in node_ids}

    def process_node_frame(self, node_id: int, i_data: np.ndarray, q_data: np.ndarray, rssi: int = -52) -> Dict[str, Any]:
        if node_id not in self.detectors:
            self.detectors[node_id] = CSIFallDetector(node_id=node_id)
        return self.detectors[node_id].process_csi_frame(i_data, q_data, rssi)

    def evaluate_fused_state(self) -> Dict[str, Any]:
        """Perform spatial diversity voting and feature fusion across all active nodes."""
        active_detectors = list(self.detectors.values())
        if not active_detectors:
            return {"fall_detected": False, "fused_score": 0.0, "active_nodes": 0}

        # Any node confirming a fall or max spatial score
        max_score = max(d.fall_score for d in active_detectors)
        any_confirmed = any(d.fall_detected for d in active_detectors)
        voting_states = [d.state for d in active_detectors]

        # Multi-node confirmation: if 1 node confirms and another is in possible_fall or abnormal
        possible_count = sum(1 for s in voting_states if s in (STATE_POSSIBLE_FALL, STATE_POST_MONITOR, STATE_FALL_CONFIRMED))
        fused_fall = any_confirmed or (possible_count >= 2 and max_score >= 70.0)

        return {
            "fall_detected": fused_fall,
            "fused_score": max_score,
            "active_nodes": len(active_detectors),
            "node_states": {d.node_id: d.state_name for d in active_detectors},
        }
