/**
 * @file fall_detector.c
 * @brief Wi-Fi CSI Fall Detection Engine for ESP32-S3 (Xtensa LX7).
 */

#include "fall_detector.h"
#include "fall_model_weights.h"
#include <math.h>
#include <string.h>
#include <stdlib.h>

#define RING_DEPTH 128
#define CALIB_FRAMES 40

/* Static circular buffers */
static float    s_amp_buf[RING_DEPTH];
static float    s_phase_buf[RING_DEPTH];
static uint16_t s_buf_idx = 0;
static uint32_t s_frame_count = 0;

/* Adaptive Baseline State */
static float    s_base_mean = 0.0f;
static float    s_base_std = 0.01f;
static bool     s_calibrated = false;

/* Temporal State Machine State */
static fall_detector_state_t s_state = FALL_STATE_NORMAL;
static uint32_t s_state_frames = 0;
static uint32_t s_event_start_frame = 0;
static uint32_t s_impact_frame = 0;
static float    s_peak_score = 0.0f;
static uint32_t s_last_alert_time_ms = 0;
static float    s_last_floor_shift = 0.0f;
static fall_subclass_t s_last_subclass = FALL_SUBCLASS_NONE;

/* Configuration */
static fall_detector_config_t s_config = {
    .floor_shift_thresh = 0.0175f,
    .confirm_frames     = 40,      /* 1.0s @ 40Hz */
    .cooldown_ms        = 5000,
    .immobility_thresh  = 0.0025f
};

void fall_detector_init(void)
{
    fall_detector_reset();
}

void fall_detector_configure(const fall_detector_config_t *cfg)
{
    if (cfg) {
        s_config = *cfg;
    }
}

void fall_detector_reset(void)
{
    memset(s_amp_buf, 0, sizeof(s_amp_buf));
    memset(s_phase_buf, 0, sizeof(s_phase_buf));
    s_buf_idx = 0;
    s_frame_count = 0;
    s_base_mean = 0.0f;
    s_base_std = 0.01f;
    s_calibrated = false;
    s_state = FALL_STATE_NORMAL;
    s_state_frames = 0;
    s_event_start_frame = 0;
    s_impact_frame = 0;
    s_peak_score = 0.0f;
    s_last_alert_time_ms = 0;
    s_last_floor_shift = 0.0f;
    s_last_subclass = FALL_SUBCLASS_NONE;
}

fall_detector_state_t fall_detector_get_state(void)
{
    return s_state;
}

float fall_detector_get_score(void)
{
    return s_peak_score;
}

static inline float get_hist_amp(int offset)
{
    int idx = (int)s_buf_idx - 1 - offset;
    while (idx < 0) idx += RING_DEPTH;
    idx %= RING_DEPTH;
    return s_amp_buf[idx];
}

static inline float get_hist_phase(int offset)
{
    int idx = (int)s_buf_idx - 1 - offset;
    while (idx < 0) idx += RING_DEPTH;
    idx %= RING_DEPTH;
    return s_phase_buf[idx];
}

bool fall_detector_process_frame(const uint8_t *iq_data,
                                 uint16_t n_subcarriers,
                                 uint32_t timestamp_us,
                                 fall_detector_result_t *out_result)
{
    if (n_subcarriers == 0 || !iq_data) {
        return false;
    }

    /* 1. Extract Mean Amplitude and Sanitize Phase */
    float sum_amp = 0.0f;
    float sum_phase = 0.0f;
    float phases[128];
    uint16_t sc_count = (n_subcarriers > 128) ? 128 : n_subcarriers;

    for (uint16_t k = 0; k < sc_count; k++) {
        float i_f = (float)((int8_t)iq_data[k * 2]);
        float q_f = (float)((int8_t)iq_data[k * 2 + 1]);
        sum_amp += sqrtf(i_f * i_f + q_f * q_f);
        phases[k] = atan2f(q_f, i_f);
        sum_phase += phases[k];
    }
    float curr_amp = sum_amp / (float)sc_count;

    /* Linear Phase Sanitization: theta_tilde_k = theta_k - a*k - b */
    float a_slope = (sc_count > 1) ? (phases[sc_count - 1] - phases[0]) / (float)(sc_count - 1) : 0.0f;
    float b_offset = sum_phase / (float)sc_count;
    float sanitized_phase_sum = 0.0f;
    for (uint16_t k = 0; k < sc_count; k++) {
        float s_ph = phases[k] - (a_slope * (float)k) - b_offset;
        sanitized_phase_sum += s_ph;
    }
    float curr_phase = sanitized_phase_sum / (float)sc_count;

    /* Store in circular buffer */
    s_amp_buf[s_buf_idx] = curr_amp;
    s_phase_buf[s_buf_idx] = curr_phase;
    s_buf_idx = (s_buf_idx + 1) % RING_DEPTH;
    s_frame_count++;

    /* 2. Calibration Stage (first CALIB_FRAMES) */
    if (s_frame_count <= CALIB_FRAMES) {
        if (s_frame_count == 1) {
            s_base_mean = curr_amp;
            s_base_std = 0.01f;
        } else {
            float delta = curr_amp - s_base_mean;
            s_base_mean += delta / (float)s_frame_count;
            s_base_std = sqrtf(((s_base_std * s_base_std * (float)(s_frame_count - 1)) + delta * (curr_amp - s_base_mean)) / (float)s_frame_count);
            if (s_base_std < 0.005f) s_base_std = 0.005f;
        }
        if (s_frame_count == CALIB_FRAMES) {
            s_calibrated = true;
        }
        if (out_result) {
            memset(out_result, 0, sizeof(*out_result));
            out_result->state = FALL_STATE_NORMAL;
        }
        return false;
    }

    /* Guard baseline from division by zero */
    float base_m = (s_base_mean > 0.5f) ? s_base_mean : 0.5f;
    float base_s = (s_base_std > 0.005f) ? s_base_std : 0.005f;

    /* 3. Slow EMA Baseline Tracking during NORMAL state only */
    if (s_state == FALL_STATE_NORMAL) {
        s_base_mean += 0.005f * (curr_amp - s_base_mean);
        base_m = s_base_mean;
    }

    /* 4. Feature Extraction (12 Features) */
    /* STE Window (16 frames) */
    float ste_mean = 0.0f;
    for (int i = 0; i < 16; i++) ste_mean += get_hist_amp(i);
    ste_mean /= 16.0f;

    float amp_var = 0.0f;
    float ph_var = 0.0f;
    float mean_ph = 0.0f;
    for (int i = 0; i < 16; i++) mean_ph += get_hist_phase(i);
    mean_ph /= 16.0f;

    for (int i = 0; i < 16; i++) {
        float d_a = get_hist_amp(i) - ste_mean;
        amp_var += d_a * d_a;
        float d_p = get_hist_phase(i) - mean_ph;
        ph_var += d_p * d_p;
    }
    amp_var = (amp_var / 16.0f) / (base_m * base_m);
    ph_var = ph_var / 16.0f;

    float prev_amp = get_hist_amp(1);
    float sudden_change = fabsf(curr_amp - prev_amp) / base_m;
    float rel_dev = fabsf(curr_amp - base_m) / base_m;
    float z_score = fabsf(curr_amp - base_m) / base_s;

    /* Half-window change rate (first 8 vs second 8 of the 16-frame window) */
    float e1 = 0.0f, e2 = 0.0f;
    for (int i = 0; i < 8; i++) {
        float v1 = get_hist_amp(i);
        e1 += (v1 * v1);
        float v2 = get_hist_amp(i + 8);
        e2 += (v2 * v2);
    }
    e1 /= (8.0f * base_m * base_m);
    e2 /= (8.0f * base_m * base_m);
    float change_rate = fabsf(e1 - e2);

    /* Short-Term Energy (STE) */
    float ste_energy = 0.0f;
    for (int i = 0; i < 16; i++) {
        float a = get_hist_amp(i);
        ste_energy += a * a;
    }
    ste_energy /= (16.0f * base_m * base_m);

    /* Long-Term Energy (LTE, 64 frames) */
    float lte_energy = 0.0f;
    for (int i = 0; i < 64; i++) {
        float a = get_hist_amp(i);
        lte_energy += a * a;
    }
    lte_energy /= (64.0f * base_m * base_m);

    /* Baseline Deviation Ratio */
    float bdr = z_score;

    /* Recent 12-frame immobility metric */
    float rec_mean = 0.0f;
    for (int i = 0; i < 12; i++) rec_mean += get_hist_amp(i);
    rec_mean /= 12.0f;
    float recent_act = 0.0f;
    for (int i = 0; i < 12; i++) {
        float d = get_hist_amp(i) - rec_mean;
        recent_act += d * d;
    }
    recent_act = (recent_act / 12.0f) / (base_m * base_m);

    /* Post-Event Recovery / Permanent floor shift */
    float perm_shift = fabsf(curr_amp - base_m) / base_m;

    /* Assemble 12 Normalized Features in [0.0, 1.0] */
    float feats[12];
    feats[0]  = (amp_var > 0.08f) ? 1.0f : (amp_var / 0.08f);
    feats[1]  = (ph_var > 1.5f) ? 1.0f : (ph_var / 1.5f);
    feats[2]  = (sudden_change > 0.12f) ? 1.0f : (sudden_change / 0.12f);
    feats[3]  = (ste_energy > 2.0f) ? 1.0f : (ste_energy / 2.0f);
    feats[4]  = (rel_dev > 0.35f) ? 1.0f : (rel_dev / 0.35f);
    feats[5]  = (change_rate > 0.30f) ? 1.0f : (change_rate / 0.30f);
    feats[6]  = (ste_energy > 2.0f) ? 1.0f : (ste_energy / 2.0f);
    feats[7]  = (lte_energy > 2.0f) ? 1.0f : (lte_energy / 2.0f);
    feats[8]  = (bdr > 25.0f) ? 1.0f : (bdr / 25.0f);
    feats[9]  = ((float)s_state_frames / 40.0f) / 2.0f;
    if (feats[9] > 1.0f) feats[9] = 1.0f;
    feats[10] = (recent_act > 0.02f) ? 1.0f : (recent_act / 0.02f);
    feats[11] = (perm_shift > 0.10f) ? 1.0f : (perm_shift / 0.10f);

    /* Evaluate Composite Classifier */
    float score = evaluate_fall_classifier(feats);

    /* 5. 6-Stage Temporal State Machine */
    s_state_frames++;
    float z_dev = fabsf(curr_amp - base_m) / base_s;
    float z_sc = sudden_change * base_m / base_s;
    bool fall_confirmed_now = false;
    uint32_t now_ms = timestamp_us / 1000;

    switch (s_state) {
    case FALL_STATE_NORMAL:
        if (z_dev > 2.5f || z_sc > 2.5f || score >= 20.0f) {
            s_state = FALL_STATE_MOVEMENT;
            s_state_frames = 0;
        }
        break;

    case FALL_STATE_MOVEMENT:
        if ((z_sc > 3.5f || change_rate > 0.015f) && (z_dev > 4.0f || score >= 22.0f)) {
            s_state = FALL_STATE_ABNORMAL;
            s_state_frames = 0;
            s_event_start_frame = s_frame_count;
            s_peak_score = score;
        } else if (z_dev < 2.0f && s_state_frames > 30) {
            s_state = FALL_STATE_NORMAL;
            s_state_frames = 0;
        }
        break;

    case FALL_STATE_ABNORMAL:
        if (score > s_peak_score) {
            s_peak_score = score;
        }
        {
            float duration_sec = (float)(s_frame_count - s_event_start_frame) / 40.0f;
            if (duration_sec >= 0.15f && duration_sec <= 1.15f) {
                if (s_peak_score >= 24.0f || z_dev > 5.0f) {
                    s_state = FALL_STATE_POSSIBLE;
                    s_state_frames = 0;
                    s_impact_frame = s_frame_count;
                }
            } else if (duration_sec > 1.15f) {
                /* Exceeded kinetic impact window (e.g. slow intentional lie down) */
                s_state = FALL_STATE_MOVEMENT;
                s_state_frames = 0;
            }
        }
        break;

    case FALL_STATE_POSSIBLE:
        s_state = FALL_STATE_POST_MONITOR;
        s_state_frames = 0;
        break;

    case FALL_STATE_POST_MONITOR:
        if (s_state_frames > 8 && recent_act > s_config.immobility_thresh) {
            /* Active movement detected -> cancel possible fall (false alarm rejection) */
            s_state = FALL_STATE_MOVEMENT;
            s_state_frames = 0;
        } else if (s_state_frames >= s_config.confirm_frames) {
            /* Post-event immobility window satisfied: check multipath floor shift */
            if (perm_shift >= s_config.floor_shift_thresh && recent_act <= s_config.immobility_thresh) {
                s_state = FALL_STATE_CONFIRMED;
                s_state_frames = 0;
                s_last_floor_shift = perm_shift;
                s_last_alert_time_ms = now_ms;
                fall_confirmed_now = true;

                /* Classify Subclass */
                if (s_peak_score > 60.0f) {
                    s_last_subclass = FALL_SUBCLASS_FORWARD;
                } else if (change_rate > 0.06f) {
                    s_last_subclass = FALL_SUBCLASS_BACKWARD;
                } else if (ph_var > 0.5f) {
                    s_last_subclass = FALL_SUBCLASS_LATERAL;
                } else if (perm_shift < 0.035f) {
                    s_last_subclass = FALL_SUBCLASS_BED;
                } else {
                    s_last_subclass = FALL_SUBCLASS_SLOW;
                }
            } else {
                /* Multipath returned to standing baseline -> reject false alarm */
                s_state = FALL_STATE_MOVEMENT;
                s_state_frames = 0;
            }
        }
        break;

    case FALL_STATE_CONFIRMED:
        /* Cooldown debounce */
        if ((now_ms - s_last_alert_time_ms) >= s_config.cooldown_ms) {
            s_state = FALL_STATE_MOVEMENT;
            s_state_frames = 0;
        }
        break;
    }

    /* Populate Result */
    if (out_result) {
        out_result->confirmed = (s_state == FALL_STATE_CONFIRMED);
        out_result->score = s_peak_score;
        out_result->state = s_state;
        out_result->subclass = s_last_subclass;
        memcpy(out_result->features, feats, sizeof(feats));
        out_result->impact_time_ms = (uint32_t)((float)s_impact_frame / 40.0f * 1000.0f);
        out_result->confirm_time_ms = s_last_alert_time_ms;
        out_result->permanent_floor_shift = s_last_floor_shift;
    }

    return fall_confirmed_now;
}
