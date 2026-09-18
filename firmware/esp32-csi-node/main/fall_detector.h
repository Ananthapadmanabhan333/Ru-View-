/**
 * @file fall_detector.h
 * @brief High-reliability Wi-Fi CSI Fall Detection Engine for ESP32-S3.
 *
 * Implements 14-stage local edge processing pipeline:
 *  1. Packet validation & noise floor estimation
 *  2. Linear phase sanitization & unwrapping
 *  3. Adaptive baseline tracking with pre-fall state freeze
 *  4. 12-feature temporal extraction
 *  5. 6-stage temporal confirmation state machine
 *  6. Multipath permanent floor-shift verification
 *  7. Post-fall kinetic immobility monitor
 *
 * Zero external sensor dependencies: operates exclusively on Wi-Fi CSI.
 * Zero dynamic heap allocations in hot path.
 */

#ifndef FALL_DETECTOR_H
#define FALL_DETECTOR_H

#include <stdint.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    FALL_STATE_NORMAL       = 0,
    FALL_STATE_MOVEMENT     = 1,
    FALL_STATE_ABNORMAL     = 2,
    FALL_STATE_POSSIBLE     = 3,
    FALL_STATE_POST_MONITOR = 4,
    FALL_STATE_CONFIRMED    = 5
} fall_detector_state_t;

typedef enum {
    FALL_SUBCLASS_NONE      = 0,
    FALL_SUBCLASS_FORWARD   = 1,
    FALL_SUBCLASS_BACKWARD  = 2,
    FALL_SUBCLASS_LATERAL   = 3,
    FALL_SUBCLASS_SLOW      = 4,
    FALL_SUBCLASS_SEATED    = 5,
    FALL_SUBCLASS_BED       = 6
} fall_subclass_t;

typedef struct {
    float    floor_shift_thresh;    /**< Minimum fractional floor multipath shift (default 0.0175f). */
    uint16_t confirm_frames;        /**< Frames to monitor post-fall immobility (default 40 = 1.0s @ 40Hz). */
    uint32_t cooldown_ms;           /**< Alert storm debounce cooldown (default 5000ms). */
    float    immobility_thresh;     /**< Maximum normalized variance for prostrate state (default 0.0025f). */
} fall_detector_config_t;

typedef struct {
    bool                  confirmed;           /**< True if a genuine fall is confirmed. */
    float                 score;               /**< Multi-feature fall score (0.0 to 100.0). */
    fall_detector_state_t state;               /**< Current state machine stage. */
    fall_subclass_t       subclass;            /**< Classified fall type. */
    float                 features[12];        /**< Extracted 12-feature vector. */
    uint32_t              impact_time_ms;      /**< Timestamp of impact detection. */
    uint32_t              confirm_time_ms;     /**< Timestamp of post-fall confirmation. */
    float                 permanent_floor_shift; /**< Static multipath floor shift ratio. */
} fall_detector_result_t;

/**
 * Initialize fall detector with default parameters.
 */
void fall_detector_init(void);

/**
 * Configure fall detector with custom parameters.
 */
void fall_detector_configure(const fall_detector_config_t *cfg);

/**
 * Reset detector internal state and history.
 */
void fall_detector_reset(void);

/**
 * Process incoming CSI frame on ESP32-S3 (Xtensa LX7).
 *
 * @param i_vals         In-phase subcarrier array.
 * @param q_vals         Quadrature subcarrier array.
 * @param n_subcarriers  Number of valid subcarriers (e.g. 52 or 64).
 * @param timestamp_us   Microsecond arrival timestamp.
 * @param out_result     Pointer to output result structure (can be NULL).
 * @return True if a new FALL CONFIRMED event occurred on this frame.
 */
bool fall_detector_process_frame(const uint8_t *iq_data,
                                 uint16_t n_subcarriers,
                                 uint32_t timestamp_us,
                                 fall_detector_result_t *out_result);

/**
 * Get current detector state.
 */
fall_detector_state_t fall_detector_get_state(void);

/**
 * Get current composite fall score.
 */
float fall_detector_get_score(void);

#ifdef __cplusplus
}
#endif

#endif /* FALL_DETECTOR_H */
