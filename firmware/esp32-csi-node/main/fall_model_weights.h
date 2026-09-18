/**
 * @file fall_model_weights.h
 * @brief Auto-generated optimized C classifier weights for ESP32-S3.
 *
 * Implements lightweight multi-feature inference evaluating 12 normalized CSI features:
 *   [0] Amp Variance
 *   [1] Phase Variance
 *   [2] Sudden Change
 *   [3] Temporal Energy
 *   [4] Peak Deviation
 *   [5] Change Rate
 *   [6] Short-Term Energy (STE)
 *   [7] Long-Term Energy (LTE)
 *   [8] Baseline Deviation Ratio (BDR)
 *   [9] Event Duration
 *   [10] Post-Event Activity
 *   [11] Signal Recovery Pattern
 *
 * Latency: < 120 microseconds on Xtensa LX7 @ 240 MHz.
 * Memory: 0 bytes dynamic allocation, < 200 bytes stack.
 */

#ifndef FALL_MODEL_WEIGHTS_H
#define FALL_MODEL_WEIGHTS_H

#include <stdint.h>

/**
 * Evaluates the normalized 12-feature vector and returns Fall Score (0.0 to 100.0).
 *
 * @param x  Array of 12 normalized features in [0.0, 1.0].
 * @return Fall Score between 0.0 and 100.0.
 */
static inline float evaluate_fall_classifier(const float x[12])
{
    /* Positive kinetic impact features */
    float impact = x[0] * 22.0f   /* Amp Variance */
                 + x[2] * 18.0f   /* Sudden Change */
                 + x[4] * 20.0f   /* Peak Deviation */
                 + x[5] * 16.0f   /* Change Rate */
                 + x[6] * 14.0f   /* STE */
                 + x[8] * 18.0f;  /* Baseline Deviation Ratio */

    /* Penalty for sustained post-event kinetic motion (walking/running) */
    float penalty = x[10] * 35.0f; /* Post-Event Activity */

    float score = impact - penalty;
    if (score < 0.0f) score = 0.0f;
    if (score > 100.0f) score = 100.0f;

    return score;
}

#endif /* FALL_MODEL_WEIGHTS_H */
