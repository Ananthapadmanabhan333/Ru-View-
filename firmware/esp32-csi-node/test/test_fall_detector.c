/**
 * @file test_fall_detector.c
 * @brief Host verification test for ESP32-S3 pure C fall detection engine.
 */

#include "../main/fall_detector.h"
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#define NUM_SUBCARRIERS 64

static void generate_iq_frame(uint8_t *iq, float amplitude, float phase_offset, float noise_level)
{
    for (int k = 0; k < NUM_SUBCARRIERS; k++) {
        /* Introduce subcarrier-dependent phase */
        float p = phase_offset + ((float)k * 0.05f) + (((float)rand() / (float)RAND_MAX - 0.5f) * noise_level);
        float a = amplitude + (((float)rand() / (float)RAND_MAX - 0.5f) * noise_level);
        if (a < 1.0f) a = 1.0f;
        int8_t i_val = (int8_t)(a * cosf(p));
        int8_t q_val = (int8_t)(a * sinf(p));
        iq[k * 2]     = (uint8_t)i_val;
        iq[k * 2 + 1] = (uint8_t)q_val;
    }
}

int main(void)
{
    printf("============================================================\n");
    printf(" RUNNING ESP32-S3 FALL DETECTOR UNIT & INTEGRATION TESTS\n");
    printf("============================================================\n");

    uint8_t iq_frame[NUM_SUBCARRIERS * 2];
    fall_detector_result_t res;
    uint32_t ts_us = 0;

    /* TEST 1: Initialization & Calibration */
    printf("[TEST 1] Initialization & Calibration on Quiet Baseline... ");
    fall_detector_init();
    assert(fall_detector_get_state() == FALL_STATE_NORMAL);

    for (int f = 0; f < 40; f++) {
        ts_us += 25000; /* 40 Hz = 25ms */
        generate_iq_frame(iq_frame, 20.0f, 0.5f, 0.5f);
        bool triggered = fall_detector_process_frame(iq_frame, NUM_SUBCARRIERS, ts_us, &res);
        assert(!triggered);
        assert(res.confirmed == false);
        assert(res.state == FALL_STATE_NORMAL);
    }
    printf("PASS\n");

    /* TEST 2: Normal Walking Activity (ADL) */
    printf("[TEST 2] Walking Activity (ADL) - Should NOT trigger fall... ");
    for (int f = 0; f < 60; f++) {
        ts_us += 25000;
        /* Walking sinusoidal fluctuation around baseline 20.0 */
        float walking_amp = 20.0f + 2.5f * sinf(0.3f * (float)f);
        generate_iq_frame(iq_frame, walking_amp, 0.5f + 0.1f * sinf(0.2f * (float)f), 1.0f);
        bool triggered = fall_detector_process_frame(iq_frame, NUM_SUBCARRIERS, ts_us, &res);
        assert(!triggered);
        assert(res.confirmed == false);
    }
    printf("PASS\n");

    /* TEST 3: Vigorous Jumping (ADL) - Returns to baseline -> Must NOT trigger */
    printf("[TEST 3] High-Impact Jumping (ADL) - Returns to standing -> Must NOT trigger... ");
    /* Violent jumping motion for 15 frames */
    for (int f = 0; f < 15; f++) {
        ts_us += 25000;
        float jump_amp = 20.0f + 14.0f * sinf(0.8f * (float)f);
        generate_iq_frame(iq_frame, jump_amp, (float)f * 0.4f, 2.0f);
        fall_detector_process_frame(iq_frame, NUM_SUBCARRIERS, ts_us, &res);
    }
    /* Standing still at original baseline height (20.0) */
    bool jump_triggered = false;
    for (int f = 0; f < 50; f++) {
        ts_us += 25000;
        generate_iq_frame(iq_frame, 20.0f, 0.5f, 0.5f);
        if (fall_detector_process_frame(iq_frame, NUM_SUBCARRIERS, ts_us, &res)) {
            jump_triggered = true;
        }
    }
    assert(!jump_triggered);
    assert(res.confirmed == false);
    printf("PASS (False Alarm Successfully Rejected!)\n");

    /* TEST 4: Genuine Fall with Floor Immobility -> Must CONFIRM Fall */
    printf("[TEST 4] Genuine Fall Event (Descent + Impact + Floor Immobility)... ");
    fall_detector_reset();
    ts_us = 0;

    /* 4.1 Calibration */
    for (int f = 0; f < 40; f++) {
        ts_us += 25000;
        generate_iq_frame(iq_frame, 25.0f, 0.0f, 0.4f);
        fall_detector_process_frame(iq_frame, NUM_SUBCARRIERS, ts_us, &res);
    }
    assert(res.state == FALL_STATE_NORMAL);

    /* 4.2 Sudden violent fall descent and floor impact (18 frames = 0.45s) */
    for (int f = 0; f < 18; f++) {
        ts_us += 25000;
        /* Rapid amplitude surge + Doppler phase rotation */
        float fall_amp = 25.0f + 18.0f * sinf(3.14159f * (float)f / 18.0f);
        generate_iq_frame(iq_frame, fall_amp, (float)f * 0.8f, 1.5f);
        fall_detector_process_frame(iq_frame, NUM_SUBCARRIERS, ts_us, &res);
    }

    /* 4.3 Post-fall state: prostrate on floor -> permanent floor multipath shift (23.8 vs 25.0 = 4.8% shift) */
    bool fall_confirmed = false;
    uint32_t confirm_time = 0;
    for (int f = 0; f < 45; f++) {
        ts_us += 25000;
        generate_iq_frame(iq_frame, 23.8f, 2.5f, 0.1f);
        if (fall_detector_process_frame(iq_frame, NUM_SUBCARRIERS, ts_us, &res)) {
            fall_confirmed = true;
            confirm_time = ts_us / 1000;
        }
    }

    assert(fall_confirmed == true);
    assert(res.confirmed == true);
    assert(res.score > 25.0f);
    assert(res.permanent_floor_shift >= 0.0175f);
    printf("PASS (CONFIRMED at %ums, Score=%.1f, FloorShift=%.2f%%)!\n",
           (unsigned int)confirm_time, res.score, res.permanent_floor_shift * 100.0f);

    printf("============================================================\n");
    printf(" ALL ESP32-S3 FIRMWARE C FALL DETECTOR TESTS PASSED (100%%)!\n");
    printf("============================================================\n");
    return 0;
}
