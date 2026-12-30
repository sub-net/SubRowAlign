/*
 * C99 smoke test for libsub_rowalign.
 *
 * cc -std=c99 -Wall -Wextra -Werror -pedantic packaging/smoke_c_ffi.c \
 *    -Icrates/sub-rowalign-ffi/include -L<libdir> -Wl,-rpath,<libdir> \
 *    -lsub_rowalign -lm -o smoke_c_ffi
 */

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "sub_rowalign.h"

static int test_version_and_errors(void) {
    const char *ver = sub_rowalign_version();
    SubRowAlignResult res;
    SubStatus st;

    if (!ver || strcmp(ver, SUB_ROWALIGN_VERSION_STRING) != 0) {
        fprintf(stderr, "smoke_c_ffi: version mismatch (got %s, expected %s)\n",
                ver ? ver : "(null)", SUB_ROWALIGN_VERSION_STRING);
        return 1;
    }
    printf("version %s\n", ver);

    /* Null pointer validation. */
    memset(&res, 0, sizeof(res));
    st = sub_rowalign_align_row(NULL, 4, NULL, 0, NULL, &res);
    if (st != SUB_ROWALIGN_ERR_NULL_POINTER) {
        fprintf(stderr, "smoke_c_ffi: expected NULL_POINTER error, got %d\n", (int)st);
        return 1;
    }
    if (!sub_rowalign_last_error() || sub_rowalign_last_error()[0] == '\0') {
        fprintf(stderr, "smoke_c_ffi: expected non-empty last_error after NULL call\n");
        return 1;
    }

    /* Freeing NULL pointers must be safe no-ops. */
    sub_rowalign_result_free(NULL);
    sub_seetree_free(NULL);
    return 0;
}

static int test_align_row(void) {
    SubPlantingSlot slots[10];
    SubTrunkDetection dets[8];
    SubAlignConfig cfg;
    SubRowAlignResult res;
    SubStatus st;
    size_t i;
    size_t d_idx = 0;
    int found_replant = 0;
    int found_missing = 0;

    for (i = 0; i < 10; ++i) {
        memset(&slots[i], 0, sizeof(slots[i]));
        slots[i].slot_id = (uint64_t)(i + 1);
        slots[i].row_id = 0u;
        slots[i].slot_index = (uint32_t)i;
        slots[i].x_m = (double)i * 0.9;
        slots[i].y_m = 0.0;
        slots[i].prior_caliper_m = 0.12f;
        slots[i].flags = 0u;
    }

    /* Detections shifted by -0.9 m along-track, missing slots 3 and 7, replant at slot 5. */
    for (i = 0; i < 10; ++i) {
        if (i == 3 || i == 7) {
            continue;
        }
        memset(&dets[d_idx], 0, sizeof(dets[d_idx]));
        dets[d_idx].detection_id = (uint64_t)(100 + i);
        dets[d_idx].x_m = (double)i * 0.9 - 0.9;
        dets[d_idx].y_m = (i == 1) ? 0.12 : ((i == 6) ? -0.14 : 0.0);
        dets[d_idx].caliper_m = (i == 5) ? 0.05f : 0.12f;
        dets[d_idx].confidence = 0.95f;
        d_idx++;
    }

    cfg = sub_rowalign_default_config();
    cfg.nominal_spacing_m = 0.9;
    memset(&res, 0, sizeof(res));

    st = sub_rowalign_align_row(slots, 10, dets, d_idx, &cfg, &res);
    if (st != SUB_ROWALIGN_OK) {
        fprintf(stderr, "smoke_c_ffi: align_row failed (%d): %s\n",
                (int)st, sub_rowalign_last_error());
        return 1;
    }

    if (res.assignments_len != 8 || res.missing_slot_ids_len != 2) {
        fprintf(stderr, "smoke_c_ffi: unexpected counts assignments=%zu missing=%zu\n",
                res.assignments_len, res.missing_slot_ids_len);
        sub_rowalign_result_free(&res);
        return 1;
    }

    for (i = 0; i < res.assignments_len; ++i) {
        if (res.assignments[i].slot_id == 6 &&
            res.assignments[i].status == SUB_ROWALIGN_MATCH_SUSPECTED_REPLANT) {
            found_replant = 1;
        }
    }
    for (i = 0; i < res.missing_slot_ids_len; ++i) {
        if (res.missing_slot_ids[i] == 4 || res.missing_slot_ids[i] == 8) {
            found_missing++;
        }
    }

    printf("align_row assignments=%zu missing=%zu shift=%.3f m\n",
           res.assignments_len, res.missing_slot_ids_len, (double)res.row_shift_m);

    sub_rowalign_result_free(&res);

    if (!found_replant || found_missing != 2) {
        fprintf(stderr, "smoke_c_ffi: replant=%d missing_hits=%d\n",
                found_replant, found_missing);
        return 1;
    }
    return 0;
}

static int test_seetree_filter(void) {
    SubPlantingSlot slots[20];
    SubPose2D init_pose;
    SubPoseStd init_std;
    SubSeeTreeConfig cfg;
    SubSeeTreeFilter *pf = NULL;
    SubPoseEstimate est;
    SubStatus st;
    size_t i;
    int step;
    double true_x = 1.0;
    double true_y = 1.2;

    for (i = 0; i < 20; ++i) {
        memset(&slots[i], 0, sizeof(slots[i]));
        slots[i].slot_id = (uint64_t)(i + 1);
        slots[i].row_id = 0u;
        slots[i].slot_index = (uint32_t)i;
        slots[i].x_m = (double)i * 0.9;
        slots[i].y_m = 0.0;
        slots[i].prior_caliper_m = 0.07f + (float)(i % 5) * 0.02f;
        slots[i].flags = 0u;
    }

    init_pose.x_m = true_x + 0.4;
    init_pose.y_m = true_y - 0.15;
    init_pose.theta_rad = 0.04;

    init_std.x_m = 0.8;
    init_std.y_m = 0.3;
    init_std.theta_rad = 0.10;

    cfg = sub_seetree_default_config();
    pf = sub_seetree_new_with_config(slots, 20, init_pose, init_std, 256, 42u, &cfg);
    if (!pf) {
        fprintf(stderr, "smoke_c_ffi: sub_seetree_new_with_config failed: %s\n",
                sub_rowalign_last_error());
        return 1;
    }
    if (sub_seetree_particle_count(pf) != 256) {
        fprintf(stderr, "smoke_c_ffi: unexpected particle count %zu\n",
                sub_seetree_particle_count(pf));
        sub_seetree_free(pf);
        return 1;
    }

    memset(&est, 0, sizeof(est));
    for (step = 0; step < 8; ++step) {
        SubOdomStep odom;
        SubLocalTrunkObs obs[4];
        size_t obs_count = 0;

        true_x += 0.5;
        memset(&odom, 0, sizeof(odom));
        odom.ds_m = 0.5;
        odom.dtheta_rad = 0.0;
        odom.dlat_m = 0.0;
        odom.in_headland = 0u;

        st = sub_seetree_predict(pf, odom);
        if (st != SUB_ROWALIGN_OK) {
            fprintf(stderr, "smoke_c_ffi: predict failed (%d)\n", (int)st);
            sub_seetree_free(pf);
            return 1;
        }

        for (i = 0; i < 20 && obs_count < 4; ++i) {
            double dx = slots[i].x_m - true_x;
            double dy = slots[i].y_m - true_y;
            if (fabs(dx) < 2.2) {
                obs[obs_count].x_m = dx;
                obs[obs_count].y_m = dy;
                obs[obs_count].caliper_m = slots[i].prior_caliper_m;
                obs[obs_count].confidence = 0.95f;
                obs_count++;
            }
        }

        st = sub_seetree_update(pf, obs, obs_count, &est);
        if (st != SUB_ROWALIGN_OK) {
            fprintf(stderr, "smoke_c_ffi: update failed (%d)\n", (int)st);
            sub_seetree_free(pf);
            return 1;
        }
    }

    st = sub_seetree_estimate(pf, &est);
    sub_seetree_free(pf);
    if (st != SUB_ROWALIGN_OK) {
        fprintf(stderr, "smoke_c_ffi: estimate failed (%d)\n", (int)st);
        return 1;
    }

    if (fabs(est.pose.x_m - true_x) > 0.35 || fabs(est.pose.y_m - true_y) > 0.35) {
        fprintf(stderr, "smoke_c_ffi: seetree error too large est=(%.3f, %.3f) true=(%.3f, %.3f)\n",
                est.pose.x_m, est.pose.y_m, true_x, true_y);
        return 1;
    }

    printf("seetree pose=(%.3f, %.3f, %.3f) n_eff=%.1f\n",
           est.pose.x_m, est.pose.y_m, est.pose.theta_rad, est.n_eff);
    return 0;
}

int main(void) {
    if (test_version_and_errors() != 0) {
        return 1;
    }
    if (test_align_row() != 0) {
        return 1;
    }
    if (test_seetree_filter() != 0) {
        return 1;
    }
    printf("smoke_c_ffi: PASS\n");
    return 0;
}
