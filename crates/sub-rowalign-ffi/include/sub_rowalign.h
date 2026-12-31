/*
 * SubRowAlign C99 FFI header
 * Copyright (c) 2026 Sub-Net e.U. and SubRowAlign contributors
 * SPDX-License-Identifier: LicenseRef-MITNC-1.1
 */

#ifndef SUB_ROWALIGN_H
#define SUB_ROWALIGN_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define SUB_ROWALIGN_VERSION_MAJOR 0
#define SUB_ROWALIGN_VERSION_MINOR 1
#define SUB_ROWALIGN_VERSION_PATCH 2
#define SUB_ROWALIGN_VERSION_STRING "0.1.2"

/* PlantingSlot attribute bitmask flags. */
#define SUB_ROWALIGN_FLAG_EXPECTED_EMPTY ((uint8_t)1u)
#define SUB_ROWALIGN_FLAG_KNOWN_REPLANT  ((uint8_t)2u)

/* Assignment classification status values (SubAssignment.status). */
#define SUB_ROWALIGN_MATCH_MATCHED           ((uint8_t)0u)
#define SUB_ROWALIGN_MATCH_AMBIGUOUS         ((uint8_t)1u)
#define SUB_ROWALIGN_MATCH_SUSPECTED_REPLANT ((uint8_t)2u)

/* Status codes returned by fallible SubRowAlign C API functions. */
typedef enum SubStatus {
    SUB_ROWALIGN_OK = 0,
    SUB_ROWALIGN_ERR_NULL_POINTER = -1,
    SUB_ROWALIGN_ERR_INVALID_ARG = -2,
    SUB_ROWALIGN_ERR_INSUFFICIENT_SLOTS = -3,
    SUB_ROWALIGN_ERR_NON_FINITE_INPUT = -4,
    SUB_ROWALIGN_ERR_DEGENERATE_GEOMETRY = -5,
    SUB_ROWALIGN_ERR_INVALID_CONFIG = -6,
    SUB_ROWALIGN_ERR_INVALID_SLOT_ORDER = -7,
    SUB_ROWALIGN_ERR_PANIC = -8
} SubStatus;

/*
 * Surveyed planting slot in a local right-handed metric ENU frame.
 * Callers should zero-initialize `_reserved` bytes for forward compatibility;
 * the library safely ignores them on input.
 */
typedef struct SubPlantingSlot {
    uint64_t slot_id;
    uint32_t row_id;
    uint32_t slot_index;
    double   x_m;
    double   y_m;
    float    prior_caliper_m; /* NaN or <= 0.0f if unknown */
    uint8_t  flags;           /* SUB_ROWALIGN_FLAG_* bitmask */
    uint8_t  _reserved[3];    /* zero-init recommended; safely ignored on input */
} SubPlantingSlot;

/* Detected stem / trunk landmark in the same local metric ENU frame. */
typedef struct SubTrunkDetection {
    uint64_t detection_id;
    double   x_m;
    double   y_m;
    float    caliper_m;       /* NaN or <= 0.0f if unavailable */
    float    confidence;      /* 0.0f..=1.0f */
} SubTrunkDetection;

/* Configuration for batch row registration. Obtain defaults via sub_rowalign_default_config(). */
typedef struct SubAlignConfig {
    double   nominal_spacing_m;
    double   max_shift_m;
    double   max_heading_skew_rad;
    double   ransac_inlier_tol_m;
    double   max_cross_track_m;
    double   graph_max_edge_m;
    double   graph_edge_tol_m;
    double   max_match_m;
    double   gap_slot_cost;
    double   expected_empty_gap_cost;
    double   spurious_det_cost;
    double   weight_along;
    double   weight_cross;
    double   weight_graph;
    double   weight_caliper;
    double   caliper_sigma_m;
    double   ambiguity_margin_m;
    uint64_t seed;
    uint32_t ransac_iterations;
    uint32_t graph_knn;
    float    replant_drop_ratio;
    uint8_t  enable_se2_ransac; /* non-zero = enabled */
    uint8_t  _reserved[3];      /* zero-init recommended; safely ignored on input, zeroed by default_config() */
} SubAlignConfig;

/* Single detection-to-slot assignment with residuals and confidence metrics. */
typedef struct SubAssignment {
    uint64_t detection_id;
    uint64_t slot_id;
    float    cross_track_m;
    float    along_track_m;
    float    margin_to_next_m;
    float    row_shift_residual_m;
    float    graph_score;
    uint8_t  status;          /* SUB_ROWALIGN_MATCH_* */
    uint8_t  _reserved[3];    /* zero-initialized on output */
} SubAssignment;

/*
 * Batch row alignment output.
 * Heap-allocated arrays inside this struct must be released exactly once
 * with sub_rowalign_result_free().
 */
typedef struct SubRowAlignResult {
    SubAssignment *assignments;
    size_t         assignments_len;
    uint64_t      *missing_slot_ids;
    size_t         missing_slot_ids_len;
    uint64_t      *unmatched_detection_ids;
    size_t         unmatched_detection_ids_len;
    float          row_shift_m;
    float          row_heading_residual_rad;
    float          inlier_ratio;
    uint32_t       _reserved; /* zero-initialized on output */
} SubRowAlignResult;

/* Planar pose in the local right-handed metric ENU frame. */
typedef struct SubPose2D {
    double x_m;
    double y_m;
    double theta_rad;
} SubPose2D;

/* Planar pose standard deviations in the local ENU frame. */
typedef struct SubPoseStd {
    double x_m;
    double y_m;
    double theta_rad;
} SubPoseStd;

/*
 * Incremental odometry step for SeeTree particle filter prediction.
 * Callers should zero-initialize `_reserved` bytes for forward compatibility;
 * the library safely ignores them on input.
 */
typedef struct SubOdomStep {
    double  ds_m;
    double  dtheta_rad;
    double  dlat_m;
    uint8_t in_headland; /* non-zero while executing an out-of-row headland turn */
    uint8_t _reserved[7]; /* zero-init recommended; safely ignored on input */
} SubOdomStep;

/* Trunk observation in the robot frame (+x forward, +y left). */
typedef struct SubLocalTrunkObs {
    double x_m;
    double y_m;
    float  caliper_m;    /* NaN or <= 0.0f if unavailable */
    float  confidence;   /* 0.0f..=1.0f */
} SubLocalTrunkObs;

/* Posterior pose estimate emitted by the SeeTree particle filter. */
typedef struct SubPoseEstimate {
    SubPose2D  pose;
    SubPoseStd std;
    double     n_eff;
    uint32_t   matched_row_id;
    uint8_t    has_matched_row_id; /* non-zero if matched_row_id is valid */
    uint8_t    in_headland;        /* non-zero if currently in headland */
    uint8_t    _reserved[2];       /* zero-initialized on output */
} SubPoseEstimate;

/* Configuration for SeeTree particle filter. Obtain defaults via sub_seetree_default_config(). */
typedef struct SubSeeTreeConfig {
    double sigma_s_m;
    double sigma_lat_m;
    double sigma_theta_rad;
    double sigma_pos_m;
    double sigma_width_m;
    double max_obs_dist_m;
    double outlier_nll_floor;
    double resample_ratio;
    double grid_cell_m;
    double headland_noise_scale;
} SubSeeTreeConfig;

/*
 * Opaque SeeTree online particle filter handle.
 *
 * Thread safety: a single SubSeeTreeFilter handle is NOT thread-safe for
 * concurrent mutation; serialize calls on the same handle. Release handles
 * with sub_seetree_free().
 */
typedef struct SubSeeTreeFilter SubSeeTreeFilter;

/* Return static NUL-terminated library version string (e.g. "0.1.1"). */
const char *sub_rowalign_version(void);

/*
 * Return thread-local NUL-terminated error message from the last failed call
 * on this thread, or "" if the most recent fallible call succeeded.
 * Preserved by sub_rowalign_version(), sub_rowalign_result_free(), and sub_seetree_free().
 */
const char *sub_rowalign_last_error(void);

/* Return default batch row registration configuration. */
SubAlignConfig sub_rowalign_default_config(void);

/*
 * Align detected trunk landmarks against surveyed planting slots along one row.
 *
 * Preconditions:
 * - `slots` must be non-NULL and readable for `slots_len` elements.
 * - `detections` may be NULL only when `detections_len == 0`.
 * - `cfg` may be NULL to use sub_rowalign_default_config().
 * - `out_result` must be non-NULL and writable.
 *
 * On SUB_ROWALIGN_OK, release `*out_result` with sub_rowalign_result_free().
 */
SubStatus sub_rowalign_align_row(
    const SubPlantingSlot *slots,
    size_t slots_len,
    const SubTrunkDetection *detections,
    size_t detections_len,
    const SubAlignConfig *cfg,
    SubRowAlignResult *out_result
);

/*
 * Release heap buffers owned by `*result` and zero its pointers/lengths.
 * Passing NULL is a safe no-op. Preserves sub_rowalign_last_error().
 */
void sub_rowalign_result_free(SubRowAlignResult *result);

/* Return default SeeTree particle filter configuration. */
SubSeeTreeConfig sub_seetree_default_config(void);

/*
 * Create a new SeeTree online trunk-width particle filter with default config.
 * Returns NULL on error (inspect sub_rowalign_last_error()).
 * Release with sub_seetree_free().
 */
SubSeeTreeFilter *sub_seetree_new(
    const SubPlantingSlot *slots,
    size_t slots_len,
    SubPose2D init_pose,
    SubPoseStd init_std,
    size_t num_particles,
    uint64_t seed
);

/*
 * Create a new SeeTree online trunk-width particle filter with custom config.
 * If `cfg` is NULL, uses sub_seetree_default_config().
 * Returns NULL on error (inspect sub_rowalign_last_error()).
 */
SubSeeTreeFilter *sub_seetree_new_with_config(
    const SubPlantingSlot *slots,
    size_t slots_len,
    SubPose2D init_pose,
    SubPoseStd init_std,
    size_t num_particles,
    uint64_t seed,
    const SubSeeTreeConfig *cfg
);

/* Propagate particles forward by one odometry step. */
SubStatus sub_seetree_predict(SubSeeTreeFilter *filter, SubOdomStep odom);

/*
 * Update particle weights from robot-frame trunk observations and write the
 * posterior pose estimate to `*out_estimate`.
 * `obs` may be NULL only when `obs_len == 0`.
 */
SubStatus sub_seetree_update(
    SubSeeTreeFilter *filter,
    const SubLocalTrunkObs *obs,
    size_t obs_len,
    SubPoseEstimate *out_estimate
);

/* Query the current posterior pose estimate without mutating the filter. */
SubStatus sub_seetree_estimate(
    const SubSeeTreeFilter *filter,
    SubPoseEstimate *out_estimate
);

/* Return the number of particles in `filter`, or 0 if `filter` is NULL. */
size_t sub_seetree_particle_count(const SubSeeTreeFilter *filter);

/*
 * Free a SeeTree filter handle returned by sub_seetree_new*().
 * Passing NULL is a safe no-op. Preserves sub_rowalign_last_error().
 */
void sub_seetree_free(SubSeeTreeFilter *filter);

#ifdef __cplusplus
}
#endif

#endif /* SUB_ROWALIGN_H */
