//! `sub-rowalign-core`: `#![no_std]` + `alloc` geometric registration engine for gap-tolerant
//! planting-row slot alignment and trunk-width-augmented particle-filter localization.
//!
//! Pipeline stages:
//! 1. **Stage 1 (`ransac`):** 1D along-track RANSAC + 2D SE(2) Kabsch closed-form RANSAC with
//!    trimmed least-squares refinement.
//! 2. **Stage 2 (`graph`):** Tree-SLAM cascade-graph k-NN neighborhood association
//!    (`arxiv:2507.12093`).
//! 3. **Stage 3 (`dtw`):** Gap-penalized monotonic 1-to-1 DP alignment with forward-backward
//!    ambiguity margins, missing-slot detection, and replant classification.
//! 4. **Stage 4 (`seetree`):** Online trunk-width particle filter (`arxiv:2504.10764`).

#![no_std]
#![forbid(unsafe_code)]

extern crate alloc;

pub mod dtw;
pub mod frame;
pub mod graph;
pub mod ransac;
pub mod seetree;
pub mod types;

use alloc::vec::Vec;

pub use crate::frame::{RowCoord, RowFrame};
pub use crate::seetree::SeeTreeFilter;
pub use crate::types::{
    AlignConfig, AlignError, Assignment, LocalTrunkObs, MatchStatus, OdomStep, Particle,
    PlantingSlot, Pose2D, PoseEstimate, PoseStd, RowAlignResult, SeeTreeConfig, TrunkDetection,
    FLAG_EXPECTED_EMPTY, FLAG_KNOWN_REPLANT,
};

/// Validates `AlignConfig` parameters and rejects non-finite or out-of-range values.
fn validate_config(cfg: &AlignConfig) -> Result<(), AlignError> {
    let finite_checks = [
        cfg.nominal_spacing_m,
        cfg.max_shift_m,
        cfg.max_heading_skew_rad,
        cfg.ransac_inlier_tol_m,
        cfg.max_cross_track_m,
        cfg.graph_max_edge_m,
        cfg.graph_edge_tol_m,
        cfg.max_match_m,
        cfg.gap_slot_cost,
        cfg.expected_empty_gap_cost,
        cfg.spurious_det_cost,
        cfg.weight_along,
        cfg.weight_cross,
        cfg.weight_graph,
        cfg.weight_caliper,
        cfg.caliper_sigma_m,
        cfg.ambiguity_margin_m,
    ];
    for &v in &finite_checks {
        if !v.is_finite() {
            return Err(AlignError::NonFiniteInput);
        }
    }
    if !cfg.replant_drop_ratio.is_finite() {
        return Err(AlignError::NonFiniteInput);
    }

    if cfg.max_shift_m < 0.0
        || cfg.max_heading_skew_rad < 0.0
        || cfg.max_cross_track_m <= 0.0
        || cfg.graph_knn == 0
        || cfg.graph_max_edge_m <= 0.0
        || cfg.graph_edge_tol_m <= 0.0
        || cfg.gap_slot_cost < 0.0
        || cfg.expected_empty_gap_cost < 0.0
        || cfg.spurious_det_cost < 0.0
        || cfg.weight_along < 0.0
        || cfg.weight_cross < 0.0
        || cfg.weight_graph < 0.0
        || cfg.weight_caliper < 0.0
        || cfg.caliper_sigma_m <= 0.0
        || cfg.ambiguity_margin_m < 0.0
        || !(0.0..=1.0).contains(&cfg.replant_drop_ratio)
    {
        return Err(AlignError::InvalidConfig);
    }

    Ok(())
}

/// Aligns detected trunk landmarks against a surveyed planting row.
///
/// Runs Stage 1 (1D/2D SE(2) RANSAC), Stage 2 (cascade-graph k-NN neighborhood scoring), and
/// Stage 3 (gap-penalized monotonic 1-to-1 DP alignment) in a deterministic local metric ENU
/// row frame.
pub fn align_row(
    slots: &[PlantingSlot],
    detections: &[TrunkDetection],
    cfg: &AlignConfig,
) -> Result<RowAlignResult, AlignError> {
    validate_config(cfg)?;
    let frame = RowFrame::from_slots(slots)?;

    let spacing_m = if cfg.nominal_spacing_m > 0.0 {
        cfg.nominal_spacing_m
    } else {
        frame.median_spacing_m()
    };

    // Validate detections and project onto raw row frame.
    let mut raw_coords = Vec::with_capacity(detections.len());
    for det in detections {
        if !det.x_m.is_finite()
            || !det.y_m.is_finite()
            || det.caliper_m.is_infinite()
            || !det.confidence.is_finite()
        {
            return Err(AlignError::NonFiniteInput);
        }
        raw_coords.push(frame.project_unchecked(det.x_m, det.y_m));
    }

    // Stage 1: Global 1D / 2D SE(2) RANSAC registration.
    let stage1 = ransac::estimate_row_transform(&frame, detections, &raw_coords, cfg, spacing_m);

    // Apply Stage 1 transform and partition detections into in-corridor vs out-of-corridor.
    let mut aligned_dets: Vec<graph::AlignedDetection> = Vec::with_capacity(detections.len());
    let mut out_of_corridor_ids: Vec<u64> = Vec::new();

    for (det, rc) in detections.iter().zip(raw_coords.iter()) {
        let (s_m, n_m) = if stage1.use_se2 {
            let (ax, ay) = stage1.se2.apply(det.x_m, det.y_m);
            let proj = frame.project_unchecked(ax, ay);
            (proj.along_track_m, proj.cross_track_m)
        } else {
            (rc.along_track_m + stage1.row_shift_m, rc.cross_track_m)
        };

        if frame::abs_f64(n_m) <= cfg.max_cross_track_m {
            aligned_dets.push(graph::AlignedDetection {
                det: *det,
                s_m,
                n_m,
            });
        } else {
            out_of_corridor_ids.push(det.detection_id);
        }
    }

    // Sort in-corridor detections monotonically by aligned along-track coordinate.
    aligned_dets.sort_by(|a, b| {
        a.s_m
            .total_cmp(&b.s_m)
            .then_with(|| a.det.detection_id.cmp(&b.det.detection_id))
    });

    // Stage 2: Build k-NN spatial neighborhood graph.
    let nb_graph = graph::NeighborhoodGraph::build(&aligned_dets, cfg);

    // Stage 3: Gap-penalized monotonic 1-to-1 DP alignment.
    let mut dtw_out = dtw::align_sequence(&frame, &aligned_dets, &nb_graph, cfg, spacing_m);
    dtw_out.unmatched_detection_ids.extend(out_of_corridor_ids);

    Ok(RowAlignResult {
        assignments: dtw_out.assignments,
        missing_slot_ids: dtw_out.missing_slot_ids,
        unmatched_detection_ids: dtw_out.unmatched_detection_ids,
        row_shift_m: stage1.row_shift_m as f32,
        row_heading_residual_rad: stage1.heading_residual_rad as f32,
        inlier_ratio: stage1.inlier_ratio as f32,
    })
}
