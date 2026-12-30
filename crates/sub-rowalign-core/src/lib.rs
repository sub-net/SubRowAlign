//! `sub-rowalign-core`: `#![no_std]` + `alloc` geometric registration engine for gap-tolerant
//! planting-row slot alignment and trunk-width-augmented particle-filter localization.
//!
//! Pipeline stages:
//! 1. **Stage 1 (`ransac`):** 1D Hough shift voting + 2D SE(2) line-slope / Kabsch closed-form
//!    RANSAC with trimmed least-squares refinement.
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
pub(crate) mod math;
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

/// Reusable scratch workspace for zero-allocation-churn batch row registration via
/// [`align_row_with_scratch`].
#[derive(Clone, Debug, Default)]
pub struct RowAlignWorkspace {
    frame: RowFrame,
    seg_lens: Vec<f64>,
    id_scratch: Vec<u64>,
    raw_coords: Vec<RowCoord>,
    aligned_dets: Vec<graph::AlignedDetection>,
    out_of_corridor_ids: Vec<u64>,
    ransac_scratch: ransac::RansacScratch,
    graph: graph::NeighborhoodGraph,
    dtw_scratch: dtw::DtwScratch,
}

impl RowAlignWorkspace {
    /// Creates an empty reusable workspace that grows lazily on first use.
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates a reusable workspace pre-sized for rows of up to `slots_cap` slots and
    /// `detections_cap` detections.
    pub fn with_capacity(slots_cap: usize, detections_cap: usize) -> Self {
        Self {
            frame: RowFrame::default(),
            seg_lens: Vec::with_capacity(slots_cap),
            id_scratch: Vec::new(),
            raw_coords: Vec::with_capacity(detections_cap),
            aligned_dets: Vec::with_capacity(detections_cap),
            out_of_corridor_ids: Vec::new(),
            ransac_scratch: ransac::RansacScratch::with_capacity(detections_cap),
            graph: graph::NeighborhoodGraph::default(),
            dtw_scratch: dtw::DtwScratch::with_capacity(slots_cap, detections_cap),
        }
    }
}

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
/// Runs Stage 1 (1D/2D SE(2) Hough/RANSAC), Stage 2 (cascade-graph k-NN neighborhood scoring), and
/// Stage 3 (gap-penalized monotonic 1-to-1 DP alignment) in a deterministic local metric ENU
/// row frame.
pub fn align_row(
    slots: &[PlantingSlot],
    detections: &[TrunkDetection],
    cfg: &AlignConfig,
) -> Result<RowAlignResult, AlignError> {
    let mut ws = RowAlignWorkspace::with_capacity(slots.len(), detections.len());
    align_row_with_scratch(slots, detections, cfg, &mut ws)
}

/// Aligns detected trunk landmarks against a surveyed planting row, reusing all intermediate
/// scratch buffers inside `ws` to eliminate per-row heap churn across multi-row batches.
///
/// Produces bit-identical output to [`align_row`].
pub fn align_row_with_scratch(
    slots: &[PlantingSlot],
    detections: &[TrunkDetection],
    cfg: &AlignConfig,
    ws: &mut RowAlignWorkspace,
) -> Result<RowAlignResult, AlignError> {
    validate_config(cfg)?;
    let need_median = cfg.nominal_spacing_m <= 0.0;
    ws.frame
        .rebuild_from_slots(slots, need_median, &mut ws.seg_lens, &mut ws.id_scratch)?;

    let spacing_m = if cfg.nominal_spacing_m > 0.0 {
        cfg.nominal_spacing_m
    } else {
        ws.frame.median_spacing_m()
    };

    // Validate detections and project onto raw row frame using O(1) hinted projection.
    ws.raw_coords.clear();
    ws.raw_coords.reserve(detections.len());
    let mut hint = 0usize;
    for det in detections {
        if !det.x_m.is_finite()
            || !det.y_m.is_finite()
            || det.caliper_m.is_infinite()
            || !det.confidence.is_finite()
        {
            return Err(AlignError::NonFiniteInput);
        }
        ws.raw_coords
            .push(ws.frame.project_unchecked_hinted(det.x_m, det.y_m, &mut hint));
    }

    // Stage 1: Global 1D / 2D SE(2) Hough/RANSAC registration.
    let stage1 = ransac::estimate_row_transform_with_scratch(
        &ws.frame,
        detections,
        &ws.raw_coords,
        cfg,
        spacing_m,
        &mut ws.ransac_scratch,
    );

    // Apply Stage 1 transform and partition detections into in-corridor vs out-of-corridor.
    ws.aligned_dets.clear();
    ws.aligned_dets.reserve(detections.len());
    ws.out_of_corridor_ids.clear();

    if stage1.use_se2 {
        let mut proj_hint = 0usize;
        if ws.frame.is_chord_monotonic() && ws.frame.max_chord_dev_m() <= 0.15 {
            // Fast affine pre-reject of clearly out-of-corridor detections before polyline projection.
            let (ax0, ay0, tx0, ty0) = ws.frame.chord_basis();
            let a_ux = stage1.se2.cos_t * tx0 + stage1.se2.sin_t * ty0;
            let a_uy = -stage1.se2.sin_t * tx0 + stage1.se2.cos_t * ty0;
            let b_n = -(stage1.se2.tx_m - ax0) * ty0 + (stage1.se2.ty_m - ay0) * tx0;
            let n_pre_gate = cfg.max_cross_track_m + 0.20;

            for det in detections {
                let n_approx = -a_uy * det.x_m + a_ux * det.y_m + b_n;
                if frame::abs_f64(n_approx) > n_pre_gate {
                    ws.out_of_corridor_ids.push(det.detection_id);
                    continue;
                }
                let (ax, ay) = stage1.se2.apply(det.x_m, det.y_m);
                let proj = ws.frame.project_unchecked_hinted(ax, ay, &mut proj_hint);
                if frame::abs_f64(proj.cross_track_m) <= cfg.max_cross_track_m {
                    ws.aligned_dets.push(graph::AlignedDetection {
                        det: *det,
                        s_m: proj.along_track_m,
                        n_m: proj.cross_track_m,
                    });
                } else {
                    ws.out_of_corridor_ids.push(det.detection_id);
                }
            }
        } else {
            for det in detections {
                let (ax, ay) = stage1.se2.apply(det.x_m, det.y_m);
                let proj = ws.frame.project_unchecked_hinted(ax, ay, &mut proj_hint);
                if frame::abs_f64(proj.cross_track_m) <= cfg.max_cross_track_m {
                    ws.aligned_dets.push(graph::AlignedDetection {
                        det: *det,
                        s_m: proj.along_track_m,
                        n_m: proj.cross_track_m,
                    });
                } else {
                    ws.out_of_corridor_ids.push(det.detection_id);
                }
            }
        }
    } else {
        for (det, rc) in detections.iter().zip(ws.raw_coords.iter()) {
            let s_m = rc.along_track_m + stage1.row_shift_m;
            let n_m = rc.cross_track_m;
            if frame::abs_f64(n_m) <= cfg.max_cross_track_m {
                ws.aligned_dets.push(graph::AlignedDetection {
                    det: *det,
                    s_m,
                    n_m,
                });
            } else {
                ws.out_of_corridor_ids.push(det.detection_id);
            }
        }
    }

    // Sort in-corridor detections monotonically by aligned along-track coordinate (skip if already sorted).
    let mut dets_sorted = true;
    for w in ws.aligned_dets.windows(2) {
        if w[1].s_m < w[0].s_m
            || (w[1].s_m == w[0].s_m && w[1].det.detection_id < w[0].det.detection_id)
        {
            dets_sorted = false;
            break;
        }
    }
    if !dets_sorted {
        ws.aligned_dets.sort_by(|a, b| {
            a.s_m
                .total_cmp(&b.s_m)
                .then_with(|| a.det.detection_id.cmp(&b.det.detection_id))
        });
    }

    // Stage 2: Build k-NN spatial neighborhood graph.
    ws.graph.rebuild(&ws.aligned_dets, cfg);

    // Stage 3: Gap-penalized monotonic 1-to-1 DP alignment.
    let mut dtw_out = dtw::align_sequence_with_scratch(
        &ws.frame,
        &ws.aligned_dets,
        &ws.graph,
        cfg,
        spacing_m,
        &mut ws.dtw_scratch,
    );
    dtw_out
        .unmatched_detection_ids
        .extend_from_slice(&ws.out_of_corridor_ids);

    Ok(RowAlignResult {
        assignments: dtw_out.assignments,
        missing_slot_ids: dtw_out.missing_slot_ids,
        unmatched_detection_ids: dtw_out.unmatched_detection_ids,
        row_shift_m: stage1.row_shift_m as f32,
        row_heading_residual_rad: stage1.heading_residual_rad as f32,
        inlier_ratio: stage1.inlier_ratio as f32,
    })
}
