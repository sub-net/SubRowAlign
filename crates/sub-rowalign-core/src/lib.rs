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
#![cfg_attr(not(feature = "simd"), forbid(unsafe_code))]

extern crate alloc;
#[cfg(feature = "std")]
extern crate std;

pub mod dtw;
pub mod frame;
pub mod graph;
pub(crate) mod math;
pub mod ransac;
pub mod seetree;
#[cfg(feature = "simd")]
pub(crate) mod simd;
pub mod types;

use alloc::vec::Vec;

pub use crate::frame::{RowCoord, RowFrame};
pub use crate::seetree::SeeTreeFilter;
pub use crate::types::{
    AlignConfig, AlignError, Assignment, LocalTrunkObs, MatchStatus, OdomStep, Particle,
    PlantingSlot, Pose2D, PoseEstimate, PoseStd, RowAlignResult, SeeTreeConfig, TrunkDetection,
    FLAG_EXPECTED_EMPTY, FLAG_KNOWN_REPLANT,
};

/// Returns the active SIMD backend selected for this process/target.
///
/// Possible return values:
/// - `"avx2+fma"` (`x86_64` with AVX2 + FMA and the `simd` feature enabled)
/// - `"sse4.1"` (`x86_64` with SSE4.1 and the `simd` feature enabled)
/// - `"neon"` (`aarch64` with NEON and the `simd` feature enabled)
/// - `"wasm-simd128"` (`wasm32` compiled with `+simd128` and the `simd` feature enabled)
/// - `"scalar"` (when `simd` is disabled or no supported SIMD ISA is available)
#[inline]
pub fn active_simd_backend() -> &'static str {
    #[cfg(feature = "simd")]
    {
        simd::active_backend_name()
    }
    #[cfg(not(feature = "simd"))]
    {
        "scalar"
    }
}

/// Per-stage wall-clock timing breakdown (in nanoseconds) returned by [`align_row_profiled`].
#[cfg(feature = "std")]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RowAlignBreakdown {
    pub frame_ns: u64,
    pub project_ns: u64,
    pub ransac_ns: u64,
    pub transform_ns: u64,
    pub graph_ns: u64,
    pub dtw_ns: u64,
}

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

/// Applies Stage 1 transform and partitions detections into sorted in-corridor vs out-of-corridor.
fn apply_stage1_transform(
    detections: &[TrunkDetection],
    stage1: &ransac::Stage1Estimate,
    cfg: &AlignConfig,
    ws: &mut RowAlignWorkspace,
) {
    ws.aligned_dets.clear();
    ws.aligned_dets.reserve(detections.len());
    ws.out_of_corridor_ids.clear();

    if stage1.use_se2 {
        if ws.frame.is_straight() {
            let (ax0, ay0, tx0, ty0) = ws.frame.chord_basis();
            let a_ux = stage1.se2.cos_t * tx0 + stage1.se2.sin_t * ty0;
            let a_uy = -stage1.se2.sin_t * tx0 + stage1.se2.cos_t * ty0;
            let b_u = (stage1.se2.tx_m - ax0) * tx0 + (stage1.se2.ty_m - ay0) * ty0;
            let b_n = -(stage1.se2.tx_m - ax0) * ty0 + (stage1.se2.ty_m - ay0) * tx0;

            for det in detections {
                let n_m = -a_uy * det.x_m + a_ux * det.y_m + b_n;
                if frame::abs_f64(n_m) <= cfg.max_cross_track_m {
                    let s_m = a_ux * det.x_m + a_uy * det.y_m + b_u;
                    ws.aligned_dets.push(graph::AlignedDetection {
                        det: *det,
                        s_m,
                        n_m,
                    });
                } else {
                    ws.out_of_corridor_ids.push(det.detection_id);
                }
            }
        } else if ws.frame.is_chord_monotonic() && ws.frame.max_chord_dev_m() <= 0.15 {
            let mut proj_hint = 0usize;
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
            let mut proj_hint = 0usize;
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

    // Sort in-corridor detections monotonically by aligned along-track coordinate (skip if sorted).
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

    // Validate detections and project onto raw row frame.
    ws.frame
        .project_detections_batch(detections, &mut ws.raw_coords)?;

    // Stage 1: Global 1D / 2D SE(2) Hough/RANSAC registration.
    let stage1 = ransac::estimate_row_transform_with_scratch(
        &ws.frame,
        detections,
        &ws.raw_coords,
        cfg,
        spacing_m,
        &mut ws.ransac_scratch,
    );

    // Apply Stage 1 transform and partition into sorted in-corridor vs out-of-corridor.
    apply_stage1_transform(detections, &stage1, cfg, ws);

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

/// Aligns a single row like [`align_row_with_scratch`] and returns a per-stage timing breakdown.
#[cfg(feature = "std")]
pub fn align_row_profiled(
    slots: &[PlantingSlot],
    detections: &[TrunkDetection],
    cfg: &AlignConfig,
    ws: &mut RowAlignWorkspace,
) -> Result<(RowAlignResult, RowAlignBreakdown), AlignError> {
    use std::time::Instant;

    validate_config(cfg)?;
    let t0 = Instant::now();
    let need_median = cfg.nominal_spacing_m <= 0.0;
    ws.frame
        .rebuild_from_slots(slots, need_median, &mut ws.seg_lens, &mut ws.id_scratch)?;
    let t1 = Instant::now();

    let spacing_m = if cfg.nominal_spacing_m > 0.0 {
        cfg.nominal_spacing_m
    } else {
        ws.frame.median_spacing_m()
    };

    ws.frame
        .project_detections_batch(detections, &mut ws.raw_coords)?;
    let t2 = Instant::now();

    let stage1 = ransac::estimate_row_transform_with_scratch(
        &ws.frame,
        detections,
        &ws.raw_coords,
        cfg,
        spacing_m,
        &mut ws.ransac_scratch,
    );
    let t3 = Instant::now();

    apply_stage1_transform(detections, &stage1, cfg, ws);
    let t4 = Instant::now();

    ws.graph.rebuild(&ws.aligned_dets, cfg);
    let t5 = Instant::now();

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
    let t6 = Instant::now();

    let result = RowAlignResult {
        assignments: dtw_out.assignments,
        missing_slot_ids: dtw_out.missing_slot_ids,
        unmatched_detection_ids: dtw_out.unmatched_detection_ids,
        row_shift_m: stage1.row_shift_m as f32,
        row_heading_residual_rad: stage1.heading_residual_rad as f32,
        inlier_ratio: stage1.inlier_ratio as f32,
    };
    let breakdown = RowAlignBreakdown {
        frame_ns: t1.duration_since(t0).as_nanos() as u64,
        project_ns: t2.duration_since(t1).as_nanos() as u64,
        ransac_ns: t3.duration_since(t2).as_nanos() as u64,
        transform_ns: t4.duration_since(t3).as_nanos() as u64,
        graph_ns: t5.duration_since(t4).as_nanos() as u64,
        dtw_ns: t6.duration_since(t5).as_nanos() as u64,
    };
    Ok((result, breakdown))
}

/// Aligns a batch of independent planting rows in parallel using zero-dependency
/// `std::thread::scope` and one reusable [`RowAlignWorkspace`] per worker thread.
///
/// Pass `threads == 0` to auto-detect via `std::thread::available_parallelism()`.
/// Output order matches `rows` deterministically and is bit-identical to sequential
/// [`align_row`] calls.
#[cfg(feature = "std")]
pub fn align_rows_parallel(
    rows: &[(&[PlantingSlot], &[TrunkDetection])],
    cfg: &AlignConfig,
    threads: usize,
) -> Result<Vec<RowAlignResult>, AlignError> {
    use core::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    validate_config(cfg)?;
    if rows.is_empty() {
        return Ok(Vec::new());
    }

    let available = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    let num_threads = if threads == 0 {
        available.min(rows.len().div_ceil(10)).clamp(1, 12)
    } else {
        threads.clamp(1, rows.len())
    };

    let mut max_slots = 0usize;
    let mut max_dets = 0usize;
    for &(slots, dets) in rows {
        if slots.len() > max_slots {
            max_slots = slots.len();
        }
        if dets.len() > max_dets {
            max_dets = dets.len();
        }
    }

    if num_threads == 1 {
        let mut ws = RowAlignWorkspace::with_capacity(max_slots, max_dets);
        let mut out = Vec::with_capacity(rows.len());
        for &(slots, dets) in rows {
            out.push(align_row_with_scratch(slots, dets, cfg, &mut ws)?);
        }
        return Ok(out);
    }

    let next_idx = AtomicUsize::new(0);
    let has_error = AtomicBool::new(false);
    let per_worker_cap = rows.len().div_ceil(num_threads) + 2;

    let per_thread: Vec<Vec<(usize, Result<RowAlignResult, AlignError>)>> =
        std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(num_threads - 1);
            for _ in 1..num_threads {
                let next_ref = &next_idx;
                let err_ref = &has_error;
                handles.push(s.spawn(move || {
                    let mut ws = RowAlignWorkspace::with_capacity(max_slots, max_dets);
                    let mut local = Vec::with_capacity(per_worker_cap);
                    loop {
                        if err_ref.load(Ordering::Relaxed) {
                            break;
                        }
                        let idx = next_ref.fetch_add(1, Ordering::Relaxed);
                        if idx >= rows.len() {
                            break;
                        }
                        let (slots, dets) = rows[idx];
                        let res = align_row_with_scratch(slots, dets, cfg, &mut ws);
                        if res.is_err() {
                            err_ref.store(true, Ordering::Relaxed);
                        }
                        local.push((idx, res));
                    }
                    local
                }));
            }

            // Execute worker 0 directly on the calling thread to eliminate 1 spawn + wakeup latency.
            let mut ws0 = RowAlignWorkspace::with_capacity(max_slots, max_dets);
            let mut local0 = Vec::with_capacity(per_worker_cap);
            loop {
                if has_error.load(Ordering::Relaxed) {
                    break;
                }
                let idx = next_idx.fetch_add(1, Ordering::Relaxed);
                if idx >= rows.len() {
                    break;
                }
                let (slots, dets) = rows[idx];
                let res = align_row_with_scratch(slots, dets, cfg, &mut ws0);
                if res.is_err() {
                    has_error.store(true, Ordering::Relaxed);
                }
                local0.push((idx, res));
            }

            let mut collected = Vec::with_capacity(num_threads);
            collected.push(local0);
            for h in handles {
                collected.push(h.join().expect("align_rows_parallel worker panicked"));
            }
            collected
        });

    let mut ordered: Vec<Option<RowAlignResult>> = (0..rows.len()).map(|_| None).collect();
    let mut first_err: Option<(usize, AlignError)> = None;

    for batch in per_thread {
        for (idx, res) in batch {
            match res {
                Ok(val) => ordered[idx] = Some(val),
                Err(e) => {
                    if first_err.is_none_or(|(best_i, _)| idx < best_i) {
                        first_err = Some((idx, e));
                    }
                }
            }
        }
    }

    if let Some((_, err)) = first_err {
        return Err(err);
    }

    let mut out = Vec::with_capacity(rows.len());
    for item in ordered {
        out.push(item.expect("all rows processed"));
    }
    Ok(out)
}
