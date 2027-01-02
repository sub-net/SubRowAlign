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

    /// Heap bytes retained by this workspace's reusable buffers.
    #[cfg(feature = "std")]
    pub(crate) fn retained_bytes(&self) -> usize {
        self.frame.retained_bytes()
            + self.seg_lens.capacity() * core::mem::size_of::<f64>()
            + self.id_scratch.capacity() * core::mem::size_of::<u64>()
            + self.raw_coords.capacity() * core::mem::size_of::<RowCoord>()
            + self.aligned_dets.capacity() * core::mem::size_of::<graph::AlignedDetection>()
            + self.out_of_corridor_ids.capacity() * core::mem::size_of::<u64>()
            + self.ransac_scratch.retained_bytes()
            + self.graph.retained_bytes()
            + self.dtw_scratch.retained_bytes()
    }
}

/// Drop a thread-local align workspace after an oversized call so one large row cannot pin
/// multi-megabyte scratch on that thread.
#[cfg(feature = "std")]
const TLS_MAX_RETAINED_SLOTS: usize = 4096;
#[cfg(feature = "std")]
const TLS_MAX_RETAINED_DETECTIONS: usize = 1024;
#[cfg(feature = "std")]
const TLS_MAX_RETAINED_BYTES: usize = 256 * 1024;

#[cfg(feature = "std")]
std::thread_local! {
    static ALIGN_WS: std::cell::RefCell<RowAlignWorkspace> =
        std::cell::RefCell::new(RowAlignWorkspace::new());
}

#[cfg(feature = "std")]
fn align_row_with_fresh_scratch(
    slots: &[PlantingSlot],
    detections: &[TrunkDetection],
    cfg: &AlignConfig,
) -> Result<RowAlignResult, AlignError> {
    let mut ws = RowAlignWorkspace::new();
    align_row_with_scratch(slots, detections, cfg, &mut ws)
}

#[cfg(feature = "std")]
fn maybe_reset_tls_workspace(ws: &mut RowAlignWorkspace, slots_len: usize, dets_len: usize) {
    if slots_len > TLS_MAX_RETAINED_SLOTS
        || dets_len > TLS_MAX_RETAINED_DETECTIONS
        || ws.retained_bytes() > TLS_MAX_RETAINED_BYTES
    {
        *ws = RowAlignWorkspace::new();
    }
}

/// Minimum positive physical tolerance (metres) accepted in config validation so `f64 -> f32`
/// conversions never underflow to `0.0f32` or produce `0.0 * inf = NaN`.
const MIN_POSITIVE_TOL_M: f64 = 1e-12;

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
        || cfg.max_heading_skew_rad > core::f64::consts::PI
        || (cfg.nominal_spacing_m > 0.0 && cfg.nominal_spacing_m < MIN_POSITIVE_TOL_M)
        || (cfg.ransac_inlier_tol_m > 0.0 && cfg.ransac_inlier_tol_m < MIN_POSITIVE_TOL_M)
        || (cfg.max_match_m > 0.0 && cfg.max_match_m < MIN_POSITIVE_TOL_M)
        || cfg.max_cross_track_m < MIN_POSITIVE_TOL_M
        || cfg.graph_knn == 0
        || cfg.graph_max_edge_m < MIN_POSITIVE_TOL_M
        || cfg.graph_edge_tol_m < MIN_POSITIVE_TOL_M
        || cfg.gap_slot_cost < 0.0
        || cfg.expected_empty_gap_cost < 0.0
        || cfg.spurious_det_cost < 0.0
        || cfg.weight_along < 0.0
        || cfg.weight_cross < 0.0
        || cfg.weight_graph < 0.0
        || cfg.weight_caliper < 0.0
        || cfg.caliper_sigma_m < MIN_POSITIVE_TOL_M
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
            let b_u = (stage1.se2.tx_m - ax0) * tx0 + (stage1.se2.ty_m - ay0) * ty0;
            let b_n = -(stage1.se2.tx_m - ax0) * ty0 + (stage1.se2.ty_m - ay0) * tx0;
            let n_pre_gate = cfg.max_cross_track_m + 0.20;

            for det in detections {
                let n_approx = -a_uy * det.x_m + a_ux * det.y_m + b_n;
                if frame::abs_f64(n_approx) > n_pre_gate {
                    ws.out_of_corridor_ids.push(det.detection_id);
                    continue;
                }
                let u_q = a_ux * det.x_m + a_uy * det.y_m + b_u;
                let (ax, ay) = stage1.se2.apply(det.x_m, det.y_m);
                let proj =
                    ws.frame
                        .project_chord_hinted_with_uv(ax, ay, u_q, n_approx, &mut proj_hint);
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
    #[cfg(feature = "std")]
    {
        ALIGN_WS
            .try_with(|cell| match cell.try_borrow_mut() {
                Ok(mut ws) => {
                    let result = align_row_with_scratch(slots, detections, cfg, &mut ws);
                    maybe_reset_tls_workspace(&mut ws, slots.len(), detections.len());
                    result
                }
                Err(_) => align_row_with_fresh_scratch(slots, detections, cfg),
            })
            .unwrap_or_else(|_| align_row_with_fresh_scratch(slots, detections, cfg))
    }
    #[cfg(not(feature = "std"))]
    {
        let mut ws = RowAlignWorkspace::with_capacity(slots.len(), detections.len());
        align_row_with_scratch(slots, detections, cfg, &mut ws)
    }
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
    validate_config(cfg)?;
    if rows.is_empty() {
        return Ok(Vec::new());
    }

    let available = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    let num_threads = if threads == 0 {
        available.min(rows.len().div_ceil(4)).clamp(1, 20)
    } else {
        threads.clamp(1, rows.len())
    };

    if num_threads == 1 {
        let mut max_slots = 0usize;
        let mut max_dets = 0usize;
        for &(slots, dets) in rows {
            max_slots = max_slots.max(slots.len());
            max_dets = max_dets.max(dets.len());
        }
        let mut ws = RowAlignWorkspace::with_capacity(max_slots, max_dets);
        let mut out = Vec::with_capacity(rows.len());
        for &(slots, dets) in rows {
            out.push(align_row_with_scratch(slots, dets, cfg, &mut ws)?);
        }
        return Ok(out);
    }

    let chunk_size = rows.len().div_ceil(num_threads);
    let mut chunks = rows.chunks(chunk_size);
    let first_chunk = chunks.next().unwrap_or(&[]);

    let run_chunk = |chunk: &[(&[PlantingSlot], &[TrunkDetection])]| -> Result<Vec<RowAlignResult>, AlignError> {
        let mut max_slots = 0usize;
        let mut max_dets = 0usize;
        for &(slots, dets) in chunk {
            max_slots = max_slots.max(slots.len());
            max_dets = max_dets.max(dets.len());
        }
        let mut ws = RowAlignWorkspace::with_capacity(max_slots, max_dets);
        let mut local = Vec::with_capacity(chunk.len());
        for &(slots, dets) in chunk {
            local.push(align_row_with_scratch(slots, dets, cfg, &mut ws)?);
        }
        Ok(local)
    };

    let chunk_results: Vec<Result<Vec<RowAlignResult>, AlignError>> = std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(num_threads.saturating_sub(1));
        for chunk in chunks {
            handles.push(s.spawn(move || run_chunk(chunk)));
        }
        // Execute chunk 0 directly on the calling thread to eliminate 1 spawn + wakeup latency.
        let res0 = run_chunk(first_chunk);

        let mut collected = Vec::with_capacity(handles.len() + 1);
        collected.push(res0);
        for h in handles {
            collected.push(h.join().expect("align_rows_parallel worker panicked"));
        }
        collected
    });

    let mut out = Vec::with_capacity(rows.len());
    for batch_res in chunk_results {
        out.extend(batch_res?);
    }
    Ok(out)
}

#[cfg(all(test, feature = "std"))]
mod tls_align_tests {
    use super::*;

    fn straight_row(n: usize) -> (Vec<PlantingSlot>, Vec<TrunkDetection>) {
        let mut slots = Vec::with_capacity(n);
        let mut dets = Vec::with_capacity(n);
        for i in 0..n {
            let x = (i as f64) * 0.9;
            slots.push(PlantingSlot {
                slot_id: (i as u64) + 1,
                row_id: 1,
                slot_index: i as u32,
                x_m: x,
                y_m: 0.0,
                prior_caliper_m: 0.08,
                flags: 0,
            });
            dets.push(TrunkDetection {
                detection_id: (i as u64) + 1,
                x_m: x,
                y_m: 0.02,
                caliper_m: 0.08,
                confidence: 1.0,
            });
        }
        (slots, dets)
    }

    fn tls_retained_bytes() -> usize {
        ALIGN_WS.with(|cell| cell.borrow().retained_bytes())
    }

    #[test]
    fn align_row_from_thread_local_destructor_does_not_panic() {
        std::thread_local! {
            static CALL_ON_DROP: CallAlignOnDrop = const { CallAlignOnDrop };
        }
        struct CallAlignOnDrop;
        impl Drop for CallAlignOnDrop {
            fn drop(&mut self) {
                let (slots, dets) = straight_row(8);
                let _ = align_row(&slots, &dets, &AlignConfig::default());
            }
        }

        std::thread::spawn(|| {
            // Init the drop hook first so ALIGN_WS is destroyed before this destructor runs.
            CALL_ON_DROP.with(|_| {});
            let (slots, dets) = straight_row(8);
            align_row(&slots, &dets, &AlignConfig::default()).expect("warm align_row");
        })
        .join()
        .expect("destructor thread");
    }

    #[test]
    fn align_row_reentrant_borrow_falls_back_without_panic() {
        let (slots, dets) = straight_row(8);
        ALIGN_WS.with(|cell| {
            let _guard = cell.borrow_mut();
            align_row(&slots, &dets, &AlignConfig::default()).expect("reentrant align_row");
        });
    }

    #[test]
    fn oversized_align_row_drops_tls_workspace_retention() {
        let (small_slots, small_dets) = straight_row(16);
        align_row(&small_slots, &small_dets, &AlignConfig::default()).expect("small align");
        let retained_after_small = tls_retained_bytes();
        assert!(
            retained_after_small > 0,
            "small calls should keep a warm TLS workspace"
        );

        let (big_slots, big_dets) = straight_row(TLS_MAX_RETAINED_SLOTS + 1);
        align_row(&big_slots, &big_dets, &AlignConfig::default()).expect("oversized align");
        assert_eq!(
            tls_retained_bytes(),
            0,
            "oversized align_row must drop the TLS workspace"
        );

        let (wide_slots, mut wide_dets) = straight_row(32);
        while wide_dets.len() <= TLS_MAX_RETAINED_DETECTIONS {
            let i = wide_dets.len();
            wide_dets.push(TrunkDetection {
                detection_id: 10_000 + i as u64,
                x_m: (i as f64) * 0.9,
                y_m: 0.02,
                caliper_m: 0.08,
                confidence: 1.0,
            });
        }
        align_row(&wide_slots, &wide_dets, &AlignConfig::default()).expect("many detections");
        assert_eq!(
            tls_retained_bytes(),
            0,
            "a call with more than 1024 detections must drop the TLS workspace"
        );
    }
}
