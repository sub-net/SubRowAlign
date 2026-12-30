//! Stage 2 — Tree-SLAM cascade-graph k-NN neighborhood association (`arxiv:2507.12093`).
//!
//! Builds a k-NN spatial neighborhood graph over Stage-1-aligned detections within
//! `graph_max_edge_m` (default 4.0 m) and evaluates each gated `(detection, slot)` pair
//! through a 3-stage cascade filter:
//! 1. Coarse Euclidean / corridor gating.
//! 2. Edge-topology consistency score against the catalog slot neighborhood (handles 1–3
//!    consecutive missing trees while suppressing off-grid trellis posts).
//! 3. Bounded caliper consistency penalty.

use alloc::vec::Vec;

use crate::frame::RowFrame;
use crate::types::{AlignConfig, PlantingSlot, TrunkDetection};

/// Stage-1-aligned detection prepared for Stage 2 and Stage 3.
#[derive(Clone, Copy, Debug)]
pub struct AlignedDetection {
    /// Original detection.
    pub det: TrunkDetection,
    /// Aligned along-track coordinate `s` (metres) after Stage 1 transform.
    pub s_m: f64,
    /// Aligned signed cross-track coordinate `n` (metres) after Stage 1 transform.
    pub n_m: f64,
}

/// Directed edge vector `(ds, dn)` from a detection to one of its k-NN neighbors.
#[derive(Clone, Copy, Debug)]
struct EdgeVec {
    ds: f64,
    dn: f64,
}

/// Precomputed k-NN spatial neighborhood graph over ordered in-corridor detections.
#[derive(Clone, Debug)]
pub struct NeighborhoodGraph {
    edges: Vec<EdgeVec>,
    offsets: Vec<usize>,
}

impl NeighborhoodGraph {
    /// Constructs the k-NN spatial neighborhood graph for detections sorted by `s_m`.
    pub fn build(dets: &[AlignedDetection], cfg: &AlignConfig) -> Self {
        let m = dets.len();
        let k = (cfg.graph_knn as usize).max(1);
        let max_edge = cfg.graph_max_edge_m;
        let max_edge2 = max_edge * max_edge;

        let mut edges = Vec::with_capacity(m * k);
        let mut offsets = Vec::with_capacity(m + 1);
        let mut scratch: Vec<(f64, EdgeVec)> = Vec::with_capacity(16);

        offsets.push(0);
        for i in 0..m {
            scratch.clear();
            let si = dets[i].s_m;
            let ni = dets[i].n_m;

            // Scan left while within max_edge in along-track coordinate.
            let mut l = i;
            while l > 0 {
                l -= 1;
                let ds = dets[l].s_m - si;
                if -ds > max_edge {
                    break;
                }
                let dn = dets[l].n_m - ni;
                let d2 = ds * ds + dn * dn;
                if d2 <= max_edge2 && d2 > 1e-12 {
                    scratch.push((d2, EdgeVec { ds, dn }));
                }
            }

            // Scan right while within max_edge in along-track coordinate.
            let mut r = i + 1;
            while r < m {
                let ds = dets[r].s_m - si;
                if ds > max_edge {
                    break;
                }
                let dn = dets[r].n_m - ni;
                let d2 = ds * ds + dn * dn;
                if d2 <= max_edge2 && d2 > 1e-12 {
                    scratch.push((d2, EdgeVec { ds, dn }));
                }
                r += 1;
            }

            // Keep up to k nearest neighbors.
            if scratch.len() > k {
                scratch.sort_by(|a, b| a.0.total_cmp(&b.0));
                scratch.truncate(k);
            }
            for &(_, ev) in &scratch {
                edges.push(ev);
            }
            offsets.push(edges.len());
        }

        Self { edges, offsets }
    }

    /// Evaluates the cascade neighborhood edge-topology consistency score in `[0.0, 1.0]`
    /// for associating detection `det_idx` with catalog slot `slot_idx`.
    pub fn topology_score(
        &self,
        det_idx: usize,
        slot_idx: usize,
        frame: &RowFrame,
        cfg: &AlignConfig,
    ) -> f64 {
        let start = self.offsets[det_idx];
        let end = self.offsets[det_idx + 1];
        let det_edges = &self.edges[start..end];
        if det_edges.is_empty() {
            return 0.5;
        }

        let slot_s = frame.slot_s();
        let sj = slot_s[slot_idx];
        let tol = cfg.graph_edge_tol_m;
        let mut matched_weight = 0.0_f64;

        for edge in det_edges {
            let target_s = sj + edge.ds;
            let pos = slot_s.partition_point(|&s| s < target_s);

            let mut best_err_s = f64::INFINITY;
            if pos < slot_s.len() && pos != slot_idx {
                best_err_s = libm::fabs(slot_s[pos] - target_s);
            }
            if pos > 0 && (pos - 1) != slot_idx {
                let err_prev = libm::fabs(slot_s[pos - 1] - target_s);
                if err_prev < best_err_s {
                    best_err_s = err_prev;
                }
            }
            // Handle edge case where nearest index was slot_idx itself.
            if pos == slot_idx && pos + 1 < slot_s.len() {
                let err_next = libm::fabs(slot_s[pos + 1] - target_s);
                if err_next < best_err_s {
                    best_err_s = err_next;
                }
            }

            let err = libm::hypot(best_err_s, edge.dn);
            if err <= tol {
                // Smooth score in [0.7, 1.0] for edges passing the cascade tolerance.
                matched_weight += 1.0 - 0.3 * (err / tol);
            }
        }

        (matched_weight / det_edges.len() as f64).clamp(0.0, 1.0)
    }
}

/// Computes the bounded normalized caliper consistency penalty `min(|w_det - w_prior| / sigma_w, 2.0)`.
///
/// Bounded so young replants (with a large caliper drop) remain matchable to their exact slot
/// and are classified as `MatchStatus::SuspectedReplant` instead of being skipped.
#[inline]
pub fn caliper_penalty(det: &TrunkDetection, slot: &PlantingSlot, cfg: &AlignConfig) -> f64 {
    if !det.has_valid_caliper() || !slot.has_valid_caliper() || cfg.caliper_sigma_m <= 0.0 {
        return 0.0;
    }
    let diff = libm::fabs(det.caliper_m as f64 - slot.prior_caliper_m as f64);
    let z = diff / cfg.caliper_sigma_m;
    if z < 2.0 {
        z
    } else {
        2.0
    }
}
