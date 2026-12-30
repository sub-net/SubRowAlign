//! Stage 3 — Gap-penalized monotonic 1-to-1 DP alignment (Needleman-Wunsch / modified DTW)
//! solved in exact sparse `O(|E| log N)` via Fenwick trees (Binary Indexed Trees),
//! with forward-backward exact second-best DP deltas, missing-slot detection, and replant flagging.

use alloc::vec;
use alloc::vec::Vec;

use crate::frame::RowFrame;
use crate::graph::{caliper_penalty, AlignedDetection, NeighborhoodGraph};
use crate::types::{AlignConfig, Assignment, MatchStatus};

/// Output of Stage 3 sequence alignment.
#[derive(Clone, Debug)]
pub struct DtwOutput {
    pub assignments: Vec<Assignment>,
    pub missing_slot_ids: Vec<u64>,
    pub unmatched_detection_ids: Vec<u64>,
}

/// Precomputed gated match candidate edge `(det_idx, slot_idx)` with positive/signed net gain.
#[derive(Clone, Copy, Debug)]
struct MatchEdge {
    det_idx: usize,
    slot_idx: usize,
    /// Net cost savings `spurious_det_cost + slot_skip_cost[slot_idx] - match_cost`.
    gain: f64,
    graph_score: f32,
}

const NONE_EDGE: usize = usize::MAX;

/// Prefix-maximum Fenwick tree storing `(max_gain, argmax_edge_idx)` over 1-indexed positions.
struct MaxFenwick {
    vals: Vec<f64>,
    idxs: Vec<usize>,
}

impl MaxFenwick {
    fn new(size: usize) -> Self {
        Self {
            vals: vec![0.0_f64; size + 1],
            idxs: vec![NONE_EDGE; size + 1],
        }
    }

    #[inline]
    fn update(&mut self, mut pos: usize, val: f64, edge_idx: usize) {
        let len = self.vals.len();
        while pos < len {
            if val > self.vals[pos] {
                self.vals[pos] = val;
                self.idxs[pos] = edge_idx;
            }
            pos += pos & pos.wrapping_neg();
        }
    }

    #[inline]
    fn query(&self, mut pos: usize) -> (f64, usize) {
        let mut best_v = 0.0_f64;
        let mut best_i = NONE_EDGE;
        while pos > 0 {
            let v = self.vals[pos];
            if v > best_v {
                best_v = v;
                best_i = self.idxs[pos];
            }
            pos &= pos - 1;
        }
        (best_v, best_i)
    }
}

/// Runs Stage 3 monotonic 1-to-1 DP alignment over in-corridor detections and ordered slots.
///
/// Mathematically identical to the full `(M+1) x (N+1)` Needleman-Wunsch / modified DTW matrix:
/// subtracting the constant all-skip baseline converts minimum total cost into maximum net-gain
/// strictly increasing chain over the sparse gated candidate edges `|E| = O(M)`.
pub fn align_sequence(
    frame: &RowFrame,
    dets: &[AlignedDetection],
    graph: &NeighborhoodGraph,
    cfg: &AlignConfig,
    spacing_m: f64,
) -> DtwOutput {
    let slots = frame.slots();
    let slot_s = frame.slot_s();
    let m = dets.len();
    let n = slots.len();

    if m == 0 {
        return DtwOutput {
            assignments: Vec::new(),
            missing_slot_ids: slots.iter().map(|s| s.slot_id).collect(),
            unmatched_detection_ids: Vec::new(),
        };
    }

    let max_match_m = if cfg.max_match_m > 0.0 {
        cfg.max_match_m
    } else {
        0.45 * spacing_m
    };

    let spur = cfg.spurious_det_cost;
    let slot_skip_costs: Vec<f64> = slots
        .iter()
        .map(|s| {
            if s.is_expected_empty() || s.is_known_replant() {
                cfg.expected_empty_gap_cost
            } else {
                cfg.gap_slot_cost
            }
        })
        .collect();

    // Build sparse gated match edges sorted by (det_idx, slot_idx).
    let mut edges: Vec<MatchEdge> = Vec::with_capacity(m * 2);
    let mut det_offsets: Vec<usize> = Vec::with_capacity(m + 1);
    det_offsets.push(0);

    for (i, d) in dets.iter().enumerate() {
        let lo = slot_s.partition_point(|&s| s < d.s_m - max_match_m);
        let hi = slot_s.partition_point(|&s| s <= d.s_m + max_match_m);
        for j in lo..hi {
            let ds = d.s_m - slot_s[j];
            let dn = d.n_m;
            let g_score = graph.topology_score(i, j, frame, cfg);
            let cal_pen = caliper_penalty(&d.det, &slots[j], cfg);
            let match_cost = cfg.weight_along * ds * ds
                + cfg.weight_cross * dn * dn
                + cfg.weight_graph * (1.0 - g_score)
                + cfg.weight_caliper * cal_pen;
            let gain = spur + slot_skip_costs[j] - match_cost;
            edges.push(MatchEdge {
                det_idx: i,
                slot_idx: j,
                gain,
                graph_score: g_score as f32,
            });
        }
        det_offsets.push(edges.len());
    }

    let num_edges = edges.len();
    if num_edges == 0 {
        return DtwOutput {
            assignments: Vec::new(),
            missing_slot_ids: slots.iter().map(|s| s.slot_id).collect(),
            unmatched_detection_ids: dets.iter().map(|d| d.det.detection_id).collect(),
        };
    }

    // Forward sparse DP: f_gain[e] = max gain of a strictly increasing chain ending at edge e.
    let mut f_gain = vec![0.0_f64; num_edges];
    let mut prev_edge = vec![NONE_EDGE; num_edges];
    let mut bit_fwd = MaxFenwick::new(n);

    let mut opt_gain = 0.0_f64;
    let mut opt_end = NONE_EDGE;

    for i in 0..m {
        let start = det_offsets[i];
        let end = det_offsets[i + 1];
        if start == end {
            continue;
        }
        for e in start..end {
            let edge = edges[e];
            // Strictly smaller slot index j' < edge.slot_idx => prefix [1..=edge.slot_idx].
            let (best_prev, prev_idx) = bit_fwd.query(edge.slot_idx);
            let fg = best_prev + edge.gain;
            f_gain[e] = fg;
            prev_edge[e] = prev_idx;
            if fg > opt_gain {
                opt_gain = fg;
                opt_end = e;
            }
        }
        // Commit group i AFTER evaluating all edges for det i (enforces strict i_prev < i).
        for e in start..end {
            if f_gain[e] > 0.0 {
                bit_fwd.update(edges[e].slot_idx + 1, f_gain[e], e);
            }
        }
    }

    // Backward sparse DP: b_gain[e] = max gain of a strictly increasing chain starting at edge e.
    let mut b_gain = vec![0.0_f64; num_edges];
    let mut bit_bwd = MaxFenwick::new(n);

    for i in (0..m).rev() {
        let start = det_offsets[i];
        let end = det_offsets[i + 1];
        if start == end {
            continue;
        }
        for e in start..end {
            let edge = edges[e];
            // Strictly larger slot index j' > edge.slot_idx => reversed index in [1..=(n - 1 - j)].
            let rev_query = n - 1 - edge.slot_idx;
            let (best_next, _) = bit_bwd.query(rev_query);
            b_gain[e] = edge.gain + best_next;
        }
        for e in start..end {
            if b_gain[e] > 0.0 {
                let rev_pos = n - edges[e].slot_idx;
                bit_bwd.update(rev_pos, b_gain[e], e);
            }
        }
    }

    // Record top-2 full-chain gains per slot for O(1) competing-detection margin lookup.
    // Tuple: (best_gain, best_edge, second_gain).
    let mut slot_top2: Vec<(f64, usize, f64)> = vec![(f64::NEG_INFINITY, NONE_EDGE, f64::NEG_INFINITY); n];
    for e in 0..num_edges {
        let cg = f_gain[e] + b_gain[e] - edges[e].gain;
        let sj = edges[e].slot_idx;
        let entry = &mut slot_top2[sj];
        if cg > entry.0 {
            entry.2 = entry.0;
            entry.0 = cg;
            entry.1 = e;
        } else if cg > entry.2 {
            entry.2 = cg;
        }
    }

    // Backtrack optimal chain of edges.
    let mut chosen_edges: Vec<usize> = Vec::with_capacity(m.min(n));
    let mut cur = opt_end;
    while cur != NONE_EDGE {
        chosen_edges.push(cur);
        cur = prev_edge[cur];
    }
    chosen_edges.reverse();

    let mut matched_det = vec![false; m];
    let mut matched_slot = vec![false; n];
    let mut assignments = Vec::with_capacity(chosen_edges.len());

    for &e_idx in &chosen_edges {
        let edge = edges[e_idx];
        let di = edge.det_idx;
        let sj = edge.slot_idx;
        matched_det[di] = true;
        matched_slot[sj] = true;

        let d = dets[di];
        let slot = slots[sj];
        let ds = d.s_m - slot_s[sj];
        let dn = d.n_m;

        // 1. Geometric distance margin: d(det_i, slot_second_best) - d(det_i, slot_j).
        let d_best = libm::sqrt(ds * ds + dn * dn);
        let mut d_second2 = f64::INFINITY;
        let check_lo = sj.saturating_sub(2);
        let check_hi = (sj + 3).min(n);
        for (k, &sk) in slot_s.iter().enumerate().take(check_hi).skip(check_lo) {
            if k == sj {
                continue;
            }
            let dsk = d.s_m - sk;
            let dk2 = dsk * dsk + dn * dn;
            if dk2 < d_second2 {
                d_second2 = dk2;
            }
        }
        let dist_margin_m = if d_second2.is_finite() {
            (libm::sqrt(d_second2) - d_best).max(0.0)
        } else {
            f64::INFINITY
        };

        // 2. Exact second-best DP delta excluding edge e_idx = (di, sj).
        // Alternative A: drop (di, sj) (skip det di and skip slot sj).
        let mut best_alt_gain = opt_gain - edge.gain;

        // Alternative B: match det di to another gated slot k != sj.
        for alt_e in det_offsets[di]..det_offsets[di + 1] {
            if alt_e != e_idx {
                let alt_cg = f_gain[alt_e] + b_gain[alt_e] - edges[alt_e].gain;
                if alt_cg > best_alt_gain {
                    best_alt_gain = alt_cg;
                }
            }
        }

        // Alternative C: match slot sj to another gated detection i' != di.
        let (top_g, top_e, sec_g) = slot_top2[sj];
        let alt_slot_g = if top_e != e_idx { top_g } else { sec_g };
        if alt_slot_g > best_alt_gain {
            best_alt_gain = alt_slot_g;
        }

        let dp_delta = (opt_gain - best_alt_gain).max(0.0);
        let dp_margin_m = if cfg.weight_along > 0.0 {
            libm::sqrt(dp_delta / cfg.weight_along)
        } else {
            dist_margin_m
        };

        let margin_to_next_m = if dist_margin_m.is_finite() {
            dist_margin_m.min(dp_margin_m)
        } else {
            dp_margin_m
        };

        let is_replant = if slot.has_valid_caliper() && d.det.has_valid_caliper() {
            let drop_ratio = (slot.prior_caliper_m - d.det.caliper_m) / slot.prior_caliper_m;
            drop_ratio > cfg.replant_drop_ratio
        } else {
            false
        };

        let status = if is_replant {
            MatchStatus::SuspectedReplant
        } else if margin_to_next_m < cfg.ambiguity_margin_m {
            MatchStatus::Ambiguous
        } else {
            MatchStatus::Matched
        };

        assignments.push(Assignment {
            detection_id: d.det.detection_id,
            slot_id: slot.slot_id,
            cross_track_m: dn as f32,
            along_track_m: d.s_m as f32,
            margin_to_next_m: margin_to_next_m as f32,
            row_shift_residual_m: ds as f32,
            graph_score: edge.graph_score,
            status,
        });
    }

    let mut missing_slot_ids = Vec::with_capacity(n - chosen_edges.len());
    for (sj, &used) in matched_slot.iter().enumerate() {
        if !used {
            missing_slot_ids.push(slots[sj].slot_id);
        }
    }

    let mut unmatched_detection_ids = Vec::with_capacity(m - chosen_edges.len());
    for (di, &used) in matched_det.iter().enumerate() {
        if !used {
            unmatched_detection_ids.push(dets[di].det.detection_id);
        }
    }

    DtwOutput {
        assignments,
        missing_slot_ids,
        unmatched_detection_ids,
    }
}
