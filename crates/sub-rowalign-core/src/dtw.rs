//! Stage 3 — Gap-penalized monotonic 1-to-1 DP alignment (Needleman-Wunsch / modified DTW)
//! solved in exact sparse `O(|E| + N)` via lazy monotonic prefix/suffix-max arrays,
//! with forward-backward exact second-best DP deltas, missing-slot detection, and replant flagging.

use alloc::vec::Vec;

use crate::frame::RowFrame;
use crate::graph::{AlignedDetection, NeighborhoodGraph};
use crate::math::{abs_f32, fast_sqrt_f32};
use crate::types::{
    AlignConfig, Assignment, MatchStatus, FLAG_EXPECTED_EMPTY, FLAG_KNOWN_REPLANT,
};

/// Output of Stage 3 sequence alignment.
#[derive(Clone, Debug)]
pub struct DtwOutput {
    pub assignments: Vec<Assignment>,
    pub missing_slot_ids: Vec<u64>,
    pub unmatched_detection_ids: Vec<u64>,
}

/// Precomputed gated match candidate edge `(det_idx, slot_idx)` with signed net gain.
#[derive(Clone, Copy, Debug)]
struct MatchEdge {
    det_idx: u32,
    slot_idx: u32,
    /// Net cost savings `spurious_det_cost + slot_skip_cost(slot) - match_cost`.
    gain: f64,
    graph_score: f32,
}

const NONE_EDGE: u32 = u32::MAX;

/// Reusable scratch buffers for zero-allocation-churn Stage 3 `O(|E| + N)` monotonic DP.
#[derive(Clone, Debug, Default)]
pub(crate) struct DtwScratch {
    edges: Vec<MatchEdge>,
    det_offsets: Vec<u32>,
    f_gain: Vec<f64>,
    prev_edge: Vec<u32>,
    b_gain: Vec<f64>,
    slot_best_v: Vec<f64>,
    slot_best_e: Vec<u32>,
    pref_v: Vec<f64>,
    pref_e: Vec<u32>,
    slot_top2: Vec<(f64, u32, f64)>,
    chosen_edges: Vec<u32>,
}

impl DtwScratch {
    pub(crate) fn with_capacity(slots_cap: usize, dets_cap: usize) -> Self {
        let edge_cap = dets_cap.saturating_mul(2);
        Self {
            edges: Vec::with_capacity(edge_cap),
            det_offsets: Vec::with_capacity(dets_cap + 1),
            f_gain: Vec::with_capacity(edge_cap),
            prev_edge: Vec::with_capacity(edge_cap),
            b_gain: Vec::with_capacity(edge_cap),
            slot_best_v: Vec::with_capacity(slots_cap),
            slot_best_e: Vec::with_capacity(slots_cap),
            pref_v: Vec::with_capacity(slots_cap),
            pref_e: Vec::with_capacity(slots_cap),
            slot_top2: Vec::with_capacity(slots_cap),
            chosen_edges: Vec::with_capacity(dets_cap.min(slots_cap)),
        }
    }
}

#[inline(always)]
fn slot_skip_cost_flags(flags: u8, cfg: &AlignConfig) -> f64 {
    if (flags & (FLAG_EXPECTED_EMPTY | FLAG_KNOWN_REPLANT)) != 0 {
        cfg.expected_empty_gap_cost
    } else {
        cfg.gap_slot_cost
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
    let mut scratch = DtwScratch::with_capacity(frame.slots().len(), dets.len());
    align_sequence_with_scratch(frame, dets, graph, cfg, spacing_m, &mut scratch)
}

pub(crate) fn align_sequence_with_scratch(
    frame: &RowFrame,
    dets: &[AlignedDetection],
    graph: &NeighborhoodGraph,
    cfg: &AlignConfig,
    spacing_m: f64,
    sc: &mut DtwScratch,
) -> DtwOutput {
    let slots = frame.slots();
    let slot_s = frame.slot_s();
    let slot_s_f32 = frame.slot_s_f32();
    let slot_cal = frame.slot_caliper();
    let slot_flags = frame.slot_flags();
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
    let inv_cal_sigma = if cfg.caliper_sigma_m > 0.0 {
        (1.0 / cfg.caliper_sigma_m) as f32
    } else {
        0.0
    };
    let inv_spacing_f32 = (1.0 / spacing_m.max(1e-6)) as f32;
    let g_tol_f32 = cfg.graph_edge_tol_m as f32;
    let g_tol2 = g_tol_f32 * g_tol_f32;
    let g_inv_tol = 1.0_f32 / g_tol_f32;

    // Build sparse gated match edges sorted by (det_idx, slot_idx) using monotonic two-pointer scan.
    sc.edges.clear();
    sc.det_offsets.clear();
    sc.det_offsets.reserve(m + 1);
    sc.det_offsets.push(0);

    let mut strictly_1to1 = true;
    let mut prev_det = u32::MAX;
    let mut prev_slot = u32::MAX;
    let mut lo = 0usize;
    let mut hi = 0usize;
    for (i, d) in dets.iter().enumerate() {
        let s_lo = d.s_m - max_match_m;
        let s_hi = d.s_m + max_match_m;
        while lo < n && slot_s[lo] < s_lo {
            lo += 1;
        }
        if hi < lo {
            hi = lo;
        }
        while hi < n && slot_s[hi] <= s_hi {
            hi += 1;
        }
        let det_cal = if d.det.has_valid_caliper() {
            d.det.caliper_m
        } else {
            0.0
        };
        let cross_term = cfg.weight_cross * d.n_m * d.n_m;

        for j in lo..hi {
            let ds = d.s_m - slot_s[j];
            let g_score = graph.topology_score_fast(
                i,
                j,
                slot_s_f32,
                inv_spacing_f32,
                g_tol_f32,
                g_tol2,
                g_inv_tol,
            );
            let s_cal = slot_cal[j];
            let cal_pen = if det_cal > 0.0 && s_cal > 0.0 && inv_cal_sigma > 0.0 {
                let z = abs_f32(det_cal - s_cal) * inv_cal_sigma;
                (if z < 2.0 { z } else { 2.0 }) as f64
            } else {
                0.0
            };
            let match_cost = cfg.weight_along * ds * ds
                + cross_term
                + cfg.weight_graph * (1.0 - g_score)
                + cfg.weight_caliper * cal_pen;
            let gain = spur + slot_skip_cost_flags(slot_flags[j], cfg) - match_cost;
            let di = i as u32;
            let sj = j as u32;
            if prev_det != u32::MAX && (di <= prev_det || sj <= prev_slot) {
                strictly_1to1 = false;
            }
            prev_det = di;
            prev_slot = sj;
            sc.edges.push(MatchEdge {
                det_idx: di,
                slot_idx: sj,
                gain,
                graph_score: g_score as f32,
            });
        }
        sc.det_offsets.push(sc.edges.len() as u32);
    }

    let num_edges = sc.edges.len();
    if num_edges == 0 {
        return DtwOutput {
            assignments: Vec::new(),
            missing_slot_ids: slots.iter().map(|s| s.slot_id).collect(),
            unmatched_detection_ids: dets.iter().map(|d| d.det.detection_id).collect(),
        };
    }

    let opt_gain: f64;
    if strictly_1to1 {
        // Exact O(|E|) identity: when every edge has strictly increasing (det_idx, slot_idx),
        // edges never conflict, so optimal chain = {e : gain > 0} and exact dp_delta = edge.gain.
        sc.chosen_edges.clear();
        let mut g_sum = 0.0_f64;
        for (e, edge) in sc.edges.iter().enumerate() {
            if edge.gain > 0.0 {
                g_sum += edge.gain;
                sc.chosen_edges.push(e as u32);
            }
        }
        opt_gain = g_sum;
    } else {
        // Forward sparse O(|E| + N) monotonic prefix-max DP:
        // f_gain[e] = max gain of a strictly increasing chain ending at edge e.
        if sc.f_gain.len() < num_edges {
            sc.f_gain.resize(num_edges, 0.0);
        }
        if sc.prev_edge.len() < num_edges {
            sc.prev_edge.resize(num_edges, NONE_EDGE);
        }
        if sc.slot_best_v.len() < n {
            sc.slot_best_v.resize(n, 0.0);
        }
        sc.slot_best_v[..n].fill(0.0);
        if sc.slot_best_e.len() < n {
            sc.slot_best_e.resize(n, NONE_EDGE);
        }
        sc.slot_best_e[..n].fill(NONE_EDGE);
        if sc.pref_v.len() < n {
            sc.pref_v.resize(n, 0.0);
        }
        sc.pref_v[0] = 0.0;
        if sc.pref_e.len() < n {
            sc.pref_e.resize(n, NONE_EDGE);
        }
        sc.pref_e[0] = NONE_EDGE;

        let mut best_g = 0.0_f64;
        let mut opt_end = NONE_EDGE;
        let mut valid_prefix = 0usize;

        for i in 0..m {
            let start = sc.det_offsets[i] as usize;
            let end = sc.det_offsets[i + 1] as usize;
            if start == end {
                continue;
            }
            let max_slot = sc.edges[end - 1].slot_idx as usize;
            if valid_prefix < max_slot {
                for k in valid_prefix..max_slot {
                    let sv = sc.slot_best_v[k];
                    let pv = sc.pref_v[k];
                    if sv > pv {
                        sc.pref_v[k + 1] = sv;
                        sc.pref_e[k + 1] = sc.slot_best_e[k];
                    } else {
                        sc.pref_v[k + 1] = pv;
                        sc.pref_e[k + 1] = sc.pref_e[k];
                    }
                }
                valid_prefix = max_slot;
            }
            for e in start..end {
                let edge = sc.edges[e];
                let sj = edge.slot_idx as usize;
                let fg = sc.pref_v[sj] + edge.gain;
                sc.f_gain[e] = fg;
                sc.prev_edge[e] = sc.pref_e[sj];
                if fg > best_g {
                    best_g = fg;
                    opt_end = e as u32;
                }
            }
            let mut min_dirty = usize::MAX;
            for e in start..end {
                let fg = sc.f_gain[e];
                let sj = sc.edges[e].slot_idx as usize;
                if fg > sc.slot_best_v[sj] {
                    sc.slot_best_v[sj] = fg;
                    sc.slot_best_e[sj] = e as u32;
                    if sj < min_dirty {
                        min_dirty = sj;
                    }
                }
            }
            if min_dirty < valid_prefix {
                valid_prefix = min_dirty;
            }
        }
        opt_gain = best_g;

        // Backward sparse O(|E| + N) monotonic suffix-max DP (reuses `slot_best_v` and `pref_v`).
        if sc.b_gain.len() < num_edges {
            sc.b_gain.resize(num_edges, 0.0);
        }
        sc.slot_best_v[..n].fill(0.0);
        sc.pref_v[n - 1] = 0.0;
        let mut valid_suffix = n - 1;

        for i in (0..m).rev() {
            let start = sc.det_offsets[i] as usize;
            let end = sc.det_offsets[i + 1] as usize;
            if start == end {
                continue;
            }
            let min_slot = sc.edges[start].slot_idx as usize;
            while valid_suffix > min_slot {
                let k = valid_suffix - 1;
                let sv = sc.slot_best_v[k + 1];
                let nv = sc.pref_v[k + 1];
                sc.pref_v[k] = if sv > nv { sv } else { nv };
                valid_suffix = k;
            }
            for e in start..end {
                let edge = sc.edges[e];
                sc.b_gain[e] = edge.gain + sc.pref_v[edge.slot_idx as usize];
            }
            let mut max_dirty = 0usize;
            let mut any_dirty = false;
            for e in start..end {
                let bg = sc.b_gain[e];
                let sj = sc.edges[e].slot_idx as usize;
                if bg > sc.slot_best_v[sj] {
                    sc.slot_best_v[sj] = bg;
                    if !any_dirty || sj > max_dirty {
                        max_dirty = sj;
                        any_dirty = true;
                    }
                }
            }
            if any_dirty && max_dirty > valid_suffix {
                valid_suffix = max_dirty;
            }
        }

        // Record top-2 full-chain gains per slot for O(1) competing-detection margin lookup.
        if sc.slot_top2.len() < n {
            sc.slot_top2
                .resize(n, (f64::NEG_INFINITY, NONE_EDGE, f64::NEG_INFINITY));
        }
        sc.slot_top2[..n].fill((f64::NEG_INFINITY, NONE_EDGE, f64::NEG_INFINITY));
        for e in 0..num_edges {
            let edge = sc.edges[e];
            let cg = sc.f_gain[e] + sc.b_gain[e] - edge.gain;
            let entry = &mut sc.slot_top2[edge.slot_idx as usize];
            if cg > entry.0 {
                entry.2 = entry.0;
                entry.0 = cg;
                entry.1 = e as u32;
            } else if cg > entry.2 {
                entry.2 = cg;
            }
        }

        // Backtrack optimal chain of edges (strictly increasing in both det_idx and slot_idx).
        sc.chosen_edges.clear();
        let mut cur = opt_end;
        while cur != NONE_EDGE {
            sc.chosen_edges.push(cur);
            cur = sc.prev_edge[cur as usize];
        }
        sc.chosen_edges.reverse();
    }

    let chosen_len = sc.chosen_edges.len();
    let mut assignments = Vec::with_capacity(chosen_len);
    let mut missing_slot_ids = Vec::with_capacity(n - chosen_len);
    let mut unmatched_detection_ids = Vec::with_capacity(m - chosen_len);

    let inv_weight_along = if cfg.weight_along > 0.0 {
        1.0 / cfg.weight_along
    } else {
        0.0
    };
    let ambig_margin = cfg.ambiguity_margin_m as f32;

    let mut next_expected_slot = 0usize;
    let mut next_expected_det = 0usize;

    for &e_u32 in &sc.chosen_edges {
        let e_idx = e_u32 as usize;
        let edge = sc.edges[e_idx];
        let di = edge.det_idx as usize;
        let sj = edge.slot_idx as usize;

        while next_expected_slot < sj {
            missing_slot_ids.push(slots[next_expected_slot].slot_id);
            next_expected_slot += 1;
        }
        next_expected_slot = sj + 1;

        while next_expected_det < di {
            unmatched_detection_ids.push(dets[next_expected_det].det.detection_id);
            next_expected_det += 1;
        }
        next_expected_det = di + 1;

        let d = dets[di];
        let slot = slots[sj];
        let ds = d.s_m - slot_s[sj];
        let dn = d.n_m;

        // 1. Geometric distance margin: d(det_i, slot_second_best) - d(det_i, slot_j).
        let ds_f = ds as f32;
        let dn_f = dn as f32;
        let dn2_f = dn_f * dn_f;
        let d_best = fast_sqrt_f32(ds_f * ds_f + dn2_f);
        let mut d_second2 = f32::INFINITY;
        if (sj == 0 || d.s_m >= slot_s[sj - 1]) && (sj + 1 >= n || d.s_m <= slot_s[sj + 1]) {
            if sj > 0 {
                let dsk = (d.s_m - slot_s[sj - 1]) as f32;
                d_second2 = dsk * dsk + dn2_f;
            }
            if sj + 1 < n {
                let dsk = (d.s_m - slot_s[sj + 1]) as f32;
                let dk2 = dsk * dsk + dn2_f;
                if dk2 < d_second2 {
                    d_second2 = dk2;
                }
            }
        } else {
            let check_lo = sj.saturating_sub(2);
            let check_hi = (sj + 3).min(n);
            for (k, &sk) in slot_s.iter().enumerate().take(check_hi).skip(check_lo) {
                if k == sj {
                    continue;
                }
                let dsk = (d.s_m - sk) as f32;
                let dk2 = dsk * dsk + dn2_f;
                if dk2 < d_second2 {
                    d_second2 = dk2;
                }
            }
        }
        let dist_margin_m = if d_second2.is_finite() {
            (fast_sqrt_f32(d_second2) - d_best).max(0.0)
        } else {
            f32::INFINITY
        };

        // 2. Exact second-best DP delta excluding edge e_idx = (di, sj).
        let dp_delta = if strictly_1to1 {
            edge.gain.max(0.0)
        } else {
            let mut best_alt_gain = opt_gain - edge.gain;

            let alt_start = sc.det_offsets[di] as usize;
            let alt_end = sc.det_offsets[di + 1] as usize;
            for alt_e in alt_start..alt_end {
                if alt_e != e_idx {
                    let alt_cg = sc.f_gain[alt_e] + sc.b_gain[alt_e] - sc.edges[alt_e].gain;
                    if alt_cg > best_alt_gain {
                        best_alt_gain = alt_cg;
                    }
                }
            }

            let (top_g, top_e, sec_g) = sc.slot_top2[sj];
            let alt_slot_g = if top_e != e_u32 { top_g } else { sec_g };
            if alt_slot_g > best_alt_gain {
                best_alt_gain = alt_slot_g;
            }

            (opt_gain - best_alt_gain).max(0.0)
        };
        let dp_margin_m = if inv_weight_along > 0.0 {
            fast_sqrt_f32((dp_delta * inv_weight_along) as f32)
        } else {
            dist_margin_m
        };

        let margin_to_next_m = if dist_margin_m.is_finite() {
            dist_margin_m.min(dp_margin_m)
        } else {
            dp_margin_m
        };

        let s_cal = slot_cal[sj];
        let is_replant = if s_cal > 0.0 && d.det.has_valid_caliper() {
            let drop_ratio = (s_cal - d.det.caliper_m) / s_cal;
            drop_ratio > cfg.replant_drop_ratio
        } else {
            false
        };

        let status = if is_replant {
            MatchStatus::SuspectedReplant
        } else if margin_to_next_m < ambig_margin {
            MatchStatus::Ambiguous
        } else {
            MatchStatus::Matched
        };

        assignments.push(Assignment {
            detection_id: d.det.detection_id,
            slot_id: slot.slot_id,
            cross_track_m: dn_f,
            along_track_m: d.s_m as f32,
            margin_to_next_m,
            row_shift_residual_m: ds_f,
            graph_score: edge.graph_score,
            status,
        });
    }

    while next_expected_slot < n {
        missing_slot_ids.push(slots[next_expected_slot].slot_id);
        next_expected_slot += 1;
    }
    while next_expected_det < m {
        unmatched_detection_ids.push(dets[next_expected_det].det.detection_id);
        next_expected_det += 1;
    }

    DtwOutput {
        assignments,
        missing_slot_ids,
        unmatched_detection_ids,
    }
}
