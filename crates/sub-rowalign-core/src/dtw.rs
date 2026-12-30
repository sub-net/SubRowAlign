//! Stage 3 — Gap-penalized monotonic 1-to-1 DP alignment (Needleman-Wunsch / modified DTW)
//! with exact forward-backward ambiguity margins, missing-slot detection, and replant flagging.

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

/// Precomputed gated match candidate for one detection.
#[derive(Clone, Copy, Debug)]
struct MatchCand {
    slot_idx: usize,
    cost: f64,
    graph_score: f32,
}

const BP_SKIP_SLOT: u8 = 0;
const BP_SKIP_DET: u8 = 1;
const BP_MATCH: u8 = 2;

/// Runs Stage 3 monotonic 1-to-1 DP alignment over in-corridor detections and ordered slots.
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

    // Per-slot skip penalty (lower if slot is flagged expected empty or known replant).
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

    // Precompute sparse gated match candidates for each detection i.
    let mut cands: Vec<MatchCand> = Vec::with_capacity(m * 2);
    let mut cand_offsets: Vec<usize> = Vec::with_capacity(m + 1);
    cand_offsets.push(0);

    for (i, d) in dets.iter().enumerate() {
        let lo = slot_s.partition_point(|&s| s < d.s_m - max_match_m);
        let hi = slot_s.partition_point(|&s| s <= d.s_m + max_match_m);
        for j in lo..hi {
            let ds = d.s_m - slot_s[j];
            let dn = d.n_m;
            let g_score = graph.topology_score(i, j, frame, cfg);
            let cal_pen = caliper_penalty(&d.det, &slots[j], cfg);
            let cost = cfg.weight_along * ds * ds
                + cfg.weight_cross * dn * dn
                + cfg.weight_graph * (1.0 - g_score)
                + cfg.weight_caliper * cal_pen;
            cands.push(MatchCand {
                slot_idx: j,
                cost,
                graph_score: g_score as f32,
            });
        }
        cand_offsets.push(cands.len());
    }

    let cols = n + 1;
    let total_cells = (m + 1) * cols;

    // Forward DP table F[i][j] and backpointer table BP[i][j].
    let mut fwd = vec![0.0_f64; total_cells];
    let mut bp = vec![BP_SKIP_SLOT; total_cells];

    // Base row i = 0: skipping slots 0..j.
    for j in 1..=n {
        fwd[j] = fwd[j - 1] + slot_skip_costs[j - 1];
        bp[j] = BP_SKIP_SLOT;
    }

    let spur = cfg.spurious_det_cost;

    for i in 1..=m {
        let prev_row = (i - 1) * cols;
        let cur_row = i * cols;

        // j = 0: skipping detections 0..i.
        fwd[cur_row] = fwd[prev_row] + spur;
        bp[cur_row] = BP_SKIP_DET;

        let c_start = cand_offsets[i - 1];
        let c_end = cand_offsets[i];
        let row_cands = &cands[c_start..c_end];
        let mut c_ptr = 0usize;

        for j in 1..=n {
            // Option 1: skip detection i-1.
            let mut best = fwd[prev_row + j] + spur;
            let mut best_bp = BP_SKIP_DET;

            // Option 2: skip slot j-1.
            let skip_s = fwd[cur_row + j - 1] + slot_skip_costs[j - 1];
            if skip_s < best {
                best = skip_s;
                best_bp = BP_SKIP_SLOT;
            }

            // Option 3: match (i-1, j-1) if within sparse candidate list.
            while c_ptr < row_cands.len() && row_cands[c_ptr].slot_idx < j - 1 {
                c_ptr += 1;
            }
            if c_ptr < row_cands.len() && row_cands[c_ptr].slot_idx == j - 1 {
                let mc = fwd[prev_row + j - 1] + row_cands[c_ptr].cost;
                if mc < best {
                    best = mc;
                    best_bp = BP_MATCH;
                }
            }

            fwd[cur_row + j] = best;
            bp[cur_row + j] = best_bp;
        }
    }

    let opt_cost = fwd[m * cols + n];

    // Backward DP table B[i][j] = min cost to align dets[i..m] with slots[j..n].
    let mut bwd = vec![0.0_f64; total_cells];
    let last_row = m * cols;
    for j in (0..n).rev() {
        bwd[last_row + j] = bwd[last_row + j + 1] + slot_skip_costs[j];
    }

    for i in (0..m).rev() {
        let cur_row = i * cols;
        let next_row = (i + 1) * cols;

        bwd[cur_row + n] = bwd[next_row + n] + spur;

        let c_start = cand_offsets[i];
        let c_end = cand_offsets[i + 1];
        let row_cands = &cands[c_start..c_end];
        let mut c_ptr = row_cands.len();

        for j in (0..n).rev() {
            let mut best = bwd[next_row + j] + spur;
            let skip_s = bwd[cur_row + j + 1] + slot_skip_costs[j];
            if skip_s < best {
                best = skip_s;
            }

            while c_ptr > 0 && row_cands[c_ptr - 1].slot_idx > j {
                c_ptr -= 1;
            }
            if c_ptr > 0 && row_cands[c_ptr - 1].slot_idx == j {
                let mc = bwd[next_row + j + 1] + row_cands[c_ptr - 1].cost;
                if mc < best {
                    best = mc;
                }
            }

            bwd[cur_row + j] = best;
        }
    }

    // Backtrack optimal path.
    let mut matched_pairs: Vec<(usize, usize)> = Vec::with_capacity(m.min(n));
    let mut missing_slot_ids: Vec<u64> = Vec::new();
    let mut unmatched_detection_ids: Vec<u64> = Vec::new();

    let mut i = m;
    let mut j = n;
    while i > 0 || j > 0 {
        let action = bp[i * cols + j];
        match action {
            BP_MATCH => {
                matched_pairs.push((i - 1, j - 1));
                i -= 1;
                j -= 1;
            }
            BP_SKIP_DET => {
                unmatched_detection_ids.push(dets[i - 1].det.detection_id);
                i -= 1;
            }
            _ => {
                missing_slot_ids.push(slots[j - 1].slot_id);
                j -= 1;
            }
        }
    }

    matched_pairs.reverse();
    missing_slot_ids.reverse();
    unmatched_detection_ids.reverse();

    // Build Assignment records with distance margin, DP delta margin, and status classification.
    let mut assignments = Vec::with_capacity(matched_pairs.len());
    for &(di, sj) in &matched_pairs {
        let d = dets[di];
        let slot = slots[sj];
        let ds = d.s_m - slot_s[sj];
        let dn = d.n_m;

        // Recover precomputed graph_score for (di, sj).
        let row_cands = &cands[cand_offsets[di]..cand_offsets[di + 1]];
        let g_score = row_cands
            .iter()
            .find(|c| c.slot_idx == sj)
            .map(|c| c.graph_score)
            .unwrap_or(0.0);

        // 1. Geometric distance margin: d(det_i, slot_second_best) - d(det_i, slot_j).
        let d_best = libm::hypot(ds, dn);
        let mut d_second = f64::INFINITY;
        let check_lo = sj.saturating_sub(2);
        let check_hi = (sj + 3).min(n);
        for (k, &sk) in slot_s.iter().enumerate().take(check_hi).skip(check_lo) {
            if k == sj {
                continue;
            }
            let dk = libm::hypot(d.s_m - sk, dn);
            if dk < d_second {
                d_second = dk;
            }
        }
        let dist_margin_m = if d_second.is_finite() {
            (d_second - d_best).max(0.0)
        } else {
            f64::INFINITY
        };

        // 2. Exact second-best DP path delta excluding match (di, sj).
        let mut best_alt = f64::INFINITY;
        // Alternative A: skip det di at state (di, sj).
        let alt_skip_det = fwd[di * cols + sj] + spur + bwd[(di + 1) * cols + sj];
        if alt_skip_det < best_alt {
            best_alt = alt_skip_det;
        }
        // Alternative B: skip slot sj at state (di, sj).
        let alt_skip_slot = fwd[di * cols + sj] + slot_skip_costs[sj] + bwd[di * cols + sj + 1];
        if alt_skip_slot < best_alt {
            best_alt = alt_skip_slot;
        }
        // Alternative C: match det di to any other gated slot k != sj.
        for cand in row_cands {
            if cand.slot_idx != sj {
                let k = cand.slot_idx;
                let alt_other = fwd[di * cols + k] + cand.cost + bwd[(di + 1) * cols + k + 1];
                if alt_other < best_alt {
                    best_alt = alt_other;
                }
            }
        }

        let dp_delta = (best_alt - opt_cost).max(0.0);
        let dp_margin_m = if cfg.weight_along > 0.0 && best_alt.is_finite() {
            libm::sqrt(dp_delta / cfg.weight_along)
        } else {
            dist_margin_m
        };

        let margin_to_next_m = if dist_margin_m.is_finite() {
            dist_margin_m.min(dp_margin_m)
        } else {
            dp_margin_m
        };

        // Replant / Ambiguity classification.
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
            graph_score: g_score,
            status,
        });
    }

    DtwOutput {
        assignments,
        missing_slot_ids,
        unmatched_detection_ids,
    }
}
