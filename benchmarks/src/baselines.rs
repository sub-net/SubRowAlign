//! Fair competing library wrappers and classic baseline algorithms for head-to-head comparison.
//!
//! Competing native Rust crates:
//! - `kiddo` (`ImmutableKdTree`): KD-tree nearest-neighbor matching + trimmed 2D point-to-point ICP.
//! - `nalgebra` (`Matrix2::svd`): 2D Kabsch / Procrustes SVD-ICP with centroid initialization.
//! - `pathfinding` (`kuhn_munkres_min`): Hungarian optimal 1-to-1 bipartite assignment (raw and shift-compensated).
//! - `dtw_rs` (`dtw_with_distance`): standard sequence DTW without gap/spurious skipping.
//! - `NaiveBruteForcePf`: classic O(N_p * N_obs * N_slots) position-only particle filter (no spatial grid, no caliper width).

use std::f64::consts::{PI, TAU};

use dtw_rs::{dtw_with_distance, Solution};
use kiddo::{ImmutableKdTree, SquaredEuclidean};
use nalgebra::Matrix2;
use pathfinding::kuhn_munkres::kuhn_munkres_min;
use pathfinding::matrix::Matrix;
use sub_rowalign_core::{
    LocalTrunkObs, OdomStep, Particle, PlantingSlot, Pose2D, PoseEstimate, PoseStd, SeeTreeConfig,
    TrunkDetection,
};

use crate::sim::Rng;

/// Uniform alignment result emitted by every competing batch algorithm: `(detection_id, slot_id)`.
pub type MatchPairs = Vec<(u64, u64)>;

/// Computes 1-to-1 greedy nearest-neighbor slot assignment via `kiddo::ImmutableKdTree`
/// gated at `max_match_m` (no global shift estimation).
pub fn kiddo_nn_align(
    slots: &[PlantingSlot],
    detections: &[TrunkDetection],
    max_match_m: f64,
) -> MatchPairs {
    if slots.is_empty() || detections.is_empty() {
        return Vec::new();
    }
    let pts: Vec<[f64; 2]> = slots.iter().map(|s| [s.x_m, s.y_m]).collect();
    let tree: ImmutableKdTree<f64, 2> =
        ImmutableKdTree::new_from_slice(&pts).expect("kiddo ImmutableKdTree build");
    let gate_sq = max_match_m * max_match_m;

    let mut cands: Vec<(f64, usize, usize)> = Vec::with_capacity(detections.len());
    for (di, d) in detections.iter().enumerate() {
        let nearest = tree
            .query(&[d.x_m, d.y_m])
            .nearest_one::<SquaredEuclidean<f64>>()
            .execute();
        if nearest.distance <= gate_sq {
            cands.push((nearest.distance, di, nearest.item as usize));
        }
    }
    resolve_greedy_1to1(slots, detections, &mut cands)
}

/// Iterative 2D point-to-point rigid ICP powered by `kiddo::ImmutableKdTree` for NN queries.
///
/// Uses trimmed outlier rejection (closest 80% pairs inside an annealing gate `3.0 m -> 0.55 m`),
/// closed-form 2D rigid centroid + rotation update, and final 1-to-1 assignment gated at `max_match_m`.
pub fn kiddo_icp_align(
    slots: &[PlantingSlot],
    detections: &[TrunkDetection],
    max_match_m: f64,
) -> MatchPairs {
    if slots.len() < 2 || detections.is_empty() {
        return Vec::new();
    }
    let pts: Vec<[f64; 2]> = slots.iter().map(|s| [s.x_m, s.y_m]).collect();
    let tree: ImmutableKdTree<f64, 2> =
        ImmutableKdTree::new_from_slice(&pts).expect("kiddo ImmutableKdTree build");

    let (smx, smy) = mean_xy_slots(slots);
    let (dmx, dmy) = mean_xy_dets(detections);
    let init_dx = smx - dmx;
    let init_dy = smy - dmy;
    let init_norm = (init_dx * init_dx + init_dy * init_dy).sqrt();
    let (mut tx, mut ty) = if init_norm > 3.5 {
        let sc = 3.5 / init_norm;
        (init_dx * sc, init_dy * sc)
    } else {
        (init_dx, init_dy)
    };
    let mut theta = 0.0_f64;
    let max_skew = 0.12_f64; // ~7 deg cap to keep ICP well-behaved on rows

    let mut corres: Vec<(f64, usize, usize)> = Vec::with_capacity(detections.len());

    for iter in 0..25usize {
        corres.clear();
        let gate_m = (3.0 - 0.12 * (iter as f64)).max(0.55);
        let gate_sq = gate_m * gate_m;
        let c = theta.cos();
        let s = theta.sin();

        for (di, d) in detections.iter().enumerate() {
            let qx = c * d.x_m - s * d.y_m + tx;
            let qy = s * d.x_m + c * d.y_m + ty;
            let nearest = tree
                .query(&[qx, qy])
                .nearest_one::<SquaredEuclidean<f64>>()
                .execute();
            if nearest.distance <= gate_sq {
                corres.push((nearest.distance, di, nearest.item as usize));
            }
        }
        if corres.len() < 2 {
            break;
        }
        corres.sort_by(|a, b| a.0.total_cmp(&b.0));
        let keep = ((corres.len() * 4) / 5).max(2);
        let slice = &corres[..keep];

        // Closed-form 2D rigid step on original detections -> target slots.
        let inv_k = 1.0 / (slice.len() as f64);
        let (mut qmx, mut qmy, mut pmx, mut pmy) = (0.0, 0.0, 0.0, 0.0);
        for &(_, di, si) in slice {
            qmx += detections[di].x_m;
            qmy += detections[di].y_m;
            pmx += slots[si].x_m;
            pmy += slots[si].y_m;
        }
        qmx *= inv_k;
        qmy *= inv_k;
        pmx *= inv_k;
        pmy *= inv_k;

        let (mut cs, mut sn) = (0.0, 0.0);
        for &(_, di, si) in slice {
            let dqx = detections[di].x_m - qmx;
            let dqy = detections[di].y_m - qmy;
            let dpx = slots[si].x_m - pmx;
            let dpy = slots[si].y_m - pmy;
            cs += dqx * dpx + dqy * dpy;
            sn += dqx * dpy - dqy * dpx;
        }
        let new_theta = sn.atan2(cs).clamp(-max_skew, max_skew);
        let nc = new_theta.cos();
        let ns = new_theta.sin();
        let new_tx = pmx - (nc * qmx - ns * qmy);
        let new_ty = pmy - (ns * qmx + nc * qmy);

        let delta = ((new_tx - tx).powi(2) + (new_ty - ty).powi(2)).sqrt()
            + (new_theta - theta).abs() * 10.0;
        theta = new_theta;
        tx = new_tx;
        ty = new_ty;
        if delta < 1e-5 {
            break;
        }
    }

    let c = theta.cos();
    let s = theta.sin();
    let gate_sq = max_match_m * max_match_m;
    let mut final_cands: Vec<(f64, usize, usize)> = Vec::with_capacity(detections.len());
    for (di, d) in detections.iter().enumerate() {
        let qx = c * d.x_m - s * d.y_m + tx;
        let qy = s * d.x_m + c * d.y_m + ty;
        let nearest = tree
            .query(&[qx, qy])
            .nearest_one::<SquaredEuclidean<f64>>()
            .execute();
        if nearest.distance <= gate_sq {
            final_cands.push((nearest.distance, di, nearest.item as usize));
        }
    }
    resolve_greedy_1to1(slots, detections, &mut final_cands)
}

/// 2D Kabsch / Procrustes SVD-ICP using `nalgebra::Matrix2::svd` with centroid pre-alignment.
///
/// Initializes translation from detection-to-slot centroid offset (clamped to `3.5 m`),
/// then iterates trimmed SVD-Kabsch updates using fast sorted-X nearest-slot search.
pub fn nalgebra_svd_icp_align(
    slots: &[PlantingSlot],
    detections: &[TrunkDetection],
    max_match_m: f64,
) -> MatchPairs {
    if slots.len() < 2 || detections.is_empty() {
        return Vec::new();
    }

    // Build X-sorted index of slots for O(log N) 2D nearest-neighbor search without external tree.
    let mut sorted_slots: Vec<(f64, f64, usize)> = slots
        .iter()
        .enumerate()
        .map(|(i, s)| (s.x_m, s.y_m, i))
        .collect();
    sorted_slots.sort_by(|a, b| a.0.total_cmp(&b.0));

    // Fair centroid pre-alignment (clamped to 3.5 m) so SVD-ICP gets a strong initial guess.
    let (smx, smy) = mean_xy_slots(slots);
    let (dmx, dmy) = mean_xy_dets(detections);
    let init_dx = smx - dmx;
    let init_dy = smy - dmy;
    let init_norm = (init_dx * init_dx + init_dy * init_dy).sqrt();
    let (mut tx, mut ty) = if init_norm > 3.5 {
        let sc = 3.5 / init_norm;
        (init_dx * sc, init_dy * sc)
    } else {
        (init_dx, init_dy)
    };
    let mut rot = Matrix2::<f64>::identity();
    let max_skew = 0.12_f64;

    let mut corres: Vec<(f64, usize, usize)> = Vec::with_capacity(detections.len());

    for iter in 0..25usize {
        corres.clear();
        let gate_m = (3.0 - 0.12 * (iter as f64)).max(0.55);
        let gate_sq = gate_m * gate_m;

        for (di, d) in detections.iter().enumerate() {
            let qx = rot[(0, 0)] * d.x_m + rot[(0, 1)] * d.y_m + tx;
            let qy = rot[(1, 0)] * d.x_m + rot[(1, 1)] * d.y_m + ty;
            if let Some((d2, si)) = nearest_slot_sorted(&sorted_slots, qx, qy, gate_m, gate_sq) {
                corres.push((d2, di, si));
            }
        }
        if corres.len() < 2 {
            break;
        }
        corres.sort_by(|a, b| a.0.total_cmp(&b.0));
        let keep = ((corres.len() * 4) / 5).max(2);
        let slice = &corres[..keep];

        let inv_k = 1.0 / (slice.len() as f64);
        let (mut qmx, mut qmy, mut pmx, mut pmy) = (0.0, 0.0, 0.0, 0.0);
        for &(_, di, si) in slice {
            qmx += detections[di].x_m;
            qmy += detections[di].y_m;
            pmx += slots[si].x_m;
            pmy += slots[si].y_m;
        }
        qmx *= inv_k;
        qmy *= inv_k;
        pmx *= inv_k;
        pmy *= inv_k;

        // 2x2 cross-covariance H = sum (q - qm) * (p - pm)^T, solved via nalgebra SVD.
        let mut h = Matrix2::<f64>::zeros();
        for &(_, di, si) in slice {
            let dqx = detections[di].x_m - qmx;
            let dqy = detections[di].y_m - qmy;
            let dpx = slots[si].x_m - pmx;
            let dpy = slots[si].y_m - pmy;
            h[(0, 0)] += dqx * dpx;
            h[(0, 1)] += dqx * dpy;
            h[(1, 0)] += dqy * dpx;
            h[(1, 1)] += dqy * dpy;
        }

        let svd = h.svd(true, true);
        let (Some(u), Some(v_t)) = (svd.u, svd.v_t) else {
            break;
        };
        let mut r_mat = v_t.transpose() * u.transpose();
        if r_mat.determinant() < 0.0 {
            let mut v = v_t.transpose();
            v[(0, 1)] = -v[(0, 1)];
            v[(1, 1)] = -v[(1, 1)];
            r_mat = v * u.transpose();
        }
        let angle = r_mat[(1, 0)].atan2(r_mat[(0, 0)]).clamp(-max_skew, max_skew);
        let c = angle.cos();
        let s = angle.sin();
        let new_rot = Matrix2::new(c, -s, s, c);
        let new_tx = pmx - (new_rot[(0, 0)] * qmx + new_rot[(0, 1)] * qmy);
        let new_ty = pmy - (new_rot[(1, 0)] * qmx + new_rot[(1, 1)] * qmy);

        let delta = ((new_tx - tx).powi(2) + (new_ty - ty).powi(2)).sqrt()
            + (new_rot[(1, 0)] - rot[(1, 0)]).abs() * 10.0;
        rot = new_rot;
        tx = new_tx;
        ty = new_ty;
        if delta < 1e-5 {
            break;
        }
    }

    let gate_sq = max_match_m * max_match_m;
    let mut final_cands: Vec<(f64, usize, usize)> = Vec::with_capacity(detections.len());
    for (di, d) in detections.iter().enumerate() {
        let qx = rot[(0, 0)] * d.x_m + rot[(0, 1)] * d.y_m + tx;
        let qy = rot[(1, 0)] * d.x_m + rot[(1, 1)] * d.y_m + ty;
        if let Some((d2, si)) = nearest_slot_sorted(&sorted_slots, qx, qy, max_match_m, gate_sq) {
            final_cands.push((d2, di, si));
        }
    }
    resolve_greedy_1to1(slots, detections, &mut final_cands)
}

/// Optimal 1-to-1 bipartite assignment via `pathfinding::kuhn_munkres::kuhn_munkres_min`
/// on raw ENU coordinates with gated distance matrix (`max_match_m`).
pub fn hungarian_raw_align(
    slots: &[PlantingSlot],
    detections: &[TrunkDetection],
    max_match_m: f64,
) -> MatchPairs {
    let det_xy: Vec<(f64, f64)> = detections.iter().map(|d| (d.x_m, d.y_m)).collect();
    hungarian_from_xy(slots, detections, &det_xy, max_match_m)
}

/// Shift- and heading-compensated Hungarian assignment via `pathfinding::kuhn_munkres_min`.
///
/// Estimates global rigid alignment via centroid offset + principal-axis (PCA) heading
/// alignment, then runs optimal gated bipartite matching at `max_match_m`.
pub fn hungarian_shift_comp_align(
    slots: &[PlantingSlot],
    detections: &[TrunkDetection],
    max_match_m: f64,
) -> MatchPairs {
    if slots.len() < 2 || detections.is_empty() {
        return Vec::new();
    }
    let det_xy = prealign_centroid_pca(slots, detections);
    hungarian_from_xy(slots, detections, &det_xy, max_match_m)
}

/// Standard DTW sequence alignment via `dtw_rs::dtw_with_distance` (without gap/spurious skipping).
///
/// Applies fair centroid + PCA heading pre-alignment, sorts detections along the row chord,
/// computes the exact DTW warping path on 2D Euclidean distance, and extracts best 1-to-1
/// pairs within `max_match_m`.
pub fn dtw_standard_align(
    slots: &[PlantingSlot],
    detections: &[TrunkDetection],
    max_match_m: f64,
) -> MatchPairs {
    if slots.len() < 2 || detections.is_empty() {
        return Vec::new();
    }

    let aligned_xy = prealign_centroid_pca(slots, detections);
    let (tx, ty) = row_chord_unit(slots);
    let ax0 = slots[0].x_m;
    let ay0 = slots[0].y_m;

    let mut ordered_dets: Vec<(f64, usize, [f64; 2])> = aligned_xy
        .iter()
        .enumerate()
        .map(|(di, &(x, y))| {
            let s = (x - ax0) * tx + (y - ay0) * ty;
            (s, di, [x, y])
        })
        .collect();
    ordered_dets.sort_by(|a, b| a.0.total_cmp(&b.0));

    let det_pts: Vec<[f64; 2]> = ordered_dets.iter().map(|d| d.2).collect();
    let slot_pts: Vec<[f64; 2]> = slots.iter().map(|s| [s.x_m, s.y_m]).collect();

    let sol = dtw_with_distance(&det_pts, &slot_pts, |a: &[f64; 2], b: &[f64; 2]| {
        let dx = a[0] - b[0];
        let dy = a[1] - b[1];
        (dx * dx + dy * dy).sqrt()
    });

    // Standard DTW warps every point (many-to-one across gaps/spurious posts).
    // Extract the tightest 1-to-1 assignments from the warping path within max_match_m.
    let gate_sq = max_match_m * max_match_m;
    let mut cands: Vec<(f64, usize, usize)> = Vec::with_capacity(sol.path().len());
    for (pi, pj) in sol.path() {
        let a = det_pts[pi];
        let b = slot_pts[pj];
        let dx = a[0] - b[0];
        let dy = a[1] - b[1];
        let d2 = dx * dx + dy * dy;
        if d2 <= gate_sq {
            cands.push((d2, ordered_dets[pi].1, pj));
        }
    }
    resolve_greedy_1to1(slots, detections, &mut cands)
}

fn hungarian_from_xy(
    slots: &[PlantingSlot],
    detections: &[TrunkDetection],
    det_xy: &[(f64, f64)],
    max_match_m: f64,
) -> MatchPairs {
    let m = detections.len();
    let n = slots.len();
    if m == 0 || n == 0 {
        return Vec::new();
    }
    // Scale metres to integer tenths of a millimetre; cap at gate_cost so unmatched items
    // pay a flat dummy penalty instead of distorting valid local assignments.
    let scale = 10_000.0_f64;
    let gate_sq = max_match_m * max_match_m;
    let gate_cost = (max_match_m * scale).round() as i64 + 1;

    let mut pairs = Vec::with_capacity(m.min(n));
    if m <= n {
        let mut weights = Matrix::new(m, n, gate_cost);
        for (i, &(dx_p, dy_p)) in det_xy.iter().enumerate() {
            for (j, s) in slots.iter().enumerate() {
                let dx = dx_p - s.x_m;
                let dy = dy_p - s.y_m;
                let d2 = dx * dx + dy * dy;
                if d2 <= gate_sq {
                    weights[(i, j)] = (d2.sqrt() * scale).round() as i64;
                }
            }
        }
        let (_, assign) = kuhn_munkres_min(&weights);
        for (i, j) in assign.into_iter().enumerate() {
            if weights[(i, j)] < gate_cost {
                pairs.push((detections[i].detection_id, slots[j].slot_id));
            }
        }
    } else {
        // Transpose so rows <= cols as required by pathfinding::kuhn_munkres_min.
        let mut weights = Matrix::new(n, m, gate_cost);
        for (j, s) in slots.iter().enumerate() {
            for (i, &(dx_p, dy_p)) in det_xy.iter().enumerate() {
                let dx = dx_p - s.x_m;
                let dy = dy_p - s.y_m;
                let d2 = dx * dx + dy * dy;
                if d2 <= gate_sq {
                    weights[(j, i)] = (d2.sqrt() * scale).round() as i64;
                }
            }
        }
        let (_, assign) = kuhn_munkres_min(&weights);
        for (j, i) in assign.into_iter().enumerate() {
            if weights[(j, i)] < gate_cost {
                pairs.push((detections[i].detection_id, slots[j].slot_id));
            }
        }
    }
    pairs
}

fn resolve_greedy_1to1(
    slots: &[PlantingSlot],
    detections: &[TrunkDetection],
    cands: &mut [(f64, usize, usize)],
) -> MatchPairs {
    cands.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut used_det = vec![false; detections.len()];
    let mut used_slot = vec![false; slots.len()];
    let mut out = Vec::with_capacity(cands.len().min(slots.len()));
    for &(_, di, si) in cands.iter() {
        if !used_det[di] && !used_slot[si] {
            used_det[di] = true;
            used_slot[si] = true;
            out.push((detections[di].detection_id, slots[si].slot_id));
        }
    }
    out
}

fn nearest_slot_sorted(
    sorted_slots: &[(f64, f64, usize)],
    qx: f64,
    qy: f64,
    gate_m: f64,
    gate_sq: f64,
) -> Option<(f64, usize)> {
    let n = sorted_slots.len();
    let mid = sorted_slots.partition_point(|s| s.0 < qx);
    let mut best_d2 = gate_sq;
    let mut best_si: Option<usize> = None;

    let mut r = mid;
    while r < n {
        let dx = sorted_slots[r].0 - qx;
        if dx > gate_m {
            break;
        }
        let dy = sorted_slots[r].1 - qy;
        let d2 = dx * dx + dy * dy;
        if d2 <= best_d2 {
            best_d2 = d2;
            best_si = Some(sorted_slots[r].2);
        }
        r += 1;
    }

    let mut l = mid;
    while l > 0 {
        l -= 1;
        let dx = qx - sorted_slots[l].0;
        if dx > gate_m {
            break;
        }
        let dy = sorted_slots[l].1 - qy;
        let d2 = dx * dx + dy * dy;
        if d2 <= best_d2 {
            best_d2 = d2;
            best_si = Some(sorted_slots[l].2);
        }
    }

    best_si.map(|si| (best_d2, si))
}

fn mean_xy_slots(slots: &[PlantingSlot]) -> (f64, f64) {
    let inv = 1.0 / (slots.len().max(1) as f64);
    let mut sx = 0.0;
    let mut sy = 0.0;
    for s in slots {
        sx += s.x_m;
        sy += s.y_m;
    }
    (sx * inv, sy * inv)
}

fn mean_xy_dets(dets: &[TrunkDetection]) -> (f64, f64) {
    let inv = 1.0 / (dets.len().max(1) as f64);
    let mut sx = 0.0;
    let mut sy = 0.0;
    for d in dets {
        sx += d.x_m;
        sy += d.y_m;
    }
    (sx * inv, sy * inv)
}

fn row_chord_unit(slots: &[PlantingSlot]) -> (f64, f64) {
    let dx = slots[slots.len() - 1].x_m - slots[0].x_m;
    let dy = slots[slots.len() - 1].y_m - slots[0].y_m;
    let len = (dx * dx + dy * dy).sqrt().max(1e-9);
    (dx / len, dy / len)
}

/// Computes dominant principal-axis angle of a 2D point cloud (aligned with forward direction).
fn principal_axis_angle(pts: impl Iterator<Item = (f64, f64)>, mx: f64, my: f64) -> f64 {
    let (mut cxx, mut cxy, mut cyy) = (0.0, 0.0, 0.0);
    for (x, y) in pts {
        let dx = x - mx;
        let dy = y - my;
        cxx += dx * dx;
        cxy += dx * dy;
        cyy += dy * dy;
    }
    0.5 * (2.0 * cxy).atan2(cxx - cyy)
}

/// Pre-aligns detections to slots using centroid translation + PCA principal-axis rotation.
fn prealign_centroid_pca(slots: &[PlantingSlot], dets: &[TrunkDetection]) -> Vec<(f64, f64)> {
    let (smx, smy) = mean_xy_slots(slots);
    let (dmx, dmy) = mean_xy_dets(dets);

    let slot_ang = principal_axis_angle(slots.iter().map(|s| (s.x_m, s.y_m)), smx, smy);
    let det_ang = principal_axis_angle(dets.iter().map(|d| (d.x_m, d.y_m)), dmx, dmy);
    let mut dtheta = wrap_angle(slot_ang - det_ang);
    if dtheta > 0.5 * PI {
        dtheta -= PI;
    } else if dtheta < -0.5 * PI {
        dtheta += PI;
    }
    dtheta = dtheta.clamp(-0.12, 0.12);

    let c = dtheta.cos();
    let s = dtheta.sin();
    dets.iter()
        .map(|d| {
            let lx = d.x_m - dmx;
            let ly = d.y_m - dmy;
            (c * lx - s * ly + smx, s * lx + c * ly + smy)
        })
        .collect()
}

#[inline]
fn wrap_angle(mut a: f64) -> f64 {
    while a > PI {
        a -= TAU;
    }
    while a <= -PI {
        a += TAU;
    }
    a
}

/// Classic brute-force position-only Monte Carlo Localization (MCL) particle filter.
///
/// Uses the same motion model, Huberized position likelihood, adaptive tempering,
/// and systematic resampling as `SeeTreeFilter`, but performs naive `O(N_p * N_obs * N_slots)`
/// linear nearest-slot scan without spatial hashing and ignores trunk caliper widths.
pub struct NaiveBruteForcePf {
    cfg: SeeTreeConfig,
    slots: Vec<(f64, f64, u32)>,
    particles: Vec<Particle>,
    rng: Rng,
    in_headland: bool,
    matched_row_id: Option<u32>,
    prev_log_w: Vec<f64>,
    step_ll: Vec<f64>,
    trial_w: Vec<f64>,
    particle_row: Vec<Option<u32>>,
    particle_matches: Vec<u16>,
}

impl NaiveBruteForcePf {
    pub fn new(
        slots: &[PlantingSlot],
        init_pose: Pose2D,
        init_std: PoseStd,
        num_particles: usize,
        seed: u64,
        cfg: SeeTreeConfig,
    ) -> Self {
        let mut rng = Rng::new(seed);
        let inv_n = 1.0 / (num_particles as f64);
        let mut particles = Vec::with_capacity(num_particles);
        for _ in 0..num_particles {
            particles.push(Particle {
                x_m: init_pose.x_m + rng.next_gaussian() * init_std.x_m,
                y_m: init_pose.y_m + rng.next_gaussian() * init_std.y_m,
                theta_rad: wrap_angle(init_pose.theta_rad + rng.next_gaussian() * init_std.theta_rad),
                weight: inv_n,
            });
        }
        let compact_slots = slots.iter().map(|s| (s.x_m, s.y_m, s.row_id)).collect();
        Self {
            cfg,
            slots: compact_slots,
            particles,
            rng,
            in_headland: false,
            matched_row_id: None,
            prev_log_w: vec![0.0; num_particles],
            step_ll: vec![0.0; num_particles],
            trial_w: vec![0.0; num_particles],
            particle_row: vec![None; num_particles],
            particle_matches: vec![0; num_particles],
        }
    }

    pub fn predict(&mut self, odom: OdomStep) {
        let entering_headland = odom.in_headland && !self.in_headland;
        self.in_headland = odom.in_headland;
        if entering_headland {
            self.matched_row_id = None;
        }
        let trans_mag = (odom.ds_m * odom.ds_m + odom.dlat_m * odom.dlat_m).sqrt();
        let rot_mag = odom.dtheta_rad.abs();
        if trans_mag == 0.0 && rot_mag == 0.0 {
            return;
        }
        let base_scale = (trans_mag + 0.5 * rot_mag).max(0.04).sqrt();
        let noise_scale = if self.in_headland {
            base_scale * self.cfg.headland_noise_scale
        } else {
            base_scale
        };
        let sig_s = self.cfg.sigma_s_m * noise_scale;
        let sig_lat = self.cfg.sigma_lat_m * noise_scale;
        let sig_theta = self.cfg.sigma_theta_rad * noise_scale;

        for p in &mut self.particles {
            let ds = odom.ds_m + self.rng.next_gaussian() * sig_s;
            let dlat = odom.dlat_m + self.rng.next_gaussian() * sig_lat;
            let dtheta = odom.dtheta_rad + self.rng.next_gaussian() * sig_theta;
            let theta_mid = p.theta_rad + 0.5 * dtheta;
            let c = theta_mid.cos();
            let s = theta_mid.sin();
            p.x_m += c * ds - s * dlat;
            p.y_m += s * ds + c * dlat;
            p.theta_rad = wrap_angle(p.theta_rad + dtheta);
        }
    }

    pub fn update(&mut self, obs: &[LocalTrunkObs]) -> PoseEstimate {
        if obs.is_empty() {
            return self.estimate();
        }
        let n = self.particles.len();
        let max_dist_sq = self.cfg.max_obs_dist_m * self.cfg.max_obs_dist_m;
        let inv_sigma_pos = 1.0 / self.cfg.sigma_pos_m;
        let outlier_floor = self.cfg.outlier_nll_floor;

        let mut min_ll = f64::INFINITY;
        let mut max_ll = f64::NEG_INFINITY;

        for i in 0..n {
            let p = self.particles[i];
            let c = p.theta_rad.cos();
            let s = p.theta_rad.sin();
            let mut ll = 0.0;
            let mut best_row: Option<u32> = None;
            let mut row_counts: [(u32, u16); 4] = [(0, 0); 4];
            let mut rc_len = 0usize;
            let mut total_matches = 0u16;

            for o in obs {
                let wx = p.x_m + c * o.x_m - s * o.y_m;
                let wy = p.y_m + s * o.x_m + c * o.y_m;
                let conf = (o.confidence as f64).clamp(0.2, 1.0);

                // Naive O(N_slots) brute-force linear nearest-slot scan (no spatial grid, no width).
                let mut best_d2 = max_dist_sq;
                let mut matched_rid: Option<u32> = None;
                for &(sx, sy, rid) in &self.slots {
                    let dx = wx - sx;
                    let dy = wy - sy;
                    let d2 = dx * dx + dy * dy;
                    if d2 <= best_d2 {
                        best_d2 = d2;
                        matched_rid = Some(rid);
                    }
                }

                let nll = if let Some(rid) = matched_rid {
                    let r = best_d2.sqrt() * inv_sigma_pos;
                    let h = if r <= 2.5 {
                        0.5 * r * r
                    } else {
                        2.5 * (r - 1.25)
                    };
                    if h < outlier_floor {
                        total_matches = total_matches.saturating_add(1);
                        let mut found = false;
                        for entry in &mut row_counts[..rc_len] {
                            if entry.0 == rid {
                                entry.1 += 1;
                                found = true;
                                break;
                            }
                        }
                        if !found && rc_len < row_counts.len() {
                            row_counts[rc_len] = (rid, 1);
                            rc_len += 1;
                        }
                        h
                    } else {
                        outlier_floor
                    }
                } else {
                    outlier_floor
                };
                ll -= conf * nll;
            }

            let mut dom_cnt = 0u16;
            for &(rid, cnt) in &row_counts[..rc_len] {
                if cnt > dom_cnt {
                    dom_cnt = cnt;
                    best_row = Some(rid);
                }
            }
            self.step_ll[i] = ll;
            self.particle_row[i] = best_row;
            self.particle_matches[i] = total_matches;
            if ll < min_ll {
                min_ll = ll;
            }
            if ll > max_ll {
                max_ll = ll;
            }
        }

        for i in 0..n {
            let w = self.particles[i].weight;
            self.prev_log_w[i] = if w > 1e-300 { w.ln() } else { -700.0 };
        }

        let n_f = n as f64;
        let min_step_n_eff = (0.08 * n_f).max(2.0).min(0.5 * n_f);
        let mut n_eff = eval_tempered(&self.prev_log_w, &self.step_ll, 1.0, &mut self.trial_w);
        if n > 2 && n_eff < min_step_n_eff && (max_ll - min_ll) > 1e-9 {
            let (mut lo, mut hi, mut best_a) = (0.05, 1.0, 0.05);
            for _ in 0..8 {
                let mid = 0.5 * (lo + hi);
                let eff = eval_tempered(&self.prev_log_w, &self.step_ll, mid, &mut self.trial_w);
                if eff >= min_step_n_eff {
                    best_a = mid;
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            n_eff = eval_tempered(&self.prev_log_w, &self.step_ll, best_a, &mut self.trial_w);
        }

        for i in 0..n {
            self.particles[i].weight = self.trial_w[i];
        }

        // Update matched_row_id via weighted votes.
        let mut votes: Vec<(u32, f64)> = Vec::new();
        let mut weighted_matches = 0.0;
        let mut total_vote_w = 0.0;
        for i in 0..n {
            let w = self.particles[i].weight;
            let m = self.particle_matches[i] as f64;
            weighted_matches += w * m;
            if let Some(rid) = self.particle_row[i] {
                if m > 0.0 {
                    let vw = w * m;
                    total_vote_w += vw;
                    if let Some(v) = votes.iter_mut().find(|v| v.0 == rid) {
                        v.1 += vw;
                    } else {
                        votes.push((rid, vw));
                    }
                }
            }
        }
        if let Some(&(best_rid, best_w)) = votes.iter().max_by(|a, b| a.1.total_cmp(&b.1)) {
            let share = best_w / total_vote_w.max(1e-12);
            if self.in_headland {
                if weighted_matches >= 1.75 && share >= 0.45 {
                    self.in_headland = false;
                    self.matched_row_id = Some(best_rid);
                }
            } else if weighted_matches >= 0.75 && share >= 0.35 {
                self.matched_row_id = Some(best_rid);
            }
        }

        let est = self.estimate_with_neff(n_eff);

        if n > 1 && n_eff < self.cfg.resample_ratio * n_f {
            let inv_n = 1.0 / n_f;
            let u0 = self.rng.next_f64() * inv_n;
            let mut cdf = self.particles[0].weight;
            let mut idx = 0usize;
            let mut next = Vec::with_capacity(n);
            for m in 0..n {
                let u = u0 + (m as f64) * inv_n;
                while u > cdf && idx + 1 < n {
                    idx += 1;
                    cdf += self.particles[idx].weight;
                }
                let mut p = self.particles[idx];
                p.weight = inv_n;
                next.push(p);
            }
            self.particles = next;
        }

        est
    }

    pub fn estimate(&self) -> PoseEstimate {
        let sum_w2: f64 = self.particles.iter().map(|p| p.weight * p.weight).sum();
        let n_eff = if sum_w2 > 0.0 { 1.0 / sum_w2 } else { 0.0 };
        self.estimate_with_neff(n_eff)
    }

    fn estimate_with_neff(&self, n_eff: f64) -> PoseEstimate {
        let (mut xm, mut ym, mut ss, mut cs) = (0.0, 0.0, 0.0, 0.0);
        for p in &self.particles {
            xm += p.weight * p.x_m;
            ym += p.weight * p.y_m;
            ss += p.weight * p.theta_rad.sin();
            cs += p.weight * p.theta_rad.cos();
        }
        let tm = ss.atan2(cs);
        let (mut vx, mut vy, mut vt) = (0.0, 0.0, 0.0);
        for p in &self.particles {
            let dx = p.x_m - xm;
            let dy = p.y_m - ym;
            let dt = wrap_angle(p.theta_rad - tm);
            vx += p.weight * dx * dx;
            vy += p.weight * dy * dy;
            vt += p.weight * dt * dt;
        }
        PoseEstimate {
            pose: Pose2D {
                x_m: xm,
                y_m: ym,
                theta_rad: tm,
            },
            std: PoseStd {
                x_m: vx.max(0.0).sqrt(),
                y_m: vy.max(0.0).sqrt(),
                theta_rad: vt.max(0.0).sqrt(),
            },
            n_eff,
            matched_row_id: self.matched_row_id,
            in_headland: self.in_headland,
        }
    }
}

fn eval_tempered(prev_log_w: &[f64], step_ll: &[f64], alpha: f64, out_w: &mut [f64]) -> f64 {
    let n = prev_log_w.len();
    let mut max_lw = f64::NEG_INFINITY;
    for i in 0..n {
        let lw = prev_log_w[i] + alpha * step_ll[i];
        if lw > max_lw {
            max_lw = lw;
        }
    }
    let mut sum_w = 0.0;
    for i in 0..n {
        let w = (prev_log_w[i] + alpha * step_ll[i] - max_lw).exp();
        out_w[i] = w;
        sum_w += w;
    }
    if sum_w <= 0.0 || !sum_w.is_finite() {
        let inv_n = 1.0 / (n as f64);
        out_w.fill(inv_n);
        return n as f64;
    }
    let inv = 1.0 / sum_w;
    let mut sum_w2 = 0.0;
    for w in out_w.iter_mut() {
        *w *= inv;
        sum_w2 += (*w) * (*w);
    }
    if sum_w2 > 0.0 {
        1.0 / sum_w2
    } else {
        n as f64
    }
}
