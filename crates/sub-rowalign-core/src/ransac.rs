//! Stage 1 — 1D along-track RANSAC + 2D SE(2) Kabsch closed-form RANSAC
//! with MLESAC scoring, trimmed least-squares refinement, and deterministic SplitMix64 sampling.

use alloc::vec::Vec;

use crate::frame::{RowCoord, RowFrame};
use crate::types::{AlignConfig, PlantingSlot, TrunkDetection};

/// Deterministic SplitMix64 PRNG for reproducible RANSAC sampling.
#[derive(Clone, Copy, Debug)]
pub(crate) struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    #[inline]
    pub const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    #[inline]
    pub fn gen_range(&mut self, bound: usize) -> usize {
        debug_assert!(bound > 0);
        (self.next_u64() as usize) % bound
    }
}

/// 2D planar rigid transform `p' = R(theta) * p + (tx, ty)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Se2Transform {
    pub theta_rad: f64,
    pub cos_t: f64,
    pub sin_t: f64,
    pub tx_m: f64,
    pub ty_m: f64,
}

impl Se2Transform {
    #[inline]
    pub fn identity() -> Self {
        Self {
            theta_rad: 0.0,
            cos_t: 1.0,
            sin_t: 0.0,
            tx_m: 0.0,
            ty_m: 0.0,
        }
    }

    #[inline]
    pub fn from_angle_translation(theta_rad: f64, tx_m: f64, ty_m: f64) -> Self {
        Self {
            theta_rad,
            cos_t: libm::cos(theta_rad),
            sin_t: libm::sin(theta_rad),
            tx_m,
            ty_m,
        }
    }

    #[inline]
    pub fn apply(&self, x: f64, y: f64) -> (f64, f64) {
        (
            self.cos_t * x - self.sin_t * y + self.tx_m,
            self.sin_t * x + self.cos_t * y + self.ty_m,
        )
    }
}

/// Output of Stage 1 global row-frame registration.
#[derive(Clone, Copy, Debug)]
pub struct Stage1Estimate {
    /// Global along-track shift `delta_s` in metres (`s_aligned ≈ s_raw + row_shift_m`).
    pub row_shift_m: f64,
    /// Estimated heading skew residual in radians (`0.0` when 1D model is selected).
    pub heading_residual_rad: f64,
    /// Fraction of detections supporting the winning consensus model in `[0.0, 1.0]`.
    pub inlier_ratio: f64,
    /// Selected 2D SE(2) rigid transform (if `use_se2` is true).
    pub se2: Se2Transform,
    /// Whether Stage 2 & Stage 3 should transform detections with `se2` rather than 1D `row_shift_m`.
    pub use_se2: bool,
}

#[derive(Clone, Copy, Debug)]
struct DetItem {
    x_m: f64,
    y_m: f64,
    s_raw: f64,
    n_raw: f64,
    caliper_m: f32,
}

#[derive(Clone, Copy, Debug)]
struct Score {
    inliers: usize,
    mlesac: f64,
    residual_sum: f64,
}

impl Score {
    #[inline]
    fn zero() -> Self {
        Self {
            inliers: 0,
            mlesac: 0.0,
            residual_sum: 0.0,
        }
    }

    #[inline]
    fn is_better_than(self, other: Self) -> bool {
        if (self.mlesac - other.mlesac) > 1e-9 {
            true
        } else if (other.mlesac - self.mlesac) > 1e-9 {
            false
        } else {
            self.inliers > other.inliers
                || (self.inliers == other.inliers && self.residual_sum < other.residual_sum)
        }
    }
}

#[inline]
fn inlier_reward(
    ds: f64,
    dn: f64,
    tol: f64,
    max_n: f64,
    det_cal: f32,
    slot: &PlantingSlot,
    cal_sigma: f64,
) -> f64 {
    let geom_norm2 = ((ds * ds) / (tol * tol) + (dn * dn) / (max_n * max_n)).min(1.5);
    let cal_norm2 = if det_cal.is_finite()
        && det_cal > 0.0
        && slot.has_valid_caliper()
        && cal_sigma > 0.0
    {
        let z = (libm::fabs(det_cal as f64 - slot.prior_caliper_m as f64) / cal_sigma).min(2.5);
        let zn = z / 2.5;
        zn * zn
    } else {
        0.0
    };
    (1.0 - 0.35 * geom_norm2 - 0.30 * cal_norm2).max(0.1)
}

/// Runs Stage 1 (1D along-track RANSAC + 2D SE(2) Kabsch RANSAC with trimmed LS refinement).
pub fn estimate_row_transform(
    frame: &RowFrame,
    detections: &[TrunkDetection],
    raw_coords: &[RowCoord],
    cfg: &AlignConfig,
    spacing_m: f64,
) -> Stage1Estimate {
    if detections.is_empty() {
        return Stage1Estimate {
            row_shift_m: 0.0,
            heading_residual_rad: 0.0,
            inlier_ratio: 0.0,
            se2: Se2Transform::identity(),
            use_se2: false,
        };
    }

    let inlier_tol_m = if cfg.ransac_inlier_tol_m > 0.0 {
        cfg.ransac_inlier_tol_m
    } else {
        0.25 * spacing_m
    };

    // Build detection list sorted by raw along-track coordinate s_raw.
    let mut items: Vec<DetItem> = Vec::with_capacity(detections.len());
    for (det, rc) in detections.iter().zip(raw_coords.iter()) {
        items.push(DetItem {
            x_m: det.x_m,
            y_m: det.y_m,
            s_raw: rc.along_track_m,
            n_raw: rc.cross_track_m,
            caliper_m: det.caliper_m,
        });
    }
    items.sort_by(|a, b| a.s_raw.total_cmp(&b.s_raw));

    let mut rng = SplitMix64::new(cfg.seed);

    // Part A: 1D along-track RANSAC (known row, zero rotation).
    let (shift_1d, score_1d) = run_1d_ransac(frame, &items, cfg, inlier_tol_m, &mut rng);

    // Part B: 2D SE(2) Kabsch RANSAC + trimmed least squares.
    let se2_candidate = if cfg.enable_se2_ransac && items.len() >= 4 {
        run_se2_ransac(frame, &items, cfg, spacing_m, inlier_tol_m, &mut rng)
    } else {
        None
    };

    let total_dets = detections.len() as f64;

    if let Some((se2_xf, score_se2)) = se2_candidate {
        let rms_1d = if score_1d.inliers > 0 {
            libm::sqrt(score_1d.residual_sum / score_1d.inliers as f64)
        } else {
            f64::INFINITY
        };
        let rms_se2 = if score_se2.inliers > 0 {
            libm::sqrt(score_se2.residual_sum / score_se2.inliers as f64)
        } else {
            f64::INFINITY
        };

        // Adopt SE(2) when it explains strictly more inliers, OR on a row with >= 6 inliers
        // when it significantly reduces residual RMS with a non-trivial heading angle.
        let use_se2 = score_se2.inliers > score_1d.inliers
            || (score_se2.inliers == score_1d.inliers
                && score_se2.inliers >= 6
                && libm::fabs(se2_xf.theta_rad) >= 0.003
                && rms_se2 < 0.85 * rms_1d);

        if use_se2 {
            let mid_s = 0.5 * frame.total_length_m();
            let (mx, my, _, _) = frame.sample_at_s(mid_s);
            let (tx, ty) = se2_xf.apply(mx, my);
            let mid_after = frame.project_unchecked(tx, ty);
            let row_shift_m = mid_after.along_track_m - mid_s;

            return Stage1Estimate {
                row_shift_m,
                heading_residual_rad: se2_xf.theta_rad,
                inlier_ratio: (score_se2.inliers as f64 / total_dets).clamp(0.0, 1.0),
                se2: se2_xf,
                use_se2: true,
            };
        }
    }

    Stage1Estimate {
        row_shift_m: shift_1d,
        heading_residual_rad: 0.0,
        inlier_ratio: (score_1d.inliers as f64 / total_dets).clamp(0.0, 1.0),
        se2: Se2Transform::identity(),
        use_se2: false,
    }
}

fn run_1d_ransac(
    frame: &RowFrame,
    items: &[DetItem],
    cfg: &AlignConfig,
    inlier_tol_m: f64,
    rng: &mut SplitMix64,
) -> (f64, Score) {
    let slots = frame.slots();
    let slot_s = frame.slot_s();
    let cand: Vec<DetItem> = items
        .iter()
        .copied()
        .filter(|d| libm::fabs(d.n_raw) <= cfg.max_cross_track_m)
        .collect();

    if cand.is_empty() {
        return (0.0, Score::zero());
    }

    let mut best_shift = 0.0_f64;
    let mut best_score = score_1d_shift(slots, slot_s, &cand, 0.0, inlier_tol_m, cfg);

    let iters = cfg.ransac_iterations.max(16) as usize;
    if cand.len() <= 24 && slot_s.len() <= 64 {
        for d in &cand {
            let lo = slot_s.partition_point(|&s| s < d.s_raw - cfg.max_shift_m);
            let hi = slot_s.partition_point(|&s| s <= d.s_raw + cfg.max_shift_m);
            for &s_j in &slot_s[lo..hi] {
                let delta_s = s_j - d.s_raw;
                let sc = score_1d_shift(slots, slot_s, &cand, delta_s, inlier_tol_m, cfg);
                if sc.is_better_than(best_score) {
                    best_score = sc;
                    best_shift = delta_s;
                }
            }
        }
    } else {
        for _ in 0..iters {
            let d = cand[rng.gen_range(cand.len())];
            let lo = slot_s.partition_point(|&s| s < d.s_raw - cfg.max_shift_m);
            let hi = slot_s.partition_point(|&s| s <= d.s_raw + cfg.max_shift_m);
            if lo >= hi {
                continue;
            }
            let j = lo + rng.gen_range(hi - lo);
            let delta_s = slot_s[j] - d.s_raw;
            let sc = score_1d_shift(slots, slot_s, &cand, delta_s, inlier_tol_m, cfg);
            if sc.is_better_than(best_score) {
                best_score = sc;
                best_shift = delta_s;
            }
        }
    }

    // Trimmed least-squares refinement (2 passes).
    let mut residuals: Vec<f64> = Vec::with_capacity(cand.len());
    for _ in 0..2 {
        residuals.clear();
        collect_1d_inlier_residuals(slots, slot_s, &cand, best_shift, inlier_tol_m, &mut residuals);
        if residuals.is_empty() {
            break;
        }
        residuals.sort_by(|a, b| libm::fabs(*a).total_cmp(&libm::fabs(*b)));
        let keep = if residuals.len() >= 10 {
            (residuals.len() * 9) / 10
        } else {
            residuals.len()
        };
        let mean_delta: f64 = residuals[..keep].iter().sum::<f64>() / keep as f64;
        let refined = (best_shift + mean_delta).clamp(-cfg.max_shift_m, cfg.max_shift_m);
        let sc = score_1d_shift(slots, slot_s, &cand, refined, inlier_tol_m, cfg);
        if sc.is_better_than(best_score) || sc.inliers >= best_score.inliers {
            best_shift = refined;
            best_score = sc;
        }
    }

    (best_shift, best_score)
}

/// Monotonic O(M + N) MLESAC scorer for a 1D along-track shift hypothesis.
fn score_1d_shift(
    slots: &[PlantingSlot],
    slot_s: &[f64],
    cand: &[DetItem],
    delta_s: f64,
    tol: f64,
    cfg: &AlignConfig,
) -> Score {
    let n = slot_s.len();
    let mut j = 0usize;
    let mut inliers = 0usize;
    let mut mlesac = 0.0_f64;
    let mut residual_sum = 0.0_f64;
    let mut last_slot: Option<usize> = None;
    let mut last_err2 = f64::INFINITY;
    let mut last_reward = 0.0_f64;

    for d in cand {
        let s_pred = d.s_raw + delta_s;
        while j + 1 < n && slot_s[j + 1] < s_pred {
            j += 1;
        }
        let mut best_j = j;
        let mut best_err = libm::fabs(s_pred - slot_s[j]);
        if j + 1 < n {
            let err_next = libm::fabs(s_pred - slot_s[j + 1]);
            if err_next < best_err {
                best_err = err_next;
                best_j = j + 1;
            }
        }
        if best_err <= tol && !slots[best_j].is_expected_empty() {
            let err2 = best_err * best_err + d.n_raw * d.n_raw;
            let rew = inlier_reward(
                best_err,
                d.n_raw,
                tol,
                cfg.max_cross_track_m,
                d.caliper_m,
                &slots[best_j],
                cfg.caliper_sigma_m,
            );
            if last_slot == Some(best_j) {
                if rew > last_reward {
                    mlesac += rew - last_reward;
                    residual_sum += err2 - last_err2;
                    last_reward = rew;
                    last_err2 = err2;
                }
            } else {
                inliers += 1;
                mlesac += rew;
                residual_sum += err2;
                last_slot = Some(best_j);
                last_reward = rew;
                last_err2 = err2;
            }
        }
    }

    Score {
        inliers,
        mlesac,
        residual_sum,
    }
}

fn collect_1d_inlier_residuals(
    slots: &[PlantingSlot],
    slot_s: &[f64],
    cand: &[DetItem],
    delta_s: f64,
    tol: f64,
    out: &mut Vec<f64>,
) {
    let n = slot_s.len();
    let mut j = 0usize;
    let mut last_slot: Option<usize> = None;
    let mut last_abs = f64::INFINITY;

    for d in cand {
        let s_pred = d.s_raw + delta_s;
        while j + 1 < n && slot_s[j + 1] < s_pred {
            j += 1;
        }
        let mut best_j = j;
        let mut best_diff = slot_s[j] - s_pred;
        if j + 1 < n {
            let diff_next = slot_s[j + 1] - s_pred;
            if libm::fabs(diff_next) < libm::fabs(best_diff) {
                best_diff = diff_next;
                best_j = j + 1;
            }
        }
        let abs_diff = libm::fabs(best_diff);
        if abs_diff <= tol && !slots[best_j].is_expected_empty() {
            if last_slot == Some(best_j) {
                if abs_diff < last_abs {
                    if let Some(last) = out.last_mut() {
                        *last = best_diff;
                    }
                    last_abs = abs_diff;
                }
            } else {
                out.push(best_diff);
                last_slot = Some(best_j);
                last_abs = abs_diff;
            }
        }
    }
}

fn run_se2_ransac(
    frame: &RowFrame,
    items: &[DetItem],
    cfg: &AlignConfig,
    spacing_m: f64,
    inlier_tol_m: f64,
    rng: &mut SplitMix64,
) -> Option<(Se2Transform, Score)> {
    let slots = frame.slots();
    let slot_s = frame.slot_s();
    let row_len = frame.total_length_m();
    let max_skew = cfg.max_heading_skew_rad;
    let max_raw_n = cfg.max_cross_track_m + row_len * libm::sin(max_skew) + cfg.max_shift_m;

    let cand: Vec<DetItem> = items
        .iter()
        .copied()
        .filter(|d| libm::fabs(d.n_raw) <= max_raw_n)
        .collect();

    if cand.len() < 4 {
        return None;
    }

    let search_window_s = cfg.max_shift_m + row_len * (1.0 - libm::cos(max_skew)) + 0.5;
    let dist_tol = 2.5 * inlier_tol_m;
    let min_baseline = (0.15 * row_len).clamp(spacing_m, 40.0).min(0.6 * row_len);
    let num_pairs = (cfg.ransac_iterations as usize / 6).clamp(24, 64);

    let mut best_xf = Se2Transform::identity();
    let mut best_score = score_se2(frame, &cand, best_xf, inlier_tol_m, cfg);

    for _ in 0..num_pairs {
        let mut idx_a = rng.gen_range(cand.len());
        let mut idx_b = rng.gen_range(cand.len());
        for _ in 0..8 {
            if idx_a != idx_b && libm::fabs(cand[idx_b].s_raw - cand[idx_a].s_raw) >= min_baseline {
                break;
            }
            idx_a = rng.gen_range(cand.len());
            idx_b = rng.gen_range(cand.len());
        }
        if idx_a == idx_b {
            continue;
        }
        if cand[idx_a].s_raw > cand[idx_b].s_raw {
            core::mem::swap(&mut idx_a, &mut idx_b);
        }

        let da = cand[idx_a];
        let db = cand[idx_b];
        let ds_ab = db.s_raw - da.s_raw;
        let d_det = libm::hypot(db.x_m - da.x_m, db.y_m - da.y_m);
        if d_det < 0.5 * spacing_m {
            continue;
        }

        let u_lo = slot_s.partition_point(|&s| s < da.s_raw - search_window_s);
        let u_hi = slot_s.partition_point(|&s| s <= da.s_raw + search_window_s);
        if u_lo >= u_hi {
            continue;
        }

        let v_window = row_len * (1.0 - libm::cos(max_skew)) + dist_tol + 0.2;

        for u in u_lo..u_hi {
            let su = slot_s[u];
            let sv_approx = su + ds_ab;
            let v_lo = slot_s
                .partition_point(|&s| s < sv_approx - v_window)
                .max(u + 1);
            let v_hi = slot_s.partition_point(|&s| s <= sv_approx + v_window);

            for v in v_lo..v_hi {
                let pu = slots[u];
                let pv = slots[v];
                let d_slot = libm::hypot(pv.x_m - pu.x_m, pv.y_m - pu.y_m);
                if libm::fabs(d_slot - d_det) > dist_tol {
                    continue;
                }

                let Some(xf) = kabsch_2d_pair(
                    da.x_m, da.y_m, db.x_m, db.y_m, pu.x_m, pu.y_m, pv.x_m, pv.y_m,
                ) else {
                    continue;
                };
                if libm::fabs(xf.theta_rad) > max_skew {
                    continue;
                }

                let sc = score_se2(frame, &cand, xf, inlier_tol_m, cfg);
                if sc.is_better_than(best_score) {
                    best_score = sc;
                    best_xf = xf;
                }
            }
        }
    }

    if best_score.inliers < 2 {
        return None;
    }

    // Trimmed 2D Kabsch least-squares refinement (3 iterations).
    let mut pairs: Vec<(usize, usize, f64)> = Vec::with_capacity(cand.len());
    for _ in 0..3 {
        pairs.clear();
        collect_se2_inlier_pairs(
            frame,
            &cand,
            best_xf,
            inlier_tol_m,
            cfg.max_cross_track_m,
            &mut pairs,
        );
        if pairs.len() < 2 {
            break;
        }
        pairs.sort_by(|a, b| a.2.total_cmp(&b.2));
        let keep = if pairs.len() >= 10 {
            (pairs.len() * 9) / 10
        } else {
            pairs.len()
        };
        if let Some(refined) = kabsch_2d_pairs(&cand, slots, &pairs[..keep], max_skew) {
            let sc = score_se2(frame, &cand, refined, inlier_tol_m, cfg);
            if sc.is_better_than(best_score) {
                best_xf = refined;
                best_score = sc;
            }
        }
    }

    Some((best_xf, best_score))
}

/// Closed-form 2D Kabsch SE(2) from 2 point correspondences `(qa, qb) -> (pa, pb)`.
#[allow(clippy::too_many_arguments)]
fn kabsch_2d_pair(
    qax: f64,
    qay: f64,
    qbx: f64,
    qby: f64,
    pax: f64,
    pay: f64,
    pbx: f64,
    pby: f64,
) -> Option<Se2Transform> {
    let qmx = 0.5 * (qax + qbx);
    let qmy = 0.5 * (qay + qby);
    let pmx = 0.5 * (pax + pbx);
    let pmy = 0.5 * (pay + pby);

    let dqx = qbx - qax;
    let dqy = qby - qay;
    let dpx = pbx - pax;
    let dpy = pby - pay;

    let c = dqx * dpx + dqy * dpy;
    let s = dqx * dpy - dqy * dpx;
    if c * c + s * s < 1e-18 {
        return None;
    }
    let theta = libm::atan2(s, c);
    let cos_t = libm::cos(theta);
    let sin_t = libm::sin(theta);
    let tx = pmx - (cos_t * qmx - sin_t * qmy);
    let ty = pmy - (sin_t * qmx + cos_t * qmy);

    Some(Se2Transform {
        theta_rad: theta,
        cos_t,
        sin_t,
        tx_m: tx,
        ty_m: ty,
    })
}

/// Closed-form 2D Kabsch SE(2) over a set of `(det_idx, slot_idx, err2)` correspondences.
fn kabsch_2d_pairs(
    cand: &[DetItem],
    slots: &[PlantingSlot],
    pairs: &[(usize, usize, f64)],
    max_skew: f64,
) -> Option<Se2Transform> {
    let m = pairs.len();
    if m < 2 {
        return None;
    }
    let inv_m = 1.0 / m as f64;
    let mut qmx = 0.0;
    let mut qmy = 0.0;
    let mut pmx = 0.0;
    let mut pmy = 0.0;

    for &(di, sj, _) in pairs {
        qmx += cand[di].x_m;
        qmy += cand[di].y_m;
        pmx += slots[sj].x_m;
        pmy += slots[sj].y_m;
    }
    qmx *= inv_m;
    qmy *= inv_m;
    pmx *= inv_m;
    pmy *= inv_m;

    let mut c = 0.0;
    let mut s = 0.0;
    for &(di, sj, _) in pairs {
        let dqx = cand[di].x_m - qmx;
        let dqy = cand[di].y_m - qmy;
        let dpx = slots[sj].x_m - pmx;
        let dpy = slots[sj].y_m - pmy;
        c += dqx * dpx + dqy * dpy;
        s += dqx * dpy - dqy * dpx;
    }

    if c * c + s * s < 1e-18 {
        return None;
    }
    let theta = libm::atan2(s, c).clamp(-max_skew, max_skew);
    let cos_t = libm::cos(theta);
    let sin_t = libm::sin(theta);
    let tx = pmx - (cos_t * qmx - sin_t * qmy);
    let ty = pmy - (sin_t * qmx + cos_t * qmy);

    Some(Se2Transform {
        theta_rad: theta,
        cos_t,
        sin_t,
        tx_m: tx,
        ty_m: ty,
    })
}

/// Fast O(M + N) monotonic two-pointer MLESAC scorer for a 2D SE(2) hypothesis.
fn score_se2(
    frame: &RowFrame,
    cand: &[DetItem],
    xf: Se2Transform,
    inlier_tol_m: f64,
    cfg: &AlignConfig,
) -> Score {
    let slots = frame.slots();
    let stx = frame.slot_tx();
    let sty = frame.slot_ty();
    let n = slots.len();

    let mut j = 0usize;
    let mut inliers = 0usize;
    let mut mlesac = 0.0_f64;
    let mut residual_sum = 0.0_f64;
    let mut last_slot: Option<usize> = None;
    let mut last_err2 = f64::INFINITY;
    let mut last_reward = 0.0_f64;

    for d in cand {
        let (qx, qy) = xf.apply(d.x_m, d.y_m);

        let mut cur_d2 = {
            let dx = qx - slots[j].x_m;
            let dy = qy - slots[j].y_m;
            dx * dx + dy * dy
        };
        while j + 1 < n {
            let dx = qx - slots[j + 1].x_m;
            let dy = qy - slots[j + 1].y_m;
            let next_d2 = dx * dx + dy * dy;
            if next_d2 <= cur_d2 {
                j += 1;
                cur_d2 = next_d2;
            } else {
                break;
            }
        }
        while j > 0 {
            let dx = qx - slots[j - 1].x_m;
            let dy = qy - slots[j - 1].y_m;
            let prev_d2 = dx * dx + dy * dy;
            if prev_d2 < cur_d2 {
                j -= 1;
                cur_d2 = prev_d2;
            } else {
                break;
            }
        }

        let dx = qx - slots[j].x_m;
        let dy = qy - slots[j].y_m;
        let ds = dx * stx[j] + dy * sty[j];
        let dn = -sty[j] * dx + stx[j] * dy;

        if libm::fabs(ds) <= inlier_tol_m
            && libm::fabs(dn) <= cfg.max_cross_track_m
            && !slots[j].is_expected_empty()
        {
            let err2 = ds * ds + dn * dn;
            let rew = inlier_reward(
                ds,
                dn,
                inlier_tol_m,
                cfg.max_cross_track_m,
                d.caliper_m,
                &slots[j],
                cfg.caliper_sigma_m,
            );
            if last_slot == Some(j) {
                if rew > last_reward {
                    mlesac += rew - last_reward;
                    residual_sum += err2 - last_err2;
                    last_reward = rew;
                    last_err2 = err2;
                }
            } else {
                inliers += 1;
                mlesac += rew;
                residual_sum += err2;
                last_slot = Some(j);
                last_reward = rew;
                last_err2 = err2;
            }
        }
    }

    Score {
        inliers,
        mlesac,
        residual_sum,
    }
}

fn collect_se2_inlier_pairs(
    frame: &RowFrame,
    cand: &[DetItem],
    xf: Se2Transform,
    inlier_tol_m: f64,
    max_cross_track_m: f64,
    out: &mut Vec<(usize, usize, f64)>,
) {
    let slots = frame.slots();
    let stx = frame.slot_tx();
    let sty = frame.slot_ty();
    let n = slots.len();

    let mut j = 0usize;
    let mut last_slot: Option<usize> = None;
    let mut last_err2 = f64::INFINITY;

    for (i, d) in cand.iter().enumerate() {
        let (qx, qy) = xf.apply(d.x_m, d.y_m);

        let mut cur_d2 = {
            let dx = qx - slots[j].x_m;
            let dy = qy - slots[j].y_m;
            dx * dx + dy * dy
        };
        while j + 1 < n {
            let dx = qx - slots[j + 1].x_m;
            let dy = qy - slots[j + 1].y_m;
            let next_d2 = dx * dx + dy * dy;
            if next_d2 <= cur_d2 {
                j += 1;
                cur_d2 = next_d2;
            } else {
                break;
            }
        }
        while j > 0 {
            let dx = qx - slots[j - 1].x_m;
            let dy = qy - slots[j - 1].y_m;
            let prev_d2 = dx * dx + dy * dy;
            if prev_d2 < cur_d2 {
                j -= 1;
                cur_d2 = prev_d2;
            } else {
                break;
            }
        }

        let dx = qx - slots[j].x_m;
        let dy = qy - slots[j].y_m;
        let ds = dx * stx[j] + dy * sty[j];
        let dn = -sty[j] * dx + stx[j] * dy;

        if libm::fabs(ds) <= inlier_tol_m
            && libm::fabs(dn) <= max_cross_track_m
            && !slots[j].is_expected_empty()
        {
            let err2 = ds * ds + dn * dn;
            if last_slot == Some(j) {
                if err2 < last_err2 {
                    if let Some(last) = out.last_mut() {
                        *last = (i, j, err2);
                    }
                    last_err2 = err2;
                }
            } else {
                out.push((i, j, err2));
                last_slot = Some(j);
                last_err2 = err2;
            }
        }
    }
}
