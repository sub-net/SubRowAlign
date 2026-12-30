//! Stage 1 — Fast 1D Hough/KDE shift voting + 2D SE(2) line-slope / Kabsch RANSAC
//! with MLESAC scoring, trimmed least-squares refinement, and deterministic SplitMix64 sampling.

use alloc::vec::Vec;

use crate::frame::{abs_f64, RowCoord, RowFrame};
use crate::math::{abs_f32, fast_inv_sqrt_f64, fast_sincos_f64, fast_sqrt_f64};
use crate::types::{AlignConfig, PlantingSlot, TrunkDetection, FLAG_EXPECTED_EMPTY};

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
        let (sin_t, cos_t) = fast_sincos_f64(theta_rad);
        Self {
            theta_rad,
            cos_t,
            sin_t,
            tx_m,
            ty_m,
        }
    }

    #[inline(always)]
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

#[derive(Clone, Copy, Debug, Default)]
struct DetItem {
    x_m: f64,
    y_m: f64,
    s_raw: f64,
    n_raw: f64,
    /// Pre-validated caliper (`<= 0.0` if unavailable).
    caliper_m: f32,
}

/// Reusable scratch buffers for zero-allocation-churn SIMD affine projection & MLESAC scoring.
#[cfg(feature = "simd")]
#[derive(Clone, Debug, Default)]
pub(crate) struct ScoringScratch {
    proj_x: Vec<f64>,
    proj_y: Vec<f64>,
    proj_u: Vec<f64>,
    proj_n: Vec<f64>,
    ds: Vec<f32>,
    dn: Vec<f32>,
    dcal: Vec<f32>,
    scal: Vec<f32>,
    slot: Vec<u32>,
    rew: Vec<f32>,
}

#[cfg(not(feature = "simd"))]
#[derive(Clone, Debug, Default)]
pub(crate) struct ScoringScratch {}

/// Reusable scratch buffers for zero-allocation-churn Stage 1 estimation.
#[derive(Clone, Debug, Default)]
pub(crate) struct RansacScratch {
    items: Vec<DetItem>,
    cand_1d: Vec<DetItem>,
    cand_se2: Vec<DetItem>,
    rot_cand: Vec<DetItem>,
    residuals: Vec<f64>,
    pairs: Vec<(usize, usize, f64)>,
    score_sc: ScoringScratch,
}

impl RansacScratch {
    pub(crate) fn with_capacity(dets_cap: usize) -> Self {
        Self {
            items: Vec::with_capacity(dets_cap),
            cand_1d: Vec::with_capacity(dets_cap),
            cand_se2: Vec::new(),
            rot_cand: Vec::new(),
            residuals: Vec::new(),
            pairs: Vec::new(),
            score_sc: ScoringScratch::default(),
        }
    }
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

#[cfg(not(feature = "simd"))]
#[inline(always)]
fn inlier_reward_compact(
    ds: f64,
    dn: f64,
    inv_tol2: f64,
    inv_max_n2: f64,
    det_cal: f32,
    slot_cal: f32,
    inv_cal_sigma: f32,
) -> f64 {
    let g = ds * ds * inv_tol2 + dn * dn * inv_max_n2;
    let geom_norm2 = if g < 1.5 { g } else { 1.5 };
    let cal_norm2 = if inv_cal_sigma > 0.0 && det_cal > 0.0 && slot_cal > 0.0 {
        let diff = abs_f32(det_cal - slot_cal) * inv_cal_sigma;
        let z = if diff < 2.5 { diff } else { 2.5 };
        let zn = (z * 0.4) as f64;
        zn * zn
    } else {
        0.0
    };
    let r = 1.0 - 0.35 * geom_norm2 - 0.30 * cal_norm2;
    if r > 0.1 {
        r
    } else {
        0.1
    }
}

/// Fills a fixed-capacity stack subsample with evenly strided items from `cand`.
#[inline]
fn fill_strided_subsample<const MAX: usize>(cand: &[DetItem], out: &mut [DetItem; MAX]) -> usize {
    let n = cand.len();
    if n <= MAX {
        out[..n].copy_from_slice(cand);
        return n;
    }
    let last = n - 1;
    let denom = MAX - 1;
    for (k, dst) in out.iter_mut().enumerate() {
        let idx = (k * last) / denom;
        *dst = cand[idx];
    }
    MAX
}

#[inline]
fn sort_items_by_s_raw(items: &mut [DetItem]) {
    let mut sorted = true;
    for w in items.windows(2) {
        if w[1].s_raw < w[0].s_raw {
            sorted = false;
            break;
        }
    }
    if !sorted {
        items.sort_by(|a, b| a.s_raw.total_cmp(&b.s_raw));
    }
}

/// Runs Stage 1 (1D Hough/RANSAC + 2D SE(2) line-slope/Kabsch RANSAC with trimmed LS refinement).
pub fn estimate_row_transform(
    frame: &RowFrame,
    detections: &[TrunkDetection],
    raw_coords: &[RowCoord],
    cfg: &AlignConfig,
    spacing_m: f64,
) -> Stage1Estimate {
    let mut scratch = RansacScratch::with_capacity(detections.len());
    estimate_row_transform_with_scratch(frame, detections, raw_coords, cfg, spacing_m, &mut scratch)
}

pub(crate) fn estimate_row_transform_with_scratch(
    frame: &RowFrame,
    detections: &[TrunkDetection],
    raw_coords: &[RowCoord],
    cfg: &AlignConfig,
    spacing_m: f64,
    sc: &mut RansacScratch,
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

    sc.items.clear();
    sc.items.reserve(detections.len());
    sc.cand_1d.clear();
    sc.cand_1d.reserve(detections.len());

    let mut has_any_caliper = false;
    for (det, rc) in detections.iter().zip(raw_coords.iter()) {
        let cal = if det.has_valid_caliper() {
            has_any_caliper = true;
            det.caliper_m
        } else {
            0.0
        };
        let item = DetItem {
            x_m: det.x_m,
            y_m: det.y_m,
            s_raw: rc.along_track_m,
            n_raw: rc.cross_track_m,
            caliper_m: cal,
        };
        sc.items.push(item);
        if abs_f64(item.n_raw) <= cfg.max_cross_track_m {
            sc.cand_1d.push(item);
        }
    }
    sort_items_by_s_raw(&mut sc.items);
    sort_items_by_s_raw(&mut sc.cand_1d);

    let slot_has_caliper = has_any_caliper && frame.slot_caliper().iter().any(|&c| c > 0.0);

    let mut rng = SplitMix64::new(cfg.seed);

    // Skip Part A (1D Hough + LS) when SE(2) is enabled and < 60% of detections sit inside the
    // raw un-rotated corridor (strongly skewed rows), saving a full 1D Hough + scoring pass.
    let skip_part_a = cfg.enable_se2_ransac
        && sc.items.len() >= 4
        && sc.cand_1d.len() * 10 < sc.items.len() * 6;

    let (shift_1d, score_1d) = if skip_part_a {
        (0.0, Score::zero())
    } else {
        run_1d_hough_and_refine(frame, cfg, inlier_tol_m, slot_has_caliper, sc)
    };

    // Fast zero-skew exit for straight/jittered rows when 1D already explains >= 80% of all
    // detections with negligible cross-track slope (< 0.002 rad).
    let skip_se2 = if !cfg.enable_se2_ransac || sc.items.len() < 4 {
        true
    } else if !skip_part_a
        && score_1d.inliers * 10 >= sc.items.len() * 8
        && frame.max_chord_dev_m() <= 0.15
    {
        estimate_inlier_cross_slope(frame, &sc.cand_1d, shift_1d, inlier_tol_m) < 0.002
    } else {
        false
    };

    // Part B: 2D SE(2) line-slope + un-rotated 1D Hough + trimmed Kabsch LS (+ 2-pt fallback).
    let se2_candidate = if !skip_se2 {
        run_se2_ransac(
            frame,
            cfg,
            spacing_m,
            inlier_tol_m,
            shift_1d,
            score_1d,
            skip_part_a,
            slot_has_caliper,
            &mut rng,
            sc,
        )
    } else {
        None
    };

    let total_dets = detections.len() as f64;

    if let Some((se2_xf, score_se2)) = se2_candidate {
        let rms_1d = if score_1d.inliers > 0 {
            fast_sqrt_f64(score_1d.residual_sum / score_1d.inliers as f64)
        } else {
            f64::INFINITY
        };
        let rms_se2 = if score_se2.inliers > 0 {
            fast_sqrt_f64(score_se2.residual_sum / score_se2.inliers as f64)
        } else {
            f64::INFINITY
        };

        let use_se2 = score_se2.inliers > score_1d.inliers
            || (score_se2.inliers == score_1d.inliers
                && score_se2.inliers >= 6
                && rms_se2 < 0.85 * rms_1d
                && (abs_f64(se2_xf.theta_rad) >= 0.003 || !frame.is_straight()));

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

/// Computes `|dn/ds|` OLS slope across 1D inliers to detect zero-skew straight rows in O(M).
fn estimate_inlier_cross_slope(
    frame: &RowFrame,
    cand: &[DetItem],
    delta_s: f64,
    tol: f64,
) -> f64 {
    let slot_flags = frame.slot_flags();
    let slot_s = frame.slot_s();
    let n = slot_s.len();
    let mut j = 0usize;
    let mut cnt = 0.0_f64;
    let mut sum_s = 0.0_f64;
    let mut sum_n = 0.0_f64;
    let mut sum_ss = 0.0_f64;
    let mut sum_sn = 0.0_f64;

    for d in cand {
        let s_pred = d.s_raw + delta_s;
        while j + 1 < n && slot_s[j + 1] < s_pred {
            j += 1;
        }
        let mut best_j = j;
        let mut best_err = abs_f64(s_pred - slot_s[j]);
        if j + 1 < n {
            let err_next = abs_f64(s_pred - slot_s[j + 1]);
            if err_next < best_err {
                best_err = err_next;
                best_j = j + 1;
            }
        }
        if best_err <= tol && (slot_flags[best_j] & FLAG_EXPECTED_EMPTY) == 0 {
            cnt += 1.0;
            sum_s += d.s_raw;
            sum_n += d.n_raw;
            sum_ss += d.s_raw * d.s_raw;
            sum_sn += d.s_raw * d.n_raw;
        }
    }
    if cnt < 4.0 {
        return f64::INFINITY;
    }
    let var_s = sum_ss - (sum_s * sum_s) / cnt;
    if var_s <= 1e-6 {
        return 0.0;
    }
    let cov_sn = sum_sn - (sum_s * sum_n) / cnt;
    abs_f64(cov_sn / var_s)
}

/// Stack-allocated O(M) 1D Hough shift histogram voter.
///
/// Accumulates caliper-weighted votes for `delta_s = slot_s[j] - d.s_raw` within
/// `[-max_shift, +max_shift]` via a monotonic two-pointer scan (zero binary searches,
/// zero heap allocations) and extracts up to `max_peaks` distinct local peaks.
#[allow(clippy::too_many_arguments)]
fn hough_top_1d_shifts<const K: usize>(
    slot_s: &[f64],
    slot_cal: &[f32],
    slot_flags: &[u8],
    cand: &[DetItem],
    max_shift: f64,
    inlier_tol_m: f64,
    caliper_sigma_m: f64,
    max_peaks: usize,
    out_peaks: &mut [(f64, f64); K],
) -> usize {
    if cand.is_empty() || max_shift <= 0.0 {
        out_peaks[0] = (0.0, 1.0);
        return 1;
    }

    const MAX_BINS: usize = 256;
    let span = 2.0 * max_shift;
    let target_bin_w = (0.45 * inlier_tol_m).max(span / (MAX_BINS as f64 - 2.0));
    let num_bins = ((span / target_bin_w) as usize + 1).clamp(4, MAX_BINS);
    let inv_bin_w = (num_bins as f64) / span;

    let mut hist_w = [0.0_f32; MAX_BINS];
    let mut hist_ds = [0.0_f64; MAX_BINS];

    let inv_cal_sigma = if caliper_sigma_m > 0.0 {
        (1.0 / caliper_sigma_m) as f32
    } else {
        0.0
    };

    // Sample up to 48 evenly strided detections (all detections when <= 48) for O(M) voting.
    let m = cand.len();
    let sample_cnt = m.min(48);
    let n = slot_s.len();
    let mut lo = 0usize;
    let mut hi = 0usize;

    for sample_idx in 0..sample_cnt {
        let idx = if sample_cnt == m {
            sample_idx
        } else {
            (sample_idx * (m - 1)) / (sample_cnt - 1)
        };
        let d = cand[idx];
        let s_min = d.s_raw - max_shift;
        let s_max = d.s_raw + max_shift;

        while lo < n && slot_s[lo] < s_min {
            lo += 1;
        }
        if hi < lo {
            hi = lo;
        }
        while hi < n && slot_s[hi] <= s_max {
            hi += 1;
        }

        let det_cal = d.caliper_m;
        if inv_cal_sigma > 0.0 && det_cal > 0.0 {
            for j in lo..hi {
                if (slot_flags[j] & FLAG_EXPECTED_EMPTY) != 0 {
                    continue;
                }
                let ds = slot_s[j] - d.s_raw;
                let b = (((ds + max_shift) * inv_bin_w) as usize).min(num_bins - 1);
                let sc = slot_cal[j];
                let w: f32 = if sc > 0.0 {
                    let z = abs_f32(det_cal - sc) * inv_cal_sigma;
                    if z <= 1.5 {
                        1.45
                    } else if z <= 2.5 {
                        1.0
                    } else {
                        0.75
                    }
                } else {
                    1.0
                };
                hist_w[b] += w;
                hist_ds[b] += (w as f64) * ds;
            }
        } else {
            for j in lo..hi {
                if (slot_flags[j] & FLAG_EXPECTED_EMPTY) != 0 {
                    continue;
                }
                let ds = slot_s[j] - d.s_raw;
                let b = (((ds + max_shift) * inv_bin_w) as usize).min(num_bins - 1);
                hist_w[b] += 1.0;
                hist_ds[b] += ds;
            }
        }
    }

    // Extract top local peaks using 2-adjacent-bin window sums (peak-filtered before insert).
    let cap = max_peaks.min(K).max(1);
    let mut top_len = 0usize;
    let merge_tol = 0.65 * inlier_tol_m;
    let mut prev_w = 0.0_f32;
    let mut cur_w = hist_w[0] + hist_w[1];

    for b in 0..num_bins {
        let next_w = if b + 1 < num_bins {
            hist_w[b + 1] + if b + 2 < num_bins { hist_w[b + 2] } else { 0.0 }
        } else {
            0.0
        };
        if cur_w > 0.0 && cur_w >= prev_w && cur_w >= next_w {
            let pair_ds = hist_ds[b] + if b + 1 < num_bins { hist_ds[b + 1] } else { 0.0 };
            let centroid_ds = (pair_ds / cur_w as f64).clamp(-max_shift, max_shift);
            insert_top_shift_capped(
                out_peaks,
                &mut top_len,
                cap,
                centroid_ds,
                cur_w as f64,
                merge_tol,
            );
        }
        prev_w = cur_w;
        cur_w = next_w;
    }

    if top_len == 0 {
        out_peaks[0] = (0.0, 0.0);
        top_len = 1;
    }
    top_len
}

fn run_1d_hough_and_refine(
    frame: &RowFrame,
    cfg: &AlignConfig,
    inlier_tol_m: f64,
    use_caliper_pruning: bool,
    sc: &mut RansacScratch,
) -> (f64, Score) {
    let slot_s = frame.slot_s();
    let slot_cal = frame.slot_caliper();
    let slot_flags = frame.slot_flags();

    if sc.cand_1d.is_empty() {
        return (0.0, Score::zero());
    }

    let mut best_shift = 0.0_f64;
    let mut best_score = score_1d_shift(
        slot_s,
        slot_cal,
        slot_flags,
        &sc.cand_1d,
        0.0,
        inlier_tol_m,
        cfg,
        &mut sc.score_sc,
    );

    if cfg.max_shift_m > 0.0 {
        if sc.cand_1d.len() <= 20 && slot_s.len() <= 48 {
            for d in &sc.cand_1d {
                let lo = slot_s.partition_point(|&s| s < d.s_raw - cfg.max_shift_m);
                let hi = slot_s.partition_point(|&s| s <= d.s_raw + cfg.max_shift_m);
                for &s_j in &slot_s[lo..hi] {
                    let delta_s = s_j - d.s_raw;
                    let score = score_1d_shift(
                        slot_s,
                        slot_cal,
                        slot_flags,
                        &sc.cand_1d,
                        delta_s,
                        inlier_tol_m,
                        cfg,
                        &mut sc.score_sc,
                    );
                    if score.is_better_than(best_score) {
                        best_score = score;
                        best_shift = delta_s;
                    }
                }
            }
        } else {
            let max_peaks = if use_caliper_pruning { 6 } else { 10 };
            let mut peaks = [(0.0_f64, -1.0_f64); 10];
            let peak_len = hough_top_1d_shifts(
                slot_s,
                slot_cal,
                slot_flags,
                &sc.cand_1d,
                cfg.max_shift_m,
                inlier_tol_m,
                cfg.caliper_sigma_m,
                max_peaks,
                &mut peaks,
            );
            for &(delta_s, _) in &peaks[..peak_len] {
                let score = score_1d_shift(
                    slot_s,
                    slot_cal,
                    slot_flags,
                    &sc.cand_1d,
                    delta_s,
                    inlier_tol_m,
                    cfg,
                    &mut sc.score_sc,
                );
                if score.is_better_than(best_score) {
                    best_score = score;
                    best_shift = delta_s;
                }
            }
        }
    }

    // Trimmed least-squares refinement (up to 2 passes, O(M) trimming).
    for _ in 0..2 {
        sc.residuals.clear();
        collect_1d_inlier_residuals(
            slot_s,
            slot_flags,
            &sc.cand_1d,
            best_shift,
            inlier_tol_m,
            &mut sc.residuals,
        );
        if sc.residuals.is_empty() {
            break;
        }
        let keep = if sc.residuals.len() >= 10 {
            (sc.residuals.len() * 9) / 10
        } else {
            sc.residuals.len()
        };
        if keep < sc.residuals.len() {
            sc.residuals
                .select_nth_unstable_by(keep, |a, b| abs_f64(*a).total_cmp(&abs_f64(*b)));
        }
        let mean_delta: f64 = sc.residuals[..keep].iter().sum::<f64>() / keep as f64;
        if abs_f64(mean_delta) < 1e-4 {
            break;
        }
        let refined = (best_shift + mean_delta).clamp(-cfg.max_shift_m, cfg.max_shift_m);
        let score = score_1d_shift(
            slot_s,
            slot_cal,
            slot_flags,
            &sc.cand_1d,
            refined,
            inlier_tol_m,
            cfg,
            &mut sc.score_sc,
        );
        if score.is_better_than(best_score) || score.inliers >= best_score.inliers {
            best_shift = refined;
            best_score = score;
        }
    }

    (best_shift, best_score)
}

#[inline]
fn insert_top_shift_capped<const K: usize>(
    top: &mut [(f64, f64); K],
    top_len: &mut usize,
    cap: usize,
    delta_s: f64,
    score: f64,
    merge_tol: f64,
) {
    for item in &mut top[..*top_len] {
        if abs_f64(item.0 - delta_s) <= merge_tol {
            if score > item.1 {
                *item = (delta_s, score);
            }
            return;
        }
    }
    if *top_len < cap {
        top[*top_len] = (delta_s, score);
        *top_len += 1;
    } else {
        let mut min_idx = 0usize;
        for k in 1..cap {
            if top[k].1 < top[min_idx].1 {
                min_idx = k;
            }
        }
        if score > top[min_idx].1 {
            top[min_idx] = (delta_s, score);
        }
    }
}

#[cfg(feature = "simd")]
#[inline]
fn finalize_mlesac_simd(
    score_sc: &mut ScoringScratch,
    has_dup: bool,
    inv_tol2: f64,
    inv_max_n2: f64,
    inv_cal_sigma: f32,
) -> Score {
    let k = score_sc.ds.len();
    if k == 0 {
        return Score::zero();
    }
    if !has_dup {
        let (mlesac, residual_sum) = crate::simd::score_mlesac_residuals_f32(
            &score_sc.ds,
            &score_sc.dn,
            &score_sc.dcal,
            &score_sc.scal,
            inv_tol2 as f32,
            inv_max_n2 as f32,
            inv_cal_sigma,
            None,
        );
        return Score {
            inliers: k,
            mlesac,
            residual_sum,
        };
    }

    score_sc.rew.resize(k, 0.0);
    let _ = crate::simd::score_mlesac_residuals_f32(
        &score_sc.ds,
        &score_sc.dn,
        &score_sc.dcal,
        &score_sc.scal,
        inv_tol2 as f32,
        inv_max_n2 as f32,
        inv_cal_sigma,
        Some(&mut score_sc.rew),
    );
    let mut inliers = 0usize;
    let mut mlesac = 0.0_f64;
    let mut residual_sum = 0.0_f64;
    let mut last_slot = u32::MAX;
    let mut last_rew = 0.0_f64;
    let mut last_err2 = f64::INFINITY;
    for i in 0..k {
        let sj = score_sc.slot[i];
        let rew = score_sc.rew[i] as f64;
        let ds_i = score_sc.ds[i] as f64;
        let dn_i = score_sc.dn[i] as f64;
        let err2 = ds_i * ds_i + dn_i * dn_i;
        if sj == last_slot {
            if rew > last_rew {
                mlesac += rew - last_rew;
                residual_sum += err2 - last_err2;
                last_rew = rew;
                last_err2 = err2;
            }
        } else {
            inliers += 1;
            mlesac += rew;
            residual_sum += err2;
            last_slot = sj;
            last_rew = rew;
            last_err2 = err2;
        }
    }
    Score {
        inliers,
        mlesac,
        residual_sum,
    }
}

/// Monotonic O(M + N) MLESAC scorer for a 1D along-track shift hypothesis using compact arrays.
#[allow(clippy::too_many_arguments)]
fn score_1d_shift(
    slot_s: &[f64],
    slot_cal: &[f32],
    slot_flags: &[u8],
    cand: &[DetItem],
    delta_s: f64,
    tol: f64,
    cfg: &AlignConfig,
    score_sc: &mut ScoringScratch,
) -> Score {
    let n = slot_s.len();
    let inv_tol2 = 1.0 / (tol * tol);
    let inv_max_n2 = 1.0 / (cfg.max_cross_track_m * cfg.max_cross_track_m);
    let inv_cal_sigma = if cfg.caliper_sigma_m > 0.0 {
        (1.0 / cfg.caliper_sigma_m) as f32
    } else {
        0.0
    };

    #[cfg(feature = "simd")]
    {
        score_sc.ds.clear();
        score_sc.dn.clear();
        score_sc.dcal.clear();
        score_sc.scal.clear();
        score_sc.slot.clear();
        let mut j = 0usize;
        let mut prev_slot = u32::MAX;
        let mut has_dup = false;
        for d in cand {
            let s_pred = d.s_raw + delta_s;
            while j + 1 < n && slot_s[j + 1] < s_pred {
                j += 1;
            }
            let mut best_j = j;
            let mut best_err = abs_f64(s_pred - slot_s[j]);
            if j + 1 < n {
                let err_next = abs_f64(s_pred - slot_s[j + 1]);
                if err_next < best_err {
                    best_err = err_next;
                    best_j = j + 1;
                }
            }
            if best_err <= tol && (slot_flags[best_j] & FLAG_EXPECTED_EMPTY) == 0 {
                let sj = best_j as u32;
                if sj == prev_slot {
                    has_dup = true;
                }
                prev_slot = sj;
                score_sc.ds.push(best_err as f32);
                score_sc.dn.push(d.n_raw as f32);
                score_sc.dcal.push(d.caliper_m);
                score_sc.scal.push(slot_cal[best_j]);
                score_sc.slot.push(sj);
            }
        }
        finalize_mlesac_simd(score_sc, has_dup, inv_tol2, inv_max_n2, inv_cal_sigma)
    }

    #[cfg(not(feature = "simd"))]
    {
        let _ = score_sc;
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
            let mut best_err = abs_f64(s_pred - slot_s[j]);
            if j + 1 < n {
                let err_next = abs_f64(s_pred - slot_s[j + 1]);
                if err_next < best_err {
                    best_err = err_next;
                    best_j = j + 1;
                }
            }
            if best_err <= tol && (slot_flags[best_j] & FLAG_EXPECTED_EMPTY) == 0 {
                let err2 = best_err * best_err + d.n_raw * d.n_raw;
                let rew = inlier_reward_compact(
                    best_err,
                    d.n_raw,
                    inv_tol2,
                    inv_max_n2,
                    d.caliper_m,
                    slot_cal[best_j],
                    inv_cal_sigma,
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
}

fn collect_1d_inlier_residuals(
    slot_s: &[f64],
    slot_flags: &[u8],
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
            if abs_f64(diff_next) < abs_f64(best_diff) {
                best_diff = diff_next;
                best_j = j + 1;
            }
        }
        let abs_diff = abs_f64(best_diff);
        if abs_diff <= tol && (slot_flags[best_j] & FLAG_EXPECTED_EMPTY) == 0 {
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

/// Runs trimmed 2D Kabsch least-squares refinement (up to `max_iters` passes) in place.
#[allow(clippy::too_many_arguments)]
fn refine_se2_kabsch(
    frame: &RowFrame,
    cand: &[DetItem],
    best_xf: &mut Se2Transform,
    best_score: &mut Score,
    inlier_tol_m: f64,
    cfg: &AlignConfig,
    max_iters: usize,
    pairs: &mut Vec<(usize, usize, f64)>,
    score_sc: &mut ScoringScratch,
) {
    let slots = frame.slots();
    let max_skew = cfg.max_heading_skew_rad;
    for _ in 0..max_iters {
        pairs.clear();
        collect_se2_inlier_pairs(
            frame,
            cand,
            *best_xf,
            inlier_tol_m,
            cfg.max_cross_track_m,
            pairs,
            score_sc,
        );
        if pairs.len() < 2 {
            break;
        }
        let keep = if pairs.len() >= 10 {
            (pairs.len() * 9) / 10
        } else {
            pairs.len()
        };
        if keep < pairs.len() {
            pairs.select_nth_unstable_by(keep, |a, b| a.2.total_cmp(&b.2));
        }
        if let Some(refined) = kabsch_2d_pairs(cand, slots, &pairs[..keep], max_skew) {
            let dtheta = abs_f64(refined.theta_rad - best_xf.theta_rad);
            let dtrans = abs_f64(refined.tx_m - best_xf.tx_m) + abs_f64(refined.ty_m - best_xf.ty_m);
            let score = score_se2(frame, cand, refined, inlier_tol_m, cfg, score_sc);
            if score.is_better_than(*best_score) {
                *best_xf = refined;
                *best_score = score;
            }
            if dtheta < 5e-5 && dtrans < 2e-3 {
                break;
            }
        } else {
            break;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn run_se2_ransac(
    frame: &RowFrame,
    cfg: &AlignConfig,
    spacing_m: f64,
    inlier_tol_m: f64,
    shift_1d: f64,
    score_1d: Score,
    part_a_skipped: bool,
    use_caliper_pruning: bool,
    rng: &mut SplitMix64,
    sc: &mut RansacScratch,
) -> Option<(Se2Transform, Score)> {
    let slots = frame.slots();
    let slot_s = frame.slot_s();
    let slot_cal = frame.slot_caliper();
    let slot_flags = frame.slot_flags();
    let row_len = frame.total_length_m();
    let max_skew = cfg.max_heading_skew_rad;
    let (sin_max_skew, cos_max_skew) = fast_sincos_f64(max_skew);
    let tan_max_skew = libm::tan(max_skew.min(1.4));
    let max_raw_n = cfg.max_cross_track_m + row_len * sin_max_skew + cfg.max_shift_m;

    sc.cand_se2.clear();
    sc.cand_se2.reserve(sc.items.len());
    #[cfg(feature = "simd")]
    {
        sc.score_sc.proj_x.clear();
        sc.score_sc.proj_y.clear();
        sc.score_sc.proj_x.reserve(sc.items.len());
        sc.score_sc.proj_y.reserve(sc.items.len());
    }
    for &d in &sc.items {
        if abs_f64(d.n_raw) <= max_raw_n {
            sc.cand_se2.push(d);
            #[cfg(feature = "simd")]
            {
                sc.score_sc.proj_x.push(d.x_m);
                sc.score_sc.proj_y.push(d.y_m);
            }
        }
    }

    if sc.cand_se2.len() < 4 {
        return None;
    }

    let min_baseline = (0.15 * row_len).clamp(spacing_m, 40.0).min(0.6 * row_len);
    let mut sub_arr = [DetItem::default(); 32];
    let sub_len = fill_strided_subsample(&sc.cand_se2, &mut sub_arr);
    let sub = &sub_arr[..sub_len];

    // Initialize best SE(2) candidate from the 1D translation model.
    let mid_s = 0.5 * row_len;
    let (mx, my, mid_tx, mid_ty) = frame.sample_at_s(mid_s);
    let mut best_xf = Se2Transform {
        theta_rad: 0.0,
        cos_t: 1.0,
        sin_t: 0.0,
        tx_m: shift_1d * mid_tx,
        ty_m: shift_1d * mid_ty,
    };
    let mut best_score = score_1d;

    // Fast Path 1: O(M) robust cross-track line-slope heading pre-estimator -> single un-rotation
    // -> O(M) 1D Hough shift voting -> top exact SE(2) verification -> trimmed Kabsch LS refinement.
    let mut best_slope = 0.0_f64;
    let mut best_intercept = 0.0_f64;
    let mut best_line_inliers = 0usize;
    let slope_tol = cfg.max_cross_track_m.min(0.45);
    #[cfg(feature = "simd")]
    let (sub_s_f32, sub_n_f32) = {
        let mut s_arr = [0.0_f32; 32];
        let mut n_arr = [0.0_f32; 32];
        for (k, d) in sub.iter().enumerate() {
            s_arr[k] = d.s_raw as f32;
            n_arr[k] = d.n_raw as f32;
        }
        (s_arr, n_arr)
    };

    for _ in 0..28 {
        let mut a = rng.gen_range(sub.len());
        let mut b = rng.gen_range(sub.len());
        if a == b {
            continue;
        }
        if sub[a].s_raw > sub[b].s_raw {
            core::mem::swap(&mut a, &mut b);
        }
        let ds = sub[b].s_raw - sub[a].s_raw;
        if ds < min_baseline * 0.5 {
            continue;
        }
        let slope = (sub[b].n_raw - sub[a].n_raw) / ds;
        if abs_f64(slope) > tan_max_skew * 1.15 {
            continue;
        }
        let intercept = sub[a].n_raw - slope * sub[a].s_raw;
        #[cfg(feature = "simd")]
        let count = crate::simd::count_line_inliers_f32(
            &sub_s_f32[..sub_len],
            &sub_n_f32[..sub_len],
            slope as f32,
            intercept as f32,
            slope_tol as f32,
        );
        #[cfg(not(feature = "simd"))]
        let count = {
            let mut c = 0usize;
            for d in sub {
                if abs_f64(d.n_raw - (intercept + slope * d.s_raw)) <= slope_tol {
                    c += 1;
                }
            }
            c
        };
        if count > best_line_inliers {
            best_line_inliers = count;
            best_slope = slope;
            best_intercept = intercept;
        }
    }

    let search_window_s = cfg.max_shift_m + row_len * (1.0 - cos_max_skew) + 0.5;

    if best_line_inliers >= 4 && (part_a_skipped || abs_f64(best_slope) > 1e-4) {
        // 2-pass trimmed OLS over all line inliers in `cand_se2` (suppresses laterally offset posts).
        for &ols_tol in &[slope_tol, slope_tol.min(0.24)] {
            let mut sum_w = 0.0_f64;
            let mut sum_s = 0.0_f64;
            let mut sum_n = 0.0_f64;
            let mut sum_ss = 0.0_f64;
            let mut sum_sn = 0.0_f64;
            for d in &sc.cand_se2 {
                if abs_f64(d.n_raw - (best_intercept + best_slope * d.s_raw)) <= ols_tol {
                    sum_w += 1.0;
                    sum_s += d.s_raw;
                    sum_n += d.n_raw;
                    sum_ss += d.s_raw * d.s_raw;
                    sum_sn += d.s_raw * d.n_raw;
                }
            }
            if sum_w >= 6.0 {
                let inv_w = 1.0 / sum_w;
                let mean_s = sum_s * inv_w;
                let mean_n = sum_n * inv_w;
                let var_s = sum_ss - sum_s * mean_s;
                if var_s > 1e-6 {
                    let cov_sn = sum_sn - sum_s * mean_n;
                    best_slope = cov_sn / var_s;
                    best_intercept = mean_n - best_slope * mean_s;
                }
            }
        }

        let theta_est = libm::atan(-best_slope).clamp(-max_skew, max_skew);
        let (sin_e, cos_e) = fast_sincos_f64(theta_est);
        let mnx = -mid_ty;
        let mny = mid_tx;
        let n_at_mid = best_intercept + best_slope * mid_s;

        // Base SE(2) rotating around row midpoint and cancelling cross-track offset at midpoint.
        let base_tx = mx - (cos_e * mx - sin_e * my) - n_at_mid * mnx;
        let base_ty = my - (sin_e * mx + cos_e * my) - n_at_mid * mny;

        // Un-rotate and project ALL `cand_se2` ONCE into 1D row coordinates.
        sc.rot_cand.clear();
        sc.rot_cand.reserve(sc.cand_se2.len());
        let corridor_tol = cfg.max_cross_track_m * 1.35;
        let use_chord_fast = frame.is_chord_monotonic() && frame.max_chord_dev_m() <= 0.15;

        if use_chord_fast {
            let (ax0, ay0, tx0, ty0) = frame.chord_basis();
            let a_ux = cos_e * tx0 + sin_e * ty0;
            let a_uy = -sin_e * tx0 + cos_e * ty0;
            let b_u = (base_tx - ax0) * tx0 + (base_ty - ay0) * ty0;
            let b_n = -(base_tx - ax0) * ty0 + (base_ty - ay0) * tx0;

            #[cfg(feature = "simd")]
            {
                let m = sc.cand_se2.len();
                sc.score_sc.proj_u.resize(m, 0.0);
                sc.score_sc.proj_n.resize(m, 0.0);
                crate::simd::project_affine_f64_batch(
                    &sc.score_sc.proj_x,
                    &sc.score_sc.proj_y,
                    a_ux,
                    a_uy,
                    b_u,
                    b_n,
                    &mut sc.score_sc.proj_u,
                    &mut sc.score_sc.proj_n,
                );
                for (i, &d) in sc.cand_se2.iter().enumerate() {
                    let n_rot = sc.score_sc.proj_n[i];
                    if abs_f64(n_rot) <= corridor_tol {
                        sc.rot_cand.push(DetItem {
                            s_raw: sc.score_sc.proj_u[i],
                            n_raw: n_rot,
                            ..d
                        });
                    }
                }
            }

            #[cfg(not(feature = "simd"))]
            for &d in &sc.cand_se2 {
                let n_rot = -a_uy * d.x_m + a_ux * d.y_m + b_n;
                if abs_f64(n_rot) <= corridor_tol {
                    let s_rot = a_ux * d.x_m + a_uy * d.y_m + b_u;
                    sc.rot_cand.push(DetItem {
                        s_raw: s_rot,
                        n_raw: n_rot,
                        ..d
                    });
                }
            }
        } else {
            let mut hint = 0usize;
            for &d in &sc.cand_se2 {
                let ax = cos_e * d.x_m - sin_e * d.y_m + base_tx;
                let ay = sin_e * d.x_m + cos_e * d.y_m + base_ty;
                let proj = frame.project_unchecked_hinted(ax, ay, &mut hint);
                if abs_f64(proj.cross_track_m) <= corridor_tol {
                    sc.rot_cand.push(DetItem {
                        s_raw: proj.along_track_m,
                        n_raw: proj.cross_track_m,
                        ..d
                    });
                }
            }
        }

        if !sc.rot_cand.is_empty() {
            sort_items_by_s_raw(&mut sc.rot_cand);

            let max_peaks = if use_caliper_pruning && use_chord_fast {
                6
            } else {
                10
            };
            let mut hough_peaks = [(0.0_f64, -1.0_f64); 10];
            let peak_len = hough_top_1d_shifts(
                slot_s,
                slot_cal,
                slot_flags,
                &sc.rot_cand,
                search_window_s,
                inlier_tol_m,
                cfg.caliper_sigma_m,
                max_peaks,
                &mut hough_peaks,
            );

            // Rank Hough peaks in 1D; keep top 3 sorted descending by 1D MLESAC.
            let mut top3: [(f64, f64); 3] = [(0.0, -1.0); 3];
            let mut top3_len = 0usize;
            let mut best_1d_inliers = 0usize;
            for &(ds, _) in &hough_peaks[..peak_len] {
                let s1d = score_1d_shift(
                    slot_s,
                    slot_cal,
                    slot_flags,
                    &sc.rot_cand,
                    ds,
                    inlier_tol_m,
                    cfg,
                    &mut sc.score_sc,
                );
                if s1d.inliers > best_1d_inliers {
                    best_1d_inliers = s1d.inliers;
                }
                insert_top_shift_capped(&mut top3, &mut top3_len, 3, ds, s1d.mlesac, 0.5 * inlier_tol_m);
            }

            // Sort top3 descending by 1D score.
            for a in 0..top3_len {
                for b in (a + 1)..top3_len {
                    if top3[b].1 > top3[a].1 {
                        top3.swap(a, b);
                    }
                }
            }

            // On straight/jittered rows with a clear #1 winner (>3% ahead of #2 and >=65% inliers),
            // verify only #1 in full 2D SE(2) (saves 2 redundant 2D scoring sweeps).
            let eval_count = if use_chord_fast
                && top3_len >= 1
                && best_1d_inliers * 100 >= sc.rot_cand.len() * 65
                && (top3_len == 1 || top3[0].1 > top3[1].1 * 1.03)
            {
                1
            } else {
                top3_len
            };

            for &(ds, _) in &top3[..eval_count] {
                let xf = Se2Transform {
                    theta_rad: theta_est,
                    cos_t: cos_e,
                    sin_t: sin_e,
                    tx_m: base_tx + ds * mid_tx,
                    ty_m: base_ty + ds * mid_ty,
                };
                let score = score_se2(frame, &sc.cand_se2, xf, inlier_tol_m, cfg, &mut sc.score_sc);
                if score.is_better_than(best_score) {
                    best_score = score;
                    best_xf = xf;
                }
            }
        }
    }

    // Refine Fast Path 1 / 1D consensus via trimmed 2D Kabsch LS *before* deciding if
    // the slower 2-point RANSAC fallback is needed (critical for curved & torture rows).
    if best_score.inliers >= 2 {
        refine_se2_kabsch(
            frame,
            &sc.cand_se2,
            &mut best_xf,
            &mut best_score,
            inlier_tol_m,
            cfg,
            3,
            &mut sc.pairs,
            &mut sc.score_sc,
        );
    }

    // On curved rows, an arc-length shift `ds` couples with rigid heading `dtheta ≈ kappa * ds`.
    if best_score.inliers >= 4 && frame.max_chord_dev_m() > 0.15 && cfg.max_shift_m > 0.5 * spacing_m
    {
        disambiguate_curved_arc_aliases(
            frame,
            &sc.cand_se2,
            &mut best_xf,
            &mut best_score,
            spacing_m,
            inlier_tol_m,
            cfg,
            &mut sc.pairs,
            &mut sc.score_sc,
        );
    }

    // Fast Path 2: Strided 2-point Kabsch SE(2) RANSAC fallback when Fast Path 1 + Kabsch
    // did not reach strong consensus (< 60% of candidate detections or < 6 inliers).
    let need_2pt_ransac = best_score.inliers * 10 < sc.cand_se2.len() * 6 || best_score.inliers < 6;
    if need_2pt_ransac {
        let prev_inliers = best_score.inliers;
        let prev_mlesac = best_score.mlesac;
        let dist_tol = 2.5 * inlier_tol_m;
        let num_pairs = (cfg.ransac_iterations as usize / 16).clamp(12, 20);
        let mut best_sub_inliers = score_se2_fast_count(
            frame,
            sub,
            best_xf,
            inlier_tol_m,
            cfg.max_cross_track_m,
        );
        let is_curved = frame.max_chord_dev_m() > 0.15;

        for _ in 0..num_pairs {
            let mut idx_a = rng.gen_range(sc.cand_se2.len());
            let mut idx_b = rng.gen_range(sc.cand_se2.len());
            for _ in 0..6 {
                if idx_a != idx_b
                    && abs_f64(sc.cand_se2[idx_b].s_raw - sc.cand_se2[idx_a].s_raw) >= min_baseline
                {
                    break;
                }
                idx_a = rng.gen_range(sc.cand_se2.len());
                idx_b = rng.gen_range(sc.cand_se2.len());
            }
            if idx_a == idx_b {
                continue;
            }
            if sc.cand_se2[idx_a].s_raw > sc.cand_se2[idx_b].s_raw {
                core::mem::swap(&mut idx_a, &mut idx_b);
            }

            let da = sc.cand_se2[idx_a];
            let db = sc.cand_se2[idx_b];
            let ds_ab = db.s_raw - da.s_raw;
            let dqx = db.x_m - da.x_m;
            let dqy = db.y_m - da.y_m;
            let d_det2 = dqx * dqx + dqy * dqy;
            let d_det = fast_sqrt_f64(d_det2);
            if d_det < 0.5 * spacing_m {
                continue;
            }

            let u_lo = slot_s.partition_point(|&s| s < da.s_raw - search_window_s);
            let u_hi = slot_s.partition_point(|&s| s <= da.s_raw + search_window_s);
            if u_lo >= u_hi {
                continue;
            }

            let mut v_window = row_len * (1.0 - cos_max_skew) + dist_tol + 0.2;
            if is_curved {
                v_window += ds_ab * 0.08;
            }
            let d_min = (d_det - dist_tol).max(0.0);
            let d_max = d_det + dist_tol;
            let d_min2 = d_min * d_min;
            let d_max2 = d_max * d_max;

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
                    let dpx = pv.x_m - pu.x_m;
                    let dpy = pv.y_m - pu.y_m;
                    let d_slot2 = dpx * dpx + dpy * dpy;
                    if d_slot2 < d_min2 || d_slot2 > d_max2 {
                        continue;
                    }

                    let Some(xf) = kabsch_2d_pair_fast(
                        da.x_m,
                        da.y_m,
                        db.x_m,
                        db.y_m,
                        pu.x_m,
                        pu.y_m,
                        pv.x_m,
                        pv.y_m,
                        cos_max_skew,
                    ) else {
                        continue;
                    };

                    let sub_cnt = score_se2_fast_count(
                        frame,
                        sub,
                        xf,
                        inlier_tol_m,
                        cfg.max_cross_track_m,
                    );
                    if sub_cnt + 2 >= best_sub_inliers {
                        let score = score_se2(
                            frame,
                            &sc.cand_se2,
                            xf,
                            inlier_tol_m,
                            cfg,
                            &mut sc.score_sc,
                        );
                        if score.is_better_than(best_score) {
                            best_score = score;
                            best_xf = Se2Transform {
                                theta_rad: libm::atan2(xf.sin_t, xf.cos_t),
                                ..xf
                            };
                            if sub_cnt > best_sub_inliers {
                                best_sub_inliers = sub_cnt;
                            }
                        }
                    }
                }
            }
        }

        if best_score.inliers > prev_inliers || best_score.mlesac > prev_mlesac + 1e-9 {
            refine_se2_kabsch(
                frame,
                &sc.cand_se2,
                &mut best_xf,
                &mut best_score,
                inlier_tol_m,
                cfg,
                3,
                &mut sc.pairs,
                &mut sc.score_sc,
            );
            if best_score.inliers >= 4
                && frame.max_chord_dev_m() > 0.15
                && cfg.max_shift_m > 0.5 * spacing_m
            {
                disambiguate_curved_arc_aliases(
                    frame,
                    &sc.cand_se2,
                    &mut best_xf,
                    &mut best_score,
                    spacing_m,
                    inlier_tol_m,
                    cfg,
                    &mut sc.pairs,
                    &mut sc.score_sc,
                );
            }
        }
    }

    if best_score.inliers < 2 {
        return None;
    }

    Some((best_xf, best_score))
}

/// Computes a jitter-resistant unit tangent at arc-length `s` using a chord of span `2 * half_win`.
#[inline]
fn smoothed_tangent_at_s(frame: &RowFrame, s: f64, half_win: f64) -> (f64, f64) {
    let row_len = frame.total_length_m();
    let s0 = (s - half_win).max(0.0);
    let s1 = (s + half_win).min(row_len);
    if s1 - s0 <= 1e-6 {
        let (_, _, tx, ty) = frame.sample_at_s(s);
        return (tx, ty);
    }
    let (x0, y0, _, _) = frame.sample_at_s(s0);
    let (x1, y1, _, _) = frame.sample_at_s(s1);
    let dx = x1 - x0;
    let dy = y1 - y0;
    let n2 = dx * dx + dy * dy;
    if n2 > 1e-18 {
        let inv_n = fast_inv_sqrt_f64(n2);
        (dx * inv_n, dy * inv_n)
    } else {
        let (_, _, tx, ty) = frame.sample_at_s(s);
        (tx, ty)
    }
}

/// Disambiguates integer-slot periodic aliases on curved rows by sliding `best_xf` rigidly along
/// the polyline by `k * spacing_m` (coupling translation and heading rotation along the arc).
#[allow(clippy::too_many_arguments)]
fn disambiguate_curved_arc_aliases(
    frame: &RowFrame,
    cand: &[DetItem],
    best_xf: &mut Se2Transform,
    best_score: &mut Score,
    spacing_m: f64,
    inlier_tol_m: f64,
    cfg: &AlignConfig,
    pairs: &mut Vec<(usize, usize, f64)>,
    score_sc: &mut ScoringScratch,
) {
    let row_len = frame.total_length_m();
    let mid_s = 0.5 * row_len;
    let half_win = (0.12 * row_len).clamp(4.0, 20.0);
    let (mx, my, _, _) = frame.sample_at_s(mid_s);
    let (mtx, mty) = smoothed_tangent_at_s(frame, mid_s, half_win);
    let (bmx, bmy) = best_xf.apply(mx, my);
    let base_shift = frame.project_unchecked(bmx, bmy).along_track_m - mid_s;
    let limit = cfg.max_shift_m + spacing_m;
    let k_min = (((-limit - base_shift) / spacing_m) as isize - 1).max(-20);
    let k_max = (((limit - base_shift) / spacing_m) as isize + 1).min(20);
    let max_skew = cfg.max_heading_skew_rad;
    let base_xf = *best_xf;
    let mut improved = false;

    for k in k_min..=k_max {
        if k == 0 {
            continue;
        }
        let ds = (k as f64) * spacing_m;
        let dst_s = (mid_s + ds).clamp(0.0, row_len);
        let (dx, dy, _, _) = frame.sample_at_s(dst_s);
        let (dtx, dty) = smoothed_tangent_at_s(frame, dst_s, half_win);
        let dtheta = libm::atan2(mtx * dty - mty * dtx, mtx * dtx + mty * dty);
        let new_theta = base_xf.theta_rad + dtheta;
        if abs_f64(new_theta) > max_skew + 1e-4 {
            continue;
        }
        let (sd, cd) = fast_sincos_f64(dtheta);
        let (sn, cn) = fast_sincos_f64(new_theta);
        let bx = base_xf.tx_m - mx;
        let by = base_xf.ty_m - my;
        let tx = dx + (cd * bx - sd * by);
        let ty = dy + (sd * bx + cd * by);
        let xf_slid = Se2Transform {
            theta_rad: new_theta.clamp(-max_skew, max_skew),
            cos_t: cn,
            sin_t: sn,
            tx_m: tx,
            ty_m: ty,
        };

        let score = score_se2(frame, cand, xf_slid, inlier_tol_m, cfg, score_sc);
        if score.is_better_than(*best_score) {
            *best_score = score;
            *best_xf = xf_slid;
            improved = true;
        }
    }

    if improved {
        refine_se2_kabsch(
            frame,
            cand,
            best_xf,
            best_score,
            inlier_tol_m,
            cfg,
            3,
            pairs,
            score_sc,
        );
    }
}

/// Trig-free closed-form 2D Kabsch SE(2) from 2 correspondences `(qa, qb) -> (pa, pb)`.
/// Rejects hypotheses with `cos(theta) < cos_max_skew` without calling `atan2`, `cos`, or `sin`.
#[allow(clippy::too_many_arguments)]
#[inline]
fn kabsch_2d_pair_fast(
    qax: f64,
    qay: f64,
    qbx: f64,
    qby: f64,
    pax: f64,
    pay: f64,
    pbx: f64,
    pby: f64,
    cos_max_skew: f64,
) -> Option<Se2Transform> {
    let dqx = qbx - qax;
    let dqy = qby - qay;
    let dpx = pbx - pax;
    let dpy = pby - pay;

    let c = dqx * dpx + dqy * dpy;
    let s = dqx * dpy - dqy * dpx;
    let r2 = c * c + s * s;
    if r2 < 1e-18 || c <= 0.0 {
        return None;
    }
    let inv_r = fast_inv_sqrt_f64(r2);
    let cos_t = c * inv_r;
    if cos_t < cos_max_skew {
        return None;
    }
    let sin_t = s * inv_r;

    let qmx = 0.5 * (qax + qbx);
    let qmy = 0.5 * (qay + qby);
    let pmx = 0.5 * (pax + pbx);
    let pmy = 0.5 * (pay + pby);

    let tx = pmx - (cos_t * qmx - sin_t * qmy);
    let ty = pmy - (sin_t * qmx + cos_t * qmy);

    Some(Se2Transform {
        theta_rad: 0.0,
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
    let (sin_t, cos_t) = fast_sincos_f64(theta);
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

/// Locates the nearest slot index to `(qx, qy)` starting from running pointer `j`.
#[inline(always)]
fn advance_nearest_slot_2d(slots: &[PlantingSlot], qx: f64, qy: f64, j: &mut usize) -> usize {
    let n = slots.len();
    let mut idx = *j;
    let mut cur_d2 = {
        let dx = qx - slots[idx].x_m;
        let dy = qy - slots[idx].y_m;
        dx * dx + dy * dy
    };
    while idx + 1 < n {
        let dx = qx - slots[idx + 1].x_m;
        let dy = qy - slots[idx + 1].y_m;
        let next_d2 = dx * dx + dy * dy;
        if next_d2 <= cur_d2 {
            idx += 1;
            cur_d2 = next_d2;
        } else {
            break;
        }
    }
    while idx > 0 {
        let dx = qx - slots[idx - 1].x_m;
        let dy = qy - slots[idx - 1].y_m;
        let prev_d2 = dx * dx + dy * dy;
        if prev_d2 < cur_d2 {
            idx -= 1;
            cur_d2 = prev_d2;
        } else {
            break;
        }
    }
    *j = idx;
    idx
}

/// Ultra-fast inlier counter on a strided subsample for 2-point SE(2) pre-filtering.
fn score_se2_fast_count(
    frame: &RowFrame,
    sub: &[DetItem],
    xf: Se2Transform,
    inlier_tol_m: f64,
    max_cross_track_m: f64,
) -> usize {
    let slots = frame.slots();
    let slot_flags = frame.slot_flags();
    let stx = frame.slot_tx();
    let sty = frame.slot_ty();
    let n = slots.len();

    if frame.is_chord_monotonic() && frame.max_chord_dev_m() <= 0.15 {
        let slot_u = frame.slot_chord_u();
        let (ax0, ay0, tx0, ty0) = frame.chord_basis();
        let a_ux = xf.cos_t * tx0 + xf.sin_t * ty0;
        let a_uy = -xf.sin_t * tx0 + xf.cos_t * ty0;
        let b_u = (xf.tx_m - ax0) * tx0 + (xf.ty_m - ay0) * ty0;
        let b_n = -(xf.tx_m - ax0) * ty0 + (xf.ty_m - ay0) * tx0;
        let approx_n_gate = max_cross_track_m + 0.20;

        let mut j = 0usize;
        let mut inliers = 0usize;
        let mut last_slot: Option<usize> = None;

        for d in sub {
            let n_approx = -a_uy * d.x_m + a_ux * d.y_m + b_n;
            if abs_f64(n_approx) > approx_n_gate {
                continue;
            }
            let u_q = a_ux * d.x_m + a_uy * d.y_m + b_u;
            while j + 1 < n && slot_u[j + 1] < u_q {
                j += 1;
            }
            while j > 0 && slot_u[j] > u_q {
                j -= 1;
            }
            let best_j = if j + 1 < n && abs_f64(slot_u[j + 1] - u_q) < abs_f64(u_q - slot_u[j]) {
                j + 1
            } else {
                j
            };
            let (qx, qy) = xf.apply(d.x_m, d.y_m);
            let dx = qx - slots[best_j].x_m;
            let dy = qy - slots[best_j].y_m;
            let ds = dx * stx[best_j] + dy * sty[best_j];
            let dn = -sty[best_j] * dx + stx[best_j] * dy;
            if abs_f64(ds) <= inlier_tol_m
                && abs_f64(dn) <= max_cross_track_m
                && (slot_flags[best_j] & FLAG_EXPECTED_EMPTY) == 0
                && last_slot != Some(best_j)
            {
                inliers += 1;
                last_slot = Some(best_j);
            }
        }
        return inliers;
    }

    let mut j = 0usize;
    let mut inliers = 0usize;
    let mut last_slot: Option<usize> = None;

    for d in sub {
        let (qx, qy) = xf.apply(d.x_m, d.y_m);
        let best_j = advance_nearest_slot_2d(slots, qx, qy, &mut j);
        let dx = qx - slots[best_j].x_m;
        let dy = qy - slots[best_j].y_m;
        let ds = dx * stx[best_j] + dy * sty[best_j];
        let dn = -sty[best_j] * dx + stx[best_j] * dy;
        if abs_f64(ds) <= inlier_tol_m
            && abs_f64(dn) <= max_cross_track_m
            && (slot_flags[best_j] & FLAG_EXPECTED_EMPTY) == 0
            && last_slot != Some(best_j)
        {
            inliers += 1;
            last_slot = Some(best_j);
        }
    }
    inliers
}

/// Fast O(M + N) monotonic two-pointer MLESAC scorer for a 2D SE(2) hypothesis.
fn score_se2(
    frame: &RowFrame,
    cand: &[DetItem],
    xf: Se2Transform,
    inlier_tol_m: f64,
    cfg: &AlignConfig,
    score_sc: &mut ScoringScratch,
) -> Score {
    let slots = frame.slots();
    let slot_cal = frame.slot_caliper();
    let slot_flags = frame.slot_flags();
    let stx = frame.slot_tx();
    let sty = frame.slot_ty();
    let n = slots.len();
    let inv_tol2 = 1.0 / (inlier_tol_m * inlier_tol_m);
    let inv_max_n2 = 1.0 / (cfg.max_cross_track_m * cfg.max_cross_track_m);
    let inv_cal_sigma = if cfg.caliper_sigma_m > 0.0 {
        (1.0 / cfg.caliper_sigma_m) as f32
    } else {
        0.0
    };

    #[cfg(feature = "simd")]
    {
        score_sc.ds.clear();
        score_sc.dn.clear();
        score_sc.dcal.clear();
        score_sc.scal.clear();
        score_sc.slot.clear();
        let mut j = 0usize;
        let mut prev_slot = u32::MAX;
        let mut has_dup = false;

        if frame.is_chord_monotonic() && frame.max_chord_dev_m() <= 0.15 {
            let slot_u = frame.slot_chord_u();
            let (ax0, ay0, tx0, ty0) = frame.chord_basis();
            let a_ux = xf.cos_t * tx0 + xf.sin_t * ty0;
            let a_uy = -xf.sin_t * tx0 + xf.cos_t * ty0;
            let b_u = (xf.tx_m - ax0) * tx0 + (xf.ty_m - ay0) * ty0;
            let b_n = -(xf.tx_m - ax0) * ty0 + (xf.ty_m - ay0) * tx0;

            let m = cand.len();
            debug_assert_eq!(score_sc.proj_x.len(), m);
            debug_assert_eq!(score_sc.proj_y.len(), m);
            score_sc.proj_u.resize(m, 0.0);
            score_sc.proj_n.resize(m, 0.0);
            crate::simd::project_affine_f64_batch(
                &score_sc.proj_x,
                &score_sc.proj_y,
                a_ux,
                a_uy,
                b_u,
                b_n,
                &mut score_sc.proj_u,
                &mut score_sc.proj_n,
            );

            if frame.is_straight() {
                for (i, d) in cand.iter().enumerate() {
                    let dn = score_sc.proj_n[i];
                    if abs_f64(dn) > cfg.max_cross_track_m {
                        continue;
                    }
                    let u_q = score_sc.proj_u[i];
                    while j + 1 < n && slot_u[j + 1] < u_q {
                        j += 1;
                    }
                    while j > 0 && slot_u[j] > u_q {
                        j -= 1;
                    }
                    let best_j =
                        if j + 1 < n && abs_f64(slot_u[j + 1] - u_q) < abs_f64(u_q - slot_u[j]) {
                            j + 1
                        } else {
                            j
                        };
                    let ds = u_q - slot_u[best_j];
                    if abs_f64(ds) <= inlier_tol_m
                        && (slot_flags[best_j] & FLAG_EXPECTED_EMPTY) == 0
                    {
                        let sj = best_j as u32;
                        if sj == prev_slot {
                            has_dup = true;
                        }
                        prev_slot = sj;
                        score_sc.ds.push(ds as f32);
                        score_sc.dn.push(dn as f32);
                        score_sc.dcal.push(d.caliper_m);
                        score_sc.scal.push(slot_cal[best_j]);
                        score_sc.slot.push(sj);
                    }
                }
            } else {
                let approx_n_gate = cfg.max_cross_track_m + 0.20;
                for (i, d) in cand.iter().enumerate() {
                    if abs_f64(score_sc.proj_n[i]) > approx_n_gate {
                        continue;
                    }
                    let u_q = score_sc.proj_u[i];
                    while j + 1 < n && slot_u[j + 1] < u_q {
                        j += 1;
                    }
                    while j > 0 && slot_u[j] > u_q {
                        j -= 1;
                    }
                    let best_j =
                        if j + 1 < n && abs_f64(slot_u[j + 1] - u_q) < abs_f64(u_q - slot_u[j]) {
                            j + 1
                        } else {
                            j
                        };
                    let (qx, qy) = xf.apply(d.x_m, d.y_m);
                    let dx = qx - slots[best_j].x_m;
                    let dy = qy - slots[best_j].y_m;
                    let ds = dx * stx[best_j] + dy * sty[best_j];
                    let dn = -sty[best_j] * dx + stx[best_j] * dy;
                    if abs_f64(ds) <= inlier_tol_m
                        && abs_f64(dn) <= cfg.max_cross_track_m
                        && (slot_flags[best_j] & FLAG_EXPECTED_EMPTY) == 0
                    {
                        let sj = best_j as u32;
                        if sj == prev_slot {
                            has_dup = true;
                        }
                        prev_slot = sj;
                        score_sc.ds.push(ds as f32);
                        score_sc.dn.push(dn as f32);
                        score_sc.dcal.push(d.caliper_m);
                        score_sc.scal.push(slot_cal[best_j]);
                        score_sc.slot.push(sj);
                    }
                }
            }
        } else {
            for d in cand {
                let (qx, qy) = xf.apply(d.x_m, d.y_m);
                let best_j = advance_nearest_slot_2d(slots, qx, qy, &mut j);
                let dx = qx - slots[best_j].x_m;
                let dy = qy - slots[best_j].y_m;
                let ds = dx * stx[best_j] + dy * sty[best_j];
                let dn = -sty[best_j] * dx + stx[best_j] * dy;
                if abs_f64(ds) <= inlier_tol_m
                    && abs_f64(dn) <= cfg.max_cross_track_m
                    && (slot_flags[best_j] & FLAG_EXPECTED_EMPTY) == 0
                {
                    let sj = best_j as u32;
                    if sj == prev_slot {
                        has_dup = true;
                    }
                    prev_slot = sj;
                    score_sc.ds.push(ds as f32);
                    score_sc.dn.push(dn as f32);
                    score_sc.dcal.push(d.caliper_m);
                    score_sc.scal.push(slot_cal[best_j]);
                    score_sc.slot.push(sj);
                }
            }
        }
        finalize_mlesac_simd(score_sc, has_dup, inv_tol2, inv_max_n2, inv_cal_sigma)
    }

    #[cfg(not(feature = "simd"))]
    {
        let _ = score_sc;
        let mut j = 0usize;
        let mut inliers = 0usize;
        let mut mlesac = 0.0_f64;
        let mut residual_sum = 0.0_f64;
        let mut last_slot: Option<usize> = None;
        let mut last_err2 = f64::INFINITY;
        let mut last_reward = 0.0_f64;

        if frame.is_chord_monotonic() && frame.max_chord_dev_m() <= 0.15 {
            let slot_u = frame.slot_chord_u();
            let (ax0, ay0, tx0, ty0) = frame.chord_basis();
            let a_ux = xf.cos_t * tx0 + xf.sin_t * ty0;
            let a_uy = -xf.sin_t * tx0 + xf.cos_t * ty0;
            let b_u = (xf.tx_m - ax0) * tx0 + (xf.ty_m - ay0) * ty0;
            let b_n = -(xf.tx_m - ax0) * ty0 + (xf.ty_m - ay0) * tx0;
            let approx_n_gate = cfg.max_cross_track_m + 0.20;

            for d in cand {
                let n_approx = -a_uy * d.x_m + a_ux * d.y_m + b_n;
                if abs_f64(n_approx) > approx_n_gate {
                    continue;
                }
                let u_q = a_ux * d.x_m + a_uy * d.y_m + b_u;
                while j + 1 < n && slot_u[j + 1] < u_q {
                    j += 1;
                }
                while j > 0 && slot_u[j] > u_q {
                    j -= 1;
                }
                let best_j =
                    if j + 1 < n && abs_f64(slot_u[j + 1] - u_q) < abs_f64(u_q - slot_u[j]) {
                        j + 1
                    } else {
                        j
                    };

                let (ds, dn) = if frame.is_straight() {
                    (u_q - slot_u[best_j], n_approx)
                } else {
                    let (qx, qy) = xf.apply(d.x_m, d.y_m);
                    let dx = qx - slots[best_j].x_m;
                    let dy = qy - slots[best_j].y_m;
                    (
                        dx * stx[best_j] + dy * sty[best_j],
                        -sty[best_j] * dx + stx[best_j] * dy,
                    )
                };

                if abs_f64(ds) <= inlier_tol_m
                    && abs_f64(dn) <= cfg.max_cross_track_m
                    && (slot_flags[best_j] & FLAG_EXPECTED_EMPTY) == 0
                {
                    let err2 = ds * ds + dn * dn;
                    let rew = inlier_reward_compact(
                        ds,
                        dn,
                        inv_tol2,
                        inv_max_n2,
                        d.caliper_m,
                        slot_cal[best_j],
                        inv_cal_sigma,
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
        } else {
            for d in cand {
                let (qx, qy) = xf.apply(d.x_m, d.y_m);
                let best_j = advance_nearest_slot_2d(slots, qx, qy, &mut j);
                let dx = qx - slots[best_j].x_m;
                let dy = qy - slots[best_j].y_m;
                let ds = dx * stx[best_j] + dy * sty[best_j];
                let dn = -sty[best_j] * dx + stx[best_j] * dy;

                if abs_f64(ds) <= inlier_tol_m
                    && abs_f64(dn) <= cfg.max_cross_track_m
                    && (slot_flags[best_j] & FLAG_EXPECTED_EMPTY) == 0
                {
                    let err2 = ds * ds + dn * dn;
                    let rew = inlier_reward_compact(
                        ds,
                        dn,
                        inv_tol2,
                        inv_max_n2,
                        d.caliper_m,
                        slot_cal[best_j],
                        inv_cal_sigma,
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
        }

        Score {
            inliers,
            mlesac,
            residual_sum,
        }
    }
}

fn collect_se2_inlier_pairs(
    frame: &RowFrame,
    cand: &[DetItem],
    xf: Se2Transform,
    inlier_tol_m: f64,
    max_cross_track_m: f64,
    out: &mut Vec<(usize, usize, f64)>,
    score_sc: &mut ScoringScratch,
) {
    let slots = frame.slots();
    let slot_flags = frame.slot_flags();
    let stx = frame.slot_tx();
    let sty = frame.slot_ty();
    let n = slots.len();

    let mut j = 0usize;
    let mut last_slot: Option<usize> = None;
    let mut last_err2 = f64::INFINITY;

    if frame.is_chord_monotonic() && frame.max_chord_dev_m() <= 0.15 {
        let slot_u = frame.slot_chord_u();
        let (ax0, ay0, tx0, ty0) = frame.chord_basis();
        let a_ux = xf.cos_t * tx0 + xf.sin_t * ty0;
        let a_uy = -xf.sin_t * tx0 + xf.cos_t * ty0;
        let b_u = (xf.tx_m - ax0) * tx0 + (xf.ty_m - ay0) * ty0;
        let b_n = -(xf.tx_m - ax0) * ty0 + (xf.ty_m - ay0) * tx0;
        let approx_n_gate = max_cross_track_m + 0.20;

        #[cfg(feature = "simd")]
        {
            let m = cand.len();
            debug_assert_eq!(score_sc.proj_x.len(), m);
            debug_assert_eq!(score_sc.proj_y.len(), m);
            score_sc.proj_u.resize(m, 0.0);
            score_sc.proj_n.resize(m, 0.0);
            crate::simd::project_affine_f64_batch(
                &score_sc.proj_x,
                &score_sc.proj_y,
                a_ux,
                a_uy,
                b_u,
                b_n,
                &mut score_sc.proj_u,
                &mut score_sc.proj_n,
            );
            for (i, d) in cand.iter().enumerate() {
                let n_approx = score_sc.proj_n[i];
                if abs_f64(n_approx) > approx_n_gate {
                    continue;
                }
                let u_q = score_sc.proj_u[i];
                while j + 1 < n && slot_u[j + 1] < u_q {
                    j += 1;
                }
                while j > 0 && slot_u[j] > u_q {
                    j -= 1;
                }
                let best_j =
                    if j + 1 < n && abs_f64(slot_u[j + 1] - u_q) < abs_f64(u_q - slot_u[j]) {
                        j + 1
                    } else {
                        j
                    };
                let (ds, dn) = if frame.is_straight() {
                    (u_q - slot_u[best_j], n_approx)
                } else {
                    let (qx, qy) = xf.apply(d.x_m, d.y_m);
                    let dx = qx - slots[best_j].x_m;
                    let dy = qy - slots[best_j].y_m;
                    (
                        dx * stx[best_j] + dy * sty[best_j],
                        -sty[best_j] * dx + stx[best_j] * dy,
                    )
                };
                if abs_f64(ds) <= inlier_tol_m
                    && abs_f64(dn) <= max_cross_track_m
                    && (slot_flags[best_j] & FLAG_EXPECTED_EMPTY) == 0
                {
                    let err2 = ds * ds + dn * dn;
                    if last_slot == Some(best_j) {
                        if err2 < last_err2 {
                            if let Some(last) = out.last_mut() {
                                *last = (i, best_j, err2);
                            }
                            last_err2 = err2;
                        }
                    } else {
                        out.push((i, best_j, err2));
                        last_slot = Some(best_j);
                        last_err2 = err2;
                    }
                }
            }
            return;
        }

        #[cfg(not(feature = "simd"))]
        {
            let _ = score_sc;
            for (i, d) in cand.iter().enumerate() {
                let n_approx = -a_uy * d.x_m + a_ux * d.y_m + b_n;
                if abs_f64(n_approx) > approx_n_gate {
                    continue;
                }
                let u_q = a_ux * d.x_m + a_uy * d.y_m + b_u;
                while j + 1 < n && slot_u[j + 1] < u_q {
                    j += 1;
                }
                while j > 0 && slot_u[j] > u_q {
                    j -= 1;
                }
                let best_j =
                    if j + 1 < n && abs_f64(slot_u[j + 1] - u_q) < abs_f64(u_q - slot_u[j]) {
                        j + 1
                    } else {
                        j
                    };

                let (ds, dn) = if frame.is_straight() {
                    (u_q - slot_u[best_j], n_approx)
                } else {
                    let (qx, qy) = xf.apply(d.x_m, d.y_m);
                    let dx = qx - slots[best_j].x_m;
                    let dy = qy - slots[best_j].y_m;
                    (
                        dx * stx[best_j] + dy * sty[best_j],
                        -sty[best_j] * dx + stx[best_j] * dy,
                    )
                };

                if abs_f64(ds) <= inlier_tol_m
                    && abs_f64(dn) <= max_cross_track_m
                    && (slot_flags[best_j] & FLAG_EXPECTED_EMPTY) == 0
                {
                    let err2 = ds * ds + dn * dn;
                    if last_slot == Some(best_j) {
                        if err2 < last_err2 {
                            if let Some(last) = out.last_mut() {
                                *last = (i, best_j, err2);
                            }
                            last_err2 = err2;
                        }
                    } else {
                        out.push((i, best_j, err2));
                        last_slot = Some(best_j);
                        last_err2 = err2;
                    }
                }
            }
            return;
        }
    }

    let _ = score_sc;
    for (i, d) in cand.iter().enumerate() {
        let (qx, qy) = xf.apply(d.x_m, d.y_m);
        let best_j = advance_nearest_slot_2d(slots, qx, qy, &mut j);
        let dx = qx - slots[best_j].x_m;
        let dy = qy - slots[best_j].y_m;
        let ds = dx * stx[best_j] + dy * sty[best_j];
        let dn = -sty[best_j] * dx + stx[best_j] * dy;

        if abs_f64(ds) <= inlier_tol_m
            && abs_f64(dn) <= max_cross_track_m
            && (slot_flags[best_j] & FLAG_EXPECTED_EMPTY) == 0
        {
            let err2 = ds * ds + dn * dn;
            if last_slot == Some(best_j) {
                if err2 < last_err2 {
                    if let Some(last) = out.last_mut() {
                        *last = (i, best_j, err2);
                    }
                    last_err2 = err2;
                }
            } else {
                out.push((i, best_j, err2));
                last_slot = Some(best_j);
                last_err2 = err2;
            }
        }
    }
}
