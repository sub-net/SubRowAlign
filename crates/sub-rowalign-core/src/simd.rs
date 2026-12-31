//! Explicit runtime- and compile-time-dispatched SIMD kernels for `sub-rowalign-core`.
//!
//! All `unsafe` architecture intrinsics in `sub-rowalign-core` are isolated in this module
//! behind the opt-in `simd` feature. When `simd` is disabled, `lib.rs` enforces
//! `#![forbid(unsafe_code)]` and this module is not compiled.
//!
//! Supported SIMD backends:
//! - `x86_64` AVX2 + FMA (8-particle-parallel `f32`, 4-wide `f64`) — runtime-dispatched with
//!   `std`, compile-time-dispatched in `#![no_std]` when built with `+avx2,+fma`.
//! - `x86_64` SSE4.1 (4-particle-parallel `f32`, 2-wide `f64`) — runtime-dispatched with `std`,
//!   compile-time-dispatched in `#![no_std]` when built with `+sse4.1`.
//! - `aarch64` NEON (4-particle-parallel `f32`, 2-wide `f64`) — compile-time-dispatched.
//! - `wasm32` SIMD128 (4-particle-parallel `f32`, 2-wide `f64`) — compile-time-dispatched with
//!   `+simd128`.
//! - Portable scalar fallback on all other targets.

use alloc::vec::Vec;

use crate::math::{abs_f32, fast_exp_neg_f32, fast_sincos_f32, wrap_angle_f32};
use crate::seetree::{
    eval_cell_caliper_scalar, eval_cell_pos_only_scalar, record_extra_row, resolve_dominant_row,
    GridSlot, MatchParams, ValidObs, NO_ROW,
};
use crate::types::Particle;

/// Active SIMD execution backend selected for this process/target.
#[allow(dead_code)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Backend {
    #[cfg(all(
        target_arch = "x86_64",
        any(feature = "std", all(target_feature = "avx2", target_feature = "fma"))
    ))]
    Avx2Fma,
    #[cfg(all(
        target_arch = "x86_64",
        any(feature = "std", target_feature = "sse4.1")
    ))]
    Sse41,
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    Neon,
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    WasmSimd128,
    Scalar,
}

/// Detects the fastest available SIMD backend at runtime (`std` on `x86_64`) or compile time.
#[inline]
pub(crate) fn detect_backend() -> Backend {
    #[cfg(all(target_arch = "x86_64", feature = "std"))]
    {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            Backend::Avx2Fma
        } else if std::is_x86_feature_detected!("sse4.1") {
            Backend::Sse41
        } else {
            Backend::Scalar
        }
    }

    #[cfg(all(target_arch = "x86_64", not(feature = "std")))]
    {
        #[cfg(all(target_feature = "avx2", target_feature = "fma"))]
        {
            Backend::Avx2Fma
        }
        #[cfg(all(
            not(all(target_feature = "avx2", target_feature = "fma")),
            target_feature = "sse4.1"
        ))]
        {
            Backend::Sse41
        }
        #[cfg(not(target_feature = "sse4.1"))]
        {
            Backend::Scalar
        }
    }

    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        Backend::Neon
    }

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        Backend::WasmSimd128
    }

    #[cfg(not(any(
        target_arch = "x86_64",
        all(target_arch = "aarch64", target_feature = "neon"),
        all(target_arch = "wasm32", target_feature = "simd128")
    )))]
    {
        Backend::Scalar
    }
}

/// Returns the human-readable identifier of the active SIMD backend.
#[inline]
pub(crate) fn active_backend_name() -> &'static str {
    match detect_backend() {
        #[cfg(all(
            target_arch = "x86_64",
            any(feature = "std", all(target_feature = "avx2", target_feature = "fma"))
        ))]
        Backend::Avx2Fma => "avx2+fma",
        #[cfg(all(
            target_arch = "x86_64",
            any(feature = "std", target_feature = "sse4.1")
        ))]
        Backend::Sse41 => "sse4.1",
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        Backend::Neon => "neon",
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        Backend::WasmSimd128 => "wasm-simd128",
        Backend::Scalar => "scalar",
    }
}

// ---------------------------------------------------------------------------
// Scalar reference kernels (fallback and tail handlers)
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn eval_particles_dilated_scalar(
    px_rel: &[f32],
    py_rel: &[f32],
    cos_f32: &[f32],
    sin_f32: &[f32],
    obs_slice: &[ValidObs],
    nx: u32,
    ny: u32,
    inv_cell_m: f32,
    offsets: &[u32],
    slots: &[GridSlot],
    mp: &MatchParams,
    step_ll: &mut [f32],
    particle_row: &mut [u32],
    particle_matches: &mut [u16],
    particle_d2_sum: &mut [f32],
    extra_spill: &mut Vec<(u8, u32, u16, f32)>,
) -> (f32, f32) {
    let n = px_rel.len();
    let nx_usize = nx as usize;
    let mut min_ll = f32::INFINITY;
    let mut max_ll = f32::NEG_INFINITY;

    for i in 0..n {
        let px = px_rel[i];
        let py = py_rel[i];
        let c = cos_f32[i];
        let s = sin_f32[i];

        let mut ll = 0.0_f32;
        let mut total_matches: u16 = 0;
        let mut r0 = NO_ROW;
        let mut c0: u16 = 0;
        let mut d0 = 0.0_f32;
        let mut r1 = NO_ROW;
        let mut c1: u16 = 0;
        let mut d1 = 0.0_f32;
        let mut extra_rows: [(u32, u16, f32); 2] = [(NO_ROW, 0, 0.0); 2];
        let mut extra_len = 0usize;
        let mut any_spill = false;

        for obs in obs_slice {
            let wx = px + c * obs.x_m - s * obs.y_m;
            let wy = py + s * obs.x_m + c * obs.y_m;
            let mut best = (mp.outlier_nll_floor, NO_ROW, mp.max_dist_sq);

            if wx >= 0.0 && wy >= 0.0 {
                let cx = (wx * inv_cell_m) as u32;
                let cy = (wy * inv_cell_m) as u32;
                if cx < nx && cy < ny {
                    let idx = (cy as usize) * nx_usize + (cx as usize);
                    let start = offsets[idx] as usize;
                    let end = offsets[idx + 1] as usize;
                    if start < end {
                        let slice = &slots[start..end];
                        if obs.has_caliper {
                            eval_cell_caliper_scalar(slice, wx, wy, obs.caliper_m, mp, &mut best);
                        } else {
                            eval_cell_pos_only_scalar(slice, wx, wy, mp, &mut best);
                        }
                    }
                }
            }

            ll -= obs.conf_weight * best.0;
            let matched_row = best.1;
            if matched_row != NO_ROW {
                let d2 = best.2;
                total_matches = total_matches.saturating_add(1);
                if r0 == matched_row {
                    c0 = c0.saturating_add(1);
                    d0 += d2;
                } else if r0 == NO_ROW {
                    r0 = matched_row;
                    c0 = 1;
                    d0 = d2;
                } else if r1 == matched_row {
                    c1 = c1.saturating_add(1);
                    d1 += d2;
                } else if r1 == NO_ROW {
                    r1 = matched_row;
                    c1 = 1;
                    d1 = d2;
                } else {
                    record_extra_row(
                        0,
                        matched_row,
                        d2,
                        &mut extra_rows,
                        &mut extra_len,
                        extra_spill,
                        &mut any_spill,
                    );
                }
            }
        }

        let (dom_row, dom_count, dom_d2) = resolve_dominant_row(
            0,
            r0,
            c0,
            d0,
            r1,
            c1,
            d1,
            &extra_rows[..extra_len],
            extra_spill,
            any_spill,
        );
        step_ll[i] = ll;
        particle_row[i] = dom_row;
        particle_matches[i] = total_matches;
        particle_d2_sum[i] = if dom_count > 0 {
            dom_d2 / (dom_count as f32)
        } else {
            mp.max_dist_sq
        };
        if ll < min_ll {
            min_ll = ll;
        }
        if ll > max_ll {
            max_ll = ll;
        }
    }

    (min_ll, max_ll)
}

#[allow(clippy::too_many_arguments)]
fn predict_particles_scalar(
    xs: &mut [f64],
    ys: &mut [f64],
    px_rel: &mut [f32],
    py_rel: &mut [f32],
    thetas_f32: &mut [f32],
    cos_f32: &mut [f32],
    sin_f32: &mut [f32],
    particles: &mut [Particle],
    ds: &[f32],
    dlat: &[f32],
    dth: &[f32],
    ox: f64,
    oy: f64,
) {
    let n = xs.len();
    for i in 0..n {
        let th = thetas_f32[i];
        let dt = dth[i];
        let (sm, cm) = fast_sincos_f32(th + 0.5 * dt);
        let th_new = wrap_angle_f32(th + dt);
        let (sn, cn) = fast_sincos_f32(th_new);
        let dx = cm * ds[i] - sm * dlat[i];
        let dy = sm * ds[i] + cm * dlat[i];
        let x = xs[i] + dx as f64;
        let y = ys[i] + dy as f64;
        xs[i] = x;
        ys[i] = y;
        px_rel[i] = (x - ox) as f32;
        py_rel[i] = (y - oy) as f32;
        thetas_f32[i] = th_new;
        cos_f32[i] = cn;
        sin_f32[i] = sn;
        particles[i].x_m = x;
        particles[i].y_m = y;
        particles[i].theta_rad = th_new as f64;
    }
}

fn evaluate_tempered_weights_scalar(
    prev_log_w: &[f32],
    step_ll: &[f32],
    alpha: f32,
    out_w: &mut [f32],
) -> (f64, f32, f64) {
    let n = prev_log_w.len();
    let mut max_lw = f32::NEG_INFINITY;
    for i in 0..n {
        let lw = prev_log_w[i] + alpha * step_ll[i];
        if lw > max_lw {
            max_lw = lw;
        }
    }
    let mut sum_w = 0.0_f64;
    for i in 0..n {
        let w = fast_exp_neg_f32(prev_log_w[i] + alpha * step_ll[i] - max_lw);
        out_w[i] = w;
        sum_w += w as f64;
    }
    if sum_w <= 0.0 || !sum_w.is_finite() {
        let inv_n = 1.0_f32 / (n as f32);
        out_w.fill(inv_n);
        return (n as f64, max_lw, 0.0);
    }
    let inv_sum = (1.0 / sum_w) as f32;
    let mut sum_w2 = 0.0_f64;
    for w in out_w.iter_mut() {
        let wn = *w * inv_sum;
        *w = wn;
        sum_w2 += (wn as f64) * (wn as f64);
    }
    let n_eff = if sum_w2 > 0.0 { 1.0 / sum_w2 } else { n as f64 };
    (n_eff, max_lw, sum_w)
}

#[allow(clippy::too_many_arguments)]
fn compute_estimate_moments_scalar(
    xs: &[f64],
    ys: &[f64],
    px_rel: &[f32],
    py_rel: &[f32],
    thetas_f32: &[f32],
    cos_f32: &[f32],
    sin_f32: &[f32],
    weights: &[f32],
    origin_x: f64,
    origin_y: f64,
) -> (f64, f64, f64, f64, f64, f64) {
    let n = weights.len();
    let mut xm = 0.0_f64;
    let mut ym = 0.0_f64;
    let mut sm = 0.0_f64;
    let mut cm = 0.0_f64;
    for i in 0..n {
        let w = weights[i] as f64;
        xm += w * xs[i];
        ym += w * ys[i];
        sm += w * sin_f32[i] as f64;
        cm += w * cos_f32[i] as f64;
    }
    let theta_mean = libm::atan2(sm, cm);
    let xm_rel = (xm - origin_x) as f32;
    let ym_rel = (ym - origin_y) as f32;
    let tm_f = theta_mean as f32;

    let mut vx = 0.0_f64;
    let mut vy = 0.0_f64;
    let mut vt = 0.0_f64;
    for i in 0..n {
        let w = weights[i] as f64;
        let dx = (px_rel[i] - xm_rel) as f64;
        let dy = (py_rel[i] - ym_rel) as f64;
        let dth = wrap_angle_f32(thetas_f32[i] - tm_f) as f64;
        vx += w * dx * dx;
        vy += w * dy * dy;
        vt += w * dth * dth;
    }
    (xm, ym, theta_mean, vx, vy, vt)
}

fn best_line_slope_scalar(
    s: &[f32],
    n: &[f32],
    slopes: &[f32],
    intercepts: &[f32],
    tol: f32,
) -> (usize, usize) {
    let mut best_idx = 0usize;
    let mut best_cnt = 0usize;
    for t in 0..slopes.len() {
        let m = slopes[t];
        let b = intercepts[t];
        let mut cnt = 0usize;
        for i in 0..s.len() {
            if abs_f32(n[i] - (b + m * s[i])) <= tol {
                cnt += 1;
            }
        }
        if cnt > best_cnt {
            best_cnt = cnt;
            best_idx = t;
        }
    }
    (best_idx, best_cnt)
}

fn sum_w2_scalar(weights: &[f32]) -> f64 {
    let mut sum = 0.0_f64;
    for &w in weights {
        let wf = w as f64;
        sum += wf * wf;
    }
    sum
}

// ---------------------------------------------------------------------------
// x86_64 AVX2 + FMA kernels (8-particle-parallel f32, 4-wide f64)
// ---------------------------------------------------------------------------

#[cfg(all(
    target_arch = "x86_64",
    any(feature = "std", all(target_feature = "avx2", target_feature = "fma"))
))]
mod avx2 {
    use alloc::vec::Vec;
    use core::arch::x86_64::*;

    use super::{eval_particles_dilated_scalar, predict_particles_scalar};
    use crate::math::{fast_exp_neg_f32, wrap_angle_f32};
    use crate::seetree::{
        huber_nll_f32, record_extra_row, resolve_dominant_row, GridSlot, MatchParams, ValidObs,
        HALF_HUBER_DELTA_F32, HUBER_DELTA_F32, NO_ROW,
    };
    use crate::types::Particle;

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    unsafe fn hsum_ps_f64_avx(v: __m256) -> f64 {
        let lo_pd = _mm256_cvtps_pd(_mm256_castps256_ps128(v));
        let hi_pd = _mm256_cvtps_pd(_mm256_extractf128_ps(v, 1));
        let sum4 = _mm256_add_pd(lo_pd, hi_pd);
        let hi2 = _mm256_extractf128_pd(sum4, 1);
        let lo2 = _mm256_castpd256_pd128(sum4);
        let s2 = _mm_add_pd(lo2, hi2);
        let s1 = _mm_add_sd(s2, _mm_unpackhi_pd(s2, s2));
        _mm_cvtsd_f64(s1)
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    unsafe fn hmin_ps_avx(v: __m256) -> f32 {
        let hi = _mm256_extractf128_ps(v, 1);
        let lo = _mm256_castps256_ps128(v);
        let m4 = _mm_min_ps(lo, hi);
        let m2 = _mm_min_ps(m4, _mm_movehl_ps(m4, m4));
        let m1 = _mm_min_ss(m2, _mm_shuffle_ps(m2, m2, 0x55));
        _mm_cvtss_f32(m1)
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    unsafe fn hmax_ps_avx(v: __m256) -> f32 {
        let hi = _mm256_extractf128_ps(v, 1);
        let lo = _mm256_castps256_ps128(v);
        let m4 = _mm_max_ps(lo, hi);
        let m2 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
        let m1 = _mm_max_ss(m2, _mm_shuffle_ps(m2, m2, 0x55));
        _mm_cvtss_f32(m1)
    }

    /// 8-wide AVX2+FMA Cody-Waite range-reduced minimax `(sin(x), cos(x))` (< 1e-6 rad err).
    #[target_feature(enable = "avx2,fma")]
    #[inline]
    unsafe fn sincos_ps_avx2(x: __m256) -> (__m256, __m256) {
        let inv_pi2 = _mm256_set1_ps(core::f32::consts::FRAC_2_PI);
        let pi2_1 = _mm256_set1_ps(1.570_785_5_f32);
        let pi2_2 = _mm256_set1_ps(1.080_427_3e-5_f32);
        let pi2_3 = _mm256_set1_ps(6.077_100_5e-11_f32);

        let qf = _mm256_round_ps(
            _mm256_mul_ps(x, inv_pi2),
            _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC,
        );
        let q = _mm256_cvtps_epi32(qf);
        let mut r = _mm256_fnmadd_ps(qf, pi2_1, x);
        r = _mm256_fnmadd_ps(qf, pi2_2, r);
        r = _mm256_fnmadd_ps(qf, pi2_3, r);

        let r2 = _mm256_mul_ps(r, r);
        let r3 = _mm256_mul_ps(r2, r);

        let mut sp = _mm256_set1_ps(-1.951_529_6e-4_f32);
        sp = _mm256_fmadd_ps(sp, r2, _mm256_set1_ps(8.333_025_5e-3_f32));
        sp = _mm256_fmadd_ps(sp, r2, _mm256_set1_ps(-1.666_665_7e-1_f32));
        sp = _mm256_fmadd_ps(sp, r3, r);

        let mut cp = _mm256_set1_ps(2.443_315_7e-5_f32);
        cp = _mm256_fmadd_ps(cp, r2, _mm256_set1_ps(-1.388_731_6e-3_f32));
        cp = _mm256_fmadd_ps(cp, r2, _mm256_set1_ps(4.166_664_6e-2_f32));
        cp = _mm256_fmadd_ps(cp, r2, _mm256_set1_ps(-0.5_f32));
        cp = _mm256_fmadd_ps(cp, r2, _mm256_set1_ps(1.0_f32));

        let swap_mask = _mm256_castsi256_ps(_mm256_slli_epi32(q, 31));
        let s0 = _mm256_blendv_ps(sp, cp, swap_mask);
        let c0 = _mm256_blendv_ps(cp, sp, swap_mask);

        let two = _mm256_set1_epi32(2);
        let one = _mm256_set1_epi32(1);
        let sin_sign = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_and_si256(q, two), 30));
        let cos_sign = _mm256_castsi256_ps(_mm256_slli_epi32(
            _mm256_and_si256(_mm256_add_epi32(q, one), two),
            30,
        ));
        (_mm256_xor_ps(s0, sin_sign), _mm256_xor_ps(c0, cos_sign))
    }

    /// 8-wide AVX2+FMA angle wrap into `(-PI, PI]`.
    #[target_feature(enable = "avx2,fma")]
    #[inline]
    unsafe fn wrap_angle_ps_avx2(x: __m256) -> __m256 {
        let inv_tau = _mm256_set1_ps(1.0 / core::f32::consts::TAU);
        let tau_hi = _mm256_set1_ps(6.283_142_f32);
        let tau_lo = _mm256_set1_ps(4.321_709_3e-5_f32);
        let pi = _mm256_set1_ps(core::f32::consts::PI);
        let neg_pi = _mm256_set1_ps(-core::f32::consts::PI);
        let tau = _mm256_set1_ps(core::f32::consts::TAU);

        let qf = _mm256_round_ps(
            _mm256_mul_ps(x, inv_tau),
            _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC,
        );
        let mut r = _mm256_fnmadd_ps(qf, tau_hi, x);
        r = _mm256_fnmadd_ps(qf, tau_lo, r);
        let gt_pi = _mm256_cmp_ps(r, pi, _CMP_GT_OQ);
        r = _mm256_sub_ps(r, _mm256_and_ps(gt_pi, tau));
        let le_npi = _mm256_cmp_ps(r, neg_pi, _CMP_LE_OQ);
        _mm256_add_ps(r, _mm256_and_ps(le_npi, tau))
    }

    /// 8-wide AVX2+FMA `exp(x)` for `x <= 0.0` (`< 1e-6` relative error, returns `0` for `x < -45`).
    #[target_feature(enable = "avx2,fma")]
    #[inline]
    unsafe fn fast_exp_neg_ps_avx2(x: __m256) -> __m256 {
        let min_x = _mm256_set1_ps(-45.0_f32);
        let valid = _mm256_cmp_ps(x, min_x, _CMP_GE_OQ);
        let xc = _mm256_max_ps(x, min_x);

        let log2_e = _mm256_set1_ps(core::f32::consts::LOG2_E);
        let ln2_hi = _mm256_set1_ps(0.693_145_75_f32);
        let ln2_lo = _mm256_set1_ps(1.428_606_8e-6_f32);

        let kf = _mm256_round_ps(
            _mm256_mul_ps(xc, log2_e),
            _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC,
        );
        let k = _mm256_cvtps_epi32(kf);
        let mut r = _mm256_fnmadd_ps(kf, ln2_hi, xc);
        r = _mm256_fnmadd_ps(kf, ln2_lo, r);

        let mut p = _mm256_set1_ps(1.388_888_9e-3_f32);
        p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(8.333_334e-3_f32));
        p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(4.166_666_8e-2_f32));
        p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.666_666_7e-1_f32));
        p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.5_f32));
        p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0_f32));
        p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0_f32));

        let exp_bits = _mm256_slli_epi32(_mm256_add_epi32(k, _mm256_set1_epi32(127)), 23);
        let pow2 = _mm256_castsi256_ps(exp_bits);
        _mm256_and_ps(_mm256_mul_ps(p, pow2), valid)
    }

    /// 8-particle-parallel AVX2+FMA dilated-grid observation likelihood + 2-row tracker.
    ///
    /// Evaluates 8 particles simultaneously across all observations on compact 16-byte `GridSlot`s:
    /// - Vectorizes `(wx, wy)` world transforms and `(cx, cy)` cell lookups across 8 particles.
    /// - Loops over only the unique cells hit by the 8-particle chunk (1 iteration when converged).
    /// - Hoists caliper Huber NLL to a single scalar per `(obs, slot)` broadcast to all 8 lanes.
    /// - Keeps `v_ll` and 2-row tracking accumulators in YMM registers across all observations.
    ///
    /// SAFETY: Caller must guarantee AVX2 and FMA CPU features are available.
    #[target_feature(enable = "avx2,fma")]
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn eval_particles_dilated_avx2(
        px_rel: &[f32],
        py_rel: &[f32],
        cos_f32: &[f32],
        sin_f32: &[f32],
        obs_slice: &[ValidObs],
        nx: u32,
        ny: u32,
        inv_cell_m: f32,
        offsets: &[u32],
        slots: &[GridSlot],
        mp: &MatchParams,
        step_ll: &mut [f32],
        particle_row: &mut [u32],
        particle_matches: &mut [u16],
        particle_d2_sum: &mut [f32],
        extra_spill: &mut Vec<(u8, u32, u16, f32)>,
    ) -> (f32, f32) {
        let n = px_rel.len();
        assert_eq!(py_rel.len(), n);
        assert_eq!(cos_f32.len(), n);
        assert_eq!(sin_f32.len(), n);
        assert_eq!(step_ll.len(), n);
        assert_eq!(particle_row.len(), n);
        assert_eq!(particle_matches.len(), n);
        assert_eq!(particle_d2_sum.len(), n);
        assert!(offsets.len() > (nx as usize).saturating_mul(ny as usize));

        let v_inv_cell = _mm256_set1_ps(inv_cell_m);
        let v_nx = _mm256_set1_epi32(nx as i32);
        let v_ny = _mm256_set1_epi32(ny as i32);
        let v_ineg1 = _mm256_set1_epi32(-1);
        let v_izero = _mm256_setzero_si256();
        let v_ino_row = _mm256_set1_epi32(NO_ROW as i32);
        let v_zero = _mm256_setzero_ps();
        let v_outlier_floor = _mm256_set1_ps(mp.outlier_nll_floor);
        let v_max_d2 = _mm256_set1_ps(mp.max_dist_sq);
        let v_huber_sq = _mm256_set1_ps(mp.huber_pos_sq);
        let v_half_inv_sp2 = _mm256_set1_ps(0.5 * mp.inv_sigma_pos2);
        let v_inv_sp = _mm256_set1_ps(mp.inv_sigma_pos);
        let v_huber_delta = _mm256_set1_ps(HUBER_DELTA_F32);
        let v_half_huber = _mm256_set1_ps(HALF_HUBER_DELTA_F32);

        let mut v_min_ll = _mm256_set1_ps(f32::INFINITY);
        let mut v_max_ll = _mm256_set1_ps(f32::NEG_INFINITY);

        let chunks = n / 8;
        for blk in 0..chunks {
            let base = blk * 8;
            // SAFETY: `base + 8 <= n`, all particle slices asserted to have length `n`.
            let v_px = _mm256_loadu_ps(px_rel.as_ptr().add(base));
            let v_py = _mm256_loadu_ps(py_rel.as_ptr().add(base));
            let v_c = _mm256_loadu_ps(cos_f32.as_ptr().add(base));
            let v_s = _mm256_loadu_ps(sin_f32.as_ptr().add(base));

            let mut v_ll = v_zero;
            let mut v_matches = v_izero;
            let mut v_r0 = v_ino_row;
            let mut v_c0 = v_izero;
            let mut v_d0 = v_zero;
            let mut v_r1 = v_ino_row;
            let mut v_c1 = v_izero;
            let mut v_d1 = v_zero;
            let mut extra_rows: [[(u32, u16, f32); 2]; 8] = [[(NO_ROW, 0, 0.0); 2]; 8];
            let mut extra_len = [0usize; 8];
            let mut any_extra = false;
            let mut any_spill = false;

            for obs in obs_slice {
                let v_ox = _mm256_set1_ps(obs.x_m);
                let v_oy = _mm256_set1_ps(obs.y_m);
                let v_wx = _mm256_fmadd_ps(v_c, v_ox, _mm256_fnmadd_ps(v_s, v_oy, v_px));
                let v_wy = _mm256_fmadd_ps(v_s, v_ox, _mm256_fmadd_ps(v_c, v_oy, v_py));

                let v_cx = _mm256_cvttps_epi32(_mm256_floor_ps(_mm256_mul_ps(v_wx, v_inv_cell)));
                let v_cy = _mm256_cvttps_epi32(_mm256_floor_ps(_mm256_mul_ps(v_wy, v_inv_cell)));
                let cx_ok = _mm256_and_si256(
                    _mm256_cmpgt_epi32(v_cx, v_ineg1),
                    _mm256_cmpgt_epi32(v_nx, v_cx),
                );
                let cy_ok = _mm256_and_si256(
                    _mm256_cmpgt_epi32(v_cy, v_ineg1),
                    _mm256_cmpgt_epi32(v_ny, v_cy),
                );
                let in_bounds = _mm256_and_si256(cx_ok, cy_ok);
                let valid_bits = _mm256_movemask_ps(_mm256_castsi256_ps(in_bounds)) as u32;

                let mut v_best_nll = v_outlier_floor;
                let mut v_best_row = v_ino_row;
                let mut v_best_d2 = v_max_d2;

                if valid_bits != 0 {
                    let v_cid_raw = _mm256_add_epi32(_mm256_mullo_epi32(v_cy, v_nx), v_cx);
                    let cid0 = _mm_cvtsi128_si32(_mm256_castsi256_si128(v_cid_raw));
                    let all_same_cell = valid_bits == 0xFF
                        && _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(
                            v_cid_raw,
                            _mm256_set1_epi32(cid0),
                        ))) == 0xFF;

                    if all_same_cell {
                        let cell_idx = cid0 as usize;
                        let cell_off = &offsets[cell_idx..cell_idx + 2];
                        let start = cell_off[0] as usize;
                        let end = cell_off[1] as usize;
                        if start < end {
                            if obs.has_caliper {
                                for slot in &slots[start..end] {
                                    let dx = _mm256_sub_ps(v_wx, _mm256_set1_ps(slot.x_rel));
                                    let dy = _mm256_sub_ps(v_wy, _mm256_set1_ps(slot.y_rel));
                                    let d2 = _mm256_fmadd_ps(dx, dx, _mm256_mul_ps(dy, dy));
                                    let active = _mm256_cmp_ps(d2, v_max_d2, _CMP_LE_OQ);
                                    if _mm256_movemask_ps(active) == 0 {
                                        continue;
                                    }
                                    let nll_w = if slot.prior_caliper_m > 0.0 {
                                        huber_nll_f32(
                                            (obs.caliper_m - slot.prior_caliper_m)
                                                * mp.inv_sigma_width,
                                        )
                                    } else {
                                        0.5
                                    };
                                    let quad = _mm256_mul_ps(d2, v_half_inv_sp2);
                                    let gt_huber = _mm256_cmp_ps(d2, v_huber_sq, _CMP_GT_OQ);
                                    let nll_pos =
                                        if _mm256_movemask_ps(_mm256_and_ps(active, gt_huber)) != 0
                                        {
                                            let lin = _mm256_mul_ps(
                                                v_huber_delta,
                                                _mm256_fmsub_ps(
                                                    _mm256_sqrt_ps(d2),
                                                    v_inv_sp,
                                                    v_half_huber,
                                                ),
                                            );
                                            _mm256_blendv_ps(quad, lin, gt_huber)
                                        } else {
                                            quad
                                        };
                                    let nll = _mm256_add_ps(nll_pos, _mm256_set1_ps(nll_w));
                                    let better = _mm256_and_ps(
                                        active,
                                        _mm256_cmp_ps(nll, v_best_nll, _CMP_LT_OQ),
                                    );
                                    if _mm256_movemask_ps(better) != 0 {
                                        v_best_nll = _mm256_blendv_ps(v_best_nll, nll, better);
                                        v_best_d2 = _mm256_blendv_ps(v_best_d2, d2, better);
                                        v_best_row = _mm256_blendv_epi8(
                                            v_best_row,
                                            _mm256_set1_epi32(slot.row_idx as i32),
                                            _mm256_castps_si256(better),
                                        );
                                    }
                                }
                            } else {
                                let mut cell_d2 = v_best_d2;
                                let mut cell_row = v_best_row;
                                let mut cell_hit_mask = v_zero;
                                let mut any_hit = false;
                                for slot in &slots[start..end] {
                                    let dx = _mm256_sub_ps(v_wx, _mm256_set1_ps(slot.x_rel));
                                    let dy = _mm256_sub_ps(v_wy, _mm256_set1_ps(slot.y_rel));
                                    let d2 = _mm256_fmadd_ps(dx, dx, _mm256_mul_ps(dy, dy));
                                    let better = _mm256_cmp_ps(d2, cell_d2, _CMP_LT_OQ);
                                    if _mm256_movemask_ps(better) != 0 {
                                        any_hit = true;
                                        cell_hit_mask = _mm256_or_ps(cell_hit_mask, better);
                                        cell_d2 = _mm256_blendv_ps(cell_d2, d2, better);
                                        cell_row = _mm256_blendv_epi8(
                                            cell_row,
                                            _mm256_set1_epi32(slot.row_idx as i32),
                                            _mm256_castps_si256(better),
                                        );
                                    }
                                }
                                if any_hit {
                                    let quad = _mm256_mul_ps(cell_d2, v_half_inv_sp2);
                                    let gt_huber = _mm256_cmp_ps(cell_d2, v_huber_sq, _CMP_GT_OQ);
                                    let nll_pos = if _mm256_movemask_ps(_mm256_and_ps(
                                        cell_hit_mask,
                                        gt_huber,
                                    )) != 0
                                    {
                                        let lin = _mm256_mul_ps(
                                            v_huber_delta,
                                            _mm256_fmsub_ps(
                                                _mm256_sqrt_ps(cell_d2),
                                                v_inv_sp,
                                                v_half_huber,
                                            ),
                                        );
                                        _mm256_blendv_ps(quad, lin, gt_huber)
                                    } else {
                                        quad
                                    };
                                    let better = _mm256_and_ps(
                                        cell_hit_mask,
                                        _mm256_cmp_ps(nll_pos, v_best_nll, _CMP_LT_OQ),
                                    );
                                    if _mm256_movemask_ps(better) != 0 {
                                        v_best_nll = _mm256_blendv_ps(v_best_nll, nll_pos, better);
                                        v_best_d2 = _mm256_blendv_ps(v_best_d2, cell_d2, better);
                                        v_best_row = _mm256_blendv_epi8(
                                            v_best_row,
                                            cell_row,
                                            _mm256_castps_si256(better),
                                        );
                                    }
                                }
                            }
                        }
                    } else {
                        let v_cid = _mm256_blendv_epi8(v_ineg1, v_cid_raw, in_bounds);
                        let mut cid_arr = [0i32; 8];
                        _mm256_storeu_si256(cid_arr.as_mut_ptr().cast(), v_cid);
                        let mut done_mask = (!valid_bits) & 0xFF;

                        while done_mask != 0xFF {
                            let first = (!done_mask).trailing_zeros() as usize;
                            let cid = cid_arr[first];
                            let lane_mask_i = _mm256_cmpeq_epi32(v_cid, _mm256_set1_epi32(cid));
                            let lane_mask_f = _mm256_castsi256_ps(lane_mask_i);
                            done_mask |= _mm256_movemask_ps(lane_mask_f) as u32;

                            let cell_idx = cid as usize;
                            let cell_off = &offsets[cell_idx..cell_idx + 2];
                            let start = cell_off[0] as usize;
                            let end = cell_off[1] as usize;
                            if start == end {
                                continue;
                            }

                            if obs.has_caliper {
                                for slot in &slots[start..end] {
                                    let dx = _mm256_sub_ps(v_wx, _mm256_set1_ps(slot.x_rel));
                                    let dy = _mm256_sub_ps(v_wy, _mm256_set1_ps(slot.y_rel));
                                    let d2 = _mm256_fmadd_ps(dx, dx, _mm256_mul_ps(dy, dy));
                                    let active = _mm256_and_ps(
                                        lane_mask_f,
                                        _mm256_cmp_ps(d2, v_max_d2, _CMP_LE_OQ),
                                    );
                                    if _mm256_movemask_ps(active) == 0 {
                                        continue;
                                    }
                                    // Caliper residual depends only on (obs, slot), NOT on particle pose!
                                    let nll_w = if slot.prior_caliper_m > 0.0 {
                                        huber_nll_f32(
                                            (obs.caliper_m - slot.prior_caliper_m)
                                                * mp.inv_sigma_width,
                                        )
                                    } else {
                                        0.5
                                    };
                                    let quad = _mm256_mul_ps(d2, v_half_inv_sp2);
                                    let gt_huber = _mm256_cmp_ps(d2, v_huber_sq, _CMP_GT_OQ);
                                    let nll_pos =
                                        if _mm256_movemask_ps(_mm256_and_ps(active, gt_huber)) != 0
                                        {
                                            let lin = _mm256_mul_ps(
                                                v_huber_delta,
                                                _mm256_fmsub_ps(
                                                    _mm256_sqrt_ps(d2),
                                                    v_inv_sp,
                                                    v_half_huber,
                                                ),
                                            );
                                            _mm256_blendv_ps(quad, lin, gt_huber)
                                        } else {
                                            quad
                                        };
                                    let nll = _mm256_add_ps(nll_pos, _mm256_set1_ps(nll_w));
                                    let better = _mm256_and_ps(
                                        active,
                                        _mm256_cmp_ps(nll, v_best_nll, _CMP_LT_OQ),
                                    );
                                    if _mm256_movemask_ps(better) != 0 {
                                        v_best_nll = _mm256_blendv_ps(v_best_nll, nll, better);
                                        v_best_d2 = _mm256_blendv_ps(v_best_d2, d2, better);
                                        v_best_row = _mm256_blendv_epi8(
                                            v_best_row,
                                            _mm256_set1_epi32(slot.row_idx as i32),
                                            _mm256_castps_si256(better),
                                        );
                                    }
                                }
                            } else {
                                let mut cell_d2 = v_best_d2;
                                let mut cell_row = v_best_row;
                                let mut cell_hit_mask = v_zero;
                                let mut any_hit = false;
                                for slot in &slots[start..end] {
                                    let dx = _mm256_sub_ps(v_wx, _mm256_set1_ps(slot.x_rel));
                                    let dy = _mm256_sub_ps(v_wy, _mm256_set1_ps(slot.y_rel));
                                    let d2 = _mm256_fmadd_ps(dx, dx, _mm256_mul_ps(dy, dy));
                                    let better = _mm256_and_ps(
                                        lane_mask_f,
                                        _mm256_cmp_ps(d2, cell_d2, _CMP_LT_OQ),
                                    );
                                    if _mm256_movemask_ps(better) != 0 {
                                        any_hit = true;
                                        cell_hit_mask = _mm256_or_ps(cell_hit_mask, better);
                                        cell_d2 = _mm256_blendv_ps(cell_d2, d2, better);
                                        cell_row = _mm256_blendv_epi8(
                                            cell_row,
                                            _mm256_set1_epi32(slot.row_idx as i32),
                                            _mm256_castps_si256(better),
                                        );
                                    }
                                }
                                if any_hit {
                                    let quad = _mm256_mul_ps(cell_d2, v_half_inv_sp2);
                                    let gt_huber = _mm256_cmp_ps(cell_d2, v_huber_sq, _CMP_GT_OQ);
                                    let nll_pos = if _mm256_movemask_ps(_mm256_and_ps(
                                        cell_hit_mask,
                                        gt_huber,
                                    )) != 0
                                    {
                                        let lin = _mm256_mul_ps(
                                            v_huber_delta,
                                            _mm256_fmsub_ps(
                                                _mm256_sqrt_ps(cell_d2),
                                                v_inv_sp,
                                                v_half_huber,
                                            ),
                                        );
                                        _mm256_blendv_ps(quad, lin, gt_huber)
                                    } else {
                                        quad
                                    };
                                    let better = _mm256_and_ps(
                                        cell_hit_mask,
                                        _mm256_cmp_ps(nll_pos, v_best_nll, _CMP_LT_OQ),
                                    );
                                    if _mm256_movemask_ps(better) != 0 {
                                        v_best_nll = _mm256_blendv_ps(v_best_nll, nll_pos, better);
                                        v_best_d2 = _mm256_blendv_ps(v_best_d2, cell_d2, better);
                                        v_best_row = _mm256_blendv_epi8(
                                            v_best_row,
                                            cell_row,
                                            _mm256_castps_si256(better),
                                        );
                                    }
                                }
                            }
                        }
                    }
                }

                v_ll = _mm256_fnmadd_ps(_mm256_set1_ps(obs.conf_weight), v_best_nll, v_ll);

                let matched_i =
                    _mm256_andnot_si256(_mm256_cmpeq_epi32(v_best_row, v_ino_row), v_ineg1);
                if _mm256_movemask_epi8(matched_i) != 0 {
                    v_matches = _mm256_sub_epi32(v_matches, matched_i);
                    let eq_r0 = _mm256_and_si256(matched_i, _mm256_cmpeq_epi32(v_best_row, v_r0));
                    let set_r0 = _mm256_and_si256(matched_i, _mm256_cmpeq_epi32(v_r0, v_ino_row));
                    let hit_r0 = _mm256_or_si256(eq_r0, set_r0);
                    v_r0 = _mm256_blendv_epi8(v_r0, v_best_row, set_r0);
                    v_c0 = _mm256_sub_epi32(v_c0, hit_r0);
                    v_d0 =
                        _mm256_add_ps(v_d0, _mm256_and_ps(_mm256_castsi256_ps(hit_r0), v_best_d2));

                    let rem1 = _mm256_andnot_si256(hit_r0, matched_i);
                    if _mm256_movemask_epi8(rem1) != 0 {
                        let eq_r1 = _mm256_and_si256(rem1, _mm256_cmpeq_epi32(v_best_row, v_r1));
                        let set_r1 = _mm256_and_si256(rem1, _mm256_cmpeq_epi32(v_r1, v_ino_row));
                        let hit_r1 = _mm256_or_si256(eq_r1, set_r1);
                        v_r1 = _mm256_blendv_epi8(v_r1, v_best_row, set_r1);
                        v_c1 = _mm256_sub_epi32(v_c1, hit_r1);
                        v_d1 = _mm256_add_ps(
                            v_d1,
                            _mm256_and_ps(_mm256_castsi256_ps(hit_r1), v_best_d2),
                        );

                        let rem2 = _mm256_andnot_si256(hit_r1, rem1);
                        let mut rem2_bits = _mm256_movemask_ps(_mm256_castsi256_ps(rem2)) as u32;
                        if rem2_bits != 0 {
                            any_extra = true;
                            let mut row_arr = [0u32; 8];
                            let mut d2_arr = [0.0_f32; 8];
                            _mm256_storeu_si256(row_arr.as_mut_ptr().cast(), v_best_row);
                            _mm256_storeu_ps(d2_arr.as_mut_ptr(), v_best_d2);
                            while rem2_bits != 0 {
                                let k = rem2_bits.trailing_zeros() as usize;
                                rem2_bits &= rem2_bits - 1;
                                record_extra_row(
                                    k as u8,
                                    row_arr[k],
                                    d2_arr[k],
                                    &mut extra_rows[k],
                                    &mut extra_len[k],
                                    extra_spill,
                                    &mut any_spill,
                                );
                            }
                        }
                    }
                }
            }

            // SAFETY: `base + 8 <= n`.
            _mm256_storeu_ps(step_ll.as_mut_ptr().add(base), v_ll);
            v_min_ll = _mm256_min_ps(v_min_ll, v_ll);
            v_max_ll = _mm256_max_ps(v_max_ll, v_ll);

            let mut m_arr = [0i32; 8];
            _mm256_storeu_si256(m_arr.as_mut_ptr().cast(), v_matches);
            let pm = &mut particle_matches[base..base + 8];
            for k in 0..8 {
                pm[k] = m_arr[k].min(u16::MAX as i32) as u16;
            }

            if !any_extra && _mm256_movemask_epi8(_mm256_cmpeq_epi32(v_r1, v_ino_row)) == -1 {
                // Fast path: all 8 particles matched at most 1 row (`r0`).
                _mm256_storeu_si256(particle_row.as_mut_ptr().add(base).cast(), v_r0);
                let has_c0 = _mm256_castsi256_ps(_mm256_cmpgt_epi32(v_c0, v_izero));
                let safe_c0 = _mm256_max_ps(_mm256_cvtepi32_ps(v_c0), _mm256_set1_ps(1.0_f32));
                let d2_mean = _mm256_blendv_ps(v_max_d2, _mm256_div_ps(v_d0, safe_c0), has_c0);
                _mm256_storeu_ps(particle_d2_sum.as_mut_ptr().add(base), d2_mean);
            } else {
                let mut r0_a = [0u32; 8];
                let mut c0_a = [0i32; 8];
                let mut d0_a = [0.0_f32; 8];
                let mut r1_a = [0u32; 8];
                let mut c1_a = [0i32; 8];
                let mut d1_a = [0.0_f32; 8];
                _mm256_storeu_si256(r0_a.as_mut_ptr().cast(), v_r0);
                _mm256_storeu_si256(c0_a.as_mut_ptr().cast(), v_c0);
                _mm256_storeu_ps(d0_a.as_mut_ptr(), v_d0);
                _mm256_storeu_si256(r1_a.as_mut_ptr().cast(), v_r1);
                _mm256_storeu_si256(c1_a.as_mut_ptr().cast(), v_c1);
                _mm256_storeu_ps(d1_a.as_mut_ptr(), v_d1);
                for k in 0..8 {
                    let (dom_row, dom_count, dom_d2) = resolve_dominant_row(
                        k as u8,
                        r0_a[k],
                        c0_a[k].min(u16::MAX as i32) as u16,
                        d0_a[k],
                        r1_a[k],
                        c1_a[k].min(u16::MAX as i32) as u16,
                        d1_a[k],
                        &extra_rows[k][..extra_len[k]],
                        extra_spill,
                        any_spill,
                    );
                    particle_row[base + k] = dom_row;
                    particle_d2_sum[base + k] = if dom_count > 0 {
                        dom_d2 / (dom_count as f32)
                    } else {
                        mp.max_dist_sq
                    };
                }
            }
        }

        let mut min_ll = if chunks > 0 {
            hmin_ps_avx(v_min_ll)
        } else {
            f32::INFINITY
        };
        let mut max_ll = if chunks > 0 {
            hmax_ps_avx(v_max_ll)
        } else {
            f32::NEG_INFINITY
        };

        let rem = chunks * 8;
        if rem < n {
            let (t_min, t_max) = eval_particles_dilated_scalar(
                &px_rel[rem..],
                &py_rel[rem..],
                &cos_f32[rem..],
                &sin_f32[rem..],
                obs_slice,
                nx,
                ny,
                inv_cell_m,
                offsets,
                slots,
                mp,
                &mut step_ll[rem..],
                &mut particle_row[rem..],
                &mut particle_matches[rem..],
                &mut particle_d2_sum[rem..],
                extra_spill,
            );
            if t_min < min_ll {
                min_ll = t_min;
            }
            if t_max > max_ll {
                max_ll = t_max;
            }
        }

        (min_ll, max_ll)
    }

    /// SAFETY: Caller must guarantee AVX2 and FMA CPU features are available.
    #[target_feature(enable = "avx2,fma")]
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn predict_particles_avx2(
        xs: &mut [f64],
        ys: &mut [f64],
        px_rel: &mut [f32],
        py_rel: &mut [f32],
        thetas_f32: &mut [f32],
        cos_f32: &mut [f32],
        sin_f32: &mut [f32],
        particles: &mut [Particle],
        ds: &[f32],
        dlat: &[f32],
        dth: &[f32],
        ox: f64,
        oy: f64,
    ) {
        let n = xs.len();
        assert_eq!(ys.len(), n);
        assert_eq!(px_rel.len(), n);
        assert_eq!(py_rel.len(), n);
        assert_eq!(thetas_f32.len(), n);
        assert_eq!(cos_f32.len(), n);
        assert_eq!(sin_f32.len(), n);
        assert_eq!(particles.len(), n);
        assert_eq!(ds.len(), n);
        assert_eq!(dlat.len(), n);
        assert_eq!(dth.len(), n);

        let v_half = _mm256_set1_ps(0.5_f32);
        let v_ox = _mm256_set1_pd(ox);
        let v_oy = _mm256_set1_pd(oy);
        let v_abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFF_FFFF_u32 as i32));
        let v_small_lim = _mm256_set1_ps(0.35_f32);
        let v_s1 = _mm256_set1_ps(-1.666_666_7e-1_f32);
        let v_s2 = _mm256_set1_ps(8.333_334e-3_f32);
        let v_c1 = _mm256_set1_ps(-0.5_f32);
        let v_c2 = _mm256_set1_ps(4.166_666_8e-2_f32);
        let v_c3 = _mm256_set1_ps(-1.388_888_9e-3_f32);
        let v_one = _mm256_set1_ps(1.0_f32);

        let chunks = n / 8;
        for blk in 0..chunks {
            let base = blk * 8;
            // SAFETY: `base + 8 <= n`, all slices asserted to have length `n`.
            let v_th = _mm256_loadu_ps(thetas_f32.as_ptr().add(base));
            let v_ds = _mm256_loadu_ps(ds.as_ptr().add(base));
            let v_dlat = _mm256_loadu_ps(dlat.as_ptr().add(base));
            let v_dth = _mm256_loadu_ps(dth.as_ptr().add(base));

            let v_h = _mm256_mul_ps(v_half, v_dth);
            let v_th_mid = _mm256_add_ps(v_th, v_h);
            let (v_sm, v_cm) = sincos_ps_avx2(v_th_mid);
            let v_th_new = wrap_angle_ps_avx2(_mm256_add_ps(v_th, v_dth));
            let large_turn = _mm256_movemask_ps(_mm256_cmp_ps(
                _mm256_and_ps(v_h, v_abs_mask),
                v_small_lim,
                _CMP_GT_OQ,
            ));
            let (v_sn, v_cn) = if large_turn == 0 {
                let h2 = _mm256_mul_ps(v_h, v_h);
                let h3 = _mm256_mul_ps(h2, v_h);
                let sh = _mm256_fmadd_ps(_mm256_fmadd_ps(v_s2, h2, v_s1), h3, v_h);
                let ch = _mm256_fmadd_ps(
                    h2,
                    _mm256_fmadd_ps(h2, _mm256_fmadd_ps(v_c3, h2, v_c2), v_c1),
                    v_one,
                );
                (
                    _mm256_fmadd_ps(v_sm, ch, _mm256_mul_ps(v_cm, sh)),
                    _mm256_fnmadd_ps(v_sm, sh, _mm256_mul_ps(v_cm, ch)),
                )
            } else {
                sincos_ps_avx2(v_th_new)
            };

            let v_dx = _mm256_fnmadd_ps(v_sm, v_dlat, _mm256_mul_ps(v_cm, v_ds));
            let v_dy = _mm256_fmadd_ps(v_sm, v_ds, _mm256_mul_ps(v_cm, v_dlat));

            _mm256_storeu_ps(thetas_f32.as_mut_ptr().add(base), v_th_new);
            _mm256_storeu_ps(cos_f32.as_mut_ptr().add(base), v_cn);
            _mm256_storeu_ps(sin_f32.as_mut_ptr().add(base), v_sn);

            let dx_lo = _mm256_cvtps_pd(_mm256_castps256_ps128(v_dx));
            let dx_hi = _mm256_cvtps_pd(_mm256_extractf128_ps(v_dx, 1));
            let dy_lo = _mm256_cvtps_pd(_mm256_castps256_ps128(v_dy));
            let dy_hi = _mm256_cvtps_pd(_mm256_extractf128_ps(v_dy, 1));

            let x_lo = _mm256_add_pd(_mm256_loadu_pd(xs.as_ptr().add(base)), dx_lo);
            let x_hi = _mm256_add_pd(_mm256_loadu_pd(xs.as_ptr().add(base + 4)), dx_hi);
            let y_lo = _mm256_add_pd(_mm256_loadu_pd(ys.as_ptr().add(base)), dy_lo);
            let y_hi = _mm256_add_pd(_mm256_loadu_pd(ys.as_ptr().add(base + 4)), dy_hi);

            _mm256_storeu_pd(xs.as_mut_ptr().add(base), x_lo);
            _mm256_storeu_pd(xs.as_mut_ptr().add(base + 4), x_hi);
            _mm256_storeu_pd(ys.as_mut_ptr().add(base), y_lo);
            _mm256_storeu_pd(ys.as_mut_ptr().add(base + 4), y_hi);

            let rx_lo = _mm256_cvtpd_ps(_mm256_sub_pd(x_lo, v_ox));
            let rx_hi = _mm256_cvtpd_ps(_mm256_sub_pd(x_hi, v_ox));
            let ry_lo = _mm256_cvtpd_ps(_mm256_sub_pd(y_lo, v_oy));
            let ry_hi = _mm256_cvtpd_ps(_mm256_sub_pd(y_hi, v_oy));

            _mm256_storeu_ps(
                px_rel.as_mut_ptr().add(base),
                _mm256_insertf128_ps(_mm256_castps128_ps256(rx_lo), rx_hi, 1),
            );
            _mm256_storeu_ps(
                py_rel.as_mut_ptr().add(base),
                _mm256_insertf128_ps(_mm256_castps128_ps256(ry_lo), ry_hi, 1),
            );

            let ps = &mut particles[base..base + 8];
            let xs_b = &xs[base..base + 8];
            let ys_b = &ys[base..base + 8];
            let th_b = &thetas_f32[base..base + 8];
            for k in 0..8 {
                ps[k].x_m = xs_b[k];
                ps[k].y_m = ys_b[k];
                ps[k].theta_rad = th_b[k] as f64;
            }
        }

        let rem_start = chunks * 8;
        if rem_start < n {
            predict_particles_scalar(
                &mut xs[rem_start..],
                &mut ys[rem_start..],
                &mut px_rel[rem_start..],
                &mut py_rel[rem_start..],
                &mut thetas_f32[rem_start..],
                &mut cos_f32[rem_start..],
                &mut sin_f32[rem_start..],
                &mut particles[rem_start..],
                &ds[rem_start..],
                &dlat[rem_start..],
                &dth[rem_start..],
                ox,
                oy,
            );
        }
    }

    /// SAFETY: Caller must guarantee AVX2 and FMA CPU features are available.
    #[target_feature(enable = "avx2,fma")]
    pub(crate) unsafe fn evaluate_tempered_weights_avx2(
        prev_log_w: &[f32],
        step_ll: &[f32],
        alpha: f32,
        out_w: &mut [f32],
    ) -> (f64, f32, f64) {
        let n = prev_log_w.len();
        assert_eq!(step_ll.len(), n);
        assert_eq!(out_w.len(), n);

        let v_alpha = _mm256_set1_ps(alpha);
        let chunks = n / 8;

        let mut v_max = _mm256_set1_ps(f32::NEG_INFINITY);
        for c in 0..chunks {
            let base = c * 8;
            // SAFETY: `base + 8 <= n`.
            let lw = _mm256_fmadd_ps(
                v_alpha,
                _mm256_loadu_ps(step_ll.as_ptr().add(base)),
                _mm256_loadu_ps(prev_log_w.as_ptr().add(base)),
            );
            v_max = _mm256_max_ps(v_max, lw);
        }
        let mut max_lw = hmax_ps_avx(v_max);
        for i in (chunks * 8)..n {
            let lw = prev_log_w[i] + alpha * step_ll[i];
            if lw > max_lw {
                max_lw = lw;
            }
        }

        let v_max_lw = _mm256_set1_ps(max_lw);
        let mut v_sum = _mm256_setzero_ps();
        for c in 0..chunks {
            let base = c * 8;
            // SAFETY: `base + 8 <= n`.
            let lw = _mm256_fmadd_ps(
                v_alpha,
                _mm256_loadu_ps(step_ll.as_ptr().add(base)),
                _mm256_loadu_ps(prev_log_w.as_ptr().add(base)),
            );
            let w = fast_exp_neg_ps_avx2(_mm256_sub_ps(lw, v_max_lw));
            _mm256_storeu_ps(out_w.as_mut_ptr().add(base), w);
            v_sum = _mm256_add_ps(v_sum, w);
        }
        let mut sum_w = hsum_ps_f64_avx(v_sum);
        for i in (chunks * 8)..n {
            let w = fast_exp_neg_f32(prev_log_w[i] + alpha * step_ll[i] - max_lw);
            out_w[i] = w;
            sum_w += w as f64;
        }

        if sum_w <= 0.0 || !sum_w.is_finite() {
            let inv_n = 1.0_f32 / (n as f32);
            out_w.fill(inv_n);
            return (n as f64, max_lw, 0.0);
        }

        let inv_sum = (1.0 / sum_w) as f32;
        let v_inv_sum = _mm256_set1_ps(inv_sum);
        let mut v_w2 = _mm256_setzero_ps();
        for c in 0..chunks {
            let base = c * 8;
            // SAFETY: `base + 8 <= n`.
            let wn = _mm256_mul_ps(_mm256_loadu_ps(out_w.as_ptr().add(base)), v_inv_sum);
            _mm256_storeu_ps(out_w.as_mut_ptr().add(base), wn);
            v_w2 = _mm256_fmadd_ps(wn, wn, v_w2);
        }
        let mut sum_w2 = hsum_ps_f64_avx(v_w2);
        for w in &mut out_w[(chunks * 8)..n] {
            let wn = *w * inv_sum;
            *w = wn;
            sum_w2 += (wn as f64) * (wn as f64);
        }

        let n_eff = if sum_w2 > 0.0 { 1.0 / sum_w2 } else { n as f64 };
        (n_eff, max_lw, sum_w)
    }

    /// SAFETY: Caller must guarantee AVX2 and FMA CPU features are available.
    #[target_feature(enable = "avx2,fma")]
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn compute_estimate_moments_avx2(
        xs: &[f64],
        ys: &[f64],
        px_rel: &[f32],
        py_rel: &[f32],
        thetas_f32: &[f32],
        cos_f32: &[f32],
        sin_f32: &[f32],
        weights: &[f32],
        origin_x: f64,
        origin_y: f64,
    ) -> (f64, f64, f64, f64, f64, f64) {
        let n = weights.len();
        assert_eq!(xs.len(), n);
        assert_eq!(ys.len(), n);
        assert_eq!(px_rel.len(), n);
        assert_eq!(py_rel.len(), n);
        assert_eq!(thetas_f32.len(), n);
        assert_eq!(cos_f32.len(), n);
        assert_eq!(sin_f32.len(), n);

        let chunks = n / 8;
        let mut v_xm_pd = _mm256_setzero_pd();
        let mut v_ym_pd = _mm256_setzero_pd();
        let mut v_sm = _mm256_setzero_ps();
        let mut v_cm = _mm256_setzero_ps();

        for c in 0..chunks {
            let base = c * 8;
            // SAFETY: `base + 8 <= n`.
            let w = _mm256_loadu_ps(weights.as_ptr().add(base));
            let w_lo = _mm256_cvtps_pd(_mm256_castps256_ps128(w));
            let w_hi = _mm256_cvtps_pd(_mm256_extractf128_ps(w, 1));
            v_xm_pd = _mm256_fmadd_pd(w_lo, _mm256_loadu_pd(xs.as_ptr().add(base)), v_xm_pd);
            v_xm_pd = _mm256_fmadd_pd(w_hi, _mm256_loadu_pd(xs.as_ptr().add(base + 4)), v_xm_pd);
            v_ym_pd = _mm256_fmadd_pd(w_lo, _mm256_loadu_pd(ys.as_ptr().add(base)), v_ym_pd);
            v_ym_pd = _mm256_fmadd_pd(w_hi, _mm256_loadu_pd(ys.as_ptr().add(base + 4)), v_ym_pd);
            v_sm = _mm256_fmadd_ps(w, _mm256_loadu_ps(sin_f32.as_ptr().add(base)), v_sm);
            v_cm = _mm256_fmadd_ps(w, _mm256_loadu_ps(cos_f32.as_ptr().add(base)), v_cm);
        }

        let xm_s2 = _mm_add_pd(
            _mm256_castpd256_pd128(v_xm_pd),
            _mm256_extractf128_pd(v_xm_pd, 1),
        );
        let mut xm = _mm_cvtsd_f64(_mm_add_sd(xm_s2, _mm_unpackhi_pd(xm_s2, xm_s2)));
        let ym_s2 = _mm_add_pd(
            _mm256_castpd256_pd128(v_ym_pd),
            _mm256_extractf128_pd(v_ym_pd, 1),
        );
        let mut ym = _mm_cvtsd_f64(_mm_add_sd(ym_s2, _mm_unpackhi_pd(ym_s2, ym_s2)));
        let mut sm = hsum_ps_f64_avx(v_sm);
        let mut cm = hsum_ps_f64_avx(v_cm);

        for i in (chunks * 8)..n {
            let w = weights[i] as f64;
            xm += w * xs[i];
            ym += w * ys[i];
            sm += w * sin_f32[i] as f64;
            cm += w * cos_f32[i] as f64;
        }

        let theta_mean = libm::atan2(sm, cm);
        let xm_f = (xm - origin_x) as f32;
        let ym_f = (ym - origin_y) as f32;
        let tm_f = theta_mean as f32;

        let v_xmf = _mm256_set1_ps(xm_f);
        let v_ymf = _mm256_set1_ps(ym_f);
        let v_tmf = _mm256_set1_ps(tm_f);
        let mut v_vx = _mm256_setzero_ps();
        let mut v_vy = _mm256_setzero_ps();
        let mut v_vt = _mm256_setzero_ps();

        for c in 0..chunks {
            let base = c * 8;
            // SAFETY: `base + 8 <= n`.
            let w = _mm256_loadu_ps(weights.as_ptr().add(base));
            let dx = _mm256_sub_ps(_mm256_loadu_ps(px_rel.as_ptr().add(base)), v_xmf);
            let dy = _mm256_sub_ps(_mm256_loadu_ps(py_rel.as_ptr().add(base)), v_ymf);
            let dth = wrap_angle_ps_avx2(_mm256_sub_ps(
                _mm256_loadu_ps(thetas_f32.as_ptr().add(base)),
                v_tmf,
            ));
            v_vx = _mm256_fmadd_ps(w, _mm256_mul_ps(dx, dx), v_vx);
            v_vy = _mm256_fmadd_ps(w, _mm256_mul_ps(dy, dy), v_vy);
            v_vt = _mm256_fmadd_ps(w, _mm256_mul_ps(dth, dth), v_vt);
        }

        let mut vx = hsum_ps_f64_avx(v_vx);
        let mut vy = hsum_ps_f64_avx(v_vy);
        let mut vt = hsum_ps_f64_avx(v_vt);

        for i in (chunks * 8)..n {
            let w = weights[i] as f64;
            let dx = (px_rel[i] - xm_f) as f64;
            let dy = (py_rel[i] - ym_f) as f64;
            let dth = wrap_angle_f32(thetas_f32[i] - tm_f) as f64;
            vx += w * dx * dx;
            vy += w * dy * dy;
            vt += w * dth * dth;
        }

        (xm, ym, theta_mean, vx, vy, vt)
    }

    /// SAFETY: Caller must guarantee AVX2 and FMA CPU features are available.
    #[target_feature(enable = "avx2,fma")]
    pub(crate) unsafe fn best_line_slope_avx2(
        s: &[f32],
        n: &[f32],
        slopes: &[f32],
        intercepts: &[f32],
        tol: f32,
    ) -> (usize, usize) {
        let len = s.len();
        assert_eq!(n.len(), len);
        assert_eq!(slopes.len(), intercepts.len());
        if slopes.is_empty() || len == 0 {
            return (0, 0);
        }

        let v_tol = _mm256_set1_ps(tol);
        let v_abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFF_FFFF_u32 as i32));
        let mut best_idx = 0usize;
        let mut best_cnt = 0usize;

        // Fast register-resident path for `len <= 32` (loads `s` and `n` ONCE across all trials).
        if len <= 32 {
            let mut s_buf = [f32::NAN; 32];
            let mut n_buf = [f32::NAN; 32];
            s_buf[..len].copy_from_slice(s);
            n_buf[..len].copy_from_slice(n);

            // SAFETY: Fixed 32-element arrays hold 4 contiguous 8-lane vectors.
            let s0 = _mm256_loadu_ps(s_buf.as_ptr());
            let n0 = _mm256_loadu_ps(n_buf.as_ptr());
            let s1 = _mm256_loadu_ps(s_buf.as_ptr().add(8));
            let n1 = _mm256_loadu_ps(n_buf.as_ptr().add(8));
            let s2 = _mm256_loadu_ps(s_buf.as_ptr().add(16));
            let n2 = _mm256_loadu_ps(n_buf.as_ptr().add(16));
            let s3 = _mm256_loadu_ps(s_buf.as_ptr().add(24));
            let n3 = _mm256_loadu_ps(n_buf.as_ptr().add(24));

            for t in 0..slopes.len() {
                let v_slope = _mm256_set1_ps(slopes[t]);
                let v_int = _mm256_set1_ps(intercepts[t]);

                let d0 = _mm256_and_ps(
                    _mm256_sub_ps(n0, _mm256_fmadd_ps(v_slope, s0, v_int)),
                    v_abs_mask,
                );
                let mut cnt =
                    (_mm256_movemask_ps(_mm256_cmp_ps(d0, v_tol, _CMP_LE_OQ)) as u32).count_ones();
                if len > 8 {
                    let d1 = _mm256_and_ps(
                        _mm256_sub_ps(n1, _mm256_fmadd_ps(v_slope, s1, v_int)),
                        v_abs_mask,
                    );
                    cnt += (_mm256_movemask_ps(_mm256_cmp_ps(d1, v_tol, _CMP_LE_OQ)) as u32)
                        .count_ones();
                }
                if len > 16 {
                    let d2 = _mm256_and_ps(
                        _mm256_sub_ps(n2, _mm256_fmadd_ps(v_slope, s2, v_int)),
                        v_abs_mask,
                    );
                    cnt += (_mm256_movemask_ps(_mm256_cmp_ps(d2, v_tol, _CMP_LE_OQ)) as u32)
                        .count_ones();
                }
                if len > 24 {
                    let d3 = _mm256_and_ps(
                        _mm256_sub_ps(n3, _mm256_fmadd_ps(v_slope, s3, v_int)),
                        v_abs_mask,
                    );
                    cnt += (_mm256_movemask_ps(_mm256_cmp_ps(d3, v_tol, _CMP_LE_OQ)) as u32)
                        .count_ones();
                }
                if (cnt as usize) > best_cnt {
                    best_cnt = cnt as usize;
                    best_idx = t;
                }
            }
            return (best_idx, best_cnt);
        }

        let chunks = len / 8;
        let rem = chunks * 8;
        for t in 0..slopes.len() {
            let slope = slopes[t];
            let intercept = intercepts[t];
            let v_slope = _mm256_set1_ps(slope);
            let v_int = _mm256_set1_ps(intercept);
            let mut count = 0usize;
            for c in 0..chunks {
                let base = c * 8;
                // SAFETY: `base + 8 <= len`.
                let vs = _mm256_loadu_ps(s.as_ptr().add(base));
                let vn = _mm256_loadu_ps(n.as_ptr().add(base));
                let diff = _mm256_and_ps(
                    _mm256_sub_ps(vn, _mm256_fmadd_ps(v_slope, vs, v_int)),
                    v_abs_mask,
                );
                let mask = _mm256_movemask_ps(_mm256_cmp_ps(diff, v_tol, _CMP_LE_OQ)) as u32;
                count += mask.count_ones() as usize;
            }
            for i in rem..len {
                if crate::math::abs_f32(n[i] - (intercept + slope * s[i])) <= tol {
                    count += 1;
                }
            }
            if count > best_cnt {
                best_cnt = count;
                best_idx = t;
            }
        }
        (best_idx, best_cnt)
    }

    /// SAFETY: Caller must guarantee AVX2 and FMA CPU features are available.
    #[target_feature(enable = "avx2,fma")]
    pub(crate) unsafe fn sum_w2_avx2(weights: &[f32]) -> f64 {
        let len = weights.len();
        let chunks = len / 8;
        let mut acc = _mm256_setzero_ps();
        for c in 0..chunks {
            let base = c * 8;
            // SAFETY: `base + 8 <= len`.
            let w = _mm256_loadu_ps(weights.as_ptr().add(base));
            acc = _mm256_fmadd_ps(w, w, acc);
        }
        let mut sum = hsum_ps_f64_avx(acc);
        for &w in &weights[(chunks * 8)..len] {
            let wf = w as f64;
            sum += wf * wf;
        }
        sum
    }
}

// ---------------------------------------------------------------------------
// x86_64 SSE4.1 kernels (4-particle-parallel f32, 2-wide f64)
// ---------------------------------------------------------------------------

#[cfg(all(
    target_arch = "x86_64",
    any(feature = "std", target_feature = "sse4.1")
))]
mod sse41 {
    use alloc::vec::Vec;
    use core::arch::x86_64::*;

    use super::{eval_particles_dilated_scalar, predict_particles_scalar};
    use crate::math::{fast_exp_neg_f32, wrap_angle_f32};
    use crate::seetree::{
        huber_nll_f32, record_extra_row, resolve_dominant_row, GridSlot, MatchParams, ValidObs,
        HALF_HUBER_DELTA_F32, HUBER_DELTA_F32, NO_ROW,
    };
    use crate::types::Particle;

    #[target_feature(enable = "sse4.1")]
    #[inline]
    unsafe fn hmin_ps_sse(v: __m128) -> f32 {
        let m2 = _mm_min_ps(v, _mm_movehl_ps(v, v));
        let m1 = _mm_min_ss(m2, _mm_shuffle_ps(m2, m2, 0x55));
        _mm_cvtss_f32(m1)
    }

    #[target_feature(enable = "sse4.1")]
    #[inline]
    unsafe fn hmax_ps_sse(v: __m128) -> f32 {
        let m2 = _mm_max_ps(v, _mm_movehl_ps(v, v));
        let m1 = _mm_max_ss(m2, _mm_shuffle_ps(m2, m2, 0x55));
        _mm_cvtss_f32(m1)
    }

    #[target_feature(enable = "sse4.1")]
    #[inline]
    unsafe fn hsum_ps_f64_sse(v: __m128) -> f64 {
        let lo = _mm_cvtps_pd(v);
        let hi = _mm_cvtps_pd(_mm_movehl_ps(v, v));
        let s2 = _mm_add_pd(lo, hi);
        let s1 = _mm_add_sd(s2, _mm_unpackhi_pd(s2, s2));
        _mm_cvtsd_f64(s1)
    }

    #[target_feature(enable = "sse4.1")]
    #[inline]
    unsafe fn sincos_ps_sse41(x: __m128) -> (__m128, __m128) {
        let inv_pi2 = _mm_set1_ps(core::f32::consts::FRAC_2_PI);
        let pi2_1 = _mm_set1_ps(1.570_785_5_f32);
        let pi2_2 = _mm_set1_ps(1.080_427_3e-5_f32);
        let pi2_3 = _mm_set1_ps(6.077_100_5e-11_f32);

        let qf = _mm_round_ps(
            _mm_mul_ps(x, inv_pi2),
            _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC,
        );
        let q = _mm_cvtps_epi32(qf);
        let mut r = _mm_sub_ps(x, _mm_mul_ps(qf, pi2_1));
        r = _mm_sub_ps(r, _mm_mul_ps(qf, pi2_2));
        r = _mm_sub_ps(r, _mm_mul_ps(qf, pi2_3));

        let r2 = _mm_mul_ps(r, r);
        let r3 = _mm_mul_ps(r2, r);

        let mut sp = _mm_set1_ps(-1.951_529_6e-4_f32);
        sp = _mm_add_ps(_mm_mul_ps(sp, r2), _mm_set1_ps(8.333_025_5e-3_f32));
        sp = _mm_add_ps(_mm_mul_ps(sp, r2), _mm_set1_ps(-1.666_665_7e-1_f32));
        sp = _mm_add_ps(_mm_mul_ps(sp, r3), r);

        let mut cp = _mm_set1_ps(2.443_315_7e-5_f32);
        cp = _mm_add_ps(_mm_mul_ps(cp, r2), _mm_set1_ps(-1.388_731_6e-3_f32));
        cp = _mm_add_ps(_mm_mul_ps(cp, r2), _mm_set1_ps(4.166_664_6e-2_f32));
        cp = _mm_add_ps(_mm_mul_ps(cp, r2), _mm_set1_ps(-0.5_f32));
        cp = _mm_add_ps(_mm_mul_ps(cp, r2), _mm_set1_ps(1.0_f32));

        let swap_mask = _mm_castsi128_ps(_mm_slli_epi32(q, 31));
        let s0 = _mm_blendv_ps(sp, cp, swap_mask);
        let c0 = _mm_blendv_ps(cp, sp, swap_mask);

        let two = _mm_set1_epi32(2);
        let one = _mm_set1_epi32(1);
        let sin_sign = _mm_castsi128_ps(_mm_slli_epi32(_mm_and_si128(q, two), 30));
        let cos_sign = _mm_castsi128_ps(_mm_slli_epi32(
            _mm_and_si128(_mm_add_epi32(q, one), two),
            30,
        ));
        (_mm_xor_ps(s0, sin_sign), _mm_xor_ps(c0, cos_sign))
    }

    #[target_feature(enable = "sse4.1")]
    #[inline]
    unsafe fn wrap_angle_ps_sse41(x: __m128) -> __m128 {
        let inv_tau = _mm_set1_ps(1.0 / core::f32::consts::TAU);
        let tau_hi = _mm_set1_ps(6.283_142_f32);
        let tau_lo = _mm_set1_ps(4.321_709_3e-5_f32);
        let pi = _mm_set1_ps(core::f32::consts::PI);
        let neg_pi = _mm_set1_ps(-core::f32::consts::PI);
        let tau = _mm_set1_ps(core::f32::consts::TAU);

        let qf = _mm_round_ps(
            _mm_mul_ps(x, inv_tau),
            _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC,
        );
        let mut r = _mm_sub_ps(x, _mm_mul_ps(qf, tau_hi));
        r = _mm_sub_ps(r, _mm_mul_ps(qf, tau_lo));
        r = _mm_sub_ps(r, _mm_and_ps(_mm_cmpgt_ps(r, pi), tau));
        _mm_add_ps(r, _mm_and_ps(_mm_cmple_ps(r, neg_pi), tau))
    }

    #[target_feature(enable = "sse4.1")]
    #[inline]
    unsafe fn fast_exp_neg_ps_sse41(x: __m128) -> __m128 {
        let min_x = _mm_set1_ps(-45.0_f32);
        let valid = _mm_cmpge_ps(x, min_x);
        let xc = _mm_max_ps(x, min_x);

        let log2_e = _mm_set1_ps(core::f32::consts::LOG2_E);
        let ln2_hi = _mm_set1_ps(0.693_145_75_f32);
        let ln2_lo = _mm_set1_ps(1.428_606_8e-6_f32);

        let kf = _mm_round_ps(
            _mm_mul_ps(xc, log2_e),
            _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC,
        );
        let k = _mm_cvtps_epi32(kf);
        let mut r = _mm_sub_ps(xc, _mm_mul_ps(kf, ln2_hi));
        r = _mm_sub_ps(r, _mm_mul_ps(kf, ln2_lo));

        let mut p = _mm_set1_ps(1.388_888_9e-3_f32);
        p = _mm_add_ps(_mm_mul_ps(p, r), _mm_set1_ps(8.333_334e-3_f32));
        p = _mm_add_ps(_mm_mul_ps(p, r), _mm_set1_ps(4.166_666_8e-2_f32));
        p = _mm_add_ps(_mm_mul_ps(p, r), _mm_set1_ps(1.666_666_7e-1_f32));
        p = _mm_add_ps(_mm_mul_ps(p, r), _mm_set1_ps(0.5_f32));
        p = _mm_add_ps(_mm_mul_ps(p, r), _mm_set1_ps(1.0_f32));
        p = _mm_add_ps(_mm_mul_ps(p, r), _mm_set1_ps(1.0_f32));

        let exp_bits = _mm_slli_epi32(_mm_add_epi32(k, _mm_set1_epi32(127)), 23);
        _mm_and_ps(_mm_mul_ps(p, _mm_castsi128_ps(exp_bits)), valid)
    }

    /// 4-particle-parallel SSE4.1 dilated-grid observation likelihood + 2-row tracker.
    ///
    /// SAFETY: Caller must guarantee SSE4.1 CPU feature is available.
    #[target_feature(enable = "sse4.1")]
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn eval_particles_dilated_sse41(
        px_rel: &[f32],
        py_rel: &[f32],
        cos_f32: &[f32],
        sin_f32: &[f32],
        obs_slice: &[ValidObs],
        nx: u32,
        ny: u32,
        inv_cell_m: f32,
        offsets: &[u32],
        slots: &[GridSlot],
        mp: &MatchParams,
        step_ll: &mut [f32],
        particle_row: &mut [u32],
        particle_matches: &mut [u16],
        particle_d2_sum: &mut [f32],
        extra_spill: &mut Vec<(u8, u32, u16, f32)>,
    ) -> (f32, f32) {
        let n = px_rel.len();
        assert_eq!(py_rel.len(), n);
        assert_eq!(cos_f32.len(), n);
        assert_eq!(sin_f32.len(), n);
        assert_eq!(step_ll.len(), n);
        assert_eq!(particle_row.len(), n);
        assert_eq!(particle_matches.len(), n);
        assert_eq!(particle_d2_sum.len(), n);
        assert!(offsets.len() > (nx as usize).saturating_mul(ny as usize));

        let v_inv_cell = _mm_set1_ps(inv_cell_m);
        let v_nx = _mm_set1_epi32(nx as i32);
        let v_ny = _mm_set1_epi32(ny as i32);
        let v_ineg1 = _mm_set1_epi32(-1);
        let v_izero = _mm_setzero_si128();
        let v_ino_row = _mm_set1_epi32(NO_ROW as i32);
        let v_zero = _mm_setzero_ps();
        let v_outlier_floor = _mm_set1_ps(mp.outlier_nll_floor);
        let v_max_d2 = _mm_set1_ps(mp.max_dist_sq);
        let v_huber_sq = _mm_set1_ps(mp.huber_pos_sq);
        let v_half_inv_sp2 = _mm_set1_ps(0.5 * mp.inv_sigma_pos2);
        let v_inv_sp = _mm_set1_ps(mp.inv_sigma_pos);
        let v_huber_delta = _mm_set1_ps(HUBER_DELTA_F32);
        let v_half_huber = _mm_set1_ps(HALF_HUBER_DELTA_F32);

        let mut v_min_ll = _mm_set1_ps(f32::INFINITY);
        let mut v_max_ll = _mm_set1_ps(f32::NEG_INFINITY);

        let chunks = n / 4;
        for blk in 0..chunks {
            let base = blk * 4;
            // SAFETY: `base + 4 <= n`.
            let v_px = _mm_loadu_ps(px_rel.as_ptr().add(base));
            let v_py = _mm_loadu_ps(py_rel.as_ptr().add(base));
            let v_c = _mm_loadu_ps(cos_f32.as_ptr().add(base));
            let v_s = _mm_loadu_ps(sin_f32.as_ptr().add(base));

            let mut v_ll = v_zero;
            let mut v_matches = v_izero;
            let mut v_r0 = v_ino_row;
            let mut v_c0 = v_izero;
            let mut v_d0 = v_zero;
            let mut v_r1 = v_ino_row;
            let mut v_c1 = v_izero;
            let mut v_d1 = v_zero;
            let mut extra_rows: [[(u32, u16, f32); 2]; 4] = [[(NO_ROW, 0, 0.0); 2]; 4];
            let mut extra_len = [0usize; 4];
            let mut any_extra = false;
            let mut any_spill = false;

            for obs in obs_slice {
                let v_ox = _mm_set1_ps(obs.x_m);
                let v_oy = _mm_set1_ps(obs.y_m);
                let v_wx = _mm_add_ps(
                    v_px,
                    _mm_sub_ps(_mm_mul_ps(v_c, v_ox), _mm_mul_ps(v_s, v_oy)),
                );
                let v_wy = _mm_add_ps(
                    v_py,
                    _mm_add_ps(_mm_mul_ps(v_s, v_ox), _mm_mul_ps(v_c, v_oy)),
                );

                let v_cx = _mm_cvttps_epi32(_mm_floor_ps(_mm_mul_ps(v_wx, v_inv_cell)));
                let v_cy = _mm_cvttps_epi32(_mm_floor_ps(_mm_mul_ps(v_wy, v_inv_cell)));
                let cx_ok =
                    _mm_and_si128(_mm_cmpgt_epi32(v_cx, v_ineg1), _mm_cmpgt_epi32(v_nx, v_cx));
                let cy_ok =
                    _mm_and_si128(_mm_cmpgt_epi32(v_cy, v_ineg1), _mm_cmpgt_epi32(v_ny, v_cy));
                let in_bounds = _mm_and_si128(cx_ok, cy_ok);
                let valid_bits = _mm_movemask_ps(_mm_castsi128_ps(in_bounds)) as u32;

                let mut v_best_nll = v_outlier_floor;
                let mut v_best_row = v_ino_row;
                let mut v_best_d2 = v_max_d2;

                if valid_bits != 0 {
                    let v_cid_raw = _mm_add_epi32(_mm_mullo_epi32(v_cy, v_nx), v_cx);
                    let cid0 = _mm_cvtsi128_si32(v_cid_raw);
                    let all_same_cell = valid_bits == 0xF
                        && _mm_movemask_ps(_mm_castsi128_ps(_mm_cmpeq_epi32(
                            v_cid_raw,
                            _mm_set1_epi32(cid0),
                        ))) == 0xF;

                    if all_same_cell {
                        let cell_idx = cid0 as usize;
                        let start = offsets[cell_idx] as usize;
                        let end = offsets[cell_idx + 1] as usize;
                        if start < end {
                            if obs.has_caliper {
                                for slot in &slots[start..end] {
                                    let dx = _mm_sub_ps(v_wx, _mm_set1_ps(slot.x_rel));
                                    let dy = _mm_sub_ps(v_wy, _mm_set1_ps(slot.y_rel));
                                    let d2 = _mm_add_ps(_mm_mul_ps(dx, dx), _mm_mul_ps(dy, dy));
                                    let active = _mm_cmple_ps(d2, v_max_d2);
                                    if _mm_movemask_ps(active) == 0 {
                                        continue;
                                    }
                                    let nll_w = if slot.prior_caliper_m > 0.0 {
                                        huber_nll_f32(
                                            (obs.caliper_m - slot.prior_caliper_m)
                                                * mp.inv_sigma_width,
                                        )
                                    } else {
                                        0.5
                                    };
                                    let quad = _mm_mul_ps(d2, v_half_inv_sp2);
                                    let gt_huber = _mm_cmpgt_ps(d2, v_huber_sq);
                                    let nll_pos =
                                        if _mm_movemask_ps(_mm_and_ps(active, gt_huber)) != 0 {
                                            let lin = _mm_mul_ps(
                                                v_huber_delta,
                                                _mm_sub_ps(
                                                    _mm_mul_ps(_mm_sqrt_ps(d2), v_inv_sp),
                                                    v_half_huber,
                                                ),
                                            );
                                            _mm_blendv_ps(quad, lin, gt_huber)
                                        } else {
                                            quad
                                        };
                                    if _mm_movemask_ps(_mm_and_ps(
                                        active,
                                        _mm_cmplt_ps(nll_pos, v_best_nll),
                                    )) == 0
                                    {
                                        continue;
                                    }
                                    let nll = _mm_add_ps(nll_pos, _mm_set1_ps(nll_w));
                                    let better = _mm_and_ps(active, _mm_cmplt_ps(nll, v_best_nll));
                                    if _mm_movemask_ps(better) != 0 {
                                        v_best_nll = _mm_blendv_ps(v_best_nll, nll, better);
                                        v_best_d2 = _mm_blendv_ps(v_best_d2, d2, better);
                                        v_best_row = _mm_blendv_epi8(
                                            v_best_row,
                                            _mm_set1_epi32(slot.row_idx as i32),
                                            _mm_castps_si128(better),
                                        );
                                    }
                                }
                            } else {
                                let mut cell_d2 = v_best_d2;
                                let mut cell_row = v_best_row;
                                let mut cell_hit_mask = v_zero;
                                let mut any_hit = false;
                                for slot in &slots[start..end] {
                                    let dx = _mm_sub_ps(v_wx, _mm_set1_ps(slot.x_rel));
                                    let dy = _mm_sub_ps(v_wy, _mm_set1_ps(slot.y_rel));
                                    let d2 = _mm_add_ps(_mm_mul_ps(dx, dx), _mm_mul_ps(dy, dy));
                                    let better = _mm_cmplt_ps(d2, cell_d2);
                                    if _mm_movemask_ps(better) != 0 {
                                        any_hit = true;
                                        cell_hit_mask = _mm_or_ps(cell_hit_mask, better);
                                        cell_d2 = _mm_blendv_ps(cell_d2, d2, better);
                                        cell_row = _mm_blendv_epi8(
                                            cell_row,
                                            _mm_set1_epi32(slot.row_idx as i32),
                                            _mm_castps_si128(better),
                                        );
                                    }
                                }
                                if any_hit {
                                    let quad = _mm_mul_ps(cell_d2, v_half_inv_sp2);
                                    let gt_huber = _mm_cmpgt_ps(cell_d2, v_huber_sq);
                                    let nll_pos = if _mm_movemask_ps(_mm_and_ps(
                                        cell_hit_mask,
                                        gt_huber,
                                    )) != 0
                                    {
                                        let lin = _mm_mul_ps(
                                            v_huber_delta,
                                            _mm_sub_ps(
                                                _mm_mul_ps(_mm_sqrt_ps(cell_d2), v_inv_sp),
                                                v_half_huber,
                                            ),
                                        );
                                        _mm_blendv_ps(quad, lin, gt_huber)
                                    } else {
                                        quad
                                    };
                                    let better = _mm_and_ps(
                                        cell_hit_mask,
                                        _mm_cmplt_ps(nll_pos, v_best_nll),
                                    );
                                    if _mm_movemask_ps(better) != 0 {
                                        v_best_nll = _mm_blendv_ps(v_best_nll, nll_pos, better);
                                        v_best_d2 = _mm_blendv_ps(v_best_d2, cell_d2, better);
                                        v_best_row = _mm_blendv_epi8(
                                            v_best_row,
                                            cell_row,
                                            _mm_castps_si128(better),
                                        );
                                    }
                                }
                            }
                        }
                    } else {
                        let v_cid = _mm_blendv_epi8(v_ineg1, v_cid_raw, in_bounds);
                        let mut cid_arr = [0i32; 4];
                        _mm_storeu_si128(cid_arr.as_mut_ptr().cast(), v_cid);
                        let mut done_mask = (!valid_bits) & 0xF;

                        while done_mask != 0xF {
                            let first = (!done_mask).trailing_zeros() as usize;
                            let cid = cid_arr[first];
                            let lane_mask_i = _mm_cmpeq_epi32(v_cid, _mm_set1_epi32(cid));
                            let lane_mask_f = _mm_castsi128_ps(lane_mask_i);
                            done_mask |= _mm_movemask_ps(lane_mask_f) as u32;

                            let cell_idx = cid as usize;
                            let start = offsets[cell_idx] as usize;
                            let end = offsets[cell_idx + 1] as usize;
                            if start == end {
                                continue;
                            }

                            if obs.has_caliper {
                                for slot in &slots[start..end] {
                                    let dx = _mm_sub_ps(v_wx, _mm_set1_ps(slot.x_rel));
                                    let dy = _mm_sub_ps(v_wy, _mm_set1_ps(slot.y_rel));
                                    let d2 = _mm_add_ps(_mm_mul_ps(dx, dx), _mm_mul_ps(dy, dy));
                                    let active =
                                        _mm_and_ps(lane_mask_f, _mm_cmple_ps(d2, v_max_d2));
                                    if _mm_movemask_ps(active) == 0 {
                                        continue;
                                    }
                                    let nll_w = if slot.prior_caliper_m > 0.0 {
                                        huber_nll_f32(
                                            (obs.caliper_m - slot.prior_caliper_m)
                                                * mp.inv_sigma_width,
                                        )
                                    } else {
                                        0.5
                                    };
                                    let quad = _mm_mul_ps(d2, v_half_inv_sp2);
                                    let gt_huber = _mm_cmpgt_ps(d2, v_huber_sq);
                                    let nll_pos =
                                        if _mm_movemask_ps(_mm_and_ps(active, gt_huber)) != 0 {
                                            let lin = _mm_mul_ps(
                                                v_huber_delta,
                                                _mm_sub_ps(
                                                    _mm_mul_ps(_mm_sqrt_ps(d2), v_inv_sp),
                                                    v_half_huber,
                                                ),
                                            );
                                            _mm_blendv_ps(quad, lin, gt_huber)
                                        } else {
                                            quad
                                        };
                                    let nll = _mm_add_ps(nll_pos, _mm_set1_ps(nll_w));
                                    let better = _mm_and_ps(active, _mm_cmplt_ps(nll, v_best_nll));
                                    if _mm_movemask_ps(better) != 0 {
                                        v_best_nll = _mm_blendv_ps(v_best_nll, nll, better);
                                        v_best_d2 = _mm_blendv_ps(v_best_d2, d2, better);
                                        v_best_row = _mm_blendv_epi8(
                                            v_best_row,
                                            _mm_set1_epi32(slot.row_idx as i32),
                                            _mm_castps_si128(better),
                                        );
                                    }
                                }
                            } else {
                                let mut cell_d2 = v_best_d2;
                                let mut cell_row = v_best_row;
                                let mut cell_hit_mask = v_zero;
                                let mut any_hit = false;
                                for slot in &slots[start..end] {
                                    let dx = _mm_sub_ps(v_wx, _mm_set1_ps(slot.x_rel));
                                    let dy = _mm_sub_ps(v_wy, _mm_set1_ps(slot.y_rel));
                                    let d2 = _mm_add_ps(_mm_mul_ps(dx, dx), _mm_mul_ps(dy, dy));
                                    let better = _mm_and_ps(lane_mask_f, _mm_cmplt_ps(d2, cell_d2));
                                    if _mm_movemask_ps(better) != 0 {
                                        any_hit = true;
                                        cell_hit_mask = _mm_or_ps(cell_hit_mask, better);
                                        cell_d2 = _mm_blendv_ps(cell_d2, d2, better);
                                        cell_row = _mm_blendv_epi8(
                                            cell_row,
                                            _mm_set1_epi32(slot.row_idx as i32),
                                            _mm_castps_si128(better),
                                        );
                                    }
                                }
                                if any_hit {
                                    let quad = _mm_mul_ps(cell_d2, v_half_inv_sp2);
                                    let gt_huber = _mm_cmpgt_ps(cell_d2, v_huber_sq);
                                    let nll_pos = if _mm_movemask_ps(_mm_and_ps(
                                        cell_hit_mask,
                                        gt_huber,
                                    )) != 0
                                    {
                                        let lin = _mm_mul_ps(
                                            v_huber_delta,
                                            _mm_sub_ps(
                                                _mm_mul_ps(_mm_sqrt_ps(cell_d2), v_inv_sp),
                                                v_half_huber,
                                            ),
                                        );
                                        _mm_blendv_ps(quad, lin, gt_huber)
                                    } else {
                                        quad
                                    };
                                    let better = _mm_and_ps(
                                        cell_hit_mask,
                                        _mm_cmplt_ps(nll_pos, v_best_nll),
                                    );
                                    if _mm_movemask_ps(better) != 0 {
                                        v_best_nll = _mm_blendv_ps(v_best_nll, nll_pos, better);
                                        v_best_d2 = _mm_blendv_ps(v_best_d2, cell_d2, better);
                                        v_best_row = _mm_blendv_epi8(
                                            v_best_row,
                                            cell_row,
                                            _mm_castps_si128(better),
                                        );
                                    }
                                }
                            }
                        }
                    }
                }

                v_ll = _mm_sub_ps(v_ll, _mm_mul_ps(_mm_set1_ps(obs.conf_weight), v_best_nll));
                let matched_i = _mm_andnot_si128(_mm_cmpeq_epi32(v_best_row, v_ino_row), v_ineg1);
                if _mm_movemask_epi8(matched_i) != 0 {
                    v_matches = _mm_sub_epi32(v_matches, matched_i);
                    let eq_r0 = _mm_and_si128(matched_i, _mm_cmpeq_epi32(v_best_row, v_r0));
                    let set_r0 = _mm_and_si128(matched_i, _mm_cmpeq_epi32(v_r0, v_ino_row));
                    let hit_r0 = _mm_or_si128(eq_r0, set_r0);
                    v_r0 = _mm_blendv_epi8(v_r0, v_best_row, set_r0);
                    v_c0 = _mm_sub_epi32(v_c0, hit_r0);
                    v_d0 = _mm_add_ps(v_d0, _mm_and_ps(_mm_castsi128_ps(hit_r0), v_best_d2));

                    let rem1 = _mm_andnot_si128(hit_r0, matched_i);
                    if _mm_movemask_epi8(rem1) != 0 {
                        let eq_r1 = _mm_and_si128(rem1, _mm_cmpeq_epi32(v_best_row, v_r1));
                        let set_r1 = _mm_and_si128(rem1, _mm_cmpeq_epi32(v_r1, v_ino_row));
                        let hit_r1 = _mm_or_si128(eq_r1, set_r1);
                        v_r1 = _mm_blendv_epi8(v_r1, v_best_row, set_r1);
                        v_c1 = _mm_sub_epi32(v_c1, hit_r1);
                        v_d1 = _mm_add_ps(v_d1, _mm_and_ps(_mm_castsi128_ps(hit_r1), v_best_d2));

                        let rem2 = _mm_andnot_si128(hit_r1, rem1);
                        let mut rem2_bits = _mm_movemask_ps(_mm_castsi128_ps(rem2)) as u32;
                        if rem2_bits != 0 {
                            any_extra = true;
                            let mut row_arr = [0u32; 4];
                            let mut d2_arr = [0.0_f32; 4];
                            _mm_storeu_si128(row_arr.as_mut_ptr().cast(), v_best_row);
                            _mm_storeu_ps(d2_arr.as_mut_ptr(), v_best_d2);
                            while rem2_bits != 0 {
                                let k = rem2_bits.trailing_zeros() as usize;
                                rem2_bits &= rem2_bits - 1;
                                record_extra_row(
                                    k as u8,
                                    row_arr[k],
                                    d2_arr[k],
                                    &mut extra_rows[k],
                                    &mut extra_len[k],
                                    extra_spill,
                                    &mut any_spill,
                                );
                            }
                        }
                    }
                }
            }

            // SAFETY: `base + 4 <= n`.
            _mm_storeu_ps(step_ll.as_mut_ptr().add(base), v_ll);
            v_min_ll = _mm_min_ps(v_min_ll, v_ll);
            v_max_ll = _mm_max_ps(v_max_ll, v_ll);

            let mut m_arr = [0i32; 4];
            _mm_storeu_si128(m_arr.as_mut_ptr().cast(), v_matches);
            for k in 0..4 {
                particle_matches[base + k] = m_arr[k].min(u16::MAX as i32) as u16;
            }

            if !any_extra && _mm_movemask_epi8(_mm_cmpeq_epi32(v_r1, v_ino_row)) == 0xFFFF {
                _mm_storeu_si128(particle_row.as_mut_ptr().add(base).cast(), v_r0);
                let has_c0 = _mm_castsi128_ps(_mm_cmpgt_epi32(v_c0, v_izero));
                let safe_c0 = _mm_max_ps(_mm_cvtepi32_ps(v_c0), _mm_set1_ps(1.0_f32));
                let d2_mean = _mm_blendv_ps(v_max_d2, _mm_div_ps(v_d0, safe_c0), has_c0);
                _mm_storeu_ps(particle_d2_sum.as_mut_ptr().add(base), d2_mean);
            } else {
                let mut r0_a = [0u32; 4];
                let mut c0_a = [0i32; 4];
                let mut d0_a = [0.0_f32; 4];
                let mut r1_a = [0u32; 4];
                let mut c1_a = [0i32; 4];
                let mut d1_a = [0.0_f32; 4];
                _mm_storeu_si128(r0_a.as_mut_ptr().cast(), v_r0);
                _mm_storeu_si128(c0_a.as_mut_ptr().cast(), v_c0);
                _mm_storeu_ps(d0_a.as_mut_ptr(), v_d0);
                _mm_storeu_si128(r1_a.as_mut_ptr().cast(), v_r1);
                _mm_storeu_si128(c1_a.as_mut_ptr().cast(), v_c1);
                _mm_storeu_ps(d1_a.as_mut_ptr(), v_d1);
                for k in 0..4 {
                    let (dom_row, dom_count, dom_d2) = resolve_dominant_row(
                        k as u8,
                        r0_a[k],
                        c0_a[k].min(u16::MAX as i32) as u16,
                        d0_a[k],
                        r1_a[k],
                        c1_a[k].min(u16::MAX as i32) as u16,
                        d1_a[k],
                        &extra_rows[k][..extra_len[k]],
                        extra_spill,
                        any_spill,
                    );
                    particle_row[base + k] = dom_row;
                    particle_d2_sum[base + k] = if dom_count > 0 {
                        dom_d2 / (dom_count as f32)
                    } else {
                        mp.max_dist_sq
                    };
                }
            }
        }

        let mut min_ll = if chunks > 0 {
            hmin_ps_sse(v_min_ll)
        } else {
            f32::INFINITY
        };
        let mut max_ll = if chunks > 0 {
            hmax_ps_sse(v_max_ll)
        } else {
            f32::NEG_INFINITY
        };

        let rem = chunks * 4;
        if rem < n {
            let (t_min, t_max) = eval_particles_dilated_scalar(
                &px_rel[rem..],
                &py_rel[rem..],
                &cos_f32[rem..],
                &sin_f32[rem..],
                obs_slice,
                nx,
                ny,
                inv_cell_m,
                offsets,
                slots,
                mp,
                &mut step_ll[rem..],
                &mut particle_row[rem..],
                &mut particle_matches[rem..],
                &mut particle_d2_sum[rem..],
                extra_spill,
            );
            if t_min < min_ll {
                min_ll = t_min;
            }
            if t_max > max_ll {
                max_ll = t_max;
            }
        }

        (min_ll, max_ll)
    }

    /// SAFETY: Caller must guarantee SSE4.1 CPU feature is available.
    #[target_feature(enable = "sse4.1")]
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn predict_particles_sse41(
        xs: &mut [f64],
        ys: &mut [f64],
        px_rel: &mut [f32],
        py_rel: &mut [f32],
        thetas_f32: &mut [f32],
        cos_f32: &mut [f32],
        sin_f32: &mut [f32],
        particles: &mut [Particle],
        ds: &[f32],
        dlat: &[f32],
        dth: &[f32],
        ox: f64,
        oy: f64,
    ) {
        let n = xs.len();
        assert_eq!(ys.len(), n);
        assert_eq!(px_rel.len(), n);
        assert_eq!(py_rel.len(), n);
        assert_eq!(thetas_f32.len(), n);
        assert_eq!(cos_f32.len(), n);
        assert_eq!(sin_f32.len(), n);
        assert_eq!(particles.len(), n);
        assert_eq!(ds.len(), n);
        assert_eq!(dlat.len(), n);
        assert_eq!(dth.len(), n);

        let v_half = _mm_set1_ps(0.5_f32);
        let v_ox = _mm_set1_pd(ox);
        let v_oy = _mm_set1_pd(oy);

        let chunks = n / 4;
        for blk in 0..chunks {
            let base = blk * 4;
            // SAFETY: `base + 4 <= n`.
            let v_th = _mm_loadu_ps(thetas_f32.as_ptr().add(base));
            let v_ds = _mm_loadu_ps(ds.as_ptr().add(base));
            let v_dlat = _mm_loadu_ps(dlat.as_ptr().add(base));
            let v_dth = _mm_loadu_ps(dth.as_ptr().add(base));

            let (v_sm, v_cm) = sincos_ps_sse41(_mm_add_ps(v_th, _mm_mul_ps(v_half, v_dth)));
            let v_th_new = wrap_angle_ps_sse41(_mm_add_ps(v_th, v_dth));
            let (v_sn, v_cn) = sincos_ps_sse41(v_th_new);

            let v_dx = _mm_sub_ps(_mm_mul_ps(v_cm, v_ds), _mm_mul_ps(v_sm, v_dlat));
            let v_dy = _mm_add_ps(_mm_mul_ps(v_sm, v_ds), _mm_mul_ps(v_cm, v_dlat));

            _mm_storeu_ps(thetas_f32.as_mut_ptr().add(base), v_th_new);
            _mm_storeu_ps(cos_f32.as_mut_ptr().add(base), v_cn);
            _mm_storeu_ps(sin_f32.as_mut_ptr().add(base), v_sn);

            let x_lo = _mm_add_pd(_mm_loadu_pd(xs.as_ptr().add(base)), _mm_cvtps_pd(v_dx));
            let x_hi = _mm_add_pd(
                _mm_loadu_pd(xs.as_ptr().add(base + 2)),
                _mm_cvtps_pd(_mm_movehl_ps(v_dx, v_dx)),
            );
            let y_lo = _mm_add_pd(_mm_loadu_pd(ys.as_ptr().add(base)), _mm_cvtps_pd(v_dy));
            let y_hi = _mm_add_pd(
                _mm_loadu_pd(ys.as_ptr().add(base + 2)),
                _mm_cvtps_pd(_mm_movehl_ps(v_dy, v_dy)),
            );

            _mm_storeu_pd(xs.as_mut_ptr().add(base), x_lo);
            _mm_storeu_pd(xs.as_mut_ptr().add(base + 2), x_hi);
            _mm_storeu_pd(ys.as_mut_ptr().add(base), y_lo);
            _mm_storeu_pd(ys.as_mut_ptr().add(base + 2), y_hi);

            let rx = _mm_movelh_ps(
                _mm_cvtpd_ps(_mm_sub_pd(x_lo, v_ox)),
                _mm_cvtpd_ps(_mm_sub_pd(x_hi, v_ox)),
            );
            let ry = _mm_movelh_ps(
                _mm_cvtpd_ps(_mm_sub_pd(y_lo, v_oy)),
                _mm_cvtpd_ps(_mm_sub_pd(y_hi, v_oy)),
            );
            _mm_storeu_ps(px_rel.as_mut_ptr().add(base), rx);
            _mm_storeu_ps(py_rel.as_mut_ptr().add(base), ry);

            for k in 0..4 {
                let idx = base + k;
                particles[idx].x_m = xs[idx];
                particles[idx].y_m = ys[idx];
                particles[idx].theta_rad = thetas_f32[idx] as f64;
            }
        }

        let rem_start = chunks * 4;
        if rem_start < n {
            predict_particles_scalar(
                &mut xs[rem_start..],
                &mut ys[rem_start..],
                &mut px_rel[rem_start..],
                &mut py_rel[rem_start..],
                &mut thetas_f32[rem_start..],
                &mut cos_f32[rem_start..],
                &mut sin_f32[rem_start..],
                &mut particles[rem_start..],
                &ds[rem_start..],
                &dlat[rem_start..],
                &dth[rem_start..],
                ox,
                oy,
            );
        }
    }

    /// SAFETY: Caller must guarantee SSE4.1 CPU feature is available.
    #[target_feature(enable = "sse4.1")]
    pub(crate) unsafe fn evaluate_tempered_weights_sse41(
        prev_log_w: &[f32],
        step_ll: &[f32],
        alpha: f32,
        out_w: &mut [f32],
    ) -> (f64, f32, f64) {
        let n = prev_log_w.len();
        assert_eq!(step_ll.len(), n);
        assert_eq!(out_w.len(), n);

        let v_alpha = _mm_set1_ps(alpha);
        let chunks = n / 4;

        let mut v_max = _mm_set1_ps(f32::NEG_INFINITY);
        for c in 0..chunks {
            let base = c * 4;
            // SAFETY: `base + 4 <= n`.
            let lw = _mm_add_ps(
                _mm_loadu_ps(prev_log_w.as_ptr().add(base)),
                _mm_mul_ps(v_alpha, _mm_loadu_ps(step_ll.as_ptr().add(base))),
            );
            v_max = _mm_max_ps(v_max, lw);
        }
        let mut max_lw = hmax_ps_sse(v_max);
        for i in (chunks * 4)..n {
            let lw = prev_log_w[i] + alpha * step_ll[i];
            if lw > max_lw {
                max_lw = lw;
            }
        }

        let v_max_lw = _mm_set1_ps(max_lw);
        let mut v_sum = _mm_setzero_ps();
        for c in 0..chunks {
            let base = c * 4;
            // SAFETY: `base + 4 <= n`.
            let lw = _mm_add_ps(
                _mm_loadu_ps(prev_log_w.as_ptr().add(base)),
                _mm_mul_ps(v_alpha, _mm_loadu_ps(step_ll.as_ptr().add(base))),
            );
            let w = fast_exp_neg_ps_sse41(_mm_sub_ps(lw, v_max_lw));
            _mm_storeu_ps(out_w.as_mut_ptr().add(base), w);
            v_sum = _mm_add_ps(v_sum, w);
        }
        let mut sum_w = hsum_ps_f64_sse(v_sum);
        for i in (chunks * 4)..n {
            let w = fast_exp_neg_f32(prev_log_w[i] + alpha * step_ll[i] - max_lw);
            out_w[i] = w;
            sum_w += w as f64;
        }

        if sum_w <= 0.0 || !sum_w.is_finite() {
            let inv_n = 1.0_f32 / (n as f32);
            out_w.fill(inv_n);
            return (n as f64, max_lw, 0.0);
        }

        let inv_sum = (1.0 / sum_w) as f32;
        let v_inv_sum = _mm_set1_ps(inv_sum);
        let mut v_w2 = _mm_setzero_ps();
        for c in 0..chunks {
            let base = c * 4;
            // SAFETY: `base + 4 <= n`.
            let wn = _mm_mul_ps(_mm_loadu_ps(out_w.as_ptr().add(base)), v_inv_sum);
            _mm_storeu_ps(out_w.as_mut_ptr().add(base), wn);
            v_w2 = _mm_add_ps(v_w2, _mm_mul_ps(wn, wn));
        }
        let mut sum_w2 = hsum_ps_f64_sse(v_w2);
        for w in &mut out_w[(chunks * 4)..n] {
            let wn = *w * inv_sum;
            *w = wn;
            sum_w2 += (wn as f64) * (wn as f64);
        }

        let n_eff = if sum_w2 > 0.0 { 1.0 / sum_w2 } else { n as f64 };
        (n_eff, max_lw, sum_w)
    }

    /// SAFETY: Caller must guarantee SSE4.1 CPU feature is available.
    #[target_feature(enable = "sse4.1")]
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn compute_estimate_moments_sse41(
        xs: &[f64],
        ys: &[f64],
        px_rel: &[f32],
        py_rel: &[f32],
        thetas_f32: &[f32],
        cos_f32: &[f32],
        sin_f32: &[f32],
        weights: &[f32],
        origin_x: f64,
        origin_y: f64,
    ) -> (f64, f64, f64, f64, f64, f64) {
        let n = weights.len();
        assert_eq!(xs.len(), n);
        assert_eq!(ys.len(), n);
        assert_eq!(px_rel.len(), n);
        assert_eq!(py_rel.len(), n);
        assert_eq!(thetas_f32.len(), n);
        assert_eq!(cos_f32.len(), n);
        assert_eq!(sin_f32.len(), n);

        let chunks = n / 4;
        let mut v_xm_pd = _mm_setzero_pd();
        let mut v_ym_pd = _mm_setzero_pd();
        let mut v_sm = _mm_setzero_ps();
        let mut v_cm = _mm_setzero_ps();

        for c in 0..chunks {
            let base = c * 4;
            // SAFETY: `base + 4 <= n`.
            let w = _mm_loadu_ps(weights.as_ptr().add(base));
            let w_lo = _mm_cvtps_pd(w);
            let w_hi = _mm_cvtps_pd(_mm_movehl_ps(w, w));
            v_xm_pd = _mm_add_pd(
                v_xm_pd,
                _mm_mul_pd(w_lo, _mm_loadu_pd(xs.as_ptr().add(base))),
            );
            v_xm_pd = _mm_add_pd(
                v_xm_pd,
                _mm_mul_pd(w_hi, _mm_loadu_pd(xs.as_ptr().add(base + 2))),
            );
            v_ym_pd = _mm_add_pd(
                v_ym_pd,
                _mm_mul_pd(w_lo, _mm_loadu_pd(ys.as_ptr().add(base))),
            );
            v_ym_pd = _mm_add_pd(
                v_ym_pd,
                _mm_mul_pd(w_hi, _mm_loadu_pd(ys.as_ptr().add(base + 2))),
            );
            v_sm = _mm_add_ps(
                v_sm,
                _mm_mul_ps(w, _mm_loadu_ps(sin_f32.as_ptr().add(base))),
            );
            v_cm = _mm_add_ps(
                v_cm,
                _mm_mul_ps(w, _mm_loadu_ps(cos_f32.as_ptr().add(base))),
            );
        }

        let mut xm = _mm_cvtsd_f64(_mm_add_sd(v_xm_pd, _mm_unpackhi_pd(v_xm_pd, v_xm_pd)));
        let mut ym = _mm_cvtsd_f64(_mm_add_sd(v_ym_pd, _mm_unpackhi_pd(v_ym_pd, v_ym_pd)));
        let mut sm = hsum_ps_f64_sse(v_sm);
        let mut cm = hsum_ps_f64_sse(v_cm);

        for i in (chunks * 4)..n {
            let w = weights[i] as f64;
            xm += w * xs[i];
            ym += w * ys[i];
            sm += w * sin_f32[i] as f64;
            cm += w * cos_f32[i] as f64;
        }

        let theta_mean = libm::atan2(sm, cm);
        let xm_f = (xm - origin_x) as f32;
        let ym_f = (ym - origin_y) as f32;
        let tm_f = theta_mean as f32;

        let v_xmf = _mm_set1_ps(xm_f);
        let v_ymf = _mm_set1_ps(ym_f);
        let v_tmf = _mm_set1_ps(tm_f);
        let mut v_vx = _mm_setzero_ps();
        let mut v_vy = _mm_setzero_ps();
        let mut v_vt = _mm_setzero_ps();

        for c in 0..chunks {
            let base = c * 4;
            // SAFETY: `base + 4 <= n`.
            let w = _mm_loadu_ps(weights.as_ptr().add(base));
            let dx = _mm_sub_ps(_mm_loadu_ps(px_rel.as_ptr().add(base)), v_xmf);
            let dy = _mm_sub_ps(_mm_loadu_ps(py_rel.as_ptr().add(base)), v_ymf);
            let dth = wrap_angle_ps_sse41(_mm_sub_ps(
                _mm_loadu_ps(thetas_f32.as_ptr().add(base)),
                v_tmf,
            ));
            v_vx = _mm_add_ps(v_vx, _mm_mul_ps(w, _mm_mul_ps(dx, dx)));
            v_vy = _mm_add_ps(v_vy, _mm_mul_ps(w, _mm_mul_ps(dy, dy)));
            v_vt = _mm_add_ps(v_vt, _mm_mul_ps(w, _mm_mul_ps(dth, dth)));
        }

        let mut vx = hsum_ps_f64_sse(v_vx);
        let mut vy = hsum_ps_f64_sse(v_vy);
        let mut vt = hsum_ps_f64_sse(v_vt);

        for i in (chunks * 4)..n {
            let w = weights[i] as f64;
            let dx = (px_rel[i] - xm_f) as f64;
            let dy = (py_rel[i] - ym_f) as f64;
            let dth = wrap_angle_f32(thetas_f32[i] - tm_f) as f64;
            vx += w * dx * dx;
            vy += w * dy * dy;
            vt += w * dth * dth;
        }

        (xm, ym, theta_mean, vx, vy, vt)
    }

    /// SAFETY: Caller must guarantee SSE4.1 CPU feature is available.
    #[target_feature(enable = "sse4.1")]
    pub(crate) unsafe fn best_line_slope_sse41(
        s: &[f32],
        n: &[f32],
        slopes: &[f32],
        intercepts: &[f32],
        tol: f32,
    ) -> (usize, usize) {
        let len = s.len();
        assert_eq!(n.len(), len);
        assert_eq!(slopes.len(), intercepts.len());
        if slopes.is_empty() || len == 0 {
            return (0, 0);
        }

        let v_tol = _mm_set1_ps(tol);
        let v_abs_mask = _mm_castsi128_ps(_mm_set1_epi32(0x7FFF_FFFF_u32 as i32));
        let chunks = len / 4;
        let rem = chunks * 4;
        let mut best_idx = 0usize;
        let mut best_cnt = 0usize;

        for t in 0..slopes.len() {
            let slope = slopes[t];
            let intercept = intercepts[t];
            let v_slope = _mm_set1_ps(slope);
            let v_int = _mm_set1_ps(intercept);
            let mut count = 0usize;
            for c in 0..chunks {
                let base = c * 4;
                // SAFETY: `base + 4 <= len`.
                let vs = _mm_loadu_ps(s.as_ptr().add(base));
                let vn = _mm_loadu_ps(n.as_ptr().add(base));
                let pred = _mm_add_ps(_mm_mul_ps(v_slope, vs), v_int);
                let diff = _mm_and_ps(_mm_sub_ps(vn, pred), v_abs_mask);
                let mask = _mm_movemask_ps(_mm_cmple_ps(diff, v_tol)) as u32;
                count += mask.count_ones() as usize;
            }
            for i in rem..len {
                if crate::math::abs_f32(n[i] - (intercept + slope * s[i])) <= tol {
                    count += 1;
                }
            }
            if count > best_cnt {
                best_cnt = count;
                best_idx = t;
            }
        }
        (best_idx, best_cnt)
    }

    /// SAFETY: Caller must guarantee SSE4.1 CPU feature is available.
    #[target_feature(enable = "sse4.1")]
    pub(crate) unsafe fn sum_w2_sse41(weights: &[f32]) -> f64 {
        let len = weights.len();
        let chunks = len / 4;
        let mut acc = _mm_setzero_ps();
        for c in 0..chunks {
            let base = c * 4;
            // SAFETY: `base + 4 <= len`.
            let w = _mm_loadu_ps(weights.as_ptr().add(base));
            acc = _mm_add_ps(acc, _mm_mul_ps(w, w));
        }
        let mut sum = hsum_ps_f64_sse(acc);
        for &w in &weights[(chunks * 4)..len] {
            let wf = w as f64;
            sum += wf * wf;
        }
        sum
    }
}

// ---------------------------------------------------------------------------
// AArch64 NEON kernels (4-particle-parallel f32, 2-wide f64)
// ---------------------------------------------------------------------------

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
mod neon {
    use alloc::vec::Vec;
    use core::arch::aarch64::*;

    use super::{eval_particles_dilated_scalar, predict_particles_scalar};
    use crate::math::{fast_exp_neg_f32, wrap_angle_f32};
    use crate::seetree::{
        huber_nll_f32, record_extra_row, resolve_dominant_row, GridSlot, MatchParams, ValidObs,
        HALF_HUBER_DELTA_F32, HUBER_DELTA_F32, NO_ROW,
    };
    use crate::types::Particle;

    #[inline(always)]
    unsafe fn hsum_f32_f64_neon(v: float32x4_t) -> f64 {
        let lo = vcvt_f64_f32(vget_low_f32(v));
        let hi = vcvt_f64_f32(vget_high_f32(v));
        vaddvq_f64(vaddq_f64(lo, hi))
    }

    #[inline]
    unsafe fn sincos_neon(x: float32x4_t) -> (float32x4_t, float32x4_t) {
        let inv_pi2 = vdupq_n_f32(core::f32::consts::FRAC_2_PI);
        let pi2_1 = vdupq_n_f32(1.570_785_5_f32);
        let pi2_2 = vdupq_n_f32(1.080_427_3e-5_f32);
        let pi2_3 = vdupq_n_f32(6.077_100_5e-11_f32);

        let qf = vrndnq_f32(vmulq_f32(x, inv_pi2));
        let q = vcvtnq_s32_f32(qf);
        let mut r = vfmsq_f32(x, qf, pi2_1);
        r = vfmsq_f32(r, qf, pi2_2);
        r = vfmsq_f32(r, qf, pi2_3);

        let r2 = vmulq_f32(r, r);
        let r3 = vmulq_f32(r2, r);

        let mut sp = vdupq_n_f32(-1.951_529_6e-4_f32);
        sp = vfmaq_f32(vdupq_n_f32(8.333_025_5e-3_f32), sp, r2);
        sp = vfmaq_f32(vdupq_n_f32(-1.666_665_7e-1_f32), sp, r2);
        sp = vfmaq_f32(r, sp, r3);

        let mut cp = vdupq_n_f32(2.443_315_7e-5_f32);
        cp = vfmaq_f32(vdupq_n_f32(-1.388_731_6e-3_f32), cp, r2);
        cp = vfmaq_f32(vdupq_n_f32(4.166_664_6e-2_f32), cp, r2);
        cp = vfmaq_f32(vdupq_n_f32(-0.5_f32), cp, r2);
        cp = vfmaq_f32(vdupq_n_f32(1.0_f32), cp, r2);

        let swap = vtstq_u32(vreinterpretq_u32_s32(q), vdupq_n_u32(1));
        let s0 = vbslq_f32(swap, cp, sp);
        let c0 = vbslq_f32(swap, sp, cp);

        let two = vdupq_n_u32(2);
        let sin_sign = vshlq_n_u32(vandq_u32(vreinterpretq_u32_s32(q), two), 30);
        let cos_sign = vshlq_n_u32(
            vandq_u32(vreinterpretq_u32_s32(vaddq_s32(q, vdupq_n_s32(1))), two),
            30,
        );
        (
            vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(s0), sin_sign)),
            vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(c0), cos_sign)),
        )
    }

    #[inline]
    unsafe fn wrap_angle_neon(x: float32x4_t) -> float32x4_t {
        let inv_tau = vdupq_n_f32(1.0 / core::f32::consts::TAU);
        let tau_hi = vdupq_n_f32(6.283_142_f32);
        let tau_lo = vdupq_n_f32(4.321_709_3e-5_f32);
        let pi = vdupq_n_f32(core::f32::consts::PI);
        let neg_pi = vdupq_n_f32(-core::f32::consts::PI);
        let tau = vdupq_n_f32(core::f32::consts::TAU);

        let qf = vrndnq_f32(vmulq_f32(x, inv_tau));
        let mut r = vfmsq_f32(x, qf, tau_hi);
        r = vfmsq_f32(r, qf, tau_lo);
        let gt_pi = vcgtq_f32(r, pi);
        r = vbslq_f32(gt_pi, vsubq_f32(r, tau), r);
        let le_npi = vcleq_f32(r, neg_pi);
        vbslq_f32(le_npi, vaddq_f32(r, tau), r)
    }

    #[inline]
    unsafe fn fast_exp_neg_neon(x: float32x4_t) -> float32x4_t {
        let min_x = vdupq_n_f32(-45.0_f32);
        let valid = vcgeq_f32(x, min_x);
        let xc = vmaxq_f32(x, min_x);
        let kf = vrndnq_f32(vmulq_f32(xc, vdupq_n_f32(core::f32::consts::LOG2_E)));
        let k = vcvtnq_s32_f32(kf);
        let mut r = vfmsq_f32(xc, kf, vdupq_n_f32(0.693_145_75_f32));
        r = vfmsq_f32(r, kf, vdupq_n_f32(1.428_606_8e-6_f32));

        let mut p = vdupq_n_f32(1.388_888_9e-3_f32);
        p = vfmaq_f32(vdupq_n_f32(8.333_334e-3_f32), p, r);
        p = vfmaq_f32(vdupq_n_f32(4.166_666_8e-2_f32), p, r);
        p = vfmaq_f32(vdupq_n_f32(1.666_666_7e-1_f32), p, r);
        p = vfmaq_f32(vdupq_n_f32(0.5_f32), p, r);
        p = vfmaq_f32(vdupq_n_f32(1.0_f32), p, r);
        p = vfmaq_f32(vdupq_n_f32(1.0_f32), p, r);

        let pow2 = vreinterpretq_f32_s32(vshlq_n_s32(vaddq_s32(k, vdupq_n_s32(127)), 23));
        vbslq_f32(valid, vmulq_f32(p, pow2), vdupq_n_f32(0.0_f32))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn eval_particles_dilated_neon(
        px_rel: &[f32],
        py_rel: &[f32],
        cos_f32: &[f32],
        sin_f32: &[f32],
        obs_slice: &[ValidObs],
        nx: u32,
        ny: u32,
        inv_cell_m: f32,
        offsets: &[u32],
        slots: &[GridSlot],
        mp: &MatchParams,
        step_ll: &mut [f32],
        particle_row: &mut [u32],
        particle_matches: &mut [u16],
        particle_d2_sum: &mut [f32],
        extra_spill: &mut Vec<(u8, u32, u16, f32)>,
    ) -> (f32, f32) {
        let n = px_rel.len();
        assert_eq!(py_rel.len(), n);
        assert_eq!(cos_f32.len(), n);
        assert_eq!(sin_f32.len(), n);
        assert_eq!(step_ll.len(), n);
        assert_eq!(particle_row.len(), n);
        assert_eq!(particle_matches.len(), n);
        assert_eq!(particle_d2_sum.len(), n);
        assert!(offsets.len() > (nx as usize).saturating_mul(ny as usize));

        let v_inv_cell = vdupq_n_f32(inv_cell_m);
        let v_nx = vdupq_n_s32(nx as i32);
        let v_ny = vdupq_n_s32(ny as i32);
        let v_ineg1 = vdupq_n_s32(-1);
        let v_izero = vdupq_n_s32(0);
        let v_ino_row = vdupq_n_u32(NO_ROW);
        let v_zero = vdupq_n_f32(0.0_f32);
        let v_outlier_floor = vdupq_n_f32(mp.outlier_nll_floor);
        let v_max_d2 = vdupq_n_f32(mp.max_dist_sq);
        let v_huber_sq = vdupq_n_f32(mp.huber_pos_sq);
        let v_half_inv_sp2 = vdupq_n_f32(0.5 * mp.inv_sigma_pos2);
        let v_inv_sp = vdupq_n_f32(mp.inv_sigma_pos);
        let v_huber_delta = vdupq_n_f32(HUBER_DELTA_F32);
        let v_half_huber = vdupq_n_f32(HALF_HUBER_DELTA_F32);

        let mut v_min_ll = vdupq_n_f32(f32::INFINITY);
        let mut v_max_ll = vdupq_n_f32(f32::NEG_INFINITY);

        let chunks = n / 4;
        for blk in 0..chunks {
            let base = blk * 4;
            // SAFETY: `base + 4 <= n`.
            let v_px = vld1q_f32(px_rel.as_ptr().add(base));
            let v_py = vld1q_f32(py_rel.as_ptr().add(base));
            let v_c = vld1q_f32(cos_f32.as_ptr().add(base));
            let v_s = vld1q_f32(sin_f32.as_ptr().add(base));

            let mut v_ll = v_zero;
            let mut v_matches = v_izero;
            let mut v_r0 = v_ino_row;
            let mut v_c0 = v_izero;
            let mut v_d0 = v_zero;
            let mut v_r1 = v_ino_row;
            let mut v_c1 = v_izero;
            let mut v_d1 = v_zero;
            let mut extra_rows: [[(u32, u16, f32); 2]; 4] = [[(NO_ROW, 0, 0.0); 2]; 4];
            let mut extra_len = [0usize; 4];
            let mut any_spill = false;

            for obs in obs_slice {
                let v_ox = vdupq_n_f32(obs.x_m);
                let v_oy = vdupq_n_f32(obs.y_m);
                let v_wx = vfmaq_f32(vfmsq_f32(v_px, v_s, v_oy), v_c, v_ox);
                let v_wy = vfmaq_f32(vfmaq_f32(v_py, v_c, v_oy), v_s, v_ox);

                let v_cx = vcvtmq_s32_f32(vmulq_f32(v_wx, v_inv_cell));
                let v_cy = vcvtmq_s32_f32(vmulq_f32(v_wy, v_inv_cell));
                let in_bounds = vandq_u32(
                    vandq_u32(vcgtq_s32(v_cx, v_ineg1), vcltq_s32(v_cx, v_nx)),
                    vandq_u32(vcgtq_s32(v_cy, v_ineg1), vcltq_s32(v_cy, v_ny)),
                );

                let mut v_best_nll = v_outlier_floor;
                let mut v_best_row = v_ino_row;
                let mut v_best_d2 = v_max_d2;

                if vmaxvq_u32(in_bounds) != 0 {
                    let v_cid_raw = vmlaq_s32(v_cx, v_cy, v_nx);
                    let cid0 = vgetq_lane_s32(v_cid_raw, 0);
                    let all_same_cell = vminvq_u32(in_bounds) == u32::MAX
                        && vminvq_u32(vceqq_s32(v_cid_raw, vdupq_n_s32(cid0))) == u32::MAX;

                    if all_same_cell {
                        let cell_idx = cid0 as usize;
                        let start = offsets[cell_idx] as usize;
                        let end = offsets[cell_idx + 1] as usize;
                        if start < end {
                            if obs.has_caliper {
                                for slot in &slots[start..end] {
                                    let dx = vsubq_f32(v_wx, vdupq_n_f32(slot.x_rel));
                                    let dy = vsubq_f32(v_wy, vdupq_n_f32(slot.y_rel));
                                    let d2 = vfmaq_f32(vmulq_f32(dy, dy), dx, dx);
                                    let active = vcleq_f32(d2, v_max_d2);
                                    if vmaxvq_u32(active) == 0 {
                                        continue;
                                    }
                                    let nll_w = if slot.prior_caliper_m > 0.0 {
                                        huber_nll_f32(
                                            (obs.caliper_m - slot.prior_caliper_m)
                                                * mp.inv_sigma_width,
                                        )
                                    } else {
                                        0.5
                                    };
                                    let quad = vmulq_f32(d2, v_half_inv_sp2);
                                    let gt_huber = vcgtq_f32(d2, v_huber_sq);
                                    let nll_pos = if vmaxvq_u32(vandq_u32(active, gt_huber)) != 0 {
                                        let lin = vmulq_f32(
                                            v_huber_delta,
                                            vsubq_f32(
                                                vmulq_f32(vsqrtq_f32(d2), v_inv_sp),
                                                v_half_huber,
                                            ),
                                        );
                                        vbslq_f32(gt_huber, lin, quad)
                                    } else {
                                        quad
                                    };
                                    if vmaxvq_u32(vandq_u32(active, vcltq_f32(nll_pos, v_best_nll)))
                                        == 0
                                    {
                                        continue;
                                    }
                                    let nll = vaddq_f32(nll_pos, vdupq_n_f32(nll_w));
                                    let better = vandq_u32(active, vcltq_f32(nll, v_best_nll));
                                    if vmaxvq_u32(better) != 0 {
                                        v_best_nll = vbslq_f32(better, nll, v_best_nll);
                                        v_best_d2 = vbslq_f32(better, d2, v_best_d2);
                                        v_best_row = vbslq_u32(
                                            better,
                                            vdupq_n_u32(slot.row_idx),
                                            v_best_row,
                                        );
                                    }
                                }
                            } else {
                                let mut cell_d2 = v_best_d2;
                                let mut cell_row = v_best_row;
                                let mut cell_hit_mask = vdupq_n_u32(0);
                                let mut any_hit = false;
                                for slot in &slots[start..end] {
                                    let dx = vsubq_f32(v_wx, vdupq_n_f32(slot.x_rel));
                                    let dy = vsubq_f32(v_wy, vdupq_n_f32(slot.y_rel));
                                    let d2 = vfmaq_f32(vmulq_f32(dy, dy), dx, dx);
                                    let better = vcltq_f32(d2, cell_d2);
                                    if vmaxvq_u32(better) != 0 {
                                        any_hit = true;
                                        cell_hit_mask = vorrq_u32(cell_hit_mask, better);
                                        cell_d2 = vbslq_f32(better, d2, cell_d2);
                                        cell_row =
                                            vbslq_u32(better, vdupq_n_u32(slot.row_idx), cell_row);
                                    }
                                }
                                if any_hit {
                                    let quad = vmulq_f32(cell_d2, v_half_inv_sp2);
                                    let gt_huber = vcgtq_f32(cell_d2, v_huber_sq);
                                    let nll_pos =
                                        if vmaxvq_u32(vandq_u32(cell_hit_mask, gt_huber)) != 0 {
                                            let lin = vmulq_f32(
                                                v_huber_delta,
                                                vsubq_f32(
                                                    vmulq_f32(vsqrtq_f32(cell_d2), v_inv_sp),
                                                    v_half_huber,
                                                ),
                                            );
                                            vbslq_f32(gt_huber, lin, quad)
                                        } else {
                                            quad
                                        };
                                    let better =
                                        vandq_u32(cell_hit_mask, vcltq_f32(nll_pos, v_best_nll));
                                    if vmaxvq_u32(better) != 0 {
                                        v_best_nll = vbslq_f32(better, nll_pos, v_best_nll);
                                        v_best_d2 = vbslq_f32(better, cell_d2, v_best_d2);
                                        v_best_row = vbslq_u32(better, cell_row, v_best_row);
                                    }
                                }
                            }
                        }
                    } else {
                        let v_cid = vbslq_s32(in_bounds, v_cid_raw, v_ineg1);
                        let mut cid_arr = [0i32; 4];
                        vst1q_s32(cid_arr.as_mut_ptr(), v_cid);
                        let mut done = [false; 4];
                        for lane in 0..4 {
                            if cid_arr[lane] < 0 {
                                done[lane] = true;
                            }
                        }

                        for lane in 0..4 {
                            if done[lane] {
                                continue;
                            }
                            let cid = cid_arr[lane];
                            for other in lane..4 {
                                if cid_arr[other] == cid {
                                    done[other] = true;
                                }
                            }
                            let lane_mask = vceqq_s32(v_cid, vdupq_n_s32(cid));
                            let cell_idx = cid as usize;
                            let start = offsets[cell_idx] as usize;
                            let end = offsets[cell_idx + 1] as usize;
                            if start == end {
                                continue;
                            }

                            if obs.has_caliper {
                                for slot in &slots[start..end] {
                                    let dx = vsubq_f32(v_wx, vdupq_n_f32(slot.x_rel));
                                    let dy = vsubq_f32(v_wy, vdupq_n_f32(slot.y_rel));
                                    let d2 = vfmaq_f32(vmulq_f32(dy, dy), dx, dx);
                                    let active = vandq_u32(lane_mask, vcleq_f32(d2, v_max_d2));
                                    if vmaxvq_u32(active) == 0 {
                                        continue;
                                    }
                                    let nll_w = if slot.prior_caliper_m > 0.0 {
                                        huber_nll_f32(
                                            (obs.caliper_m - slot.prior_caliper_m)
                                                * mp.inv_sigma_width,
                                        )
                                    } else {
                                        0.5
                                    };
                                    let quad = vmulq_f32(d2, v_half_inv_sp2);
                                    let gt_huber = vcgtq_f32(d2, v_huber_sq);
                                    let nll_pos = if vmaxvq_u32(vandq_u32(active, gt_huber)) != 0 {
                                        let lin = vmulq_f32(
                                            v_huber_delta,
                                            vsubq_f32(
                                                vmulq_f32(vsqrtq_f32(d2), v_inv_sp),
                                                v_half_huber,
                                            ),
                                        );
                                        vbslq_f32(gt_huber, lin, quad)
                                    } else {
                                        quad
                                    };
                                    let nll = vaddq_f32(nll_pos, vdupq_n_f32(nll_w));
                                    let better = vandq_u32(active, vcltq_f32(nll, v_best_nll));
                                    if vmaxvq_u32(better) != 0 {
                                        v_best_nll = vbslq_f32(better, nll, v_best_nll);
                                        v_best_d2 = vbslq_f32(better, d2, v_best_d2);
                                        v_best_row = vbslq_u32(
                                            better,
                                            vdupq_n_u32(slot.row_idx),
                                            v_best_row,
                                        );
                                    }
                                }
                            } else {
                                let mut cell_d2 = v_best_d2;
                                let mut cell_row = v_best_row;
                                let mut cell_hit_mask = vdupq_n_u32(0);
                                let mut any_hit = false;
                                for slot in &slots[start..end] {
                                    let dx = vsubq_f32(v_wx, vdupq_n_f32(slot.x_rel));
                                    let dy = vsubq_f32(v_wy, vdupq_n_f32(slot.y_rel));
                                    let d2 = vfmaq_f32(vmulq_f32(dy, dy), dx, dx);
                                    let better = vandq_u32(lane_mask, vcltq_f32(d2, cell_d2));
                                    if vmaxvq_u32(better) != 0 {
                                        any_hit = true;
                                        cell_hit_mask = vorrq_u32(cell_hit_mask, better);
                                        cell_d2 = vbslq_f32(better, d2, cell_d2);
                                        cell_row =
                                            vbslq_u32(better, vdupq_n_u32(slot.row_idx), cell_row);
                                    }
                                }
                                if any_hit {
                                    let quad = vmulq_f32(cell_d2, v_half_inv_sp2);
                                    let gt_huber = vcgtq_f32(cell_d2, v_huber_sq);
                                    let nll_pos =
                                        if vmaxvq_u32(vandq_u32(cell_hit_mask, gt_huber)) != 0 {
                                            let lin = vmulq_f32(
                                                v_huber_delta,
                                                vsubq_f32(
                                                    vmulq_f32(vsqrtq_f32(cell_d2), v_inv_sp),
                                                    v_half_huber,
                                                ),
                                            );
                                            vbslq_f32(gt_huber, lin, quad)
                                        } else {
                                            quad
                                        };
                                    let better =
                                        vandq_u32(cell_hit_mask, vcltq_f32(nll_pos, v_best_nll));
                                    if vmaxvq_u32(better) != 0 {
                                        v_best_nll = vbslq_f32(better, nll_pos, v_best_nll);
                                        v_best_d2 = vbslq_f32(better, cell_d2, v_best_d2);
                                        v_best_row = vbslq_u32(better, cell_row, v_best_row);
                                    }
                                }
                            }
                        }
                    }
                }

                v_ll = vfmsq_f32(v_ll, vdupq_n_f32(obs.conf_weight), v_best_nll);
                let matched = vmvnq_u32(vceqq_u32(v_best_row, v_ino_row));
                if vmaxvq_u32(matched) != 0 {
                    v_matches = vsubq_s32(v_matches, vreinterpretq_s32_u32(matched));
                    let eq_r0 = vandq_u32(matched, vceqq_u32(v_best_row, v_r0));
                    let set_r0 = vandq_u32(matched, vceqq_u32(v_r0, v_ino_row));
                    let hit_r0 = vorrq_u32(eq_r0, set_r0);
                    v_r0 = vbslq_u32(set_r0, v_best_row, v_r0);
                    v_c0 = vsubq_s32(v_c0, vreinterpretq_s32_u32(hit_r0));
                    v_d0 = vaddq_f32(v_d0, vbslq_f32(hit_r0, v_best_d2, v_zero));

                    let rem1 = vbicq_u32(matched, hit_r0);
                    if vmaxvq_u32(rem1) != 0 {
                        let eq_r1 = vandq_u32(rem1, vceqq_u32(v_best_row, v_r1));
                        let set_r1 = vandq_u32(rem1, vceqq_u32(v_r1, v_ino_row));
                        let hit_r1 = vorrq_u32(eq_r1, set_r1);
                        v_r1 = vbslq_u32(set_r1, v_best_row, v_r1);
                        v_c1 = vsubq_s32(v_c1, vreinterpretq_s32_u32(hit_r1));
                        v_d1 = vaddq_f32(v_d1, vbslq_f32(hit_r1, v_best_d2, v_zero));

                        let rem2 = vbicq_u32(rem1, hit_r1);
                        if vmaxvq_u32(rem2) != 0 {
                            let mut rem2_a = [0u32; 4];
                            let mut row_a = [0u32; 4];
                            let mut d2_a = [0.0_f32; 4];
                            vst1q_u32(rem2_a.as_mut_ptr(), rem2);
                            vst1q_u32(row_a.as_mut_ptr(), v_best_row);
                            vst1q_f32(d2_a.as_mut_ptr(), v_best_d2);
                            for k in 0..4 {
                                if rem2_a[k] != 0 {
                                    record_extra_row(
                                        k as u8,
                                        row_a[k],
                                        d2_a[k],
                                        &mut extra_rows[k],
                                        &mut extra_len[k],
                                        extra_spill,
                                        &mut any_spill,
                                    );
                                }
                            }
                        }
                    }
                }
            }

            vst1q_f32(step_ll.as_mut_ptr().add(base), v_ll);
            v_min_ll = vminq_f32(v_min_ll, v_ll);
            v_max_ll = vmaxq_f32(v_max_ll, v_ll);

            let mut m_arr = [0i32; 4];
            let mut r0_a = [0u32; 4];
            let mut c0_a = [0i32; 4];
            let mut d0_a = [0.0_f32; 4];
            let mut r1_a = [0u32; 4];
            let mut c1_a = [0i32; 4];
            let mut d1_a = [0.0_f32; 4];
            vst1q_s32(m_arr.as_mut_ptr(), v_matches);
            vst1q_u32(r0_a.as_mut_ptr(), v_r0);
            vst1q_s32(c0_a.as_mut_ptr(), v_c0);
            vst1q_f32(d0_a.as_mut_ptr(), v_d0);
            vst1q_u32(r1_a.as_mut_ptr(), v_r1);
            vst1q_s32(c1_a.as_mut_ptr(), v_c1);
            vst1q_f32(d1_a.as_mut_ptr(), v_d1);
            for k in 0..4 {
                particle_matches[base + k] = m_arr[k].min(u16::MAX as i32) as u16;
                let (dom_row, dom_count, dom_d2) = resolve_dominant_row(
                    k as u8,
                    r0_a[k],
                    c0_a[k].min(u16::MAX as i32) as u16,
                    d0_a[k],
                    r1_a[k],
                    c1_a[k].min(u16::MAX as i32) as u16,
                    d1_a[k],
                    &extra_rows[k][..extra_len[k]],
                    extra_spill,
                    any_spill,
                );
                particle_row[base + k] = dom_row;
                particle_d2_sum[base + k] = if dom_count > 0 {
                    dom_d2 / (dom_count as f32)
                } else {
                    mp.max_dist_sq
                };
            }
        }

        let mut min_ll = if chunks > 0 {
            vminvq_f32(v_min_ll)
        } else {
            f32::INFINITY
        };
        let mut max_ll = if chunks > 0 {
            vmaxvq_f32(v_max_ll)
        } else {
            f32::NEG_INFINITY
        };

        let rem = chunks * 4;
        if rem < n {
            let (t_min, t_max) = eval_particles_dilated_scalar(
                &px_rel[rem..],
                &py_rel[rem..],
                &cos_f32[rem..],
                &sin_f32[rem..],
                obs_slice,
                nx,
                ny,
                inv_cell_m,
                offsets,
                slots,
                mp,
                &mut step_ll[rem..],
                &mut particle_row[rem..],
                &mut particle_matches[rem..],
                &mut particle_d2_sum[rem..],
                extra_spill,
            );
            if t_min < min_ll {
                min_ll = t_min;
            }
            if t_max > max_ll {
                max_ll = t_max;
            }
        }
        (min_ll, max_ll)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn predict_particles_neon(
        xs: &mut [f64],
        ys: &mut [f64],
        px_rel: &mut [f32],
        py_rel: &mut [f32],
        thetas_f32: &mut [f32],
        cos_f32: &mut [f32],
        sin_f32: &mut [f32],
        particles: &mut [Particle],
        ds: &[f32],
        dlat: &[f32],
        dth: &[f32],
        ox: f64,
        oy: f64,
    ) {
        let n = xs.len();
        assert_eq!(ys.len(), n);
        assert_eq!(px_rel.len(), n);
        assert_eq!(py_rel.len(), n);
        assert_eq!(thetas_f32.len(), n);
        assert_eq!(cos_f32.len(), n);
        assert_eq!(sin_f32.len(), n);
        assert_eq!(particles.len(), n);
        assert_eq!(ds.len(), n);
        assert_eq!(dlat.len(), n);
        assert_eq!(dth.len(), n);

        let v_half = vdupq_n_f32(0.5_f32);
        let v_ox = vdupq_n_f64(ox);
        let v_oy = vdupq_n_f64(oy);

        let chunks = n / 4;
        for blk in 0..chunks {
            let base = blk * 4;
            // SAFETY: `base + 4 <= n`.
            let v_th = vld1q_f32(thetas_f32.as_ptr().add(base));
            let v_ds = vld1q_f32(ds.as_ptr().add(base));
            let v_dlat = vld1q_f32(dlat.as_ptr().add(base));
            let v_dth = vld1q_f32(dth.as_ptr().add(base));

            let (v_sm, v_cm) = sincos_neon(vfmaq_f32(v_th, v_half, v_dth));
            let v_th_new = wrap_angle_neon(vaddq_f32(v_th, v_dth));
            let (v_sn, v_cn) = sincos_neon(v_th_new);

            let v_dx = vfmsq_f32(vmulq_f32(v_cm, v_ds), v_sm, v_dlat);
            let v_dy = vfmaq_f32(vmulq_f32(v_cm, v_dlat), v_sm, v_ds);

            vst1q_f32(thetas_f32.as_mut_ptr().add(base), v_th_new);
            vst1q_f32(cos_f32.as_mut_ptr().add(base), v_cn);
            vst1q_f32(sin_f32.as_mut_ptr().add(base), v_sn);

            let x_lo = vaddq_f64(
                vld1q_f64(xs.as_ptr().add(base)),
                vcvt_f64_f32(vget_low_f32(v_dx)),
            );
            let x_hi = vaddq_f64(
                vld1q_f64(xs.as_ptr().add(base + 2)),
                vcvt_f64_f32(vget_high_f32(v_dx)),
            );
            let y_lo = vaddq_f64(
                vld1q_f64(ys.as_ptr().add(base)),
                vcvt_f64_f32(vget_low_f32(v_dy)),
            );
            let y_hi = vaddq_f64(
                vld1q_f64(ys.as_ptr().add(base + 2)),
                vcvt_f64_f32(vget_high_f32(v_dy)),
            );

            vst1q_f64(xs.as_mut_ptr().add(base), x_lo);
            vst1q_f64(xs.as_mut_ptr().add(base + 2), x_hi);
            vst1q_f64(ys.as_mut_ptr().add(base), y_lo);
            vst1q_f64(ys.as_mut_ptr().add(base + 2), y_hi);

            let rx = vcombine_f32(
                vcvt_f32_f64(vsubq_f64(x_lo, v_ox)),
                vcvt_f32_f64(vsubq_f64(x_hi, v_ox)),
            );
            let ry = vcombine_f32(
                vcvt_f32_f64(vsubq_f64(y_lo, v_oy)),
                vcvt_f32_f64(vsubq_f64(y_hi, v_oy)),
            );
            vst1q_f32(px_rel.as_mut_ptr().add(base), rx);
            vst1q_f32(py_rel.as_mut_ptr().add(base), ry);

            for k in 0..4 {
                let idx = base + k;
                particles[idx].x_m = xs[idx];
                particles[idx].y_m = ys[idx];
                particles[idx].theta_rad = thetas_f32[idx] as f64;
            }
        }

        let rem = chunks * 4;
        if rem < n {
            predict_particles_scalar(
                &mut xs[rem..],
                &mut ys[rem..],
                &mut px_rel[rem..],
                &mut py_rel[rem..],
                &mut thetas_f32[rem..],
                &mut cos_f32[rem..],
                &mut sin_f32[rem..],
                &mut particles[rem..],
                &ds[rem..],
                &dlat[rem..],
                &dth[rem..],
                ox,
                oy,
            );
        }
    }

    pub(crate) unsafe fn evaluate_tempered_weights_neon(
        prev_log_w: &[f32],
        step_ll: &[f32],
        alpha: f32,
        out_w: &mut [f32],
    ) -> (f64, f32, f64) {
        let n = prev_log_w.len();
        assert_eq!(step_ll.len(), n);
        assert_eq!(out_w.len(), n);

        let v_alpha = vdupq_n_f32(alpha);
        let chunks = n / 4;
        let mut v_max = vdupq_n_f32(f32::NEG_INFINITY);
        for c in 0..chunks {
            let base = c * 4;
            // SAFETY: `base + 4 <= n`.
            let lw = vfmaq_f32(
                vld1q_f32(prev_log_w.as_ptr().add(base)),
                v_alpha,
                vld1q_f32(step_ll.as_ptr().add(base)),
            );
            v_max = vmaxq_f32(v_max, lw);
        }
        let mut max_lw = vmaxvq_f32(v_max);
        for i in (chunks * 4)..n {
            let lw = prev_log_w[i] + alpha * step_ll[i];
            if lw > max_lw {
                max_lw = lw;
            }
        }

        let v_max_lw = vdupq_n_f32(max_lw);
        let mut v_sum = vdupq_n_f32(0.0_f32);
        for c in 0..chunks {
            let base = c * 4;
            // SAFETY: `base + 4 <= n`.
            let lw = vfmaq_f32(
                vld1q_f32(prev_log_w.as_ptr().add(base)),
                v_alpha,
                vld1q_f32(step_ll.as_ptr().add(base)),
            );
            let w = fast_exp_neg_neon(vsubq_f32(lw, v_max_lw));
            vst1q_f32(out_w.as_mut_ptr().add(base), w);
            v_sum = vaddq_f32(v_sum, w);
        }
        let mut sum_w = hsum_f32_f64_neon(v_sum);
        for i in (chunks * 4)..n {
            let w = fast_exp_neg_f32(prev_log_w[i] + alpha * step_ll[i] - max_lw);
            out_w[i] = w;
            sum_w += w as f64;
        }

        if sum_w <= 0.0 || !sum_w.is_finite() {
            let inv_n = 1.0_f32 / (n as f32);
            out_w.fill(inv_n);
            return (n as f64, max_lw, 0.0);
        }

        let inv_sum = (1.0 / sum_w) as f32;
        let v_inv_sum = vdupq_n_f32(inv_sum);
        let mut v_w2 = vdupq_n_f32(0.0_f32);
        for c in 0..chunks {
            let base = c * 4;
            // SAFETY: `base + 4 <= n`.
            let wn = vmulq_f32(vld1q_f32(out_w.as_ptr().add(base)), v_inv_sum);
            vst1q_f32(out_w.as_mut_ptr().add(base), wn);
            v_w2 = vfmaq_f32(v_w2, wn, wn);
        }
        let mut sum_w2 = hsum_f32_f64_neon(v_w2);
        for w in &mut out_w[(chunks * 4)..n] {
            let wn = *w * inv_sum;
            *w = wn;
            sum_w2 += (wn as f64) * (wn as f64);
        }
        let n_eff = if sum_w2 > 0.0 { 1.0 / sum_w2 } else { n as f64 };
        (n_eff, max_lw, sum_w)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn compute_estimate_moments_neon(
        xs: &[f64],
        ys: &[f64],
        px_rel: &[f32],
        py_rel: &[f32],
        thetas_f32: &[f32],
        cos_f32: &[f32],
        sin_f32: &[f32],
        weights: &[f32],
        origin_x: f64,
        origin_y: f64,
    ) -> (f64, f64, f64, f64, f64, f64) {
        let n = weights.len();
        assert_eq!(xs.len(), n);
        assert_eq!(ys.len(), n);
        assert_eq!(px_rel.len(), n);
        assert_eq!(py_rel.len(), n);
        assert_eq!(thetas_f32.len(), n);
        assert_eq!(cos_f32.len(), n);
        assert_eq!(sin_f32.len(), n);

        let chunks = n / 4;
        let mut v_xm_pd = vdupq_n_f64(0.0);
        let mut v_ym_pd = vdupq_n_f64(0.0);
        let mut v_sm = vdupq_n_f32(0.0_f32);
        let mut v_cm = vdupq_n_f32(0.0_f32);

        for c in 0..chunks {
            let base = c * 4;
            // SAFETY: `base + 4 <= n`.
            let w = vld1q_f32(weights.as_ptr().add(base));
            let w_lo = vcvt_f64_f32(vget_low_f32(w));
            let w_hi = vcvt_f64_f32(vget_high_f32(w));
            v_xm_pd = vfmaq_f64(v_xm_pd, w_lo, vld1q_f64(xs.as_ptr().add(base)));
            v_xm_pd = vfmaq_f64(v_xm_pd, w_hi, vld1q_f64(xs.as_ptr().add(base + 2)));
            v_ym_pd = vfmaq_f64(v_ym_pd, w_lo, vld1q_f64(ys.as_ptr().add(base)));
            v_ym_pd = vfmaq_f64(v_ym_pd, w_hi, vld1q_f64(ys.as_ptr().add(base + 2)));
            v_sm = vfmaq_f32(v_sm, w, vld1q_f32(sin_f32.as_ptr().add(base)));
            v_cm = vfmaq_f32(v_cm, w, vld1q_f32(cos_f32.as_ptr().add(base)));
        }
        let mut xm = vaddvq_f64(v_xm_pd);
        let mut ym = vaddvq_f64(v_ym_pd);
        let mut sm = hsum_f32_f64_neon(v_sm);
        let mut cm = hsum_f32_f64_neon(v_cm);

        for i in (chunks * 4)..n {
            let w = weights[i] as f64;
            xm += w * xs[i];
            ym += w * ys[i];
            sm += w * sin_f32[i] as f64;
            cm += w * cos_f32[i] as f64;
        }

        let theta_mean = libm::atan2(sm, cm);
        let xm_f = (xm - origin_x) as f32;
        let ym_f = (ym - origin_y) as f32;
        let tm_f = theta_mean as f32;

        let v_xmf = vdupq_n_f32(xm_f);
        let v_ymf = vdupq_n_f32(ym_f);
        let v_tmf = vdupq_n_f32(tm_f);
        let mut v_vx = vdupq_n_f32(0.0_f32);
        let mut v_vy = vdupq_n_f32(0.0_f32);
        let mut v_vt = vdupq_n_f32(0.0_f32);

        for c in 0..chunks {
            let base = c * 4;
            // SAFETY: `base + 4 <= n`.
            let w = vld1q_f32(weights.as_ptr().add(base));
            let dx = vsubq_f32(vld1q_f32(px_rel.as_ptr().add(base)), v_xmf);
            let dy = vsubq_f32(vld1q_f32(py_rel.as_ptr().add(base)), v_ymf);
            let dth = wrap_angle_neon(vsubq_f32(vld1q_f32(thetas_f32.as_ptr().add(base)), v_tmf));
            v_vx = vfmaq_f32(v_vx, w, vmulq_f32(dx, dx));
            v_vy = vfmaq_f32(v_vy, w, vmulq_f32(dy, dy));
            v_vt = vfmaq_f32(v_vt, w, vmulq_f32(dth, dth));
        }

        let mut vx = hsum_f32_f64_neon(v_vx);
        let mut vy = hsum_f32_f64_neon(v_vy);
        let mut vt = hsum_f32_f64_neon(v_vt);
        for i in (chunks * 4)..n {
            let w = weights[i] as f64;
            let dx = (px_rel[i] - xm_f) as f64;
            let dy = (py_rel[i] - ym_f) as f64;
            let dth = wrap_angle_f32(thetas_f32[i] - tm_f) as f64;
            vx += w * dx * dx;
            vy += w * dy * dy;
            vt += w * dth * dth;
        }
        (xm, ym, theta_mean, vx, vy, vt)
    }

    pub(crate) unsafe fn best_line_slope_neon(
        s: &[f32],
        n: &[f32],
        slopes: &[f32],
        intercepts: &[f32],
        tol: f32,
    ) -> (usize, usize) {
        let len = s.len();
        assert_eq!(n.len(), len);
        assert_eq!(slopes.len(), intercepts.len());
        if slopes.is_empty() || len == 0 {
            return (0, 0);
        }
        let v_tol = vdupq_n_f32(tol);
        let chunks = len / 4;
        let rem = chunks * 4;
        let mut best_idx = 0usize;
        let mut best_cnt = 0usize;

        for t in 0..slopes.len() {
            let slope = slopes[t];
            let intercept = intercepts[t];
            let v_slope = vdupq_n_f32(slope);
            let v_int = vdupq_n_f32(intercept);
            let mut count = 0usize;
            for c in 0..chunks {
                let base = c * 4;
                // SAFETY: `base + 4 <= len`.
                let pred = vfmaq_f32(v_int, v_slope, vld1q_f32(s.as_ptr().add(base)));
                let diff = vabdq_f32(vld1q_f32(n.as_ptr().add(base)), pred);
                let mask = vcleq_f32(diff, v_tol);
                count += (vaddvq_u32(vshrq_n_u32(mask, 31))) as usize;
            }
            for i in rem..len {
                if crate::math::abs_f32(n[i] - (intercept + slope * s[i])) <= tol {
                    count += 1;
                }
            }
            if count > best_cnt {
                best_cnt = count;
                best_idx = t;
            }
        }
        (best_idx, best_cnt)
    }

    pub(crate) unsafe fn sum_w2_neon(weights: &[f32]) -> f64 {
        let len = weights.len();
        let chunks = len / 4;
        let mut acc = vdupq_n_f32(0.0_f32);
        for c in 0..chunks {
            let base = c * 4;
            // SAFETY: `base + 4 <= len`.
            let w = vld1q_f32(weights.as_ptr().add(base));
            acc = vfmaq_f32(acc, w, w);
        }
        let mut sum = hsum_f32_f64_neon(acc);
        for &w in &weights[(chunks * 4)..len] {
            let wf = w as f64;
            sum += wf * wf;
        }
        sum
    }
}

// ---------------------------------------------------------------------------
// WASM32 SIMD128 kernels (4-particle-parallel f32, 2-wide f64)
// ---------------------------------------------------------------------------

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod wasm128 {
    use alloc::vec::Vec;
    use core::arch::wasm32::*;

    use super::{eval_particles_dilated_scalar, predict_particles_scalar};
    use crate::math::{fast_exp_neg_f32, wrap_angle_f32};
    use crate::seetree::{
        huber_nll_f32, record_extra_row, resolve_dominant_row, GridSlot, MatchParams, ValidObs,
        HALF_HUBER_DELTA_F32, HUBER_DELTA_F32, NO_ROW,
    };
    use crate::types::Particle;

    #[inline(always)]
    fn hmin_f32x4(v: v128) -> f32 {
        let a = f32x4_extract_lane::<0>(v);
        let b = f32x4_extract_lane::<1>(v);
        let c = f32x4_extract_lane::<2>(v);
        let d = f32x4_extract_lane::<3>(v);
        a.min(b).min(c.min(d))
    }

    #[inline(always)]
    fn hmax_f32x4(v: v128) -> f32 {
        let a = f32x4_extract_lane::<0>(v);
        let b = f32x4_extract_lane::<1>(v);
        let c = f32x4_extract_lane::<2>(v);
        let d = f32x4_extract_lane::<3>(v);
        a.max(b).max(c.max(d))
    }

    #[inline(always)]
    fn hsum_f32x4_f64(v: v128) -> f64 {
        (f32x4_extract_lane::<0>(v) as f64 + f32x4_extract_lane::<1>(v) as f64)
            + (f32x4_extract_lane::<2>(v) as f64 + f32x4_extract_lane::<3>(v) as f64)
    }

    #[inline]
    fn sincos_wasm(x: v128) -> (v128, v128) {
        let qf = f32x4_nearest(f32x4_mul(x, f32x4_splat(core::f32::consts::FRAC_2_PI)));
        let q = i32x4_trunc_sat_f32x4(qf);
        let mut r = f32x4_sub(x, f32x4_mul(qf, f32x4_splat(1.570_785_5_f32)));
        r = f32x4_sub(r, f32x4_mul(qf, f32x4_splat(1.080_427_3e-5_f32)));
        r = f32x4_sub(r, f32x4_mul(qf, f32x4_splat(6.077_100_5e-11_f32)));

        let r2 = f32x4_mul(r, r);
        let r3 = f32x4_mul(r2, r);

        let mut sp = f32x4_splat(-1.951_529_6e-4_f32);
        sp = f32x4_add(f32x4_mul(sp, r2), f32x4_splat(8.333_025_5e-3_f32));
        sp = f32x4_add(f32x4_mul(sp, r2), f32x4_splat(-1.666_665_7e-1_f32));
        sp = f32x4_add(f32x4_mul(sp, r3), r);

        let mut cp = f32x4_splat(2.443_315_7e-5_f32);
        cp = f32x4_add(f32x4_mul(cp, r2), f32x4_splat(-1.388_731_6e-3_f32));
        cp = f32x4_add(f32x4_mul(cp, r2), f32x4_splat(4.166_664_6e-2_f32));
        cp = f32x4_add(f32x4_mul(cp, r2), f32x4_splat(-0.5_f32));
        cp = f32x4_add(f32x4_mul(cp, r2), f32x4_splat(1.0_f32));

        let swap = i32x4_ne(v128_and(q, i32x4_splat(1)), i32x4_splat(0));
        let s0 = v128_bitselect(cp, sp, swap);
        let c0 = v128_bitselect(sp, cp, swap);

        let two = i32x4_splat(2);
        let sin_sign = i32x4_shl(v128_and(q, two), 30);
        let cos_sign = i32x4_shl(v128_and(i32x4_add(q, i32x4_splat(1)), two), 30);
        (v128_xor(s0, sin_sign), v128_xor(c0, cos_sign))
    }

    #[inline]
    fn wrap_angle_wasm(x: v128) -> v128 {
        let qf = f32x4_nearest(f32x4_mul(x, f32x4_splat(1.0 / core::f32::consts::TAU)));
        let mut r = f32x4_sub(x, f32x4_mul(qf, f32x4_splat(6.283_142_f32)));
        r = f32x4_sub(r, f32x4_mul(qf, f32x4_splat(4.321_709_3e-5_f32)));
        let tau = f32x4_splat(core::f32::consts::TAU);
        let gt_pi = f32x4_gt(r, f32x4_splat(core::f32::consts::PI));
        r = v128_bitselect(f32x4_sub(r, tau), r, gt_pi);
        let le_npi = f32x4_le(r, f32x4_splat(-core::f32::consts::PI));
        v128_bitselect(f32x4_add(r, tau), r, le_npi)
    }

    #[inline]
    fn fast_exp_neg_wasm(x: v128) -> v128 {
        let min_x = f32x4_splat(-45.0_f32);
        let valid = f32x4_ge(x, min_x);
        let xc = f32x4_max(x, min_x);
        let kf = f32x4_nearest(f32x4_mul(xc, f32x4_splat(core::f32::consts::LOG2_E)));
        let k = i32x4_trunc_sat_f32x4(kf);
        let mut r = f32x4_sub(xc, f32x4_mul(kf, f32x4_splat(0.693_145_75_f32)));
        r = f32x4_sub(r, f32x4_mul(kf, f32x4_splat(1.428_606_8e-6_f32)));

        let mut p = f32x4_splat(1.388_888_9e-3_f32);
        p = f32x4_add(f32x4_mul(p, r), f32x4_splat(8.333_334e-3_f32));
        p = f32x4_add(f32x4_mul(p, r), f32x4_splat(4.166_666_8e-2_f32));
        p = f32x4_add(f32x4_mul(p, r), f32x4_splat(1.666_666_7e-1_f32));
        p = f32x4_add(f32x4_mul(p, r), f32x4_splat(0.5_f32));
        p = f32x4_add(f32x4_mul(p, r), f32x4_splat(1.0_f32));
        p = f32x4_add(f32x4_mul(p, r), f32x4_splat(1.0_f32));

        let pow2 = i32x4_shl(i32x4_add(k, i32x4_splat(127)), 23);
        v128_and(f32x4_mul(p, pow2), valid)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn eval_particles_dilated_wasm(
        px_rel: &[f32],
        py_rel: &[f32],
        cos_f32: &[f32],
        sin_f32: &[f32],
        obs_slice: &[ValidObs],
        nx: u32,
        ny: u32,
        inv_cell_m: f32,
        offsets: &[u32],
        slots: &[GridSlot],
        mp: &MatchParams,
        step_ll: &mut [f32],
        particle_row: &mut [u32],
        particle_matches: &mut [u16],
        particle_d2_sum: &mut [f32],
        extra_spill: &mut Vec<(u8, u32, u16, f32)>,
    ) -> (f32, f32) {
        let n = px_rel.len();
        assert_eq!(py_rel.len(), n);
        assert_eq!(cos_f32.len(), n);
        assert_eq!(sin_f32.len(), n);
        assert_eq!(step_ll.len(), n);
        assert_eq!(particle_row.len(), n);
        assert_eq!(particle_matches.len(), n);
        assert_eq!(particle_d2_sum.len(), n);
        assert!(offsets.len() > (nx as usize).saturating_mul(ny as usize));

        let v_inv_cell = f32x4_splat(inv_cell_m);
        let v_nx = i32x4_splat(nx as i32);
        let v_ny = i32x4_splat(ny as i32);
        let v_ineg1 = i32x4_splat(-1);
        let v_izero = i32x4_splat(0);
        let v_ino_row = i32x4_splat(NO_ROW as i32);
        let v_zero = f32x4_splat(0.0_f32);
        let v_outlier_floor = f32x4_splat(mp.outlier_nll_floor);
        let v_max_d2 = f32x4_splat(mp.max_dist_sq);
        let v_huber_sq = f32x4_splat(mp.huber_pos_sq);
        let v_half_inv_sp2 = f32x4_splat(0.5 * mp.inv_sigma_pos2);
        let v_inv_sp = f32x4_splat(mp.inv_sigma_pos);
        let v_huber_delta = f32x4_splat(HUBER_DELTA_F32);
        let v_half_huber = f32x4_splat(HALF_HUBER_DELTA_F32);

        let mut v_min_ll = f32x4_splat(f32::INFINITY);
        let mut v_max_ll = f32x4_splat(f32::NEG_INFINITY);

        let chunks = n / 4;
        for blk in 0..chunks {
            let base = blk * 4;
            // SAFETY: `base + 4 <= n`.
            let v_px = v128_load(px_rel.as_ptr().add(base).cast());
            let v_py = v128_load(py_rel.as_ptr().add(base).cast());
            let v_c = v128_load(cos_f32.as_ptr().add(base).cast());
            let v_s = v128_load(sin_f32.as_ptr().add(base).cast());

            let mut v_ll = v_zero;
            let mut v_matches = v_izero;
            let mut v_r0 = v_ino_row;
            let mut v_c0 = v_izero;
            let mut v_d0 = v_zero;
            let mut v_r1 = v_ino_row;
            let mut v_c1 = v_izero;
            let mut v_d1 = v_zero;
            let mut extra_rows: [[(u32, u16, f32); 2]; 4] = [[(NO_ROW, 0, 0.0); 2]; 4];
            let mut extra_len = [0usize; 4];
            let mut any_spill = false;

            for obs in obs_slice {
                let v_ox = f32x4_splat(obs.x_m);
                let v_oy = f32x4_splat(obs.y_m);
                let v_wx = f32x4_add(v_px, f32x4_sub(f32x4_mul(v_c, v_ox), f32x4_mul(v_s, v_oy)));
                let v_wy = f32x4_add(v_py, f32x4_add(f32x4_mul(v_s, v_ox), f32x4_mul(v_c, v_oy)));

                let v_cx = i32x4_trunc_sat_f32x4(f32x4_floor(f32x4_mul(v_wx, v_inv_cell)));
                let v_cy = i32x4_trunc_sat_f32x4(f32x4_floor(f32x4_mul(v_wy, v_inv_cell)));
                let in_bounds = v128_and(
                    v128_and(i32x4_gt(v_cx, v_ineg1), i32x4_lt(v_cx, v_nx)),
                    v128_and(i32x4_gt(v_cy, v_ineg1), i32x4_lt(v_cy, v_ny)),
                );
                let valid_bits = i32x4_bitmask(in_bounds) as u32;

                let mut v_best_nll = v_outlier_floor;
                let mut v_best_row = v_ino_row;
                let mut v_best_d2 = v_max_d2;

                if valid_bits != 0 {
                    let v_cid_raw = i32x4_add(i32x4_mul(v_cy, v_nx), v_cx);
                    let cid0 = i32x4_extract_lane::<0>(v_cid_raw);
                    let all_same_cell = valid_bits == 0xF
                        && i32x4_bitmask(i32x4_eq(v_cid_raw, i32x4_splat(cid0))) == 0xF;

                    if all_same_cell {
                        let cell_idx = cid0 as usize;
                        let start = offsets[cell_idx] as usize;
                        let end = offsets[cell_idx + 1] as usize;
                        if start < end {
                            if obs.has_caliper {
                                for slot in &slots[start..end] {
                                    let dx = f32x4_sub(v_wx, f32x4_splat(slot.x_rel));
                                    let dy = f32x4_sub(v_wy, f32x4_splat(slot.y_rel));
                                    let d2 = f32x4_add(f32x4_mul(dx, dx), f32x4_mul(dy, dy));
                                    let active = f32x4_le(d2, v_max_d2);
                                    if !v128_any_true(active) {
                                        continue;
                                    }
                                    let nll_w = if slot.prior_caliper_m > 0.0 {
                                        huber_nll_f32(
                                            (obs.caliper_m - slot.prior_caliper_m)
                                                * mp.inv_sigma_width,
                                        )
                                    } else {
                                        0.5
                                    };
                                    let quad = f32x4_mul(d2, v_half_inv_sp2);
                                    let gt_huber = f32x4_gt(d2, v_huber_sq);
                                    let nll_pos = if v128_any_true(v128_and(active, gt_huber)) {
                                        let lin = f32x4_mul(
                                            v_huber_delta,
                                            f32x4_sub(
                                                f32x4_mul(f32x4_sqrt(d2), v_inv_sp),
                                                v_half_huber,
                                            ),
                                        );
                                        v128_bitselect(lin, quad, gt_huber)
                                    } else {
                                        quad
                                    };
                                    if !v128_any_true(v128_and(
                                        active,
                                        f32x4_lt(nll_pos, v_best_nll),
                                    )) {
                                        continue;
                                    }
                                    let nll = f32x4_add(nll_pos, f32x4_splat(nll_w));
                                    let better = v128_and(active, f32x4_lt(nll, v_best_nll));
                                    if v128_any_true(better) {
                                        v_best_nll = v128_bitselect(nll, v_best_nll, better);
                                        v_best_d2 = v128_bitselect(d2, v_best_d2, better);
                                        v_best_row = v128_bitselect(
                                            i32x4_splat(slot.row_idx as i32),
                                            v_best_row,
                                            better,
                                        );
                                    }
                                }
                            } else {
                                let mut cell_d2 = v_best_d2;
                                let mut cell_row = v_best_row;
                                let mut cell_hit_mask = v_izero;
                                let mut any_hit = false;
                                for slot in &slots[start..end] {
                                    let dx = f32x4_sub(v_wx, f32x4_splat(slot.x_rel));
                                    let dy = f32x4_sub(v_wy, f32x4_splat(slot.y_rel));
                                    let d2 = f32x4_add(f32x4_mul(dx, dx), f32x4_mul(dy, dy));
                                    let better = f32x4_lt(d2, cell_d2);
                                    if v128_any_true(better) {
                                        any_hit = true;
                                        cell_hit_mask = v128_or(cell_hit_mask, better);
                                        cell_d2 = v128_bitselect(d2, cell_d2, better);
                                        cell_row = v128_bitselect(
                                            i32x4_splat(slot.row_idx as i32),
                                            cell_row,
                                            better,
                                        );
                                    }
                                }
                                if any_hit {
                                    let quad = f32x4_mul(cell_d2, v_half_inv_sp2);
                                    let gt_huber = f32x4_gt(cell_d2, v_huber_sq);
                                    let nll_pos =
                                        if v128_any_true(v128_and(cell_hit_mask, gt_huber)) {
                                            let lin = f32x4_mul(
                                                v_huber_delta,
                                                f32x4_sub(
                                                    f32x4_mul(f32x4_sqrt(cell_d2), v_inv_sp),
                                                    v_half_huber,
                                                ),
                                            );
                                            v128_bitselect(lin, quad, gt_huber)
                                        } else {
                                            quad
                                        };
                                    let better =
                                        v128_and(cell_hit_mask, f32x4_lt(nll_pos, v_best_nll));
                                    if v128_any_true(better) {
                                        v_best_nll = v128_bitselect(nll_pos, v_best_nll, better);
                                        v_best_d2 = v128_bitselect(cell_d2, v_best_d2, better);
                                        v_best_row = v128_bitselect(cell_row, v_best_row, better);
                                    }
                                }
                            }
                        }
                    } else {
                        let v_cid = v128_bitselect(v_cid_raw, v_ineg1, in_bounds);
                        let mut cid_arr = [0i32; 4];
                        v128_store(cid_arr.as_mut_ptr().cast(), v_cid);
                        let mut done_mask = (!valid_bits) & 0xF;

                        while done_mask != 0xF {
                            let first = (!done_mask).trailing_zeros() as usize;
                            let cid = cid_arr[first];
                            let lane_mask = i32x4_eq(v_cid, i32x4_splat(cid));
                            done_mask |= i32x4_bitmask(lane_mask) as u32;

                            let cell_idx = cid as usize;
                            let start = offsets[cell_idx] as usize;
                            let end = offsets[cell_idx + 1] as usize;
                            if start == end {
                                continue;
                            }

                            if obs.has_caliper {
                                for slot in &slots[start..end] {
                                    let dx = f32x4_sub(v_wx, f32x4_splat(slot.x_rel));
                                    let dy = f32x4_sub(v_wy, f32x4_splat(slot.y_rel));
                                    let d2 = f32x4_add(f32x4_mul(dx, dx), f32x4_mul(dy, dy));
                                    let active = v128_and(lane_mask, f32x4_le(d2, v_max_d2));
                                    if !v128_any_true(active) {
                                        continue;
                                    }
                                    let nll_w = if slot.prior_caliper_m > 0.0 {
                                        huber_nll_f32(
                                            (obs.caliper_m - slot.prior_caliper_m)
                                                * mp.inv_sigma_width,
                                        )
                                    } else {
                                        0.5
                                    };
                                    let quad = f32x4_mul(d2, v_half_inv_sp2);
                                    let gt_huber = f32x4_gt(d2, v_huber_sq);
                                    let nll_pos = if v128_any_true(v128_and(active, gt_huber)) {
                                        let lin = f32x4_mul(
                                            v_huber_delta,
                                            f32x4_sub(
                                                f32x4_mul(f32x4_sqrt(d2), v_inv_sp),
                                                v_half_huber,
                                            ),
                                        );
                                        v128_bitselect(lin, quad, gt_huber)
                                    } else {
                                        quad
                                    };
                                    let nll = f32x4_add(nll_pos, f32x4_splat(nll_w));
                                    let better = v128_and(active, f32x4_lt(nll, v_best_nll));
                                    if v128_any_true(better) {
                                        v_best_nll = v128_bitselect(nll, v_best_nll, better);
                                        v_best_d2 = v128_bitselect(d2, v_best_d2, better);
                                        v_best_row = v128_bitselect(
                                            i32x4_splat(slot.row_idx as i32),
                                            v_best_row,
                                            better,
                                        );
                                    }
                                }
                            } else {
                                let mut cell_d2 = v_best_d2;
                                let mut cell_row = v_best_row;
                                let mut cell_hit_mask = v_izero;
                                let mut any_hit = false;
                                for slot in &slots[start..end] {
                                    let dx = f32x4_sub(v_wx, f32x4_splat(slot.x_rel));
                                    let dy = f32x4_sub(v_wy, f32x4_splat(slot.y_rel));
                                    let d2 = f32x4_add(f32x4_mul(dx, dx), f32x4_mul(dy, dy));
                                    let better = v128_and(lane_mask, f32x4_lt(d2, cell_d2));
                                    if v128_any_true(better) {
                                        any_hit = true;
                                        cell_hit_mask = v128_or(cell_hit_mask, better);
                                        cell_d2 = v128_bitselect(d2, cell_d2, better);
                                        cell_row = v128_bitselect(
                                            i32x4_splat(slot.row_idx as i32),
                                            cell_row,
                                            better,
                                        );
                                    }
                                }
                                if any_hit {
                                    let quad = f32x4_mul(cell_d2, v_half_inv_sp2);
                                    let gt_huber = f32x4_gt(cell_d2, v_huber_sq);
                                    let nll_pos =
                                        if v128_any_true(v128_and(cell_hit_mask, gt_huber)) {
                                            let lin = f32x4_mul(
                                                v_huber_delta,
                                                f32x4_sub(
                                                    f32x4_mul(f32x4_sqrt(cell_d2), v_inv_sp),
                                                    v_half_huber,
                                                ),
                                            );
                                            v128_bitselect(lin, quad, gt_huber)
                                        } else {
                                            quad
                                        };
                                    let better =
                                        v128_and(cell_hit_mask, f32x4_lt(nll_pos, v_best_nll));
                                    if v128_any_true(better) {
                                        v_best_nll = v128_bitselect(nll_pos, v_best_nll, better);
                                        v_best_d2 = v128_bitselect(cell_d2, v_best_d2, better);
                                        v_best_row = v128_bitselect(cell_row, v_best_row, better);
                                    }
                                }
                            }
                        }
                    }
                }

                v_ll = f32x4_sub(v_ll, f32x4_mul(f32x4_splat(obs.conf_weight), v_best_nll));
                let matched = v128_not(i32x4_eq(v_best_row, v_ino_row));
                if v128_any_true(matched) {
                    v_matches = i32x4_sub(v_matches, matched);
                    let eq_r0 = v128_and(matched, i32x4_eq(v_best_row, v_r0));
                    let set_r0 = v128_and(matched, i32x4_eq(v_r0, v_ino_row));
                    let hit_r0 = v128_or(eq_r0, set_r0);
                    v_r0 = v128_bitselect(v_best_row, v_r0, set_r0);
                    v_c0 = i32x4_sub(v_c0, hit_r0);
                    v_d0 = f32x4_add(v_d0, v128_and(hit_r0, v_best_d2));

                    let rem1 = v128_andnot(matched, hit_r0);
                    if v128_any_true(rem1) {
                        let eq_r1 = v128_and(rem1, i32x4_eq(v_best_row, v_r1));
                        let set_r1 = v128_and(rem1, i32x4_eq(v_r1, v_ino_row));
                        let hit_r1 = v128_or(eq_r1, set_r1);
                        v_r1 = v128_bitselect(v_best_row, v_r1, set_r1);
                        v_c1 = i32x4_sub(v_c1, hit_r1);
                        v_d1 = f32x4_add(v_d1, v128_and(hit_r1, v_best_d2));

                        let rem2 = v128_andnot(rem1, hit_r1);
                        let mut rem2_bits = i32x4_bitmask(rem2) as u32;
                        if rem2_bits != 0 {
                            let mut row_a = [0u32; 4];
                            let mut d2_a = [0.0_f32; 4];
                            v128_store(row_a.as_mut_ptr().cast(), v_best_row);
                            v128_store(d2_a.as_mut_ptr().cast(), v_best_d2);
                            while rem2_bits != 0 {
                                let k = rem2_bits.trailing_zeros() as usize;
                                rem2_bits &= rem2_bits - 1;
                                record_extra_row(
                                    k as u8,
                                    row_a[k],
                                    d2_a[k],
                                    &mut extra_rows[k],
                                    &mut extra_len[k],
                                    extra_spill,
                                    &mut any_spill,
                                );
                            }
                        }
                    }
                }
            }

            v128_store(step_ll.as_mut_ptr().add(base).cast(), v_ll);
            v_min_ll = f32x4_min(v_min_ll, v_ll);
            v_max_ll = f32x4_max(v_max_ll, v_ll);

            let mut m_arr = [0i32; 4];
            let mut r0_a = [0u32; 4];
            let mut c0_a = [0i32; 4];
            let mut d0_a = [0.0_f32; 4];
            let mut r1_a = [0u32; 4];
            let mut c1_a = [0i32; 4];
            let mut d1_a = [0.0_f32; 4];
            v128_store(m_arr.as_mut_ptr().cast(), v_matches);
            v128_store(r0_a.as_mut_ptr().cast(), v_r0);
            v128_store(c0_a.as_mut_ptr().cast(), v_c0);
            v128_store(d0_a.as_mut_ptr().cast(), v_d0);
            v128_store(r1_a.as_mut_ptr().cast(), v_r1);
            v128_store(c1_a.as_mut_ptr().cast(), v_c1);
            v128_store(d1_a.as_mut_ptr().cast(), v_d1);
            for k in 0..4 {
                particle_matches[base + k] = m_arr[k].min(u16::MAX as i32) as u16;
                let (dom_row, dom_count, dom_d2) = resolve_dominant_row(
                    k as u8,
                    r0_a[k],
                    c0_a[k].min(u16::MAX as i32) as u16,
                    d0_a[k],
                    r1_a[k],
                    c1_a[k].min(u16::MAX as i32) as u16,
                    d1_a[k],
                    &extra_rows[k][..extra_len[k]],
                    extra_spill,
                    any_spill,
                );
                particle_row[base + k] = dom_row;
                particle_d2_sum[base + k] = if dom_count > 0 {
                    dom_d2 / (dom_count as f32)
                } else {
                    mp.max_dist_sq
                };
            }
        }

        let mut min_ll = if chunks > 0 {
            hmin_f32x4(v_min_ll)
        } else {
            f32::INFINITY
        };
        let mut max_ll = if chunks > 0 {
            hmax_f32x4(v_max_ll)
        } else {
            f32::NEG_INFINITY
        };

        let rem = chunks * 4;
        if rem < n {
            let (t_min, t_max) = eval_particles_dilated_scalar(
                &px_rel[rem..],
                &py_rel[rem..],
                &cos_f32[rem..],
                &sin_f32[rem..],
                obs_slice,
                nx,
                ny,
                inv_cell_m,
                offsets,
                slots,
                mp,
                &mut step_ll[rem..],
                &mut particle_row[rem..],
                &mut particle_matches[rem..],
                &mut particle_d2_sum[rem..],
                extra_spill,
            );
            if t_min < min_ll {
                min_ll = t_min;
            }
            if t_max > max_ll {
                max_ll = t_max;
            }
        }
        (min_ll, max_ll)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn predict_particles_wasm(
        xs: &mut [f64],
        ys: &mut [f64],
        px_rel: &mut [f32],
        py_rel: &mut [f32],
        thetas_f32: &mut [f32],
        cos_f32: &mut [f32],
        sin_f32: &mut [f32],
        particles: &mut [Particle],
        ds: &[f32],
        dlat: &[f32],
        dth: &[f32],
        ox: f64,
        oy: f64,
    ) {
        let n = xs.len();
        assert_eq!(ys.len(), n);
        assert_eq!(px_rel.len(), n);
        assert_eq!(py_rel.len(), n);
        assert_eq!(thetas_f32.len(), n);
        assert_eq!(cos_f32.len(), n);
        assert_eq!(sin_f32.len(), n);
        assert_eq!(particles.len(), n);
        assert_eq!(ds.len(), n);
        assert_eq!(dlat.len(), n);
        assert_eq!(dth.len(), n);

        let v_half = f32x4_splat(0.5_f32);
        let chunks = n / 4;
        for blk in 0..chunks {
            let base = blk * 4;
            // SAFETY: `base + 4 <= n`.
            let v_th = v128_load(thetas_f32.as_ptr().add(base).cast());
            let v_ds = v128_load(ds.as_ptr().add(base).cast());
            let v_dlat = v128_load(dlat.as_ptr().add(base).cast());
            let v_dth = v128_load(dth.as_ptr().add(base).cast());

            let (v_sm, v_cm) = sincos_wasm(f32x4_add(v_th, f32x4_mul(v_half, v_dth)));
            let v_th_new = wrap_angle_wasm(f32x4_add(v_th, v_dth));
            let (v_sn, v_cn) = sincos_wasm(v_th_new);

            let v_dx = f32x4_sub(f32x4_mul(v_cm, v_ds), f32x4_mul(v_sm, v_dlat));
            let v_dy = f32x4_add(f32x4_mul(v_sm, v_ds), f32x4_mul(v_cm, v_dlat));

            v128_store(thetas_f32.as_mut_ptr().add(base).cast(), v_th_new);
            v128_store(cos_f32.as_mut_ptr().add(base).cast(), v_cn);
            v128_store(sin_f32.as_mut_ptr().add(base).cast(), v_sn);

            let mut dx_arr = [0.0_f32; 4];
            let mut dy_arr = [0.0_f32; 4];
            v128_store(dx_arr.as_mut_ptr().cast(), v_dx);
            v128_store(dy_arr.as_mut_ptr().cast(), v_dy);
            for k in 0..4 {
                let idx = base + k;
                let x = xs[idx] + dx_arr[k] as f64;
                let y = ys[idx] + dy_arr[k] as f64;
                xs[idx] = x;
                ys[idx] = y;
                px_rel[idx] = (x - ox) as f32;
                py_rel[idx] = (y - oy) as f32;
                particles[idx].x_m = x;
                particles[idx].y_m = y;
                particles[idx].theta_rad = thetas_f32[idx] as f64;
            }
        }
        let rem = chunks * 4;
        if rem < n {
            predict_particles_scalar(
                &mut xs[rem..],
                &mut ys[rem..],
                &mut px_rel[rem..],
                &mut py_rel[rem..],
                &mut thetas_f32[rem..],
                &mut cos_f32[rem..],
                &mut sin_f32[rem..],
                &mut particles[rem..],
                &ds[rem..],
                &dlat[rem..],
                &dth[rem..],
                ox,
                oy,
            );
        }
    }

    pub(crate) unsafe fn evaluate_tempered_weights_wasm(
        prev_log_w: &[f32],
        step_ll: &[f32],
        alpha: f32,
        out_w: &mut [f32],
    ) -> (f64, f32, f64) {
        let n = prev_log_w.len();
        assert_eq!(step_ll.len(), n);
        assert_eq!(out_w.len(), n);

        let v_alpha = f32x4_splat(alpha);
        let chunks = n / 4;
        let mut v_max = f32x4_splat(f32::NEG_INFINITY);
        for c in 0..chunks {
            let base = c * 4;
            // SAFETY: `base + 4 <= n`.
            let lw = f32x4_add(
                v128_load(prev_log_w.as_ptr().add(base).cast()),
                f32x4_mul(v_alpha, v128_load(step_ll.as_ptr().add(base).cast())),
            );
            v_max = f32x4_max(v_max, lw);
        }
        let mut max_lw = hmax_f32x4(v_max);
        for i in (chunks * 4)..n {
            let lw = prev_log_w[i] + alpha * step_ll[i];
            if lw > max_lw {
                max_lw = lw;
            }
        }

        let v_max_lw = f32x4_splat(max_lw);
        let mut v_sum = f32x4_splat(0.0_f32);
        for c in 0..chunks {
            let base = c * 4;
            // SAFETY: `base + 4 <= n`.
            let lw = f32x4_add(
                v128_load(prev_log_w.as_ptr().add(base).cast()),
                f32x4_mul(v_alpha, v128_load(step_ll.as_ptr().add(base).cast())),
            );
            let w = fast_exp_neg_wasm(f32x4_sub(lw, v_max_lw));
            v128_store(out_w.as_mut_ptr().add(base).cast(), w);
            v_sum = f32x4_add(v_sum, w);
        }
        let mut sum_w = hsum_f32x4_f64(v_sum);
        for i in (chunks * 4)..n {
            let w = fast_exp_neg_f32(prev_log_w[i] + alpha * step_ll[i] - max_lw);
            out_w[i] = w;
            sum_w += w as f64;
        }
        if sum_w <= 0.0 || !sum_w.is_finite() {
            let inv_n = 1.0_f32 / (n as f32);
            out_w.fill(inv_n);
            return (n as f64, max_lw, 0.0);
        }
        let inv_sum = (1.0 / sum_w) as f32;
        let v_inv_sum = f32x4_splat(inv_sum);
        let mut v_w2 = f32x4_splat(0.0_f32);
        for c in 0..chunks {
            let base = c * 4;
            // SAFETY: `base + 4 <= n`.
            let wn = f32x4_mul(v128_load(out_w.as_ptr().add(base).cast()), v_inv_sum);
            v128_store(out_w.as_mut_ptr().add(base).cast(), wn);
            v_w2 = f32x4_add(v_w2, f32x4_mul(wn, wn));
        }
        let mut sum_w2 = hsum_f32x4_f64(v_w2);
        for w in &mut out_w[(chunks * 4)..n] {
            let wn = *w * inv_sum;
            *w = wn;
            sum_w2 += (wn as f64) * (wn as f64);
        }
        let n_eff = if sum_w2 > 0.0 { 1.0 / sum_w2 } else { n as f64 };
        (n_eff, max_lw, sum_w)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn compute_estimate_moments_wasm(
        xs: &[f64],
        ys: &[f64],
        px_rel: &[f32],
        py_rel: &[f32],
        thetas_f32: &[f32],
        cos_f32: &[f32],
        sin_f32: &[f32],
        weights: &[f32],
        origin_x: f64,
        origin_y: f64,
    ) -> (f64, f64, f64, f64, f64, f64) {
        let n = weights.len();
        assert_eq!(xs.len(), n);
        assert_eq!(ys.len(), n);
        assert_eq!(px_rel.len(), n);
        assert_eq!(py_rel.len(), n);
        assert_eq!(thetas_f32.len(), n);
        assert_eq!(cos_f32.len(), n);
        assert_eq!(sin_f32.len(), n);

        let chunks = n / 4;
        let mut xm = 0.0_f64;
        let mut ym = 0.0_f64;
        let mut v_sm = f32x4_splat(0.0_f32);
        let mut v_cm = f32x4_splat(0.0_f32);
        for c in 0..chunks {
            let base = c * 4;
            // SAFETY: `base + 4 <= n`.
            let w = v128_load(weights.as_ptr().add(base).cast());
            v_sm = f32x4_add(
                v_sm,
                f32x4_mul(w, v128_load(sin_f32.as_ptr().add(base).cast())),
            );
            v_cm = f32x4_add(
                v_cm,
                f32x4_mul(w, v128_load(cos_f32.as_ptr().add(base).cast())),
            );
            for k in 0..4 {
                let wk = weights[base + k] as f64;
                xm += wk * xs[base + k];
                ym += wk * ys[base + k];
            }
        }
        let mut sm = hsum_f32x4_f64(v_sm);
        let mut cm = hsum_f32x4_f64(v_cm);
        for i in (chunks * 4)..n {
            let w = weights[i] as f64;
            xm += w * xs[i];
            ym += w * ys[i];
            sm += w * sin_f32[i] as f64;
            cm += w * cos_f32[i] as f64;
        }
        let theta_mean = libm::atan2(sm, cm);
        let xm_f = (xm - origin_x) as f32;
        let ym_f = (ym - origin_y) as f32;
        let tm_f = theta_mean as f32;

        let v_xmf = f32x4_splat(xm_f);
        let v_ymf = f32x4_splat(ym_f);
        let v_tmf = f32x4_splat(tm_f);
        let mut v_vx = f32x4_splat(0.0_f32);
        let mut v_vy = f32x4_splat(0.0_f32);
        let mut v_vt = f32x4_splat(0.0_f32);
        for c in 0..chunks {
            let base = c * 4;
            // SAFETY: `base + 4 <= n`.
            let w = v128_load(weights.as_ptr().add(base).cast());
            let dx = f32x4_sub(v128_load(px_rel.as_ptr().add(base).cast()), v_xmf);
            let dy = f32x4_sub(v128_load(py_rel.as_ptr().add(base).cast()), v_ymf);
            let dth = wrap_angle_wasm(f32x4_sub(
                v128_load(thetas_f32.as_ptr().add(base).cast()),
                v_tmf,
            ));
            v_vx = f32x4_add(v_vx, f32x4_mul(w, f32x4_mul(dx, dx)));
            v_vy = f32x4_add(v_vy, f32x4_mul(w, f32x4_mul(dy, dy)));
            v_vt = f32x4_add(v_vt, f32x4_mul(w, f32x4_mul(dth, dth)));
        }
        let mut vx = hsum_f32x4_f64(v_vx);
        let mut vy = hsum_f32x4_f64(v_vy);
        let mut vt = hsum_f32x4_f64(v_vt);
        for i in (chunks * 4)..n {
            let w = weights[i] as f64;
            let dx = (px_rel[i] - xm_f) as f64;
            let dy = (py_rel[i] - ym_f) as f64;
            let dth = wrap_angle_f32(thetas_f32[i] - tm_f) as f64;
            vx += w * dx * dx;
            vy += w * dy * dy;
            vt += w * dth * dth;
        }
        (xm, ym, theta_mean, vx, vy, vt)
    }

    pub(crate) unsafe fn best_line_slope_wasm(
        s: &[f32],
        n: &[f32],
        slopes: &[f32],
        intercepts: &[f32],
        tol: f32,
    ) -> (usize, usize) {
        let len = s.len();
        assert_eq!(n.len(), len);
        assert_eq!(slopes.len(), intercepts.len());
        if slopes.is_empty() || len == 0 {
            return (0, 0);
        }
        let v_tol = f32x4_splat(tol);
        let chunks = len / 4;
        let rem = chunks * 4;
        let mut best_idx = 0usize;
        let mut best_cnt = 0usize;

        for t in 0..slopes.len() {
            let slope = slopes[t];
            let intercept = intercepts[t];
            let v_slope = f32x4_splat(slope);
            let v_int = f32x4_splat(intercept);
            let mut count = 0usize;
            for c in 0..chunks {
                let base = c * 4;
                // SAFETY: `base + 4 <= len`.
                let pred = f32x4_add(
                    f32x4_mul(v_slope, v128_load(s.as_ptr().add(base).cast())),
                    v_int,
                );
                let diff = f32x4_abs(f32x4_sub(v128_load(n.as_ptr().add(base).cast()), pred));
                let mask = i32x4_bitmask(f32x4_le(diff, v_tol)) as u32;
                count += mask.count_ones() as usize;
            }
            for i in rem..len {
                if crate::math::abs_f32(n[i] - (intercept + slope * s[i])) <= tol {
                    count += 1;
                }
            }
            if count > best_cnt {
                best_cnt = count;
                best_idx = t;
            }
        }
        (best_idx, best_cnt)
    }

    pub(crate) unsafe fn sum_w2_wasm(weights: &[f32]) -> f64 {
        let len = weights.len();
        let chunks = len / 4;
        let mut acc = f32x4_splat(0.0_f32);
        for c in 0..chunks {
            let base = c * 4;
            // SAFETY: `base + 4 <= len`.
            let w = v128_load(weights.as_ptr().add(base).cast());
            acc = f32x4_add(acc, f32x4_mul(w, w));
        }
        let mut sum = hsum_f32x4_f64(acc);
        for &w in &weights[(chunks * 4)..len] {
            let wf = w as f64;
            sum += wf * wf;
        }
        sum
    }
}

// ---------------------------------------------------------------------------
// Dispatched safe crate-internal entry points
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_particles_dilated(
    px_rel: &[f32],
    py_rel: &[f32],
    cos_f32: &[f32],
    sin_f32: &[f32],
    obs_slice: &[ValidObs],
    nx: u32,
    ny: u32,
    inv_cell_m: f32,
    offsets: &[u32],
    slots: &[GridSlot],
    mp: &MatchParams,
    step_ll: &mut [f32],
    particle_row: &mut [u32],
    particle_matches: &mut [u16],
    particle_d2_sum: &mut [f32],
    extra_spill: &mut Vec<(u8, u32, u16, f32)>,
) -> (f32, f32) {
    match detect_backend() {
        #[cfg(all(
            target_arch = "x86_64",
            any(feature = "std", all(target_feature = "avx2", target_feature = "fma"))
        ))]
        Backend::Avx2Fma => {
            // SAFETY: `detect_backend()` verified AVX2 and FMA support at runtime or compile time.
            unsafe {
                avx2::eval_particles_dilated_avx2(
                    px_rel,
                    py_rel,
                    cos_f32,
                    sin_f32,
                    obs_slice,
                    nx,
                    ny,
                    inv_cell_m,
                    offsets,
                    slots,
                    mp,
                    step_ll,
                    particle_row,
                    particle_matches,
                    particle_d2_sum,
                    extra_spill,
                )
            }
        }
        #[cfg(all(
            target_arch = "x86_64",
            any(feature = "std", target_feature = "sse4.1")
        ))]
        Backend::Sse41 => {
            // SAFETY: `detect_backend()` verified SSE4.1 support at runtime or compile time.
            unsafe {
                sse41::eval_particles_dilated_sse41(
                    px_rel,
                    py_rel,
                    cos_f32,
                    sin_f32,
                    obs_slice,
                    nx,
                    ny,
                    inv_cell_m,
                    offsets,
                    slots,
                    mp,
                    step_ll,
                    particle_row,
                    particle_matches,
                    particle_d2_sum,
                    extra_spill,
                )
            }
        }
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        Backend::Neon => {
            // SAFETY: Compiled for `aarch64` with NEON enabled.
            unsafe {
                neon::eval_particles_dilated_neon(
                    px_rel,
                    py_rel,
                    cos_f32,
                    sin_f32,
                    obs_slice,
                    nx,
                    ny,
                    inv_cell_m,
                    offsets,
                    slots,
                    mp,
                    step_ll,
                    particle_row,
                    particle_matches,
                    particle_d2_sum,
                    extra_spill,
                )
            }
        }
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        Backend::WasmSimd128 => {
            // SAFETY: Compiled for `wasm32` with `simd128` enabled.
            unsafe {
                wasm128::eval_particles_dilated_wasm(
                    px_rel,
                    py_rel,
                    cos_f32,
                    sin_f32,
                    obs_slice,
                    nx,
                    ny,
                    inv_cell_m,
                    offsets,
                    slots,
                    mp,
                    step_ll,
                    particle_row,
                    particle_matches,
                    particle_d2_sum,
                    extra_spill,
                )
            }
        }
        Backend::Scalar => eval_particles_dilated_scalar(
            px_rel,
            py_rel,
            cos_f32,
            sin_f32,
            obs_slice,
            nx,
            ny,
            inv_cell_m,
            offsets,
            slots,
            mp,
            step_ll,
            particle_row,
            particle_matches,
            particle_d2_sum,
            extra_spill,
        ),
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn predict_particles_batch(
    xs: &mut [f64],
    ys: &mut [f64],
    px_rel: &mut [f32],
    py_rel: &mut [f32],
    thetas_f32: &mut [f32],
    cos_f32: &mut [f32],
    sin_f32: &mut [f32],
    particles: &mut [Particle],
    ds: &[f32],
    dlat: &[f32],
    dth: &[f32],
    ox: f64,
    oy: f64,
) {
    match detect_backend() {
        #[cfg(all(
            target_arch = "x86_64",
            any(feature = "std", all(target_feature = "avx2", target_feature = "fma"))
        ))]
        Backend::Avx2Fma => {
            // SAFETY: `detect_backend()` verified AVX2 and FMA support.
            unsafe {
                avx2::predict_particles_avx2(
                    xs, ys, px_rel, py_rel, thetas_f32, cos_f32, sin_f32, particles, ds, dlat, dth,
                    ox, oy,
                )
            }
        }
        #[cfg(all(
            target_arch = "x86_64",
            any(feature = "std", target_feature = "sse4.1")
        ))]
        Backend::Sse41 => {
            // SAFETY: `detect_backend()` verified SSE4.1 support.
            unsafe {
                sse41::predict_particles_sse41(
                    xs, ys, px_rel, py_rel, thetas_f32, cos_f32, sin_f32, particles, ds, dlat, dth,
                    ox, oy,
                )
            }
        }
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        Backend::Neon => {
            // SAFETY: Compiled for `aarch64` with NEON enabled.
            unsafe {
                neon::predict_particles_neon(
                    xs, ys, px_rel, py_rel, thetas_f32, cos_f32, sin_f32, particles, ds, dlat, dth,
                    ox, oy,
                )
            }
        }
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        Backend::WasmSimd128 => {
            // SAFETY: Compiled for `wasm32` with `simd128` enabled.
            unsafe {
                wasm128::predict_particles_wasm(
                    xs, ys, px_rel, py_rel, thetas_f32, cos_f32, sin_f32, particles, ds, dlat, dth,
                    ox, oy,
                )
            }
        }
        Backend::Scalar => predict_particles_scalar(
            xs, ys, px_rel, py_rel, thetas_f32, cos_f32, sin_f32, particles, ds, dlat, dth, ox, oy,
        ),
    }
}

pub(crate) fn evaluate_tempered_weights(
    prev_log_w: &[f32],
    step_ll: &[f32],
    alpha: f32,
    out_w: &mut [f32],
) -> (f64, f32, f64) {
    match detect_backend() {
        #[cfg(all(
            target_arch = "x86_64",
            any(feature = "std", all(target_feature = "avx2", target_feature = "fma"))
        ))]
        Backend::Avx2Fma => {
            // SAFETY: `detect_backend()` verified AVX2 and FMA support.
            unsafe { avx2::evaluate_tempered_weights_avx2(prev_log_w, step_ll, alpha, out_w) }
        }
        #[cfg(all(
            target_arch = "x86_64",
            any(feature = "std", target_feature = "sse4.1")
        ))]
        Backend::Sse41 => {
            // SAFETY: `detect_backend()` verified SSE4.1 support.
            unsafe { sse41::evaluate_tempered_weights_sse41(prev_log_w, step_ll, alpha, out_w) }
        }
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        Backend::Neon => {
            // SAFETY: Compiled for `aarch64` with NEON enabled.
            unsafe { neon::evaluate_tempered_weights_neon(prev_log_w, step_ll, alpha, out_w) }
        }
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        Backend::WasmSimd128 => {
            // SAFETY: Compiled for `wasm32` with `simd128` enabled.
            unsafe { wasm128::evaluate_tempered_weights_wasm(prev_log_w, step_ll, alpha, out_w) }
        }
        Backend::Scalar => evaluate_tempered_weights_scalar(prev_log_w, step_ll, alpha, out_w),
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn compute_estimate_moments(
    xs: &[f64],
    ys: &[f64],
    px_rel: &[f32],
    py_rel: &[f32],
    thetas_f32: &[f32],
    cos_f32: &[f32],
    sin_f32: &[f32],
    weights: &[f32],
    origin_x: f64,
    origin_y: f64,
) -> (f64, f64, f64, f64, f64, f64) {
    match detect_backend() {
        #[cfg(all(
            target_arch = "x86_64",
            any(feature = "std", all(target_feature = "avx2", target_feature = "fma"))
        ))]
        Backend::Avx2Fma => {
            // SAFETY: `detect_backend()` verified AVX2 and FMA support.
            unsafe {
                avx2::compute_estimate_moments_avx2(
                    xs, ys, px_rel, py_rel, thetas_f32, cos_f32, sin_f32, weights, origin_x,
                    origin_y,
                )
            }
        }
        #[cfg(all(
            target_arch = "x86_64",
            any(feature = "std", target_feature = "sse4.1")
        ))]
        Backend::Sse41 => {
            // SAFETY: `detect_backend()` verified SSE4.1 support.
            unsafe {
                sse41::compute_estimate_moments_sse41(
                    xs, ys, px_rel, py_rel, thetas_f32, cos_f32, sin_f32, weights, origin_x,
                    origin_y,
                )
            }
        }
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        Backend::Neon => {
            // SAFETY: Compiled for `aarch64` with NEON enabled.
            unsafe {
                neon::compute_estimate_moments_neon(
                    xs, ys, px_rel, py_rel, thetas_f32, cos_f32, sin_f32, weights, origin_x,
                    origin_y,
                )
            }
        }
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        Backend::WasmSimd128 => {
            // SAFETY: Compiled for `wasm32` with `simd128` enabled.
            unsafe {
                wasm128::compute_estimate_moments_wasm(
                    xs, ys, px_rel, py_rel, thetas_f32, cos_f32, sin_f32, weights, origin_x,
                    origin_y,
                )
            }
        }
        Backend::Scalar => compute_estimate_moments_scalar(
            xs, ys, px_rel, py_rel, thetas_f32, cos_f32, sin_f32, weights, origin_x, origin_y,
        ),
    }
}

pub(crate) fn best_line_slope_f32(
    s: &[f32],
    n: &[f32],
    slopes: &[f32],
    intercepts: &[f32],
    tol: f32,
) -> (usize, usize) {
    match detect_backend() {
        #[cfg(all(
            target_arch = "x86_64",
            any(feature = "std", all(target_feature = "avx2", target_feature = "fma"))
        ))]
        Backend::Avx2Fma => {
            // SAFETY: `detect_backend()` verified AVX2 and FMA support.
            unsafe { avx2::best_line_slope_avx2(s, n, slopes, intercepts, tol) }
        }
        #[cfg(all(
            target_arch = "x86_64",
            any(feature = "std", target_feature = "sse4.1")
        ))]
        Backend::Sse41 => {
            // SAFETY: `detect_backend()` verified SSE4.1 support.
            unsafe { sse41::best_line_slope_sse41(s, n, slopes, intercepts, tol) }
        }
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        Backend::Neon => {
            // SAFETY: Compiled for `aarch64` with NEON enabled.
            unsafe { neon::best_line_slope_neon(s, n, slopes, intercepts, tol) }
        }
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        Backend::WasmSimd128 => {
            // SAFETY: Compiled for `wasm32` with `simd128` enabled.
            unsafe { wasm128::best_line_slope_wasm(s, n, slopes, intercepts, tol) }
        }
        Backend::Scalar => best_line_slope_scalar(s, n, slopes, intercepts, tol),
    }
}

pub(crate) fn sum_w2_f32(weights: &[f32]) -> f64 {
    match detect_backend() {
        #[cfg(all(
            target_arch = "x86_64",
            any(feature = "std", all(target_feature = "avx2", target_feature = "fma"))
        ))]
        Backend::Avx2Fma => {
            // SAFETY: `detect_backend()` verified AVX2 and FMA support.
            unsafe { avx2::sum_w2_avx2(weights) }
        }
        #[cfg(all(
            target_arch = "x86_64",
            any(feature = "std", target_feature = "sse4.1")
        ))]
        Backend::Sse41 => {
            // SAFETY: `detect_backend()` verified SSE4.1 support.
            unsafe { sse41::sum_w2_sse41(weights) }
        }
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        Backend::Neon => {
            // SAFETY: Compiled for `aarch64` with NEON enabled.
            unsafe { neon::sum_w2_neon(weights) }
        }
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        Backend::WasmSimd128 => {
            // SAFETY: Compiled for `wasm32` with `simd128` enabled.
            unsafe { wasm128::sum_w2_wasm(weights) }
        }
        Backend::Scalar => sum_w2_scalar(weights),
    }
}

#[cfg(test)]
mod unit_tests {
    use super::*;

    #[test]
    fn simd_kernels_match_scalar_reference() {
        // Test best_line_slope_f32 (both <= 32 fast register path and > 32 chunked path)
        let sf: alloc::vec::Vec<f32> = (0..35).map(|i| i as f32 * 0.9).collect();
        let nf: alloc::vec::Vec<f32> = (0..35)
            .map(|i| 0.03 * (i as f32 * 0.9) - 0.4 + if i % 5 == 0 { 0.8 } else { 0.05 })
            .collect();
        let slopes = [0.0_f32, 0.025, 0.03, -0.02, 0.031];
        let intercepts = [0.0_f32, -0.2, -0.4, 0.1, -0.39];
        assert_eq!(
            best_line_slope_f32(&sf[..27], &nf[..27], &slopes, &intercepts, 0.25),
            best_line_slope_scalar(&sf[..27], &nf[..27], &slopes, &intercepts, 0.25)
        );
        assert_eq!(
            best_line_slope_f32(&sf, &nf, &slopes, &intercepts, 0.25),
            best_line_slope_scalar(&sf, &nf, &slopes, &intercepts, 0.25)
        );

        // Test evaluate_tempered_weights
        let lw: alloc::vec::Vec<f32> = (0..37).map(|i| -0.1 * i as f32).collect();
        let ll: alloc::vec::Vec<f32> = (0..37).map(|i| -0.35 * (i % 9) as f32).collect();
        let mut w_simd = alloc::vec![0.0_f32; 37];
        let mut w_ref = alloc::vec![0.0_f32; 37];
        let (ne1, mx1, sw1) = evaluate_tempered_weights(&lw, &ll, 0.75, &mut w_simd);
        let (ne2, mx2, sw2) = evaluate_tempered_weights_scalar(&lw, &ll, 0.75, &mut w_ref);
        assert!((ne1 - ne2).abs() < 1e-3);
        assert!((mx1 - mx2).abs() < 1e-5);
        assert!((sw1 - sw2).abs() < 1e-4);
        for i in 0..37 {
            assert!((w_simd[i] - w_ref[i]).abs() < 1e-5);
        }

        // Test predict_particles_batch, compute_estimate_moments, sum_w2_f32
        let np = 37usize;
        let mut xs_s: alloc::vec::Vec<f64> = (0..np).map(|i| 10.0 + i as f64 * 0.15).collect();
        let mut ys_s: alloc::vec::Vec<f64> = (0..np).map(|i| 2.0 + (i % 5) as f64 * 0.1).collect();
        let mut px_s: alloc::vec::Vec<f32> = xs_s.iter().map(|&x| (x - 5.0) as f32).collect();
        let mut py_s: alloc::vec::Vec<f32> = ys_s.iter().map(|&y| (y - 1.0) as f32).collect();
        let mut th_s: alloc::vec::Vec<f32> = (0..np).map(|i| -3.0 + i as f32 * 0.17).collect();
        let mut co_s = alloc::vec![1.0_f32; np];
        let mut si_s = alloc::vec![0.0_f32; np];
        let mut ps_s: alloc::vec::Vec<Particle> = (0..np)
            .map(|i| Particle {
                x_m: xs_s[i],
                y_m: ys_s[i],
                theta_rad: th_s[i] as f64,
                weight: 1.0 / np as f64,
            })
            .collect();
        let ds_p: alloc::vec::Vec<f32> = (0..np).map(|i| 0.3 + (i % 4) as f32 * 0.02).collect();
        let dl_p: alloc::vec::Vec<f32> = (0..np).map(|i| -0.02 + (i % 3) as f32 * 0.02).collect();
        let dt_p: alloc::vec::Vec<f32> = (0..np).map(|i| -0.15 + (i % 7) as f32 * 0.05).collect();

        let (mut xs_r, mut ys_r) = (xs_s.clone(), ys_s.clone());
        let (mut px_r, mut py_r) = (px_s.clone(), py_s.clone());
        let (mut th_r, mut co_r, mut si_r) = (th_s.clone(), co_s.clone(), si_s.clone());
        let mut ps_r = ps_s.clone();

        predict_particles_batch(
            &mut xs_s, &mut ys_s, &mut px_s, &mut py_s, &mut th_s, &mut co_s, &mut si_s, &mut ps_s,
            &ds_p, &dl_p, &dt_p, 5.0, 1.0,
        );
        predict_particles_scalar(
            &mut xs_r, &mut ys_r, &mut px_r, &mut py_r, &mut th_r, &mut co_r, &mut si_r, &mut ps_r,
            &ds_p, &dl_p, &dt_p, 5.0, 1.0,
        );
        for i in 0..np {
            assert!((xs_s[i] - xs_r[i]).abs() < 1e-5);
            assert!((ys_s[i] - ys_r[i]).abs() < 1e-5);
            assert!((th_s[i] - th_r[i]).abs() < 1e-5);
            assert!((co_s[i] - co_r[i]).abs() < 1e-5);
            assert!((si_s[i] - si_r[i]).abs() < 1e-5);
        }

        let w_norm: alloc::vec::Vec<f32> = (0..np)
            .map(|i| ((i + 1) as f32) / ((np * (np + 1)) as f32 * 0.5))
            .collect();
        let m_simd = compute_estimate_moments(
            &xs_s, &ys_s, &px_s, &py_s, &th_s, &co_s, &si_s, &w_norm, 5.0, 1.0,
        );
        let m_ref = compute_estimate_moments_scalar(
            &xs_s, &ys_s, &px_s, &py_s, &th_s, &co_s, &si_s, &w_norm, 5.0, 1.0,
        );
        assert!((m_simd.0 - m_ref.0).abs() < 1e-4);
        assert!((m_simd.1 - m_ref.1).abs() < 1e-4);
        assert!((m_simd.2 - m_ref.2).abs() < 1e-4);
        assert!((m_simd.3 - m_ref.3).abs() < 1e-4);
        assert!((m_simd.4 - m_ref.4).abs() < 1e-4);
        assert!((m_simd.5 - m_ref.5).abs() < 1e-4);
        assert!((sum_w2_f32(&w_norm) - sum_w2_scalar(&w_norm)).abs() < 1e-6);

        // Test 8-particle-parallel (and SSE4.1 4-particle-parallel) eval_particles_dilated
        // including multi-cell straddling, OOB particles, caliper + pos-only obs, and 3+ row IDs!
        let slots = alloc::vec![
            GridSlot {
                x_rel: 1.0,
                y_rel: 0.2,
                prior_caliper_m: 0.08,
                row_idx: 1
            },
            GridSlot {
                x_rel: 2.0,
                y_rel: 0.1,
                prior_caliper_m: 0.11,
                row_idx: 2
            },
            GridSlot {
                x_rel: 3.1,
                y_rel: 1.2,
                prior_caliper_m: 0.09,
                row_idx: 3
            },
            GridSlot {
                x_rel: 4.5,
                y_rel: 1.5,
                prior_caliper_m: 0.0,
                row_idx: 4
            },
            GridSlot {
                x_rel: 6.0,
                y_rel: 2.0,
                prior_caliper_m: 0.07,
                row_idx: 5
            },
        ];
        // 4x4 grid with varied slot slices (some empty, some multi-slot).
        let mut offsets = alloc::vec![0u32; 17];
        for cell in 0..16usize {
            let cnt = match cell % 4 {
                0 => 0,
                1 => 2,
                2 => 3,
                _ => 5,
            };
            offsets[cell + 1] = offsets[cell] + cnt;
        }
        let mut grid_slots = alloc::vec::Vec::new();
        for cell in 0..16usize {
            let cnt = (offsets[cell + 1] - offsets[cell]) as usize;
            for k in 0..cnt {
                grid_slots.push(slots[k % slots.len()]);
            }
        }
        let mp = MatchParams {
            max_dist_m: 0.75,
            max_dist_sq: 0.75 * 0.75,
            inv_sigma_pos: 1.0 / 0.18,
            inv_sigma_pos2: 1.0 / (0.18 * 0.18),
            huber_pos_sq: (2.5 * 0.18) * (2.5 * 0.18),
            inv_sigma_width: 1.0 / 0.025,
            outlier_nll_floor: 6.0,
        };
        let obs = alloc::vec![
            ValidObs {
                x_m: 1.0,
                y_m: 0.2,
                caliper_m: 0.09,
                conf_weight: 0.95,
                has_caliper: true
            },
            ValidObs {
                x_m: 2.1,
                y_m: -0.1,
                caliper_m: 0.0,
                conf_weight: 0.85,
                has_caliper: false
            },
            ValidObs {
                x_m: 0.5,
                y_m: 1.1,
                caliper_m: 0.11,
                conf_weight: 0.90,
                has_caliper: true
            },
        ];
        // Put some particles out-of-bounds (< 0 and > grid) and others spanning multiple cells.
        let mut px_t = alloc::vec![0.0_f32; np];
        let mut py_t = alloc::vec![0.0_f32; np];
        for i in 0..np {
            px_t[i] = if i % 9 == 0 {
                -2.0
            } else {
                (i as f32 * 0.31) % 7.5
            };
            py_t[i] = if i % 11 == 0 {
                15.0
            } else {
                (i as f32 * 0.19) % 3.5
            };
        }
        let (mut ll_s, mut ll_r) = (alloc::vec![0.0_f32; np], alloc::vec![0.0_f32; np]);
        let (mut rw_s, mut rw_r) = (alloc::vec![NO_ROW; np], alloc::vec![NO_ROW; np]);
        let (mut mt_s, mut mt_r) = (alloc::vec![0u16; np], alloc::vec![0u16; np]);
        let (mut d2_s, mut d2_r) = (alloc::vec![0.0_f32; np], alloc::vec![0.0_f32; np]);

        let mut spill_s = Vec::new();
        let mut spill_r = Vec::new();

        let mm_s = eval_particles_dilated(
            &px_t,
            &py_t,
            &co_s,
            &si_s,
            &obs,
            4,
            4,
            0.5,
            &offsets,
            &grid_slots,
            &mp,
            &mut ll_s,
            &mut rw_s,
            &mut mt_s,
            &mut d2_s,
            &mut spill_s,
        );
        let mm_r = eval_particles_dilated_scalar(
            &px_t,
            &py_t,
            &co_s,
            &si_s,
            &obs,
            4,
            4,
            0.5,
            &offsets,
            &grid_slots,
            &mp,
            &mut ll_r,
            &mut rw_r,
            &mut mt_r,
            &mut d2_r,
            &mut spill_r,
        );
        assert!((mm_s.0 - mm_r.0).abs() < 1e-4);
        assert!((mm_s.1 - mm_r.1).abs() < 1e-4);
        for i in 0..np {
            assert!(
                (ll_s[i] - ll_r[i]).abs() < 1e-4,
                "ll mismatch at {i}: {} vs {}",
                ll_s[i],
                ll_r[i]
            );
            assert_eq!(rw_s[i], rw_r[i], "row mismatch at {i}");
            assert_eq!(mt_s[i], mt_r[i], "matches mismatch at {i}");
            assert!((d2_s[i] - d2_r[i]).abs() < 1e-4, "d2 mismatch at {i}");
        }

        // Explicitly verify SSE4.1 4-particle-parallel kernel against scalar on x86_64.
        #[cfg(all(target_arch = "x86_64", feature = "std"))]
        if std::is_x86_feature_detected!("sse4.1") {
            let mut ll_sse = alloc::vec![0.0_f32; np];
            let mut rw_sse = alloc::vec![NO_ROW; np];
            let mut mt_sse = alloc::vec![0u16; np];
            let mut d2_sse = alloc::vec![0.0_f32; np];
            let mut spill_sse = Vec::new();
            // SAFETY: checked `sse4.1` above.
            let mm_sse = unsafe {
                sse41::eval_particles_dilated_sse41(
                    &px_t,
                    &py_t,
                    &co_s,
                    &si_s,
                    &obs,
                    4,
                    4,
                    0.5,
                    &offsets,
                    &grid_slots,
                    &mp,
                    &mut ll_sse,
                    &mut rw_sse,
                    &mut mt_sse,
                    &mut d2_sse,
                    &mut spill_sse,
                )
            };
            assert!((mm_sse.0 - mm_r.0).abs() < 1e-4);
            assert!((mm_sse.1 - mm_r.1).abs() < 1e-4);
            for i in 0..np {
                assert!((ll_sse[i] - ll_r[i]).abs() < 1e-4);
                assert_eq!(rw_sse[i], rw_r[i]);
                assert_eq!(mt_sse[i], mt_r[i]);
                assert!((d2_sse[i] - d2_r[i]).abs() < 1e-4);
            }
        }
    }

    #[test]
    fn simd_pos_only_mixed_hit_miss_parity_and_6row_spill() {
        // Regression test for Fix 2: sigma_pos_m = 0.25, max_obs_dist_m = 0.60,
        // outlier_nll_floor = 6.0 (where nll(0.60) = 0.5 * (0.60/0.25)^2 = 2.88 < 6.0!).
        // All 8 particles fall into the SAME dilated cell (cell 0, [0, 2) x [0, 2)),
        // with lanes 0, 2, 5 hitting slot 0 (distance <= 0.15 m) and lanes 1, 3, 4, 6, 7
        // missing it (distance >= 0.75 m > max_obs_dist_m = 0.60 m).
        // Missed lanes MUST receive outlier_nll_floor (6.0), NEVER nll(0.60) (2.88)!
        let mp = MatchParams {
            max_dist_m: 0.60,
            max_dist_sq: 0.60 * 0.60,
            inv_sigma_pos: 1.0 / 0.25,
            inv_sigma_pos2: 1.0 / (0.25 * 0.25),
            huber_pos_sq: (2.5 * 0.25) * (2.5 * 0.25),
            inv_sigma_width: 1.0 / 0.025,
            outlier_nll_floor: 6.0,
        };
        let grid_slots = alloc::vec![GridSlot {
            x_rel: 0.5,
            y_rel: 0.5,
            prior_caliper_m: 0.0,
            row_idx: 3,
        }];
        let offsets = alloc::vec![0u32, 1];
        // 8 particles in cell 0 (nx=1, ny=1, inv_cell_m=0.5 -> [0, 2) x [0, 2)):
        let px = [0.5_f32, 1.4, 0.55, 1.5, 1.6, 0.45, 1.7, 1.8];
        let py = [0.5_f32, 1.4, 0.55, 1.5, 1.6, 0.45, 1.7, 1.8];
        let co = [1.0_f32; 8];
        let si = [0.0_f32; 8];
        let obs = [ValidObs {
            x_m: 0.0,
            y_m: 0.0,
            caliper_m: 0.0,
            conf_weight: 1.0,
            has_caliper: false,
        }];

        let (mut ll_s, mut ll_r) = ([0.0_f32; 8], [0.0_f32; 8]);
        let (mut rw_s, mut rw_r) = ([NO_ROW; 8], [NO_ROW; 8]);
        let (mut mt_s, mut mt_r) = ([0u16; 8], [0u16; 8]);
        let (mut d2_s, mut d2_r) = ([0.0_f32; 8], [0.0_f32; 8]);
        let (mut sp_s, mut sp_r) = (Vec::new(), Vec::new());

        eval_particles_dilated(
            &px,
            &py,
            &co,
            &si,
            &obs,
            1,
            1,
            0.5,
            &offsets,
            &grid_slots,
            &mp,
            &mut ll_s,
            &mut rw_s,
            &mut mt_s,
            &mut d2_s,
            &mut sp_s,
        );
        eval_particles_dilated_scalar(
            &px,
            &py,
            &co,
            &si,
            &obs,
            1,
            1,
            0.5,
            &offsets,
            &grid_slots,
            &mp,
            &mut ll_r,
            &mut rw_r,
            &mut mt_r,
            &mut d2_r,
            &mut sp_r,
        );

        for k in 0..8 {
            assert!(
                (ll_s[k] - ll_r[k]).abs() < 1e-5,
                "lane {k} pos-only NLL diverged: simd={} vs scalar={}",
                ll_s[k],
                ll_r[k]
            );
            assert_eq!(rw_s[k], rw_r[k], "lane {k} row mismatch");
            assert_eq!(mt_s[k], mt_r[k], "lane {k} matches mismatch");
            assert!((d2_s[k] - d2_r[k]).abs() < 1e-5, "lane {k} d2 mismatch");
            if matches!(k, 1 | 3 | 4 | 6 | 7) {
                assert!(
                    (ll_s[k] - (-6.0)).abs() < 1e-5,
                    "missed lane {k} must get -outlier_nll_floor (-6.0), got {}",
                    ll_s[k]
                );
                assert_eq!(rw_s[k], NO_ROW);
                assert_eq!(mt_s[k], 0);
            } else {
                assert_eq!(rw_s[k], 3);
                assert_eq!(mt_s[k], 1);
            }
        }

        // Also explicitly check SSE4.1 on x86_64!
        #[cfg(all(target_arch = "x86_64", feature = "std"))]
        if std::is_x86_feature_detected!("sse4.1") {
            let mut ll_sse = [0.0_f32; 8];
            let mut rw_sse = [NO_ROW; 8];
            let mut mt_sse = [0u16; 8];
            let mut d2_sse = [0.0_f32; 8];
            let mut sp_sse = Vec::new();
            // SAFETY: checked sse4.1 above.
            unsafe {
                sse41::eval_particles_dilated_sse41(
                    &px,
                    &py,
                    &co,
                    &si,
                    &obs,
                    1,
                    1,
                    0.5,
                    &offsets,
                    &grid_slots,
                    &mp,
                    &mut ll_sse,
                    &mut rw_sse,
                    &mut mt_sse,
                    &mut d2_sse,
                    &mut sp_sse,
                );
            }
            for k in 0..8 {
                assert!((ll_sse[k] - ll_r[k]).abs() < 1e-5);
                assert_eq!(rw_sse[k], rw_r[k]);
                assert_eq!(mt_sse[k], mt_r[k]);
            }
        }

        // Regression test for Fix 9: 6 distinct rows visible simultaneously (row_idx 0..=5),
        // where row_idx 5 (the 6th distinct row!) gets 3 hits while rows 0..=4 each get 1 hit.
        let slots6 = alloc::vec![
            GridSlot {
                x_rel: 1.0,
                y_rel: 0.5,
                prior_caliper_m: 0.0,
                row_idx: 0
            },
            GridSlot {
                x_rel: 2.0,
                y_rel: 0.5,
                prior_caliper_m: 0.0,
                row_idx: 1
            },
            GridSlot {
                x_rel: 3.0,
                y_rel: 0.5,
                prior_caliper_m: 0.0,
                row_idx: 2
            },
            GridSlot {
                x_rel: 4.0,
                y_rel: 0.5,
                prior_caliper_m: 0.0,
                row_idx: 3
            },
            GridSlot {
                x_rel: 5.0,
                y_rel: 0.5,
                prior_caliper_m: 0.0,
                row_idx: 4
            },
            GridSlot {
                x_rel: 6.0,
                y_rel: 0.5,
                prior_caliper_m: 0.0,
                row_idx: 5
            },
            GridSlot {
                x_rel: 7.0,
                y_rel: 0.5,
                prior_caliper_m: 0.0,
                row_idx: 5
            },
            GridSlot {
                x_rel: 8.0,
                y_rel: 0.5,
                prior_caliper_m: 0.0,
                row_idx: 5
            },
        ];
        let offsets6 = alloc::vec![0u32, slots6.len() as u32];
        let px6 = [0.0_f32; 8];
        let py6 = [0.0_f32; 8];
        let obs6: Vec<ValidObs> = slots6
            .iter()
            .map(|s| ValidObs {
                x_m: s.x_rel,
                y_m: s.y_rel,
                caliper_m: 0.0,
                conf_weight: 1.0,
                has_caliper: false,
            })
            .collect();
        let (mut ll6_s, mut ll6_r) = ([0.0_f32; 8], [0.0_f32; 8]);
        let (mut rw6_s, mut rw6_r) = ([NO_ROW; 8], [NO_ROW; 8]);
        let (mut mt6_s, mut mt6_r) = ([0u16; 8], [0u16; 8]);
        let (mut d26_s, mut d26_r) = ([0.0_f32; 8], [0.0_f32; 8]);
        let (mut sp6_s, mut sp6_r) = (Vec::new(), Vec::new());

        eval_particles_dilated(
            &px6, &py6, &co, &si, &obs6, 1, 1, 0.05, &offsets6, &slots6, &mp, &mut ll6_s,
            &mut rw6_s, &mut mt6_s, &mut d26_s, &mut sp6_s,
        );
        eval_particles_dilated_scalar(
            &px6, &py6, &co, &si, &obs6, 1, 1, 0.05, &offsets6, &slots6, &mp, &mut ll6_r,
            &mut rw6_r, &mut mt6_r, &mut d26_r, &mut sp6_r,
        );
        for k in 0..8 {
            assert_eq!(rw6_s[k], 5, "6th distinct row must win on lane {k}");
            assert_eq!(rw6_r[k], 5);
            assert_eq!(mt6_s[k], 8);
            assert_eq!(mt6_r[k], 8);
        }
    }
}
