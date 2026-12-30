//! Explicit runtime- and compile-time-dispatched SIMD kernels for `sub-rowalign-core`.
//!
//! All `unsafe` architecture intrinsics in `sub-rowalign-core` are isolated in this module
//! behind the opt-in `simd` feature. When `simd` is disabled, `lib.rs` enforces
//! `#![forbid(unsafe_code)]` and this module is not compiled.
//!
//! Supported SIMD backends:
//! - `x86_64` AVX2 + FMA (8-wide `f32`, 4-wide `f64`) — runtime-dispatched with `std`,
//!   compile-time-dispatched in `#![no_std]` when built with `+avx2,+fma`.
//! - `x86_64` SSE4.1 (4-wide `f32`, 2-wide `f64`) — runtime-dispatched with `std`,
//!   compile-time-dispatched in `#![no_std]` when built with `+sse4.1`.
//! - `aarch64` NEON (4-wide `f32`, 2-wide `f64`) — compile-time-dispatched.
//! - `wasm32` SIMD128 (4-wide `f32`, 2-wide `f64`) — compile-time-dispatched with `+simd128`.
//! - Portable scalar fallback on all other targets.

use crate::math::{
    abs_f32, fast_exp_neg_f32, fast_inv_sqrt_f64, fast_sincos_f32, fast_sqrt_f32, wrap_angle_f32,
};
use crate::seetree::{
    CellSpan, GridCellBlock8, MatchParams, ValidObs, HALF_HUBER_DELTA_F32, HUBER_DELTA_F32, NO_ROW,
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
// Scalar reference kernels (used as fallback and tail handlers)
// ---------------------------------------------------------------------------

#[inline(always)]
fn huber_nll_scalar(r: f32) -> f32 {
    let ar = abs_f32(r);
    if ar <= HUBER_DELTA_F32 {
        0.5 * ar * ar
    } else {
        HUBER_DELTA_F32 * (ar - HALF_HUBER_DELTA_F32)
    }
}

#[inline(always)]
pub(crate) fn eval_blocks_caliper_scalar(
    blocks: &[GridCellBlock8],
    slot_count: usize,
    wx: f32,
    wy: f32,
    obs_caliper: f32,
    mp: &MatchParams,
    best: &mut (f32, u32, f32),
) {
    let max_d2 = mp.max_dist_sq;
    let huber_sq = mp.huber_pos_sq;
    let inv_sp2 = mp.inv_sigma_pos2;
    let inv_sp = mp.inv_sigma_pos;
    let inv_sw = mp.inv_sigma_width;

    let mut best_nll = best.0;
    let mut best_row = best.1;
    let mut best_d2 = best.2;

    let mut rem = slot_count;
    for blk in blocks {
        let lanes = rem.min(8);
        rem -= lanes;
        for k in 0..lanes {
            let dx = wx - blk.xs[k];
            let dy = wy - blk.ys[k];
            let d2 = dx * dx + dy * dy;
            if d2 > max_d2 {
                continue;
            }
            let nll_pos = if d2 <= huber_sq {
                0.5 * d2 * inv_sp2
            } else {
                HUBER_DELTA_F32 * (fast_sqrt_f32(d2) * inv_sp - HALF_HUBER_DELTA_F32)
            };
            if nll_pos >= best_nll {
                continue;
            }
            let cal = blk.cals[k];
            let nll_w = if cal > 0.0 {
                huber_nll_scalar((obs_caliper - cal) * inv_sw)
            } else {
                0.5
            };
            let nll = nll_pos + nll_w;
            if nll < best_nll {
                best_nll = nll;
                best_row = blk.row_ids[k];
                best_d2 = d2;
            }
        }
    }

    *best = (best_nll, best_row, best_d2);
}

#[inline(always)]
pub(crate) fn eval_blocks_pos_only_scalar(
    blocks: &[GridCellBlock8],
    slot_count: usize,
    wx: f32,
    wy: f32,
    mp: &MatchParams,
    best: &mut (f32, u32, f32),
) {
    let mut best_local_d2 = best.2;
    let mut found_row = best.1;

    let mut rem = slot_count;
    for blk in blocks {
        let lanes = rem.min(8);
        rem -= lanes;
        for k in 0..lanes {
            let dx = wx - blk.xs[k];
            let dy = wy - blk.ys[k];
            let d2 = dx * dx + dy * dy;
            if d2 < best_local_d2 {
                best_local_d2 = d2;
                found_row = blk.row_ids[k];
            }
        }
    }

    if found_row != best.1 || best_local_d2 < best.2 {
        let nll_pos = if best_local_d2 <= mp.huber_pos_sq {
            0.5 * best_local_d2 * mp.inv_sigma_pos2
        } else {
            HUBER_DELTA_F32 * (fast_sqrt_f32(best_local_d2) * mp.inv_sigma_pos - HALF_HUBER_DELTA_F32)
        };
        if nll_pos < best.0 {
            *best = (nll_pos, found_row, best_local_d2);
        }
    }
}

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
    cells: &[CellSpan],
    blocks: &[GridCellBlock8],
    mp: &MatchParams,
    step_ll: &mut [f32],
    particle_row: &mut [u32],
    particle_matches: &mut [u16],
    particle_d2_sum: &mut [f32],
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

        for obs in obs_slice {
            let wx = px + c * obs.x_m - s * obs.y_m;
            let wy = py + s * obs.x_m + c * obs.y_m;
            let mut best = (mp.outlier_nll_floor, NO_ROW, mp.max_dist_sq);

            if wx >= 0.0 && wy >= 0.0 {
                let cx = (wx * inv_cell_m) as u32;
                let cy = (wy * inv_cell_m) as u32;
                if cx < nx && cy < ny {
                    let span = cells[(cy as usize) * nx_usize + (cx as usize)];
                    if span.slot_count > 0 {
                        let b_start = span.block_start as usize;
                        let b_count = (span.slot_count as usize).div_ceil(8);
                        let slice = &blocks[b_start..b_start + b_count];
                        if obs.has_caliper {
                            eval_blocks_caliper_scalar(
                                slice,
                                span.slot_count as usize,
                                wx,
                                wy,
                                obs.caliper_m,
                                mp,
                                &mut best,
                            );
                        } else {
                            eval_blocks_pos_only_scalar(
                                slice,
                                span.slot_count as usize,
                                wx,
                                wy,
                                mp,
                                &mut best,
                            );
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
                    let mut found = false;
                    for entry in &mut extra_rows[..extra_len] {
                        if entry.0 == matched_row {
                            entry.1 = entry.1.saturating_add(1);
                            entry.2 += d2;
                            found = true;
                            break;
                        }
                    }
                    if !found && extra_len < extra_rows.len() {
                        extra_rows[extra_len] = (matched_row, 1, d2);
                        extra_len += 1;
                    }
                }
            }
        }

        let (dom_row, dom_count, dom_d2) =
            resolve_dominant_row(r0, c0, d0, r1, c1, d1, &extra_rows[..extra_len]);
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

#[inline(always)]
fn resolve_dominant_row(
    r0: u32,
    c0: u16,
    d0: f32,
    r1: u32,
    c1: u16,
    d1: f32,
    extra: &[(u32, u16, f32)],
) -> (u32, u16, f32) {
    let mut dom_row = r0;
    let mut dom_count = c0;
    let mut dom_d2 = d0;
    if r1 != NO_ROW
        && (c1 > dom_count || (c1 == dom_count && (d1 < dom_d2 || (d1 == dom_d2 && r1 < dom_row))))
    {
        dom_row = r1;
        dom_count = c1;
        dom_d2 = d1;
    }
    for &(rid, cnt, d2_sum) in extra {
        if cnt > dom_count
            || (cnt == dom_count && (d2_sum < dom_d2 || (d2_sum == dom_d2 && rid < dom_row)))
        {
            dom_row = rid;
            dom_count = cnt;
            dom_d2 = d2_sum;
        }
    }
    (dom_row, dom_count, dom_d2)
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

#[allow(clippy::too_many_arguments)]
fn project_affine_f64_scalar(
    xs: &[f64],
    ys: &[f64],
    a_ux: f64,
    a_uy: f64,
    b_u: f64,
    b_n: f64,
    out_s: &mut [f64],
    out_n: &mut [f64],
) {
    for i in 0..xs.len() {
        let x = xs[i];
        let y = ys[i];
        out_s[i] = a_ux * x + a_uy * y + b_u;
        out_n[i] = -a_uy * x + a_ux * y + b_n;
    }
}

fn count_line_inliers_scalar(s: &[f32], n: &[f32], slope: f32, intercept: f32, tol: f32) -> usize {
    let mut cnt = 0usize;
    for i in 0..s.len() {
        if abs_f32(n[i] - (intercept + slope * s[i])) <= tol {
            cnt += 1;
        }
    }
    cnt
}

#[allow(clippy::too_many_arguments)]
fn score_mlesac_residuals_scalar(
    ds: &[f32],
    dn: &[f32],
    det_cal: &[f32],
    slot_cal: &[f32],
    inv_tol2: f32,
    inv_max_n2: f32,
    inv_cal_sigma: f32,
    mut out_rew: Option<&mut [f32]>,
) -> (f64, f64) {
    let mut mlesac = 0.0_f64;
    let mut res_sum = 0.0_f64;
    for i in 0..ds.len() {
        let ds_i = ds[i];
        let dn_i = dn[i];
        let err2 = ds_i * ds_i + dn_i * dn_i;
        let g = ds_i * ds_i * inv_tol2 + dn_i * dn_i * inv_max_n2;
        let geom_norm2 = if g < 1.5 { g } else { 1.5 };
        let dc = det_cal[i];
        let sc = slot_cal[i];
        let cal_norm2 = if inv_cal_sigma > 0.0 && dc > 0.0 && sc > 0.0 {
            let diff = abs_f32(dc - sc) * inv_cal_sigma;
            let z = if diff < 2.5 { diff } else { 2.5 };
            let zn = z * 0.4;
            zn * zn
        } else {
            0.0
        };
        let r = 1.0 - 0.35 * geom_norm2 - 0.30 * cal_norm2;
        let rew = if r > 0.1 { r } else { 0.1 };
        if let Some(buf) = out_rew.as_deref_mut() {
            buf[i] = rew;
        }
        mlesac += rew as f64;
        res_sum += err2 as f64;
    }
    (mlesac, res_sum)
}

fn normalize_segments_scalar(
    dx: &[f64],
    dy: &[f64],
    out_len: &mut [f64],
    out_tx: &mut [f64],
    out_ty: &mut [f64],
) {
    for i in 0..dx.len() {
        let d2 = dx[i] * dx[i] + dy[i] * dy[i];
        let inv = fast_inv_sqrt_f64(d2);
        out_len[i] = d2 * inv;
        out_tx[i] = dx[i] * inv;
        out_ty[i] = dy[i] * inv;
    }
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
// x86_64 AVX2 + FMA kernels (8-wide f32, 4-wide f64)
// ---------------------------------------------------------------------------

#[cfg(all(
    target_arch = "x86_64",
    any(feature = "std", all(target_feature = "avx2", target_feature = "fma"))
))]
mod avx2 {
    use core::arch::x86_64::*;

    use super::{
        count_line_inliers_scalar, eval_blocks_caliper_scalar, eval_blocks_pos_only_scalar,
        predict_particles_scalar, project_affine_f64_scalar, resolve_dominant_row,
        score_mlesac_residuals_scalar,
    };
    use crate::math::{fast_exp_neg_f32, fast_sqrt_f32, wrap_angle_f32};
    use crate::seetree::{
        CellSpan, GridCellBlock8, MatchParams, ValidObs, HALF_HUBER_DELTA_F32, HUBER_DELTA_F32,
        NO_ROW,
    };
    use crate::types::Particle;

    #[inline(always)]
    unsafe fn hsum_ps_avx(v: __m256) -> f32 {
        let hi = _mm256_extractf128_ps(v, 1);
        let lo = _mm256_castps256_ps128(v);
        let s4 = _mm_add_ps(lo, hi);
        let s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
        let s1 = _mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 0x55));
        _mm_cvtss_f32(s1)
    }

    #[inline(always)]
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

    #[inline(always)]
    unsafe fn hmin_ps_avx(v: __m256) -> f32 {
        let hi = _mm256_extractf128_ps(v, 1);
        let lo = _mm256_castps256_ps128(v);
        let m4 = _mm_min_ps(lo, hi);
        let m2 = _mm_min_ps(m4, _mm_movehl_ps(m4, m4));
        let m1 = _mm_min_ss(m2, _mm_shuffle_ps(m2, m2, 0x55));
        _mm_cvtss_f32(m1)
    }

    #[inline(always)]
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

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    #[allow(clippy::too_many_arguments)]
    unsafe fn score_blocks_caliper_avx2_inner(
        blocks: &[GridCellBlock8],
        wx: f32,
        wy: f32,
        obs_cal: f32,
        v_max_d2: __m256,
        v_huber_sq: __m256,
        v_half_inv_sp2: __m256,
        v_inv_sp: __m256,
        v_inv_sw: __m256,
        v_huber_delta: __m256,
        v_half_huber: __m256,
        v_half: __m256,
        v_zero: __m256,
        v_abs_mask: __m256,
        best: &mut (f32, u32, f32),
    ) {
        let v_wx = _mm256_set1_ps(wx);
        let v_wy = _mm256_set1_ps(wy);
        let v_obs_cal = _mm256_set1_ps(obs_cal);

        let mut best_nll = best.0;
        let mut best_row = best.1;
        let mut best_d2 = best.2;

        for blk in blocks {
            // SAFETY: `blk.xs`, `blk.ys`, `blk.cals` are `[f32; 8]` (32 bytes); unaligned loads are always valid.
            let vx = _mm256_loadu_ps(blk.xs.as_ptr());
            let vy = _mm256_loadu_ps(blk.ys.as_ptr());
            let dx = _mm256_sub_ps(v_wx, vx);
            let dy = _mm256_sub_ps(v_wy, vy);
            let v_d2 = _mm256_fmadd_ps(dx, dx, _mm256_mul_ps(dy, dy));

            let in_range = _mm256_cmp_ps(v_d2, v_max_d2, _CMP_LE_OQ);
            if _mm256_movemask_ps(in_range) == 0 {
                continue;
            }

            let quad = _mm256_mul_ps(v_d2, v_half_inv_sp2);
            let gt_huber = _mm256_cmp_ps(v_d2, v_huber_sq, _CMP_GT_OQ);
            let nll_pos = if _mm256_movemask_ps(_mm256_and_ps(in_range, gt_huber)) != 0 {
                let dist = _mm256_sqrt_ps(v_d2);
                let lin = _mm256_mul_ps(
                    v_huber_delta,
                    _mm256_fmsub_ps(dist, v_inv_sp, v_half_huber),
                );
                _mm256_blendv_ps(quad, lin, gt_huber)
            } else {
                quad
            };

            let v_cal = _mm256_loadu_ps(blk.cals.as_ptr());
            let has_prior = _mm256_cmp_ps(v_cal, v_zero, _CMP_GT_OQ);
            let ar = _mm256_mul_ps(
                _mm256_and_ps(_mm256_sub_ps(v_obs_cal, v_cal), v_abs_mask),
                v_inv_sw,
            );
            let w_quad = _mm256_mul_ps(v_half, _mm256_mul_ps(ar, ar));
            let w_lin = _mm256_mul_ps(v_huber_delta, _mm256_sub_ps(ar, v_half_huber));
            let w_gt = _mm256_cmp_ps(ar, v_huber_delta, _CMP_GT_OQ);
            let w_huber = _mm256_blendv_ps(w_quad, w_lin, w_gt);
            let nll_w = _mm256_blendv_ps(v_half, w_huber, has_prior);

            let v_best = _mm256_set1_ps(best_nll);
            let v_nll = _mm256_blendv_ps(v_best, _mm256_add_ps(nll_pos, nll_w), in_range);
            let block_min = hmin_ps_avx(v_nll);
            if block_min < best_nll {
                let eq_mask =
                    _mm256_movemask_ps(_mm256_cmp_ps(v_nll, _mm256_set1_ps(block_min), _CMP_EQ_OQ))
                        as u32;
                let lane = eq_mask.trailing_zeros() as usize;
                if lane < 8 {
                    let mut d2_arr = [0.0_f32; 8];
                    _mm256_storeu_ps(d2_arr.as_mut_ptr(), v_d2);
                    best_nll = block_min;
                    best_row = blk.row_ids[lane];
                    best_d2 = d2_arr[lane];
                }
            }
        }

        *best = (best_nll, best_row, best_d2);
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    unsafe fn score_blocks_pos_only_avx2_inner(
        blocks: &[GridCellBlock8],
        wx: f32,
        wy: f32,
        mp: &MatchParams,
        best: &mut (f32, u32, f32),
    ) {
        let v_wx = _mm256_set1_ps(wx);
        let v_wy = _mm256_set1_ps(wy);
        let mut best_local_d2 = best.2;
        let mut found_row = best.1;

        for blk in blocks {
            // SAFETY: `blk.xs` and `blk.ys` are `[f32; 8]`; unaligned loads are always valid.
            let dx = _mm256_sub_ps(v_wx, _mm256_loadu_ps(blk.xs.as_ptr()));
            let dy = _mm256_sub_ps(v_wy, _mm256_loadu_ps(blk.ys.as_ptr()));
            let v_d2 = _mm256_fmadd_ps(dx, dx, _mm256_mul_ps(dy, dy));
            let block_min_d2 = hmin_ps_avx(v_d2);
            if block_min_d2 < best_local_d2 {
                let eq_mask = _mm256_movemask_ps(_mm256_cmp_ps(
                    v_d2,
                    _mm256_set1_ps(block_min_d2),
                    _CMP_EQ_OQ,
                )) as u32;
                let lane = eq_mask.trailing_zeros() as usize;
                if lane < 8 {
                    best_local_d2 = block_min_d2;
                    found_row = blk.row_ids[lane];
                }
            }
        }

        if found_row != best.1 || best_local_d2 < best.2 {
            let nll_pos = if best_local_d2 <= mp.huber_pos_sq {
                0.5 * best_local_d2 * mp.inv_sigma_pos2
            } else {
                HUBER_DELTA_F32
                    * (fast_sqrt_f32(best_local_d2) * mp.inv_sigma_pos - HALF_HUBER_DELTA_F32)
            };
            if nll_pos < best.0 {
                *best = (nll_pos, found_row, best_local_d2);
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    #[allow(clippy::too_many_arguments)]
    unsafe fn score_one_block_caliper_avx2(
        blk: &GridCellBlock8,
        wx: f32,
        wy: f32,
        obs_cal: f32,
        v_max_d2: __m256,
        v_huber_sq: __m256,
        v_half_inv_sp2: __m256,
        v_inv_sp: __m256,
        v_inv_sw: __m256,
        v_huber_delta: __m256,
        v_half_huber: __m256,
        v_half: __m256,
        v_zero: __m256,
        v_abs_mask: __m256,
        best: &mut (f32, u32, f32),
    ) {
        let v_wx = _mm256_set1_ps(wx);
        let v_wy = _mm256_set1_ps(wy);
        // SAFETY: `blk.xs`, `blk.ys`, `blk.cals` are `[f32; 8]` (32 bytes); unaligned loads are always valid.
        let dx = _mm256_sub_ps(v_wx, _mm256_loadu_ps(blk.xs.as_ptr()));
        let dy = _mm256_sub_ps(v_wy, _mm256_loadu_ps(blk.ys.as_ptr()));
        let v_d2 = _mm256_fmadd_ps(dx, dx, _mm256_mul_ps(dy, dy));

        let in_range = _mm256_cmp_ps(v_d2, v_max_d2, _CMP_LE_OQ);
        if _mm256_movemask_ps(in_range) == 0 {
            return;
        }

        let quad = _mm256_mul_ps(v_d2, v_half_inv_sp2);
        let gt_huber = _mm256_cmp_ps(v_d2, v_huber_sq, _CMP_GT_OQ);
        let nll_pos = if _mm256_movemask_ps(_mm256_and_ps(in_range, gt_huber)) != 0 {
            let dist = _mm256_sqrt_ps(v_d2);
            let lin = _mm256_mul_ps(
                v_huber_delta,
                _mm256_fmsub_ps(dist, v_inv_sp, v_half_huber),
            );
            _mm256_blendv_ps(quad, lin, gt_huber)
        } else {
            quad
        };

        let v_cal = _mm256_loadu_ps(blk.cals.as_ptr());
        let has_prior = _mm256_cmp_ps(v_cal, v_zero, _CMP_GT_OQ);
        let ar = _mm256_mul_ps(
            _mm256_and_ps(_mm256_sub_ps(_mm256_set1_ps(obs_cal), v_cal), v_abs_mask),
            v_inv_sw,
        );
        let w_quad = _mm256_mul_ps(v_half, _mm256_mul_ps(ar, ar));
        let w_lin = _mm256_mul_ps(v_huber_delta, _mm256_sub_ps(ar, v_half_huber));
        let w_huber = _mm256_blendv_ps(w_quad, w_lin, _mm256_cmp_ps(ar, v_huber_delta, _CMP_GT_OQ));
        let nll_w = _mm256_blendv_ps(v_half, w_huber, has_prior);

        let best_nll = best.0;
        let v_nll = _mm256_blendv_ps(
            _mm256_set1_ps(best_nll),
            _mm256_add_ps(nll_pos, nll_w),
            in_range,
        );
        let block_min = hmin_ps_avx(v_nll);
        if block_min < best_nll {
            let eq_mask =
                _mm256_movemask_ps(_mm256_cmp_ps(v_nll, _mm256_set1_ps(block_min), _CMP_EQ_OQ))
                    as u32;
            let lane = eq_mask.trailing_zeros() as usize;
            if lane < 8 {
                let mut d2_arr = [0.0_f32; 8];
                _mm256_storeu_ps(d2_arr.as_mut_ptr(), v_d2);
                *best = (block_min, blk.row_ids[lane], d2_arr[lane]);
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    unsafe fn fast_cell_coord_avx2(v: f32) -> u32 {
        let ss = _mm_set_ss(v);
        let fl = _mm_round_ss(ss, ss, _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC);
        _mm_cvttss_si32(fl) as u32
    }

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
        cells: &[CellSpan],
        blocks: &[GridCellBlock8],
        mp: &MatchParams,
        step_ll: &mut [f32],
        particle_row: &mut [u32],
        particle_matches: &mut [u16],
        particle_d2_sum: &mut [f32],
    ) -> (f32, f32) {
        let n = px_rel.len();
        assert_eq!(py_rel.len(), n);
        assert_eq!(cos_f32.len(), n);
        assert_eq!(sin_f32.len(), n);
        assert_eq!(step_ll.len(), n);
        assert_eq!(particle_row.len(), n);
        assert_eq!(particle_matches.len(), n);
        assert_eq!(particle_d2_sum.len(), n);
        assert!(cells.len() >= (nx as usize).saturating_mul(ny as usize));

        let nx_usize = nx as usize;
        let v_max_d2 = _mm256_set1_ps(mp.max_dist_sq);
        let v_huber_sq = _mm256_set1_ps(mp.huber_pos_sq);
        let v_half_inv_sp2 = _mm256_set1_ps(0.5 * mp.inv_sigma_pos2);
        let v_inv_sp = _mm256_set1_ps(mp.inv_sigma_pos);
        let v_inv_sw = _mm256_set1_ps(mp.inv_sigma_width);
        let v_huber_delta = _mm256_set1_ps(HUBER_DELTA_F32);
        let v_half_huber = _mm256_set1_ps(HALF_HUBER_DELTA_F32);
        let v_half = _mm256_set1_ps(0.5_f32);
        let v_zero = _mm256_setzero_ps();
        let v_abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFF_FFFF_u32 as i32));

        let all_cal = obs_slice.iter().all(|o| o.has_caliper);
        let no_cal = !all_cal && obs_slice.iter().all(|o| !o.has_caliper);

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

            for obs in obs_slice {
                let wx = px + c * obs.x_m - s * obs.y_m;
                let wy = py + s * obs.x_m + c * obs.y_m;
                let mut best = (mp.outlier_nll_floor, NO_ROW, mp.max_dist_sq);

                let cx = fast_cell_coord_avx2(wx * inv_cell_m);
                let cy = fast_cell_coord_avx2(wy * inv_cell_m);
                if cx < nx && cy < ny {
                    let span = cells[(cy as usize) * nx_usize + (cx as usize)];
                    if span.slot_count > 0 {
                        let b_start = span.block_start as usize;
                        if all_cal || (!no_cal && obs.has_caliper) {
                            if span.slot_count <= 8 {
                                score_one_block_caliper_avx2(
                                    &blocks[b_start],
                                    wx,
                                    wy,
                                    obs.caliper_m,
                                    v_max_d2,
                                    v_huber_sq,
                                    v_half_inv_sp2,
                                    v_inv_sp,
                                    v_inv_sw,
                                    v_huber_delta,
                                    v_half_huber,
                                    v_half,
                                    v_zero,
                                    v_abs_mask,
                                    &mut best,
                                );
                            } else {
                                let b_count = (span.slot_count as usize).div_ceil(8);
                                score_blocks_caliper_avx2_inner(
                                    &blocks[b_start..b_start + b_count],
                                    wx,
                                    wy,
                                    obs.caliper_m,
                                    v_max_d2,
                                    v_huber_sq,
                                    v_half_inv_sp2,
                                    v_inv_sp,
                                    v_inv_sw,
                                    v_huber_delta,
                                    v_half_huber,
                                    v_half,
                                    v_zero,
                                    v_abs_mask,
                                    &mut best,
                                );
                            }
                        } else {
                            let b_count = (span.slot_count as usize).div_ceil(8);
                            score_blocks_pos_only_avx2_inner(
                                &blocks[b_start..b_start + b_count],
                                wx,
                                wy,
                                mp,
                                &mut best,
                            );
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
                        let mut found = false;
                        for entry in &mut extra_rows[..extra_len] {
                            if entry.0 == matched_row {
                                entry.1 = entry.1.saturating_add(1);
                                entry.2 += d2;
                                found = true;
                                break;
                            }
                        }
                        if !found && extra_len < extra_rows.len() {
                            extra_rows[extra_len] = (matched_row, 1, d2);
                            extra_len += 1;
                        }
                    }
                }
            }

            let (dom_row, dom_count, dom_d2) =
                resolve_dominant_row(r0, c0, d0, r1, c1, d1, &extra_rows[..extra_len]);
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

    /// SAFETY: Caller must guarantee AVX2 and FMA CPU features are available.
    #[target_feature(enable = "avx2,fma")]
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn eval_blocks_single_obs_avx2(
        blocks: &[GridCellBlock8],
        slot_count: usize,
        wx: f32,
        wy: f32,
        obs_cal: f32,
        has_cal: bool,
        mp: &MatchParams,
        best: &mut (f32, u32, f32),
    ) {
        if blocks.is_empty() || slot_count == 0 {
            return;
        }
        if has_cal {
            let v_max_d2 = _mm256_set1_ps(mp.max_dist_sq);
            let v_huber_sq = _mm256_set1_ps(mp.huber_pos_sq);
            let v_half_inv_sp2 = _mm256_set1_ps(0.5 * mp.inv_sigma_pos2);
            let v_inv_sp = _mm256_set1_ps(mp.inv_sigma_pos);
            let v_inv_sw = _mm256_set1_ps(mp.inv_sigma_width);
            let v_huber_delta = _mm256_set1_ps(HUBER_DELTA_F32);
            let v_half_huber = _mm256_set1_ps(HALF_HUBER_DELTA_F32);
            let v_half = _mm256_set1_ps(0.5_f32);
            let v_zero = _mm256_setzero_ps();
            let v_abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFF_FFFF_u32 as i32));
            score_blocks_caliper_avx2_inner(
                blocks,
                wx,
                wy,
                obs_cal,
                v_max_d2,
                v_huber_sq,
                v_half_inv_sp2,
                v_inv_sp,
                v_inv_sw,
                v_huber_delta,
                v_half_huber,
                v_half,
                v_zero,
                v_abs_mask,
                best,
            );
        } else {
            score_blocks_pos_only_avx2_inner(blocks, wx, wy, mp, best);
        }
        let _ = (eval_blocks_caliper_scalar, eval_blocks_pos_only_scalar);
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
            let large_turn =
                _mm256_movemask_ps(_mm256_cmp_ps(_mm256_and_ps(v_h, v_abs_mask), v_small_lim, _CMP_GT_OQ));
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

            for k in 0..8 {
                let idx = base + k;
                particles[idx].x_m = xs[idx];
                particles[idx].y_m = ys[idx];
                particles[idx].theta_rad = thetas_f32[idx] as f64;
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
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn project_affine_f64_avx2(
        xs: &[f64],
        ys: &[f64],
        a_ux: f64,
        a_uy: f64,
        b_u: f64,
        b_n: f64,
        out_s: &mut [f64],
        out_n: &mut [f64],
    ) {
        let n = xs.len();
        assert_eq!(ys.len(), n);
        assert_eq!(out_s.len(), n);
        assert_eq!(out_n.len(), n);

        let v_aux = _mm256_set1_pd(a_ux);
        let v_auy = _mm256_set1_pd(a_uy);
        let v_bu = _mm256_set1_pd(b_u);
        let v_bn = _mm256_set1_pd(b_n);

        let chunks = n / 4;
        for c in 0..chunks {
            let base = c * 4;
            // SAFETY: `base + 4 <= n`.
            let vx = _mm256_loadu_pd(xs.as_ptr().add(base));
            let vy = _mm256_loadu_pd(ys.as_ptr().add(base));
            let vs = _mm256_fmadd_pd(v_aux, vx, _mm256_fmadd_pd(v_auy, vy, v_bu));
            let vn = _mm256_fnmadd_pd(v_auy, vx, _mm256_fmadd_pd(v_aux, vy, v_bn));
            _mm256_storeu_pd(out_s.as_mut_ptr().add(base), vs);
            _mm256_storeu_pd(out_n.as_mut_ptr().add(base), vn);
        }
        let rem = chunks * 4;
        if rem < n {
            project_affine_f64_scalar(
                &xs[rem..],
                &ys[rem..],
                a_ux,
                a_uy,
                b_u,
                b_n,
                &mut out_s[rem..],
                &mut out_n[rem..],
            );
        }
    }

    /// SAFETY: Caller must guarantee AVX2 and FMA CPU features are available.
    #[target_feature(enable = "avx2,fma")]
    pub(crate) unsafe fn count_line_inliers_avx2(
        s: &[f32],
        n: &[f32],
        slope: f32,
        intercept: f32,
        tol: f32,
    ) -> usize {
        let len = s.len();
        assert_eq!(n.len(), len);
        let v_slope = _mm256_set1_ps(slope);
        let v_int = _mm256_set1_ps(intercept);
        let v_tol = _mm256_set1_ps(tol);
        let v_abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFF_FFFF_u32 as i32));

        let chunks = len / 8;
        let mut count = 0usize;
        for c in 0..chunks {
            let base = c * 8;
            // SAFETY: `base + 8 <= len`.
            let vs = _mm256_loadu_ps(s.as_ptr().add(base));
            let vn = _mm256_loadu_ps(n.as_ptr().add(base));
            let pred = _mm256_fmadd_ps(v_slope, vs, v_int);
            let diff = _mm256_and_ps(_mm256_sub_ps(vn, pred), v_abs_mask);
            let mask = _mm256_movemask_ps(_mm256_cmp_ps(diff, v_tol, _CMP_LE_OQ)) as u32;
            count += mask.count_ones() as usize;
        }
        let rem = chunks * 8;
        if rem < len {
            count += count_line_inliers_scalar(&s[rem..], &n[rem..], slope, intercept, tol);
        }
        count
    }

    /// SAFETY: Caller must guarantee AVX2 and FMA CPU features are available.
    #[target_feature(enable = "avx2,fma")]
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn score_mlesac_residuals_avx2(
        ds: &[f32],
        dn: &[f32],
        det_cal: &[f32],
        slot_cal: &[f32],
        inv_tol2: f32,
        inv_max_n2: f32,
        inv_cal_sigma: f32,
        mut out_rew: Option<&mut [f32]>,
    ) -> (f64, f64) {
        let len = ds.len();
        assert_eq!(dn.len(), len);
        assert_eq!(det_cal.len(), len);
        assert_eq!(slot_cal.len(), len);
        if let Some(buf) = out_rew.as_deref() {
            assert_eq!(buf.len(), len);
        }

        let v_inv_tol2 = _mm256_set1_ps(inv_tol2);
        let v_inv_n2 = _mm256_set1_ps(inv_max_n2);
        let v_inv_cal = _mm256_set1_ps(inv_cal_sigma);
        let v_1_5 = _mm256_set1_ps(1.5_f32);
        let v_2_5 = _mm256_set1_ps(2.5_f32);
        let v_0_4 = _mm256_set1_ps(0.4_f32);
        let v_0_35 = _mm256_set1_ps(0.35_f32);
        let v_0_30 = _mm256_set1_ps(0.30_f32);
        let v_1_0 = _mm256_set1_ps(1.0_f32);
        let v_0_1 = _mm256_set1_ps(0.1_f32);
        let v_zero = _mm256_setzero_ps();
        let v_abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFF_FFFF_u32 as i32));
        let use_cal = inv_cal_sigma > 0.0;

        let chunks = len / 8;
        let mut v_mlesac = _mm256_setzero_ps();
        let mut v_res = _mm256_setzero_ps();

        for c in 0..chunks {
            let base = c * 8;
            // SAFETY: `base + 8 <= len`.
            let v_ds = _mm256_loadu_ps(ds.as_ptr().add(base));
            let v_dn = _mm256_loadu_ps(dn.as_ptr().add(base));
            let v_ds2 = _mm256_mul_ps(v_ds, v_ds);
            let v_dn2 = _mm256_mul_ps(v_dn, v_dn);
            let v_err2 = _mm256_add_ps(v_ds2, v_dn2);
            let g = _mm256_fmadd_ps(v_ds2, v_inv_tol2, _mm256_mul_ps(v_dn2, v_inv_n2));
            let geom = _mm256_min_ps(g, v_1_5);

            let cal_norm2 = if use_cal {
                let v_dc = _mm256_loadu_ps(det_cal.as_ptr().add(base));
                let v_sc = _mm256_loadu_ps(slot_cal.as_ptr().add(base));
                let valid = _mm256_and_ps(
                    _mm256_cmp_ps(v_dc, v_zero, _CMP_GT_OQ),
                    _mm256_cmp_ps(v_sc, v_zero, _CMP_GT_OQ),
                );
                let diff = _mm256_mul_ps(
                    _mm256_and_ps(_mm256_sub_ps(v_dc, v_sc), v_abs_mask),
                    v_inv_cal,
                );
                let zn = _mm256_mul_ps(_mm256_min_ps(diff, v_2_5), v_0_4);
                _mm256_and_ps(_mm256_mul_ps(zn, zn), valid)
            } else {
                v_zero
            };

            let r = _mm256_fnmadd_ps(v_0_30, cal_norm2, _mm256_fnmadd_ps(v_0_35, geom, v_1_0));
            let rew = _mm256_max_ps(r, v_0_1);
            if let Some(buf) = out_rew.as_deref_mut() {
                _mm256_storeu_ps(buf.as_mut_ptr().add(base), rew);
            }
            v_mlesac = _mm256_add_ps(v_mlesac, rew);
            v_res = _mm256_add_ps(v_res, v_err2);
        }

        let mut mlesac = hsum_ps_f64_avx(v_mlesac);
        let mut res_sum = hsum_ps_f64_avx(v_res);

        let rem = chunks * 8;
        if rem < len {
            let tail_buf = out_rew.map(|b| &mut b[rem..]);
            let (tm, tr) = score_mlesac_residuals_scalar(
                &ds[rem..],
                &dn[rem..],
                &det_cal[rem..],
                &slot_cal[rem..],
                inv_tol2,
                inv_max_n2,
                inv_cal_sigma,
                tail_buf,
            );
            mlesac += tm;
            res_sum += tr;
        }

        let _ = hsum_ps_avx;
        (mlesac, res_sum)
    }

    /// SAFETY: Caller must guarantee AVX2 and FMA CPU features are available.
    #[target_feature(enable = "avx2,fma")]
    pub(crate) unsafe fn normalize_segments_avx2(
        dx: &[f64],
        dy: &[f64],
        out_len: &mut [f64],
        out_tx: &mut [f64],
        out_ty: &mut [f64],
    ) {
        let len = dx.len();
        assert_eq!(dy.len(), len);
        assert_eq!(out_len.len(), len);
        assert_eq!(out_tx.len(), len);
        assert_eq!(out_ty.len(), len);

        let chunks = len / 4;
        for c in 0..chunks {
            let base = c * 4;
            // SAFETY: `base + 4 <= len`.
            let vdx = _mm256_loadu_pd(dx.as_ptr().add(base));
            let vdy = _mm256_loadu_pd(dy.as_ptr().add(base));
            let vd2 = _mm256_fmadd_pd(vdx, vdx, _mm256_mul_pd(vdy, vdy));
            let vlen = _mm256_sqrt_pd(vd2);
            let vtx = _mm256_div_pd(vdx, vlen);
            let vty = _mm256_div_pd(vdy, vlen);
            _mm256_storeu_pd(out_len.as_mut_ptr().add(base), vlen);
            _mm256_storeu_pd(out_tx.as_mut_ptr().add(base), vtx);
            _mm256_storeu_pd(out_ty.as_mut_ptr().add(base), vty);
        }
        for i in (chunks * 4)..len {
            let d2 = dx[i] * dx[i] + dy[i] * dy[i];
            let l = _mm_cvtsd_f64(_mm_sqrt_sd(_mm_setzero_pd(), _mm_set_sd(d2)));
            out_len[i] = l;
            out_tx[i] = dx[i] / l;
            out_ty[i] = dy[i] / l;
        }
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
// x86_64 SSE4.1 kernels (4-wide f32, 2-wide f64)
// ---------------------------------------------------------------------------

#[cfg(all(
    target_arch = "x86_64",
    any(feature = "std", target_feature = "sse4.1")
))]
mod sse41 {
    use core::arch::x86_64::*;

    use super::{
        count_line_inliers_scalar, predict_particles_scalar, project_affine_f64_scalar,
        resolve_dominant_row, score_mlesac_residuals_scalar,
    };
    use crate::math::{fast_exp_neg_f32, fast_sqrt_f32, wrap_angle_f32};
    use crate::seetree::{
        CellSpan, GridCellBlock8, MatchParams, ValidObs, HALF_HUBER_DELTA_F32, HUBER_DELTA_F32,
        NO_ROW,
    };
    use crate::types::Particle;

    #[inline(always)]
    unsafe fn hmin_ps_sse(v: __m128) -> f32 {
        let m2 = _mm_min_ps(v, _mm_movehl_ps(v, v));
        let m1 = _mm_min_ss(m2, _mm_shuffle_ps(m2, m2, 0x55));
        _mm_cvtss_f32(m1)
    }

    #[inline(always)]
    unsafe fn hmax_ps_sse(v: __m128) -> f32 {
        let m2 = _mm_max_ps(v, _mm_movehl_ps(v, v));
        let m1 = _mm_max_ss(m2, _mm_shuffle_ps(m2, m2, 0x55));
        _mm_cvtss_f32(m1)
    }

    #[inline(always)]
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
        let cos_sign = _mm_castsi128_ps(_mm_slli_epi32(_mm_and_si128(_mm_add_epi32(q, one), two), 30));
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

    #[target_feature(enable = "sse4.1")]
    #[inline]
    #[allow(clippy::too_many_arguments)]
    unsafe fn score_blocks_caliper_sse41_inner(
        blocks: &[GridCellBlock8],
        slot_count: usize,
        wx: f32,
        wy: f32,
        obs_cal: f32,
        mp: &MatchParams,
        best: &mut (f32, u32, f32),
    ) {
        let v_wx = _mm_set1_ps(wx);
        let v_wy = _mm_set1_ps(wy);
        let v_obs_cal = _mm_set1_ps(obs_cal);
        let v_max_d2 = _mm_set1_ps(mp.max_dist_sq);
        let v_huber_sq = _mm_set1_ps(mp.huber_pos_sq);
        let v_half_inv_sp2 = _mm_set1_ps(0.5 * mp.inv_sigma_pos2);
        let v_inv_sp = _mm_set1_ps(mp.inv_sigma_pos);
        let v_inv_sw = _mm_set1_ps(mp.inv_sigma_width);
        let v_huber_delta = _mm_set1_ps(HUBER_DELTA_F32);
        let v_half_huber = _mm_set1_ps(HALF_HUBER_DELTA_F32);
        let v_half = _mm_set1_ps(0.5_f32);
        let v_zero = _mm_setzero_ps();
        let v_abs_mask = _mm_castsi128_ps(_mm_set1_epi32(0x7FFF_FFFF_u32 as i32));

        let mut best_nll = best.0;
        let mut best_row = best.1;
        let mut best_d2 = best.2;
        let mut rem = slot_count;

        for blk in blocks {
            let halves = if rem > 4 { 2usize } else { 1usize };
            rem = rem.saturating_sub(8);
            for h in 0..halves {
                let off = h * 4;
                // SAFETY: `off` is 0 or 4 inside `[f32; 8]`.
                let dx = _mm_sub_ps(v_wx, _mm_loadu_ps(blk.xs.as_ptr().add(off)));
                let dy = _mm_sub_ps(v_wy, _mm_loadu_ps(blk.ys.as_ptr().add(off)));
                let v_d2 = _mm_add_ps(_mm_mul_ps(dx, dx), _mm_mul_ps(dy, dy));
                let in_range = _mm_cmple_ps(v_d2, v_max_d2);
                if _mm_movemask_ps(in_range) == 0 {
                    continue;
                }

                let quad = _mm_mul_ps(v_d2, v_half_inv_sp2);
                let gt_huber = _mm_cmpgt_ps(v_d2, v_huber_sq);
                let nll_pos = if _mm_movemask_ps(_mm_and_ps(in_range, gt_huber)) != 0 {
                    let lin = _mm_mul_ps(
                        v_huber_delta,
                        _mm_sub_ps(_mm_mul_ps(_mm_sqrt_ps(v_d2), v_inv_sp), v_half_huber),
                    );
                    _mm_blendv_ps(quad, lin, gt_huber)
                } else {
                    quad
                };

                let v_cal = _mm_loadu_ps(blk.cals.as_ptr().add(off));
                let has_prior = _mm_cmpgt_ps(v_cal, v_zero);
                let ar = _mm_mul_ps(
                    _mm_and_ps(_mm_sub_ps(v_obs_cal, v_cal), v_abs_mask),
                    v_inv_sw,
                );
                let w_quad = _mm_mul_ps(v_half, _mm_mul_ps(ar, ar));
                let w_lin = _mm_mul_ps(v_huber_delta, _mm_sub_ps(ar, v_half_huber));
                let w_huber = _mm_blendv_ps(w_quad, w_lin, _mm_cmpgt_ps(ar, v_huber_delta));
                let nll_w = _mm_blendv_ps(v_half, w_huber, has_prior);

                let v_best = _mm_set1_ps(best_nll);
                let v_nll = _mm_blendv_ps(v_best, _mm_add_ps(nll_pos, nll_w), in_range);
                let block_min = hmin_ps_sse(v_nll);
                if block_min < best_nll {
                    let eq_mask =
                        _mm_movemask_ps(_mm_cmpeq_ps(v_nll, _mm_set1_ps(block_min))) as u32;
                    let lane = eq_mask.trailing_zeros() as usize;
                    if lane < 4 {
                        let mut d2_arr = [0.0_f32; 4];
                        _mm_storeu_ps(d2_arr.as_mut_ptr(), v_d2);
                        best_nll = block_min;
                        best_row = blk.row_ids[off + lane];
                        best_d2 = d2_arr[lane];
                    }
                }
            }
        }

        *best = (best_nll, best_row, best_d2);
    }

    #[target_feature(enable = "sse4.1")]
    #[inline]
    unsafe fn score_blocks_pos_only_sse41_inner(
        blocks: &[GridCellBlock8],
        slot_count: usize,
        wx: f32,
        wy: f32,
        mp: &MatchParams,
        best: &mut (f32, u32, f32),
    ) {
        let v_wx = _mm_set1_ps(wx);
        let v_wy = _mm_set1_ps(wy);
        let mut best_local_d2 = best.2;
        let mut found_row = best.1;
        let mut rem = slot_count;

        for blk in blocks {
            let halves = if rem > 4 { 2usize } else { 1usize };
            rem = rem.saturating_sub(8);
            for h in 0..halves {
                let off = h * 4;
                // SAFETY: `off` is 0 or 4 inside `[f32; 8]`.
                let dx = _mm_sub_ps(v_wx, _mm_loadu_ps(blk.xs.as_ptr().add(off)));
                let dy = _mm_sub_ps(v_wy, _mm_loadu_ps(blk.ys.as_ptr().add(off)));
                let v_d2 = _mm_add_ps(_mm_mul_ps(dx, dx), _mm_mul_ps(dy, dy));
                let block_min_d2 = hmin_ps_sse(v_d2);
                if block_min_d2 < best_local_d2 {
                    let eq_mask =
                        _mm_movemask_ps(_mm_cmpeq_ps(v_d2, _mm_set1_ps(block_min_d2))) as u32;
                    let lane = eq_mask.trailing_zeros() as usize;
                    if lane < 4 {
                        best_local_d2 = block_min_d2;
                        found_row = blk.row_ids[off + lane];
                    }
                }
            }
        }

        if found_row != best.1 || best_local_d2 < best.2 {
            let nll_pos = if best_local_d2 <= mp.huber_pos_sq {
                0.5 * best_local_d2 * mp.inv_sigma_pos2
            } else {
                HUBER_DELTA_F32
                    * (fast_sqrt_f32(best_local_d2) * mp.inv_sigma_pos - HALF_HUBER_DELTA_F32)
            };
            if nll_pos < best.0 {
                *best = (nll_pos, found_row, best_local_d2);
            }
        }
    }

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
        cells: &[CellSpan],
        blocks: &[GridCellBlock8],
        mp: &MatchParams,
        step_ll: &mut [f32],
        particle_row: &mut [u32],
        particle_matches: &mut [u16],
        particle_d2_sum: &mut [f32],
    ) -> (f32, f32) {
        let n = px_rel.len();
        assert_eq!(py_rel.len(), n);
        assert_eq!(cos_f32.len(), n);
        assert_eq!(sin_f32.len(), n);
        assert_eq!(step_ll.len(), n);
        assert_eq!(particle_row.len(), n);
        assert_eq!(particle_matches.len(), n);
        assert_eq!(particle_d2_sum.len(), n);
        assert!(cells.len() >= (nx as usize).saturating_mul(ny as usize));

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

            for obs in obs_slice {
                let wx = px + c * obs.x_m - s * obs.y_m;
                let wy = py + s * obs.x_m + c * obs.y_m;
                let mut best = (mp.outlier_nll_floor, NO_ROW, mp.max_dist_sq);

                if wx >= 0.0 && wy >= 0.0 {
                    let cx = (wx * inv_cell_m) as u32;
                    let cy = (wy * inv_cell_m) as u32;
                    if cx < nx && cy < ny {
                        let span = cells[(cy as usize) * nx_usize + (cx as usize)];
                        if span.slot_count > 0 {
                            let b_start = span.block_start as usize;
                            let b_count = (span.slot_count as usize).div_ceil(8);
                            let slice = &blocks[b_start..b_start + b_count];
                            if obs.has_caliper {
                                score_blocks_caliper_sse41_inner(
                                    slice,
                                    span.slot_count as usize,
                                    wx,
                                    wy,
                                    obs.caliper_m,
                                    mp,
                                    &mut best,
                                );
                            } else {
                                score_blocks_pos_only_sse41_inner(
                                    slice,
                                    span.slot_count as usize,
                                    wx,
                                    wy,
                                    mp,
                                    &mut best,
                                );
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
                        let mut found = false;
                        for entry in &mut extra_rows[..extra_len] {
                            if entry.0 == matched_row {
                                entry.1 = entry.1.saturating_add(1);
                                entry.2 += d2;
                                found = true;
                                break;
                            }
                        }
                        if !found && extra_len < extra_rows.len() {
                            extra_rows[extra_len] = (matched_row, 1, d2);
                            extra_len += 1;
                        }
                    }
                }
            }

            let (dom_row, dom_count, dom_d2) =
                resolve_dominant_row(r0, c0, d0, r1, c1, d1, &extra_rows[..extra_len]);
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

    /// SAFETY: Caller must guarantee SSE4.1 CPU feature is available.
    #[target_feature(enable = "sse4.1")]
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn eval_blocks_single_obs_sse41(
        blocks: &[GridCellBlock8],
        slot_count: usize,
        wx: f32,
        wy: f32,
        obs_cal: f32,
        has_cal: bool,
        mp: &MatchParams,
        best: &mut (f32, u32, f32),
    ) {
        if blocks.is_empty() || slot_count == 0 {
            return;
        }
        if has_cal {
            score_blocks_caliper_sse41_inner(blocks, slot_count, wx, wy, obs_cal, mp, best);
        } else {
            score_blocks_pos_only_sse41_inner(blocks, slot_count, wx, wy, mp, best);
        }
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
            v_xm_pd = _mm_add_pd(v_xm_pd, _mm_mul_pd(w_lo, _mm_loadu_pd(xs.as_ptr().add(base))));
            v_xm_pd = _mm_add_pd(v_xm_pd, _mm_mul_pd(w_hi, _mm_loadu_pd(xs.as_ptr().add(base + 2))));
            v_ym_pd = _mm_add_pd(v_ym_pd, _mm_mul_pd(w_lo, _mm_loadu_pd(ys.as_ptr().add(base))));
            v_ym_pd = _mm_add_pd(v_ym_pd, _mm_mul_pd(w_hi, _mm_loadu_pd(ys.as_ptr().add(base + 2))));
            v_sm = _mm_add_ps(v_sm, _mm_mul_ps(w, _mm_loadu_ps(sin_f32.as_ptr().add(base))));
            v_cm = _mm_add_ps(v_cm, _mm_mul_ps(w, _mm_loadu_ps(cos_f32.as_ptr().add(base))));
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
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn project_affine_f64_sse41(
        xs: &[f64],
        ys: &[f64],
        a_ux: f64,
        a_uy: f64,
        b_u: f64,
        b_n: f64,
        out_s: &mut [f64],
        out_n: &mut [f64],
    ) {
        let n = xs.len();
        assert_eq!(ys.len(), n);
        assert_eq!(out_s.len(), n);
        assert_eq!(out_n.len(), n);

        let v_aux = _mm_set1_pd(a_ux);
        let v_auy = _mm_set1_pd(a_uy);
        let v_bu = _mm_set1_pd(b_u);
        let v_bn = _mm_set1_pd(b_n);

        let chunks = n / 2;
        for c in 0..chunks {
            let base = c * 2;
            // SAFETY: `base + 2 <= n`.
            let vx = _mm_loadu_pd(xs.as_ptr().add(base));
            let vy = _mm_loadu_pd(ys.as_ptr().add(base));
            let vs = _mm_add_pd(_mm_add_pd(_mm_mul_pd(v_aux, vx), _mm_mul_pd(v_auy, vy)), v_bu);
            let vn = _mm_add_pd(_mm_sub_pd(_mm_mul_pd(v_aux, vy), _mm_mul_pd(v_auy, vx)), v_bn);
            _mm_storeu_pd(out_s.as_mut_ptr().add(base), vs);
            _mm_storeu_pd(out_n.as_mut_ptr().add(base), vn);
        }
        let rem = chunks * 2;
        if rem < n {
            project_affine_f64_scalar(
                &xs[rem..],
                &ys[rem..],
                a_ux,
                a_uy,
                b_u,
                b_n,
                &mut out_s[rem..],
                &mut out_n[rem..],
            );
        }
    }

    /// SAFETY: Caller must guarantee SSE4.1 CPU feature is available.
    #[target_feature(enable = "sse4.1")]
    pub(crate) unsafe fn count_line_inliers_sse41(
        s: &[f32],
        n: &[f32],
        slope: f32,
        intercept: f32,
        tol: f32,
    ) -> usize {
        let len = s.len();
        assert_eq!(n.len(), len);
        let v_slope = _mm_set1_ps(slope);
        let v_int = _mm_set1_ps(intercept);
        let v_tol = _mm_set1_ps(tol);
        let v_abs_mask = _mm_castsi128_ps(_mm_set1_epi32(0x7FFF_FFFF_u32 as i32));

        let chunks = len / 4;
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
        let rem = chunks * 4;
        if rem < len {
            count += count_line_inliers_scalar(&s[rem..], &n[rem..], slope, intercept, tol);
        }
        count
    }

    /// SAFETY: Caller must guarantee SSE4.1 CPU feature is available.
    #[target_feature(enable = "sse4.1")]
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn score_mlesac_residuals_sse41(
        ds: &[f32],
        dn: &[f32],
        det_cal: &[f32],
        slot_cal: &[f32],
        inv_tol2: f32,
        inv_max_n2: f32,
        inv_cal_sigma: f32,
        mut out_rew: Option<&mut [f32]>,
    ) -> (f64, f64) {
        let len = ds.len();
        assert_eq!(dn.len(), len);
        assert_eq!(det_cal.len(), len);
        assert_eq!(slot_cal.len(), len);
        if let Some(buf) = out_rew.as_deref() {
            assert_eq!(buf.len(), len);
        }

        let v_inv_tol2 = _mm_set1_ps(inv_tol2);
        let v_inv_n2 = _mm_set1_ps(inv_max_n2);
        let v_inv_cal = _mm_set1_ps(inv_cal_sigma);
        let v_1_5 = _mm_set1_ps(1.5_f32);
        let v_2_5 = _mm_set1_ps(2.5_f32);
        let v_0_4 = _mm_set1_ps(0.4_f32);
        let v_0_35 = _mm_set1_ps(0.35_f32);
        let v_0_30 = _mm_set1_ps(0.30_f32);
        let v_1_0 = _mm_set1_ps(1.0_f32);
        let v_0_1 = _mm_set1_ps(0.1_f32);
        let v_zero = _mm_setzero_ps();
        let v_abs_mask = _mm_castsi128_ps(_mm_set1_epi32(0x7FFF_FFFF_u32 as i32));
        let use_cal = inv_cal_sigma > 0.0;

        let chunks = len / 4;
        let mut v_mlesac = _mm_setzero_ps();
        let mut v_res = _mm_setzero_ps();

        for c in 0..chunks {
            let base = c * 4;
            // SAFETY: `base + 4 <= len`.
            let v_ds = _mm_loadu_ps(ds.as_ptr().add(base));
            let v_dn = _mm_loadu_ps(dn.as_ptr().add(base));
            let v_ds2 = _mm_mul_ps(v_ds, v_ds);
            let v_dn2 = _mm_mul_ps(v_dn, v_dn);
            let v_err2 = _mm_add_ps(v_ds2, v_dn2);
            let g = _mm_add_ps(_mm_mul_ps(v_ds2, v_inv_tol2), _mm_mul_ps(v_dn2, v_inv_n2));
            let geom = _mm_min_ps(g, v_1_5);

            let cal_norm2 = if use_cal {
                let v_dc = _mm_loadu_ps(det_cal.as_ptr().add(base));
                let v_sc = _mm_loadu_ps(slot_cal.as_ptr().add(base));
                let valid = _mm_and_ps(_mm_cmpgt_ps(v_dc, v_zero), _mm_cmpgt_ps(v_sc, v_zero));
                let diff = _mm_mul_ps(_mm_and_ps(_mm_sub_ps(v_dc, v_sc), v_abs_mask), v_inv_cal);
                let zn = _mm_mul_ps(_mm_min_ps(diff, v_2_5), v_0_4);
                _mm_and_ps(_mm_mul_ps(zn, zn), valid)
            } else {
                v_zero
            };

            let r = _mm_sub_ps(
                _mm_sub_ps(v_1_0, _mm_mul_ps(v_0_35, geom)),
                _mm_mul_ps(v_0_30, cal_norm2),
            );
            let rew = _mm_max_ps(r, v_0_1);
            if let Some(buf) = out_rew.as_deref_mut() {
                _mm_storeu_ps(buf.as_mut_ptr().add(base), rew);
            }
            v_mlesac = _mm_add_ps(v_mlesac, rew);
            v_res = _mm_add_ps(v_res, v_err2);
        }

        let mut mlesac = hsum_ps_f64_sse(v_mlesac);
        let mut res_sum = hsum_ps_f64_sse(v_res);

        let rem = chunks * 4;
        if rem < len {
            let tail_buf = out_rew.map(|b| &mut b[rem..]);
            let (tm, tr) = score_mlesac_residuals_scalar(
                &ds[rem..],
                &dn[rem..],
                &det_cal[rem..],
                &slot_cal[rem..],
                inv_tol2,
                inv_max_n2,
                inv_cal_sigma,
                tail_buf,
            );
            mlesac += tm;
            res_sum += tr;
        }
        (mlesac, res_sum)
    }

    /// SAFETY: Caller must guarantee SSE4.1 CPU feature is available.
    #[target_feature(enable = "sse4.1")]
    pub(crate) unsafe fn normalize_segments_sse41(
        dx: &[f64],
        dy: &[f64],
        out_len: &mut [f64],
        out_tx: &mut [f64],
        out_ty: &mut [f64],
    ) {
        let len = dx.len();
        assert_eq!(dy.len(), len);
        assert_eq!(out_len.len(), len);
        assert_eq!(out_tx.len(), len);
        assert_eq!(out_ty.len(), len);

        let chunks = len / 2;
        for c in 0..chunks {
            let base = c * 2;
            // SAFETY: `base + 2 <= len`.
            let vdx = _mm_loadu_pd(dx.as_ptr().add(base));
            let vdy = _mm_loadu_pd(dy.as_ptr().add(base));
            let vlen = _mm_sqrt_pd(_mm_add_pd(_mm_mul_pd(vdx, vdx), _mm_mul_pd(vdy, vdy)));
            _mm_storeu_pd(out_len.as_mut_ptr().add(base), vlen);
            _mm_storeu_pd(out_tx.as_mut_ptr().add(base), _mm_div_pd(vdx, vlen));
            _mm_storeu_pd(out_ty.as_mut_ptr().add(base), _mm_div_pd(vdy, vlen));
        }
        for i in (chunks * 2)..len {
            let d2 = dx[i] * dx[i] + dy[i] * dy[i];
            let l = _mm_cvtsd_f64(_mm_sqrt_sd(_mm_setzero_pd(), _mm_set_sd(d2)));
            out_len[i] = l;
            out_tx[i] = dx[i] / l;
            out_ty[i] = dy[i] / l;
        }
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
// AArch64 NEON kernels (4-wide f32, 2-wide f64)
// ---------------------------------------------------------------------------

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
mod neon {
    use core::arch::aarch64::*;

    use super::{
        count_line_inliers_scalar, predict_particles_scalar, project_affine_f64_scalar,
        resolve_dominant_row, score_mlesac_residuals_scalar,
    };
    use crate::math::{fast_exp_neg_f32, fast_sqrt_f32, wrap_angle_f32};
    use crate::seetree::{
        CellSpan, GridCellBlock8, MatchParams, ValidObs, HALF_HUBER_DELTA_F32, HUBER_DELTA_F32,
        NO_ROW,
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

    #[inline]
    #[allow(clippy::too_many_arguments)]
    unsafe fn score_blocks_caliper_neon_inner(
        blocks: &[GridCellBlock8],
        slot_count: usize,
        wx: f32,
        wy: f32,
        obs_cal: f32,
        mp: &MatchParams,
        best: &mut (f32, u32, f32),
    ) {
        let v_wx = vdupq_n_f32(wx);
        let v_wy = vdupq_n_f32(wy);
        let v_obs_cal = vdupq_n_f32(obs_cal);
        let v_max_d2 = vdupq_n_f32(mp.max_dist_sq);
        let v_huber_sq = vdupq_n_f32(mp.huber_pos_sq);
        let v_half_inv_sp2 = vdupq_n_f32(0.5 * mp.inv_sigma_pos2);
        let v_inv_sp = vdupq_n_f32(mp.inv_sigma_pos);
        let v_inv_sw = vdupq_n_f32(mp.inv_sigma_width);
        let v_huber_delta = vdupq_n_f32(HUBER_DELTA_F32);
        let v_half_huber = vdupq_n_f32(HALF_HUBER_DELTA_F32);
        let v_half = vdupq_n_f32(0.5_f32);
        let v_zero = vdupq_n_f32(0.0_f32);

        let mut best_nll = best.0;
        let mut best_row = best.1;
        let mut best_d2 = best.2;
        let mut rem = slot_count;

        for blk in blocks {
            let halves = if rem > 4 { 2usize } else { 1usize };
            rem = rem.saturating_sub(8);
            for h in 0..halves {
                let off = h * 4;
                // SAFETY: `off` is 0 or 4 inside `[f32; 8]`.
                let dx = vsubq_f32(v_wx, vld1q_f32(blk.xs.as_ptr().add(off)));
                let dy = vsubq_f32(v_wy, vld1q_f32(blk.ys.as_ptr().add(off)));
                let v_d2 = vfmaq_f32(vmulq_f32(dy, dy), dx, dx);
                let in_range = vcleq_f32(v_d2, v_max_d2);
                if vmaxvq_u32(in_range) == 0 {
                    continue;
                }

                let quad = vmulq_f32(v_d2, v_half_inv_sp2);
                let gt_huber = vcgtq_f32(v_d2, v_huber_sq);
                let nll_pos = if vmaxvq_u32(vandq_u32(in_range, gt_huber)) != 0 {
                    let lin = vmulq_f32(
                        v_huber_delta,
                        vsubq_f32(vmulq_f32(vsqrtq_f32(v_d2), v_inv_sp), v_half_huber),
                    );
                    vbslq_f32(gt_huber, lin, quad)
                } else {
                    quad
                };

                let v_cal = vld1q_f32(blk.cals.as_ptr().add(off));
                let has_prior = vcgtq_f32(v_cal, v_zero);
                let ar = vmulq_f32(vabdq_f32(v_obs_cal, v_cal), v_inv_sw);
                let w_quad = vmulq_f32(v_half, vmulq_f32(ar, ar));
                let w_lin = vmulq_f32(v_huber_delta, vsubq_f32(ar, v_half_huber));
                let w_huber = vbslq_f32(vcgtq_f32(ar, v_huber_delta), w_lin, w_quad);
                let nll_w = vbslq_f32(has_prior, w_huber, v_half);

                let v_best = vdupq_n_f32(best_nll);
                let v_nll = vbslq_f32(in_range, vaddq_f32(nll_pos, nll_w), v_best);
                let block_min = vminvq_f32(v_nll);
                if block_min < best_nll {
                    let mut nll_arr = [0.0_f32; 4];
                    let mut d2_arr = [0.0_f32; 4];
                    vst1q_f32(nll_arr.as_mut_ptr(), v_nll);
                    vst1q_f32(d2_arr.as_mut_ptr(), v_d2);
                    for lane in 0..4 {
                        if nll_arr[lane] == block_min {
                            best_nll = block_min;
                            best_row = blk.row_ids[off + lane];
                            best_d2 = d2_arr[lane];
                            break;
                        }
                    }
                }
            }
        }
        *best = (best_nll, best_row, best_d2);
    }

    #[inline]
    unsafe fn score_blocks_pos_only_neon_inner(
        blocks: &[GridCellBlock8],
        slot_count: usize,
        wx: f32,
        wy: f32,
        mp: &MatchParams,
        best: &mut (f32, u32, f32),
    ) {
        let v_wx = vdupq_n_f32(wx);
        let v_wy = vdupq_n_f32(wy);
        let mut best_local_d2 = best.2;
        let mut found_row = best.1;
        let mut rem = slot_count;

        for blk in blocks {
            let halves = if rem > 4 { 2usize } else { 1usize };
            rem = rem.saturating_sub(8);
            for h in 0..halves {
                let off = h * 4;
                // SAFETY: `off` is 0 or 4 inside `[f32; 8]`.
                let dx = vsubq_f32(v_wx, vld1q_f32(blk.xs.as_ptr().add(off)));
                let dy = vsubq_f32(v_wy, vld1q_f32(blk.ys.as_ptr().add(off)));
                let v_d2 = vfmaq_f32(vmulq_f32(dy, dy), dx, dx);
                let block_min_d2 = vminvq_f32(v_d2);
                if block_min_d2 < best_local_d2 {
                    let mut d2_arr = [0.0_f32; 4];
                    vst1q_f32(d2_arr.as_mut_ptr(), v_d2);
                    for lane in 0..4 {
                        if d2_arr[lane] == block_min_d2 {
                            best_local_d2 = block_min_d2;
                            found_row = blk.row_ids[off + lane];
                            break;
                        }
                    }
                }
            }
        }

        if found_row != best.1 || best_local_d2 < best.2 {
            let nll_pos = if best_local_d2 <= mp.huber_pos_sq {
                0.5 * best_local_d2 * mp.inv_sigma_pos2
            } else {
                HUBER_DELTA_F32
                    * (fast_sqrt_f32(best_local_d2) * mp.inv_sigma_pos - HALF_HUBER_DELTA_F32)
            };
            if nll_pos < best.0 {
                *best = (nll_pos, found_row, best_local_d2);
            }
        }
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
        cells: &[CellSpan],
        blocks: &[GridCellBlock8],
        mp: &MatchParams,
        step_ll: &mut [f32],
        particle_row: &mut [u32],
        particle_matches: &mut [u16],
        particle_d2_sum: &mut [f32],
    ) -> (f32, f32) {
        let n = px_rel.len();
        assert_eq!(py_rel.len(), n);
        assert_eq!(cos_f32.len(), n);
        assert_eq!(sin_f32.len(), n);
        assert_eq!(step_ll.len(), n);
        assert_eq!(particle_row.len(), n);
        assert_eq!(particle_matches.len(), n);
        assert_eq!(particle_d2_sum.len(), n);
        assert!(cells.len() >= (nx as usize).saturating_mul(ny as usize));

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

            for obs in obs_slice {
                let wx = px + c * obs.x_m - s * obs.y_m;
                let wy = py + s * obs.x_m + c * obs.y_m;
                let mut best = (mp.outlier_nll_floor, NO_ROW, mp.max_dist_sq);

                if wx >= 0.0 && wy >= 0.0 {
                    let cx = (wx * inv_cell_m) as u32;
                    let cy = (wy * inv_cell_m) as u32;
                    if cx < nx && cy < ny {
                        let span = cells[(cy as usize) * nx_usize + (cx as usize)];
                        if span.slot_count > 0 {
                            let b_start = span.block_start as usize;
                            let b_count = (span.slot_count as usize).div_ceil(8);
                            let slice = &blocks[b_start..b_start + b_count];
                            if obs.has_caliper {
                                score_blocks_caliper_neon_inner(
                                    slice,
                                    span.slot_count as usize,
                                    wx,
                                    wy,
                                    obs.caliper_m,
                                    mp,
                                    &mut best,
                                );
                            } else {
                                score_blocks_pos_only_neon_inner(
                                    slice,
                                    span.slot_count as usize,
                                    wx,
                                    wy,
                                    mp,
                                    &mut best,
                                );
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
                        let mut found = false;
                        for entry in &mut extra_rows[..extra_len] {
                            if entry.0 == matched_row {
                                entry.1 = entry.1.saturating_add(1);
                                entry.2 += d2;
                                found = true;
                                break;
                            }
                        }
                        if !found && extra_len < extra_rows.len() {
                            extra_rows[extra_len] = (matched_row, 1, d2);
                            extra_len += 1;
                        }
                    }
                }
            }

            let (dom_row, dom_count, dom_d2) =
                resolve_dominant_row(r0, c0, d0, r1, c1, d1, &extra_rows[..extra_len]);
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
    pub(crate) unsafe fn eval_blocks_single_obs_neon(
        blocks: &[GridCellBlock8],
        slot_count: usize,
        wx: f32,
        wy: f32,
        obs_cal: f32,
        has_cal: bool,
        mp: &MatchParams,
        best: &mut (f32, u32, f32),
    ) {
        if blocks.is_empty() || slot_count == 0 {
            return;
        }
        if has_cal {
            score_blocks_caliper_neon_inner(blocks, slot_count, wx, wy, obs_cal, mp, best);
        } else {
            score_blocks_pos_only_neon_inner(blocks, slot_count, wx, wy, mp, best);
        }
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

            let x_lo = vaddq_f64(vld1q_f64(xs.as_ptr().add(base)), vcvt_f64_f32(vget_low_f32(v_dx)));
            let x_hi = vaddq_f64(
                vld1q_f64(xs.as_ptr().add(base + 2)),
                vcvt_f64_f32(vget_high_f32(v_dx)),
            );
            let y_lo = vaddq_f64(vld1q_f64(ys.as_ptr().add(base)), vcvt_f64_f32(vget_low_f32(v_dy)));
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

    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn project_affine_f64_neon(
        xs: &[f64],
        ys: &[f64],
        a_ux: f64,
        a_uy: f64,
        b_u: f64,
        b_n: f64,
        out_s: &mut [f64],
        out_n: &mut [f64],
    ) {
        let n = xs.len();
        assert_eq!(ys.len(), n);
        assert_eq!(out_s.len(), n);
        assert_eq!(out_n.len(), n);
        let v_aux = vdupq_n_f64(a_ux);
        let v_auy = vdupq_n_f64(a_uy);
        let v_bu = vdupq_n_f64(b_u);
        let v_bn = vdupq_n_f64(b_n);

        let chunks = n / 2;
        for c in 0..chunks {
            let base = c * 2;
            // SAFETY: `base + 2 <= n`.
            let vx = vld1q_f64(xs.as_ptr().add(base));
            let vy = vld1q_f64(ys.as_ptr().add(base));
            let vs = vfmaq_f64(vfmaq_f64(v_bu, v_auy, vy), v_aux, vx);
            let vn = vfmsq_f64(vfmaq_f64(v_bn, v_aux, vy), v_auy, vx);
            vst1q_f64(out_s.as_mut_ptr().add(base), vs);
            vst1q_f64(out_n.as_mut_ptr().add(base), vn);
        }
        let rem = chunks * 2;
        if rem < n {
            project_affine_f64_scalar(
                &xs[rem..],
                &ys[rem..],
                a_ux,
                a_uy,
                b_u,
                b_n,
                &mut out_s[rem..],
                &mut out_n[rem..],
            );
        }
    }

    pub(crate) unsafe fn count_line_inliers_neon(
        s: &[f32],
        n: &[f32],
        slope: f32,
        intercept: f32,
        tol: f32,
    ) -> usize {
        let len = s.len();
        assert_eq!(n.len(), len);
        let v_slope = vdupq_n_f32(slope);
        let v_int = vdupq_n_f32(intercept);
        let v_tol = vdupq_n_f32(tol);
        let chunks = len / 4;
        let mut count = 0usize;
        for c in 0..chunks {
            let base = c * 4;
            // SAFETY: `base + 4 <= len`.
            let pred = vfmaq_f32(v_int, v_slope, vld1q_f32(s.as_ptr().add(base)));
            let diff = vabdq_f32(vld1q_f32(n.as_ptr().add(base)), pred);
            let mask = vcleq_f32(diff, v_tol);
            count += (vaddvq_u32(vshrq_n_u32(mask, 31))) as usize;
        }
        let rem = chunks * 4;
        if rem < len {
            count += count_line_inliers_scalar(&s[rem..], &n[rem..], slope, intercept, tol);
        }
        count
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn score_mlesac_residuals_neon(
        ds: &[f32],
        dn: &[f32],
        det_cal: &[f32],
        slot_cal: &[f32],
        inv_tol2: f32,
        inv_max_n2: f32,
        inv_cal_sigma: f32,
        mut out_rew: Option<&mut [f32]>,
    ) -> (f64, f64) {
        let len = ds.len();
        assert_eq!(dn.len(), len);
        assert_eq!(det_cal.len(), len);
        assert_eq!(slot_cal.len(), len);
        if let Some(buf) = out_rew.as_deref() {
            assert_eq!(buf.len(), len);
        }
        let v_inv_tol2 = vdupq_n_f32(inv_tol2);
        let v_inv_n2 = vdupq_n_f32(inv_max_n2);
        let v_inv_cal = vdupq_n_f32(inv_cal_sigma);
        let v_1_5 = vdupq_n_f32(1.5_f32);
        let v_2_5 = vdupq_n_f32(2.5_f32);
        let v_0_4 = vdupq_n_f32(0.4_f32);
        let v_0_35 = vdupq_n_f32(0.35_f32);
        let v_0_30 = vdupq_n_f32(0.30_f32);
        let v_1_0 = vdupq_n_f32(1.0_f32);
        let v_0_1 = vdupq_n_f32(0.1_f32);
        let v_zero = vdupq_n_f32(0.0_f32);
        let use_cal = inv_cal_sigma > 0.0;

        let chunks = len / 4;
        let mut v_mlesac = vdupq_n_f32(0.0_f32);
        let mut v_res = vdupq_n_f32(0.0_f32);
        for c in 0..chunks {
            let base = c * 4;
            // SAFETY: `base + 4 <= len`.
            let v_ds = vld1q_f32(ds.as_ptr().add(base));
            let v_dn = vld1q_f32(dn.as_ptr().add(base));
            let v_ds2 = vmulq_f32(v_ds, v_ds);
            let v_dn2 = vmulq_f32(v_dn, v_dn);
            let v_err2 = vaddq_f32(v_ds2, v_dn2);
            let g = vfmaq_f32(vmulq_f32(v_dn2, v_inv_n2), v_ds2, v_inv_tol2);
            let geom = vminq_f32(g, v_1_5);

            let cal_norm2 = if use_cal {
                let v_dc = vld1q_f32(det_cal.as_ptr().add(base));
                let v_sc = vld1q_f32(slot_cal.as_ptr().add(base));
                let valid = vandq_u32(vcgtq_f32(v_dc, v_zero), vcgtq_f32(v_sc, v_zero));
                let diff = vmulq_f32(vabdq_f32(v_dc, v_sc), v_inv_cal);
                let zn = vmulq_f32(vminq_f32(diff, v_2_5), v_0_4);
                vbslq_f32(valid, vmulq_f32(zn, zn), v_zero)
            } else {
                v_zero
            };

            let r = vfmsq_f32(vfmsq_f32(v_1_0, v_0_35, geom), v_0_30, cal_norm2);
            let rew = vmaxq_f32(r, v_0_1);
            if let Some(buf) = out_rew.as_deref_mut() {
                vst1q_f32(buf.as_mut_ptr().add(base), rew);
            }
            v_mlesac = vaddq_f32(v_mlesac, rew);
            v_res = vaddq_f32(v_res, v_err2);
        }

        let mut mlesac = hsum_f32_f64_neon(v_mlesac);
        let mut res_sum = hsum_f32_f64_neon(v_res);
        let rem = chunks * 4;
        if rem < len {
            let tail_buf = out_rew.map(|b| &mut b[rem..]);
            let (tm, tr) = score_mlesac_residuals_scalar(
                &ds[rem..],
                &dn[rem..],
                &det_cal[rem..],
                &slot_cal[rem..],
                inv_tol2,
                inv_max_n2,
                inv_cal_sigma,
                tail_buf,
            );
            mlesac += tm;
            res_sum += tr;
        }
        (mlesac, res_sum)
    }

    pub(crate) unsafe fn normalize_segments_neon(
        dx: &[f64],
        dy: &[f64],
        out_len: &mut [f64],
        out_tx: &mut [f64],
        out_ty: &mut [f64],
    ) {
        let len = dx.len();
        assert_eq!(dy.len(), len);
        assert_eq!(out_len.len(), len);
        assert_eq!(out_tx.len(), len);
        assert_eq!(out_ty.len(), len);
        let chunks = len / 2;
        for c in 0..chunks {
            let base = c * 2;
            // SAFETY: `base + 2 <= len`.
            let vdx = vld1q_f64(dx.as_ptr().add(base));
            let vdy = vld1q_f64(dy.as_ptr().add(base));
            let vlen = vsqrtq_f64(vfmaq_f64(vmulq_f64(vdy, vdy), vdx, vdx));
            vst1q_f64(out_len.as_mut_ptr().add(base), vlen);
            vst1q_f64(out_tx.as_mut_ptr().add(base), vdivq_f64(vdx, vlen));
            vst1q_f64(out_ty.as_mut_ptr().add(base), vdivq_f64(vdy, vlen));
        }
        for i in (chunks * 2)..len {
            let l = libm::sqrt(dx[i] * dx[i] + dy[i] * dy[i]);
            out_len[i] = l;
            out_tx[i] = dx[i] / l;
            out_ty[i] = dy[i] / l;
        }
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
// WASM32 SIMD128 kernels (4-wide f32, 2-wide f64)
// ---------------------------------------------------------------------------

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod wasm128 {
    use core::arch::wasm32::*;

    use super::{
        count_line_inliers_scalar, predict_particles_scalar, project_affine_f64_scalar,
        resolve_dominant_row, score_mlesac_residuals_scalar,
    };
    use crate::math::{fast_exp_neg_f32, fast_sqrt_f32, wrap_angle_f32};
    use crate::seetree::{
        CellSpan, GridCellBlock8, MatchParams, ValidObs, HALF_HUBER_DELTA_F32, HUBER_DELTA_F32,
        NO_ROW,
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

    #[inline]
    #[allow(clippy::too_many_arguments)]
    unsafe fn score_blocks_caliper_wasm_inner(
        blocks: &[GridCellBlock8],
        slot_count: usize,
        wx: f32,
        wy: f32,
        obs_cal: f32,
        mp: &MatchParams,
        best: &mut (f32, u32, f32),
    ) {
        let v_wx = f32x4_splat(wx);
        let v_wy = f32x4_splat(wy);
        let v_obs_cal = f32x4_splat(obs_cal);
        let v_max_d2 = f32x4_splat(mp.max_dist_sq);
        let v_huber_sq = f32x4_splat(mp.huber_pos_sq);
        let v_half_inv_sp2 = f32x4_splat(0.5 * mp.inv_sigma_pos2);
        let v_inv_sp = f32x4_splat(mp.inv_sigma_pos);
        let v_inv_sw = f32x4_splat(mp.inv_sigma_width);
        let v_huber_delta = f32x4_splat(HUBER_DELTA_F32);
        let v_half_huber = f32x4_splat(HALF_HUBER_DELTA_F32);
        let v_half = f32x4_splat(0.5_f32);
        let v_zero = f32x4_splat(0.0_f32);

        let mut best_nll = best.0;
        let mut best_row = best.1;
        let mut best_d2 = best.2;
        let mut rem = slot_count;

        for blk in blocks {
            let halves = if rem > 4 { 2usize } else { 1usize };
            rem = rem.saturating_sub(8);
            for h in 0..halves {
                let off = h * 4;
                // SAFETY: `off` is 0 or 4 inside `[f32; 8]`.
                let dx = f32x4_sub(v_wx, v128_load(blk.xs.as_ptr().add(off).cast()));
                let dy = f32x4_sub(v_wy, v128_load(blk.ys.as_ptr().add(off).cast()));
                let v_d2 = f32x4_add(f32x4_mul(dx, dx), f32x4_mul(dy, dy));
                let in_range = f32x4_le(v_d2, v_max_d2);
                if !v128_any_true(in_range) {
                    continue;
                }

                let quad = f32x4_mul(v_d2, v_half_inv_sp2);
                let gt_huber = f32x4_gt(v_d2, v_huber_sq);
                let nll_pos = if v128_any_true(v128_and(in_range, gt_huber)) {
                    let lin = f32x4_mul(
                        v_huber_delta,
                        f32x4_sub(f32x4_mul(f32x4_sqrt(v_d2), v_inv_sp), v_half_huber),
                    );
                    v128_bitselect(lin, quad, gt_huber)
                } else {
                    quad
                };

                let v_cal = v128_load(blk.cals.as_ptr().add(off).cast());
                let has_prior = f32x4_gt(v_cal, v_zero);
                let ar = f32x4_mul(f32x4_abs(f32x4_sub(v_obs_cal, v_cal)), v_inv_sw);
                let w_quad = f32x4_mul(v_half, f32x4_mul(ar, ar));
                let w_lin = f32x4_mul(v_huber_delta, f32x4_sub(ar, v_half_huber));
                let w_huber = v128_bitselect(w_lin, w_quad, f32x4_gt(ar, v_huber_delta));
                let nll_w = v128_bitselect(w_huber, v_half, has_prior);

                let v_best = f32x4_splat(best_nll);
                let v_nll = v128_bitselect(f32x4_add(nll_pos, nll_w), v_best, in_range);
                let block_min = hmin_f32x4(v_nll);
                if block_min < best_nll {
                    let eq_mask = i32x4_bitmask(f32x4_eq(v_nll, f32x4_splat(block_min))) as u32;
                    let lane = eq_mask.trailing_zeros() as usize;
                    if lane < 4 {
                        let mut d2_arr = [0.0_f32; 4];
                        v128_store(d2_arr.as_mut_ptr().cast(), v_d2);
                        best_nll = block_min;
                        best_row = blk.row_ids[off + lane];
                        best_d2 = d2_arr[lane];
                    }
                }
            }
        }
        *best = (best_nll, best_row, best_d2);
    }

    #[inline]
    unsafe fn score_blocks_pos_only_wasm_inner(
        blocks: &[GridCellBlock8],
        slot_count: usize,
        wx: f32,
        wy: f32,
        mp: &MatchParams,
        best: &mut (f32, u32, f32),
    ) {
        let v_wx = f32x4_splat(wx);
        let v_wy = f32x4_splat(wy);
        let mut best_local_d2 = best.2;
        let mut found_row = best.1;
        let mut rem = slot_count;

        for blk in blocks {
            let halves = if rem > 4 { 2usize } else { 1usize };
            rem = rem.saturating_sub(8);
            for h in 0..halves {
                let off = h * 4;
                // SAFETY: `off` is 0 or 4 inside `[f32; 8]`.
                let dx = f32x4_sub(v_wx, v128_load(blk.xs.as_ptr().add(off).cast()));
                let dy = f32x4_sub(v_wy, v128_load(blk.ys.as_ptr().add(off).cast()));
                let v_d2 = f32x4_add(f32x4_mul(dx, dx), f32x4_mul(dy, dy));
                let block_min_d2 = hmin_f32x4(v_d2);
                if block_min_d2 < best_local_d2 {
                    let eq_mask = i32x4_bitmask(f32x4_eq(v_d2, f32x4_splat(block_min_d2))) as u32;
                    let lane = eq_mask.trailing_zeros() as usize;
                    if lane < 4 {
                        best_local_d2 = block_min_d2;
                        found_row = blk.row_ids[off + lane];
                    }
                }
            }
        }
        if found_row != best.1 || best_local_d2 < best.2 {
            let nll_pos = if best_local_d2 <= mp.huber_pos_sq {
                0.5 * best_local_d2 * mp.inv_sigma_pos2
            } else {
                HUBER_DELTA_F32
                    * (fast_sqrt_f32(best_local_d2) * mp.inv_sigma_pos - HALF_HUBER_DELTA_F32)
            };
            if nll_pos < best.0 {
                *best = (nll_pos, found_row, best_local_d2);
            }
        }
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
        cells: &[CellSpan],
        blocks: &[GridCellBlock8],
        mp: &MatchParams,
        step_ll: &mut [f32],
        particle_row: &mut [u32],
        particle_matches: &mut [u16],
        particle_d2_sum: &mut [f32],
    ) -> (f32, f32) {
        let n = px_rel.len();
        assert_eq!(py_rel.len(), n);
        assert_eq!(cos_f32.len(), n);
        assert_eq!(sin_f32.len(), n);
        assert_eq!(step_ll.len(), n);
        assert_eq!(particle_row.len(), n);
        assert_eq!(particle_matches.len(), n);
        assert_eq!(particle_d2_sum.len(), n);
        assert!(cells.len() >= (nx as usize).saturating_mul(ny as usize));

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

            for obs in obs_slice {
                let wx = px + c * obs.x_m - s * obs.y_m;
                let wy = py + s * obs.x_m + c * obs.y_m;
                let mut best = (mp.outlier_nll_floor, NO_ROW, mp.max_dist_sq);

                if wx >= 0.0 && wy >= 0.0 {
                    let cx = (wx * inv_cell_m) as u32;
                    let cy = (wy * inv_cell_m) as u32;
                    if cx < nx && cy < ny {
                        let span = cells[(cy as usize) * nx_usize + (cx as usize)];
                        if span.slot_count > 0 {
                            let b_start = span.block_start as usize;
                            let b_count = (span.slot_count as usize).div_ceil(8);
                            let slice = &blocks[b_start..b_start + b_count];
                            if obs.has_caliper {
                                score_blocks_caliper_wasm_inner(
                                    slice,
                                    span.slot_count as usize,
                                    wx,
                                    wy,
                                    obs.caliper_m,
                                    mp,
                                    &mut best,
                                );
                            } else {
                                score_blocks_pos_only_wasm_inner(
                                    slice,
                                    span.slot_count as usize,
                                    wx,
                                    wy,
                                    mp,
                                    &mut best,
                                );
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
                        let mut found = false;
                        for entry in &mut extra_rows[..extra_len] {
                            if entry.0 == matched_row {
                                entry.1 = entry.1.saturating_add(1);
                                entry.2 += d2;
                                found = true;
                                break;
                            }
                        }
                        if !found && extra_len < extra_rows.len() {
                            extra_rows[extra_len] = (matched_row, 1, d2);
                            extra_len += 1;
                        }
                    }
                }
            }

            let (dom_row, dom_count, dom_d2) =
                resolve_dominant_row(r0, c0, d0, r1, c1, d1, &extra_rows[..extra_len]);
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
    pub(crate) unsafe fn eval_blocks_single_obs_wasm(
        blocks: &[GridCellBlock8],
        slot_count: usize,
        wx: f32,
        wy: f32,
        obs_cal: f32,
        has_cal: bool,
        mp: &MatchParams,
        best: &mut (f32, u32, f32),
    ) {
        if blocks.is_empty() || slot_count == 0 {
            return;
        }
        if has_cal {
            score_blocks_caliper_wasm_inner(blocks, slot_count, wx, wy, obs_cal, mp, best);
        } else {
            score_blocks_pos_only_wasm_inner(blocks, slot_count, wx, wy, mp, best);
        }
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
            v_sm = f32x4_add(v_sm, f32x4_mul(w, v128_load(sin_f32.as_ptr().add(base).cast())));
            v_cm = f32x4_add(v_cm, f32x4_mul(w, v128_load(cos_f32.as_ptr().add(base).cast())));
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
            let dth = wrap_angle_wasm(f32x4_sub(v128_load(thetas_f32.as_ptr().add(base).cast()), v_tmf));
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

    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn project_affine_f64_wasm(
        xs: &[f64],
        ys: &[f64],
        a_ux: f64,
        a_uy: f64,
        b_u: f64,
        b_n: f64,
        out_s: &mut [f64],
        out_n: &mut [f64],
    ) {
        let n = xs.len();
        assert_eq!(ys.len(), n);
        assert_eq!(out_s.len(), n);
        assert_eq!(out_n.len(), n);
        let v_aux = f64x2_splat(a_ux);
        let v_auy = f64x2_splat(a_uy);
        let v_bu = f64x2_splat(b_u);
        let v_bn = f64x2_splat(b_n);
        let chunks = n / 2;
        for c in 0..chunks {
            let base = c * 2;
            // SAFETY: `base + 2 <= n`.
            let vx = v128_load(xs.as_ptr().add(base).cast());
            let vy = v128_load(ys.as_ptr().add(base).cast());
            let vs = f64x2_add(f64x2_add(f64x2_mul(v_aux, vx), f64x2_mul(v_auy, vy)), v_bu);
            let vn = f64x2_add(f64x2_sub(f64x2_mul(v_aux, vy), f64x2_mul(v_auy, vx)), v_bn);
            v128_store(out_s.as_mut_ptr().add(base).cast(), vs);
            v128_store(out_n.as_mut_ptr().add(base).cast(), vn);
        }
        let rem = chunks * 2;
        if rem < n {
            project_affine_f64_scalar(
                &xs[rem..],
                &ys[rem..],
                a_ux,
                a_uy,
                b_u,
                b_n,
                &mut out_s[rem..],
                &mut out_n[rem..],
            );
        }
    }

    pub(crate) unsafe fn count_line_inliers_wasm(
        s: &[f32],
        n: &[f32],
        slope: f32,
        intercept: f32,
        tol: f32,
    ) -> usize {
        let len = s.len();
        assert_eq!(n.len(), len);
        let v_slope = f32x4_splat(slope);
        let v_int = f32x4_splat(intercept);
        let v_tol = f32x4_splat(tol);
        let chunks = len / 4;
        let mut count = 0usize;
        for c in 0..chunks {
            let base = c * 4;
            // SAFETY: `base + 4 <= len`.
            let pred = f32x4_add(f32x4_mul(v_slope, v128_load(s.as_ptr().add(base).cast())), v_int);
            let diff = f32x4_abs(f32x4_sub(v128_load(n.as_ptr().add(base).cast()), pred));
            let mask = i32x4_bitmask(f32x4_le(diff, v_tol)) as u32;
            count += mask.count_ones() as usize;
        }
        let rem = chunks * 4;
        if rem < len {
            count += count_line_inliers_scalar(&s[rem..], &n[rem..], slope, intercept, tol);
        }
        count
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn score_mlesac_residuals_wasm(
        ds: &[f32],
        dn: &[f32],
        det_cal: &[f32],
        slot_cal: &[f32],
        inv_tol2: f32,
        inv_max_n2: f32,
        inv_cal_sigma: f32,
        mut out_rew: Option<&mut [f32]>,
    ) -> (f64, f64) {
        let len = ds.len();
        assert_eq!(dn.len(), len);
        assert_eq!(det_cal.len(), len);
        assert_eq!(slot_cal.len(), len);
        if let Some(buf) = out_rew.as_deref() {
            assert_eq!(buf.len(), len);
        }
        let v_inv_tol2 = f32x4_splat(inv_tol2);
        let v_inv_n2 = f32x4_splat(inv_max_n2);
        let v_inv_cal = f32x4_splat(inv_cal_sigma);
        let v_1_5 = f32x4_splat(1.5_f32);
        let v_2_5 = f32x4_splat(2.5_f32);
        let v_0_4 = f32x4_splat(0.4_f32);
        let v_0_35 = f32x4_splat(0.35_f32);
        let v_0_30 = f32x4_splat(0.30_f32);
        let v_1_0 = f32x4_splat(1.0_f32);
        let v_0_1 = f32x4_splat(0.1_f32);
        let v_zero = f32x4_splat(0.0_f32);
        let use_cal = inv_cal_sigma > 0.0;

        let chunks = len / 4;
        let mut v_mlesac = f32x4_splat(0.0_f32);
        let mut v_res = f32x4_splat(0.0_f32);
        for c in 0..chunks {
            let base = c * 4;
            // SAFETY: `base + 4 <= len`.
            let v_ds = v128_load(ds.as_ptr().add(base).cast());
            let v_dn = v128_load(dn.as_ptr().add(base).cast());
            let v_ds2 = f32x4_mul(v_ds, v_ds);
            let v_dn2 = f32x4_mul(v_dn, v_dn);
            let v_err2 = f32x4_add(v_ds2, v_dn2);
            let g = f32x4_add(f32x4_mul(v_ds2, v_inv_tol2), f32x4_mul(v_dn2, v_inv_n2));
            let geom = f32x4_min(g, v_1_5);

            let cal_norm2 = if use_cal {
                let v_dc = v128_load(det_cal.as_ptr().add(base).cast());
                let v_sc = v128_load(slot_cal.as_ptr().add(base).cast());
                let valid = v128_and(f32x4_gt(v_dc, v_zero), f32x4_gt(v_sc, v_zero));
                let diff = f32x4_mul(f32x4_abs(f32x4_sub(v_dc, v_sc)), v_inv_cal);
                let zn = f32x4_mul(f32x4_min(diff, v_2_5), v_0_4);
                v128_and(f32x4_mul(zn, zn), valid)
            } else {
                v_zero
            };

            let r = f32x4_sub(
                f32x4_sub(v_1_0, f32x4_mul(v_0_35, geom)),
                f32x4_mul(v_0_30, cal_norm2),
            );
            let rew = f32x4_max(r, v_0_1);
            if let Some(buf) = out_rew.as_deref_mut() {
                v128_store(buf.as_mut_ptr().add(base).cast(), rew);
            }
            v_mlesac = f32x4_add(v_mlesac, rew);
            v_res = f32x4_add(v_res, v_err2);
        }

        let mut mlesac = hsum_f32x4_f64(v_mlesac);
        let mut res_sum = hsum_f32x4_f64(v_res);
        let rem = chunks * 4;
        if rem < len {
            let tail_buf = out_rew.map(|b| &mut b[rem..]);
            let (tm, tr) = score_mlesac_residuals_scalar(
                &ds[rem..],
                &dn[rem..],
                &det_cal[rem..],
                &slot_cal[rem..],
                inv_tol2,
                inv_max_n2,
                inv_cal_sigma,
                tail_buf,
            );
            mlesac += tm;
            res_sum += tr;
        }
        (mlesac, res_sum)
    }

    pub(crate) unsafe fn normalize_segments_wasm(
        dx: &[f64],
        dy: &[f64],
        out_len: &mut [f64],
        out_tx: &mut [f64],
        out_ty: &mut [f64],
    ) {
        let len = dx.len();
        assert_eq!(dy.len(), len);
        assert_eq!(out_len.len(), len);
        assert_eq!(out_tx.len(), len);
        assert_eq!(out_ty.len(), len);
        let chunks = len / 2;
        for c in 0..chunks {
            let base = c * 2;
            // SAFETY: `base + 2 <= len`.
            let vdx = v128_load(dx.as_ptr().add(base).cast());
            let vdy = v128_load(dy.as_ptr().add(base).cast());
            let vlen = f64x2_sqrt(f64x2_add(f64x2_mul(vdx, vdx), f64x2_mul(vdy, vdy)));
            v128_store(out_len.as_mut_ptr().add(base).cast(), vlen);
            v128_store(out_tx.as_mut_ptr().add(base).cast(), f64x2_div(vdx, vlen));
            v128_store(out_ty.as_mut_ptr().add(base).cast(), f64x2_div(vdy, vlen));
        }
        for i in (chunks * 2)..len {
            let l = libm::sqrt(dx[i] * dx[i] + dy[i] * dy[i]);
            out_len[i] = l;
            out_tx[i] = dx[i] / l;
            out_ty[i] = dy[i] / l;
        }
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
    cells: &[CellSpan],
    blocks: &[GridCellBlock8],
    mp: &MatchParams,
    step_ll: &mut [f32],
    particle_row: &mut [u32],
    particle_matches: &mut [u16],
    particle_d2_sum: &mut [f32],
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
                    cells,
                    blocks,
                    mp,
                    step_ll,
                    particle_row,
                    particle_matches,
                    particle_d2_sum,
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
                    cells,
                    blocks,
                    mp,
                    step_ll,
                    particle_row,
                    particle_matches,
                    particle_d2_sum,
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
                    cells,
                    blocks,
                    mp,
                    step_ll,
                    particle_row,
                    particle_matches,
                    particle_d2_sum,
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
                    cells,
                    blocks,
                    mp,
                    step_ll,
                    particle_row,
                    particle_matches,
                    particle_d2_sum,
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
            cells,
            blocks,
            mp,
            step_ll,
            particle_row,
            particle_matches,
            particle_d2_sum,
        ),
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_blocks_single_obs(
    blocks: &[GridCellBlock8],
    slot_count: usize,
    wx: f32,
    wy: f32,
    obs_cal: f32,
    has_cal: bool,
    mp: &MatchParams,
    best: &mut (f32, u32, f32),
) {
    match detect_backend() {
        #[cfg(all(
            target_arch = "x86_64",
            any(feature = "std", all(target_feature = "avx2", target_feature = "fma"))
        ))]
        Backend::Avx2Fma => {
            // SAFETY: `detect_backend()` verified AVX2 and FMA support.
            unsafe {
                avx2::eval_blocks_single_obs_avx2(
                    blocks, slot_count, wx, wy, obs_cal, has_cal, mp, best,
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
                sse41::eval_blocks_single_obs_sse41(
                    blocks, slot_count, wx, wy, obs_cal, has_cal, mp, best,
                )
            }
        }
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        Backend::Neon => {
            // SAFETY: Compiled for `aarch64` with NEON enabled.
            unsafe {
                neon::eval_blocks_single_obs_neon(
                    blocks, slot_count, wx, wy, obs_cal, has_cal, mp, best,
                )
            }
        }
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        Backend::WasmSimd128 => {
            // SAFETY: Compiled for `wasm32` with `simd128` enabled.
            unsafe {
                wasm128::eval_blocks_single_obs_wasm(
                    blocks, slot_count, wx, wy, obs_cal, has_cal, mp, best,
                )
            }
        }
        Backend::Scalar => {
            if has_cal {
                eval_blocks_caliper_scalar(blocks, slot_count, wx, wy, obs_cal, mp, best);
            } else {
                eval_blocks_pos_only_scalar(blocks, slot_count, wx, wy, mp, best);
            }
        }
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

#[allow(clippy::too_many_arguments)]
pub(crate) fn project_affine_f64_batch(
    xs: &[f64],
    ys: &[f64],
    a_ux: f64,
    a_uy: f64,
    b_u: f64,
    b_n: f64,
    out_s: &mut [f64],
    out_n: &mut [f64],
) {
    match detect_backend() {
        #[cfg(all(
            target_arch = "x86_64",
            any(feature = "std", all(target_feature = "avx2", target_feature = "fma"))
        ))]
        Backend::Avx2Fma => {
            // SAFETY: `detect_backend()` verified AVX2 and FMA support.
            unsafe {
                avx2::project_affine_f64_avx2(xs, ys, a_ux, a_uy, b_u, b_n, out_s, out_n);
            }
        }
        #[cfg(all(
            target_arch = "x86_64",
            any(feature = "std", target_feature = "sse4.1")
        ))]
        Backend::Sse41 => {
            // SAFETY: `detect_backend()` verified SSE4.1 support.
            unsafe {
                sse41::project_affine_f64_sse41(xs, ys, a_ux, a_uy, b_u, b_n, out_s, out_n);
            }
        }
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        Backend::Neon => {
            // SAFETY: Compiled for `aarch64` with NEON enabled.
            unsafe {
                neon::project_affine_f64_neon(xs, ys, a_ux, a_uy, b_u, b_n, out_s, out_n);
            }
        }
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        Backend::WasmSimd128 => {
            // SAFETY: Compiled for `wasm32` with `simd128` enabled.
            unsafe {
                wasm128::project_affine_f64_wasm(xs, ys, a_ux, a_uy, b_u, b_n, out_s, out_n);
            }
        }
        Backend::Scalar => {
            project_affine_f64_scalar(xs, ys, a_ux, a_uy, b_u, b_n, out_s, out_n);
        }
    }
}

pub(crate) fn count_line_inliers_f32(
    s: &[f32],
    n: &[f32],
    slope: f32,
    intercept: f32,
    tol: f32,
) -> usize {
    match detect_backend() {
        #[cfg(all(
            target_arch = "x86_64",
            any(feature = "std", all(target_feature = "avx2", target_feature = "fma"))
        ))]
        Backend::Avx2Fma => {
            // SAFETY: `detect_backend()` verified AVX2 and FMA support.
            unsafe { avx2::count_line_inliers_avx2(s, n, slope, intercept, tol) }
        }
        #[cfg(all(
            target_arch = "x86_64",
            any(feature = "std", target_feature = "sse4.1")
        ))]
        Backend::Sse41 => {
            // SAFETY: `detect_backend()` verified SSE4.1 support.
            unsafe { sse41::count_line_inliers_sse41(s, n, slope, intercept, tol) }
        }
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        Backend::Neon => {
            // SAFETY: Compiled for `aarch64` with NEON enabled.
            unsafe { neon::count_line_inliers_neon(s, n, slope, intercept, tol) }
        }
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        Backend::WasmSimd128 => {
            // SAFETY: Compiled for `wasm32` with `simd128` enabled.
            unsafe { wasm128::count_line_inliers_wasm(s, n, slope, intercept, tol) }
        }
        Backend::Scalar => count_line_inliers_scalar(s, n, slope, intercept, tol),
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn score_mlesac_residuals_f32(
    ds: &[f32],
    dn: &[f32],
    det_cal: &[f32],
    slot_cal: &[f32],
    inv_tol2: f32,
    inv_max_n2: f32,
    inv_cal_sigma: f32,
    out_rew: Option<&mut [f32]>,
) -> (f64, f64) {
    match detect_backend() {
        #[cfg(all(
            target_arch = "x86_64",
            any(feature = "std", all(target_feature = "avx2", target_feature = "fma"))
        ))]
        Backend::Avx2Fma => {
            // SAFETY: `detect_backend()` verified AVX2 and FMA support.
            unsafe {
                avx2::score_mlesac_residuals_avx2(
                    ds,
                    dn,
                    det_cal,
                    slot_cal,
                    inv_tol2,
                    inv_max_n2,
                    inv_cal_sigma,
                    out_rew,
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
                sse41::score_mlesac_residuals_sse41(
                    ds,
                    dn,
                    det_cal,
                    slot_cal,
                    inv_tol2,
                    inv_max_n2,
                    inv_cal_sigma,
                    out_rew,
                )
            }
        }
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        Backend::Neon => {
            // SAFETY: Compiled for `aarch64` with NEON enabled.
            unsafe {
                neon::score_mlesac_residuals_neon(
                    ds,
                    dn,
                    det_cal,
                    slot_cal,
                    inv_tol2,
                    inv_max_n2,
                    inv_cal_sigma,
                    out_rew,
                )
            }
        }
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        Backend::WasmSimd128 => {
            // SAFETY: Compiled for `wasm32` with `simd128` enabled.
            unsafe {
                wasm128::score_mlesac_residuals_wasm(
                    ds,
                    dn,
                    det_cal,
                    slot_cal,
                    inv_tol2,
                    inv_max_n2,
                    inv_cal_sigma,
                    out_rew,
                )
            }
        }
        Backend::Scalar => score_mlesac_residuals_scalar(
            ds,
            dn,
            det_cal,
            slot_cal,
            inv_tol2,
            inv_max_n2,
            inv_cal_sigma,
            out_rew,
        ),
    }
}

pub(crate) fn normalize_segments_f64(
    dx: &[f64],
    dy: &[f64],
    out_len: &mut [f64],
    out_tx: &mut [f64],
    out_ty: &mut [f64],
) {
    match detect_backend() {
        #[cfg(all(
            target_arch = "x86_64",
            any(feature = "std", all(target_feature = "avx2", target_feature = "fma"))
        ))]
        Backend::Avx2Fma => {
            // SAFETY: `detect_backend()` verified AVX2 and FMA support.
            unsafe { avx2::normalize_segments_avx2(dx, dy, out_len, out_tx, out_ty) }
        }
        #[cfg(all(
            target_arch = "x86_64",
            any(feature = "std", target_feature = "sse4.1")
        ))]
        Backend::Sse41 => {
            // SAFETY: `detect_backend()` verified SSE4.1 support.
            unsafe { sse41::normalize_segments_sse41(dx, dy, out_len, out_tx, out_ty) }
        }
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        Backend::Neon => {
            // SAFETY: Compiled for `aarch64` with NEON enabled.
            unsafe { neon::normalize_segments_neon(dx, dy, out_len, out_tx, out_ty) }
        }
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        Backend::WasmSimd128 => {
            // SAFETY: Compiled for `wasm32` with `simd128` enabled.
            unsafe { wasm128::normalize_segments_wasm(dx, dy, out_len, out_tx, out_ty) }
        }
        Backend::Scalar => normalize_segments_scalar(dx, dy, out_len, out_tx, out_ty),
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
    use crate::seetree::PAD_COORD_F32;

    #[test]
    fn simd_kernels_match_scalar_reference() {
        // Test project_affine_f64_batch
        let xs: alloc::vec::Vec<f64> = (0..19).map(|i| 100.0 + i as f64 * 0.9).collect();
        let ys: alloc::vec::Vec<f64> = (0..19).map(|i| -50.0 + (i as f64 * 0.13).sin()).collect();
        let (mut s_simd, mut n_simd) = (alloc::vec![0.0; 19], alloc::vec![0.0; 19]);
        let (mut s_ref, mut n_ref) = (alloc::vec![0.0; 19], alloc::vec![0.0; 19]);
        project_affine_f64_batch(&xs, &ys, 0.999, 0.044, -99.5, 51.2, &mut s_simd, &mut n_simd);
        project_affine_f64_scalar(&xs, &ys, 0.999, 0.044, -99.5, 51.2, &mut s_ref, &mut n_ref);
        for i in 0..19 {
            assert!((s_simd[i] - s_ref[i]).abs() < 1e-12);
            assert!((n_simd[i] - n_ref[i]).abs() < 1e-12);
        }

        // Test count_line_inliers_f32
        let sf: alloc::vec::Vec<f32> = (0..35).map(|i| i as f32 * 0.9).collect();
        let nf: alloc::vec::Vec<f32> = (0..35)
            .map(|i| 0.03 * (i as f32 * 0.9) - 0.4 + if i % 5 == 0 { 0.8 } else { 0.05 })
            .collect();
        assert_eq!(
            count_line_inliers_f32(&sf, &nf, 0.03, -0.4, 0.25),
            count_line_inliers_scalar(&sf, &nf, 0.03, -0.4, 0.25)
        );

        // Test score_mlesac_residuals_f32
        let ds: alloc::vec::Vec<f32> = (0..21).map(|i| -0.2 + i as f32 * 0.02).collect();
        let dn: alloc::vec::Vec<f32> = (0..21).map(|i| -0.1 + i as f32 * 0.01).collect();
        let dc: alloc::vec::Vec<f32> = (0..21).map(|i| 0.06 + (i % 4) as f32 * 0.02).collect();
        let sc: alloc::vec::Vec<f32> = (0..21).map(|i| 0.07 + (i % 3) as f32 * 0.015).collect();
        let mut rew_simd = alloc::vec![0.0_f32; 21];
        let mut rew_ref = alloc::vec![0.0_f32; 21];
        let (m1, r1) = score_mlesac_residuals_f32(
            &ds,
            &dn,
            &dc,
            &sc,
            16.0,
            1.777,
            40.0,
            Some(&mut rew_simd),
        );
        let (m2, r2) = score_mlesac_residuals_scalar(
            &ds,
            &dn,
            &dc,
            &sc,
            16.0,
            1.777,
            40.0,
            Some(&mut rew_ref),
        );
        assert!((m1 - m2).abs() < 1e-4);
        assert!((r1 - r2).abs() < 1e-5);
        for i in 0..21 {
            assert!((rew_simd[i] - rew_ref[i]).abs() < 1e-5);
        }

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

        // Test eval_blocks_single_obs on padded GridCellBlock8
        let blk = GridCellBlock8 {
            xs: [1.0, 2.0, 3.0, 1.15, 4.0, PAD_COORD_F32, PAD_COORD_F32, PAD_COORD_F32],
            ys: [0.0, 0.1, -0.1, 0.05, 0.2, PAD_COORD_F32, PAD_COORD_F32, PAD_COORD_F32],
            cals: [0.08, 0.12, 0.06, 0.09, 0.0, 0.0, 0.0, 0.0],
            row_ids: [1, 2, 3, 4, 5, NO_ROW, NO_ROW, NO_ROW],
        };
        let mp = MatchParams {
            max_dist_m: 0.75,
            max_dist_sq: 0.75 * 0.75,
            inv_sigma_pos: 1.0 / 0.18,
            inv_sigma_pos2: 1.0 / (0.18 * 0.18),
            huber_pos_sq: (2.5 * 0.18) * (2.5 * 0.18),
            inv_sigma_width: 1.0 / 0.025,
            outlier_nll_floor: 6.0,
        };
        let mut best_simd = (6.0_f32, NO_ROW, mp.max_dist_sq);
        let mut best_ref = (6.0_f32, NO_ROW, mp.max_dist_sq);
        eval_blocks_single_obs(&[blk], 5, 1.12, 0.04, 0.091, true, &mp, &mut best_simd);
        eval_blocks_caliper_scalar(&[blk], 5, 1.12, 0.04, 0.091, &mp, &mut best_ref);
        assert_eq!(best_simd.1, best_ref.1);
        assert!((best_simd.0 - best_ref.0).abs() < 1e-5);
        assert!((best_simd.2 - best_ref.2).abs() < 1e-5);

        // Also test predict_particles_batch, eval_particles_dilated, compute_estimate_moments,
        // normalize_segments_f64, and sum_w2_f32 against scalar reference.
        let np = 37usize;
        let mut xs_s: alloc::vec::Vec<f64> = (0..np).map(|i| 10.0 + i as f64 * 0.2).collect();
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

        // Test compute_estimate_moments + sum_w2_f32
        let w_norm: alloc::vec::Vec<f32> = (0..np)
            .map(|i| {
                let raw = (i + 1) as f32;
                raw / ((np * (np + 1)) as f32 * 0.5)
            })
            .collect();
        let m_simd =
            compute_estimate_moments(&xs_s, &ys_s, &px_s, &py_s, &th_s, &co_s, &si_s, &w_norm, 5.0, 1.0);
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

        // Test eval_particles_dilated vs scalar
        let cells = alloc::vec![
            CellSpan { block_start: 0, slot_count: 5 };
            16
        ];
        let obs = alloc::vec![
            ValidObs { x_m: 1.0, y_m: 0.2, caliper_m: 0.09, conf_weight: 0.95, has_caliper: true },
            ValidObs { x_m: 2.1, y_m: -0.1, caliper_m: 0.0, conf_weight: 0.85, has_caliper: false },
        ];
        let (mut ll_s, mut ll_r) = (alloc::vec![0.0_f32; np], alloc::vec![0.0_f32; np]);
        let (mut rw_s, mut rw_r) = (alloc::vec![NO_ROW; np], alloc::vec![NO_ROW; np]);
        let (mut mt_s, mut mt_r) = (alloc::vec![0u16; np], alloc::vec![0u16; np]);
        let (mut d2_s, mut d2_r) = (alloc::vec![0.0_f32; np], alloc::vec![0.0_f32; np]);
        let mm_s = eval_particles_dilated(
            &px_s, &py_s, &co_s, &si_s, &obs, 4, 4, 0.25, &cells, &[blk], &mp, &mut ll_s, &mut rw_s,
            &mut mt_s, &mut d2_s,
        );
        let mm_r = eval_particles_dilated_scalar(
            &px_s, &py_s, &co_s, &si_s, &obs, 4, 4, 0.25, &cells, &[blk], &mp, &mut ll_r, &mut rw_r,
            &mut mt_r, &mut d2_r,
        );
        assert!((mm_s.0 - mm_r.0).abs() < 1e-4);
        assert!((mm_s.1 - mm_r.1).abs() < 1e-4);
        for i in 0..np {
            assert!((ll_s[i] - ll_r[i]).abs() < 1e-4);
            assert_eq!(rw_s[i], rw_r[i]);
            assert_eq!(mt_s[i], mt_r[i]);
        }

        // Test normalize_segments_f64 vs scalar
        let seg_dx: alloc::vec::Vec<f64> = (1..15).map(|i| 0.8 + i as f64 * 0.05).collect();
        let seg_dy: alloc::vec::Vec<f64> = (1..15).map(|i| -0.3 + i as f64 * 0.04).collect();
        let (mut l_s, mut tx_s, mut ty_s) = (
            alloc::vec![0.0; 14],
            alloc::vec![0.0; 14],
            alloc::vec![0.0; 14],
        );
        let (mut l_r, mut tx_r, mut ty_r) = (
            alloc::vec![0.0; 14],
            alloc::vec![0.0; 14],
            alloc::vec![0.0; 14],
        );
        normalize_segments_f64(&seg_dx, &seg_dy, &mut l_s, &mut tx_s, &mut ty_s);
        normalize_segments_scalar(&seg_dx, &seg_dy, &mut l_r, &mut tx_r, &mut ty_r);
        for i in 0..14 {
            assert!((l_s[i] - l_r[i]).abs() < 1e-12);
            assert!((tx_s[i] - tx_r[i]).abs() < 1e-12);
            assert!((ty_s[i] - ty_r[i]).abs() < 1e-12);
        }

        // Also test SSE4.1 explicitly against scalar on x86_64 with std.
        #[cfg(all(target_arch = "x86_64", feature = "std"))]
        if std::is_x86_feature_detected!("sse4.1") {
            let mut best_sse = (6.0_f32, NO_ROW, mp.max_dist_sq);
            // SAFETY: checked `sse4.1` above.
            unsafe {
                sse41::eval_blocks_single_obs_sse41(
                    &[blk],
                    5,
                    1.12,
                    0.04,
                    0.091,
                    true,
                    &mp,
                    &mut best_sse,
                );
            }
            assert_eq!(best_sse.1, best_ref.1);
            assert!((best_sse.0 - best_ref.0).abs() < 1e-5);
        }
    }
}
