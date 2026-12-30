//! Right-handed local metric ENU row-frame polyline projection.
//!
//! Spatial orientation contract:
//! - `along_track_m` (`s`): cumulative arc-length along the row polyline from `P_0`,
//!   increasing with `slot_index` (`>= 0` on the row).
//! - `cross_track_m` (`n`): signed perpendicular distance to the row centerline,
//!   positive to the **left** of the forward travel unit tangent `t = (dx, dy) / ||(dx, dy)||`:
//!   `n = -t_y * (x - p_x) + t_x * (y - p_y)`.

use alloc::vec::Vec;

use crate::math::{abs_f64 as math_abs_f64, fast_inv_sqrt_f64};
use crate::types::{AlignError, PlantingSlot, TrunkDetection};

#[inline(always)]
pub(crate) fn abs_f64(x: f64) -> f64 {
    math_abs_f64(x)
}

/// Projected row-frame coordinates in metres.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RowCoord {
    /// Along-track arc-length coordinate `s` in metres.
    pub along_track_m: f64,
    /// Signed cross-track offset `n` in metres (positive to the left of forward row travel).
    pub cross_track_m: f64,
}

#[derive(Clone, Copy, Debug)]
struct RowSegment {
    ax: f64,
    ay: f64,
    tx: f64,
    ty: f64,
    len: f64,
    s0: f64,
}

/// Precomputed planting-row polyline frame in local metric ENU coordinates.
#[derive(Clone, Debug, Default)]
pub struct RowFrame {
    /// Ordered slots sorted ascending by `slot_index`.
    slots: Vec<PlantingSlot>,
    /// Cumulative arc-length `s` for each ordered slot (`s[0] == 0.0`).
    slot_s: Vec<f64>,
    /// Chord projection `(slot - P_0) · t0` for each ordered slot.
    slot_chord_u: Vec<f64>,
    /// Compact pre-validated caliper (`<= 0.0` if unknown) for cache-dense Stage 1/3 scoring.
    slot_caliper: Vec<f32>,
    /// Compact slot flag byte for cache-dense Stage 1/3 scoring.
    slot_flags: Vec<u8>,
    /// Unit forward tangent `(tx, ty)` at each ordered slot.
    slot_tx: Vec<f64>,
    slot_ty: Vec<f64>,
    /// Polyline segments connecting consecutive ordered slots.
    segments: Vec<RowSegment>,
    /// True if all slots are collinear along `(ax0, ay0) + s * (tx0, ty0)` within 1e-6 m.
    is_straight: bool,
    /// True if every segment advances strictly forward along the chord `(tx0, ty0)`,
    /// enabling exact O(1) hinted / O(log N) chord-bounded projection.
    is_chord_monotonic: bool,
    /// Maximum perpendicular deviation of any slot from the chord `P_0 -> P_{N-1}`.
    max_chord_dev_m: f64,
    /// First slot coordinates and unit chord tangent.
    ax0: f64,
    ay0: f64,
    tx0: f64,
    ty0: f64,
    /// Total arc-length of the row polyline in metres.
    total_length_m: f64,
    /// Median consecutive slot spacing in metres.
    median_spacing_m: f64,
    #[cfg(feature = "simd")]
    seg_dx: Vec<f64>,
    #[cfg(feature = "simd")]
    seg_dy: Vec<f64>,
    #[cfg(feature = "simd")]
    seg_len_tmp: Vec<f64>,
    #[cfg(feature = "simd")]
    seg_tx_tmp: Vec<f64>,
    #[cfg(feature = "simd")]
    seg_ty_tmp: Vec<f64>,
}

impl RowFrame {
    /// Builds a row polyline frame from planting slots.
    ///
    /// Rejects fewer than 2 slots, non-finite coordinates, duplicate `slot_index` or `slot_id`,
    /// or degenerate (zero-length) segments.
    pub fn from_slots(input_slots: &[PlantingSlot]) -> Result<Self, AlignError> {
        let mut frame = Self::default();
        let mut seg_lens = Vec::with_capacity(input_slots.len().saturating_sub(1));
        let mut id_scratch = Vec::new();
        frame.rebuild_from_slots(input_slots, true, &mut seg_lens, &mut id_scratch)?;
        Ok(frame)
    }

    /// Rebuilds this `RowFrame` in place reusing internal buffers (zero heap churn in batch mode).
    pub(crate) fn rebuild_from_slots(
        &mut self,
        input_slots: &[PlantingSlot],
        compute_median: bool,
        seg_lens: &mut Vec<f64>,
        id_scratch: &mut Vec<u64>,
    ) -> Result<(), AlignError> {
        if input_slots.len() < 2 {
            return Err(AlignError::InsufficientSlots);
        }

        self.slots.clear();
        self.slots.reserve(input_slots.len());
        let mut already_sorted = true;
        let mut prev_idx = 0u32;
        for (i, &slot) in input_slots.iter().enumerate() {
            if !slot.x_m.is_finite() || !slot.y_m.is_finite() || slot.prior_caliper_m.is_infinite()
            {
                return Err(AlignError::NonFiniteInput);
            }
            if i > 0 && slot.slot_index <= prev_idx {
                already_sorted = false;
            }
            prev_idx = slot.slot_index;
            self.slots.push(slot);
        }

        if !already_sorted {
            self.slots.sort_by_key(|s| s.slot_index);
            for pair in self.slots.windows(2) {
                if pair[0].slot_index == pair[1].slot_index {
                    return Err(AlignError::InvalidSlotOrder);
                }
            }
        }

        // Fast-path check for strictly increasing slot_id (common case), fallback to sort check.
        let mut ids_strictly_inc = true;
        for pair in self.slots.windows(2) {
            if pair[1].slot_id <= pair[0].slot_id {
                ids_strictly_inc = false;
                break;
            }
        }
        if !ids_strictly_inc {
            id_scratch.clear();
            id_scratch.reserve(self.slots.len());
            for s in &self.slots {
                id_scratch.push(s.slot_id);
            }
            id_scratch.sort_unstable();
            for pair in id_scratch.windows(2) {
                if pair[0] == pair[1] {
                    return Err(AlignError::InvalidSlotOrder);
                }
            }
        }

        let n = self.slots.len();
        self.segments.clear();
        self.segments.reserve(n - 1);
        self.slot_s.clear();
        self.slot_s.reserve(n);
        self.slot_caliper.clear();
        self.slot_caliper.reserve(n);
        self.slot_flags.clear();
        self.slot_flags.reserve(n);
        if compute_median {
            seg_lens.clear();
            seg_lens.reserve(n - 1);
        }

        let mut cum_s = 0.0_f64;
        self.slot_s.push(0.0);
        for slot in &self.slots {
            self.slot_caliper.push(if slot.has_valid_caliper() {
                slot.prior_caliper_m
            } else {
                0.0
            });
            self.slot_flags.push(slot.flags);
        }

        #[cfg(feature = "simd")]
        {
            let m = n - 1;
            self.seg_dx.clear();
            self.seg_dy.clear();
            self.seg_dx.reserve(m);
            self.seg_dy.reserve(m);
            for k in 0..m {
                let a = self.slots[k];
                let b = self.slots[k + 1];
                let dx = b.x_m - a.x_m;
                let dy = b.y_m - a.y_m;
                let d2 = dx * dx + dy * dy;
                if !d2.is_finite() || d2 <= 1e-18 {
                    return Err(AlignError::DegenerateRowGeometry);
                }
                self.seg_dx.push(dx);
                self.seg_dy.push(dy);
            }
            self.seg_len_tmp.resize(m, 0.0);
            self.seg_tx_tmp.resize(m, 0.0);
            self.seg_ty_tmp.resize(m, 0.0);
            crate::simd::normalize_segments_f64(
                &self.seg_dx,
                &self.seg_dy,
                &mut self.seg_len_tmp,
                &mut self.seg_tx_tmp,
                &mut self.seg_ty_tmp,
            );
            for k in 0..m {
                let a = self.slots[k];
                let len = self.seg_len_tmp[k];
                self.segments.push(RowSegment {
                    ax: a.x_m,
                    ay: a.y_m,
                    tx: self.seg_tx_tmp[k],
                    ty: self.seg_ty_tmp[k],
                    len,
                    s0: cum_s,
                });
                if compute_median {
                    seg_lens.push(len);
                }
                cum_s += len;
                self.slot_s.push(cum_s);
            }
        }

        #[cfg(not(feature = "simd"))]
        for k in 0..(n - 1) {
            let a = self.slots[k];
            let b = self.slots[k + 1];
            let dx = b.x_m - a.x_m;
            let dy = b.y_m - a.y_m;
            let d2 = dx * dx + dy * dy;
            if !d2.is_finite() || d2 <= 1e-18 {
                return Err(AlignError::DegenerateRowGeometry);
            }
            let inv_len = fast_inv_sqrt_f64(d2);
            let len = d2 * inv_len;
            let tx = dx * inv_len;
            let ty = dy * inv_len;
            self.segments.push(RowSegment {
                ax: a.x_m,
                ay: a.y_m,
                tx,
                ty,
                len,
                s0: cum_s,
            });
            if compute_median {
                seg_lens.push(len);
            }
            cum_s += len;
            self.slot_s.push(cum_s);
        }

        if !cum_s.is_finite() || cum_s <= 1e-9 {
            return Err(AlignError::DegenerateRowGeometry);
        }

        // Compute chord basis P_0 -> P_{N-1}, chord monotonicity, and collinearity.
        let ax0 = self.slots[0].x_m;
        let ay0 = self.slots[0].y_m;
        let chord_dx = self.slots[n - 1].x_m - ax0;
        let chord_dy = self.slots[n - 1].y_m - ay0;
        let chord_d2 = chord_dx * chord_dx + chord_dy * chord_dy;
        let (tx0, ty0, chord_len, has_chord) = if chord_d2 > 1e-18 {
            let inv_cl = fast_inv_sqrt_f64(chord_d2);
            (chord_dx * inv_cl, chord_dy * inv_cl, chord_d2 * inv_cl, true)
        } else {
            (self.segments[0].tx, self.segments[0].ty, 0.0, false)
        };

        self.slot_chord_u.clear();
        self.slot_chord_u.reserve(n);
        let mut max_dev = 0.0_f64;
        let mut chord_monotonic = has_chord;
        let mut prev_u = -1.0_f64;

        for (k, slot) in self.slots.iter().enumerate() {
            let rx = slot.x_m - ax0;
            let ry = slot.y_m - ay0;
            let u = rx * tx0 + ry * ty0;
            let dev = abs_f64(-ty0 * rx + tx0 * ry);
            if dev > max_dev {
                max_dev = dev;
            }
            if k > 0 && u <= prev_u + 1e-9 {
                chord_monotonic = false;
            }
            prev_u = u;
            self.slot_chord_u.push(u);
        }

        let mut is_straight = has_chord
            && max_dev <= 1e-6
            && abs_f64(cum_s - chord_len) <= 1e-6 * cum_s.max(1.0);

        if chord_monotonic || is_straight {
            for seg in &self.segments {
                let dot = seg.tx * tx0 + seg.ty * ty0;
                if dot <= 1e-6 {
                    chord_monotonic = false;
                }
                if dot < 1.0 - 1e-10 {
                    is_straight = false;
                }
            }
        }

        // Compute per-slot smoothed forward unit tangents.
        self.slot_tx.clear();
        self.slot_ty.clear();
        if is_straight {
            self.slot_tx.resize(n, tx0);
            self.slot_ty.resize(n, ty0);
        } else {
            self.slot_tx.reserve(n);
            self.slot_ty.reserve(n);
            self.slot_tx.push(self.segments[0].tx);
            self.slot_ty.push(self.segments[0].ty);
            #[cfg(feature = "simd")]
            {
                let inner = n.saturating_sub(2);
                if inner > 0 {
                    self.seg_dx.clear();
                    self.seg_dy.clear();
                    self.seg_dx.reserve(inner);
                    self.seg_dy.reserve(inner);
                    for k in 1..(n - 1) {
                        let a = self.segments[k - 1];
                        let b = self.segments[k];
                        let sx = a.tx + b.tx;
                        let sy = a.ty + b.ty;
                        if sx * sx + sy * sy > 1e-18 {
                            self.seg_dx.push(sx);
                            self.seg_dy.push(sy);
                        } else {
                            self.seg_dx.push(b.tx);
                            self.seg_dy.push(b.ty);
                        }
                    }
                    self.seg_len_tmp.resize(inner, 0.0);
                    self.seg_tx_tmp.resize(inner, 0.0);
                    self.seg_ty_tmp.resize(inner, 0.0);
                    crate::simd::normalize_segments_f64(
                        &self.seg_dx,
                        &self.seg_dy,
                        &mut self.seg_len_tmp,
                        &mut self.seg_tx_tmp,
                        &mut self.seg_ty_tmp,
                    );
                    self.slot_tx.extend_from_slice(&self.seg_tx_tmp[..inner]);
                    self.slot_ty.extend_from_slice(&self.seg_ty_tmp[..inner]);
                }
            }
            #[cfg(not(feature = "simd"))]
            for k in 1..(n - 1) {
                let a = self.segments[k - 1];
                let b = self.segments[k];
                let sx = a.tx + b.tx;
                let sy = a.ty + b.ty;
                let n2 = sx * sx + sy * sy;
                if n2 > 1e-18 {
                    let inv_n = fast_inv_sqrt_f64(n2);
                    self.slot_tx.push(sx * inv_n);
                    self.slot_ty.push(sy * inv_n);
                } else {
                    self.slot_tx.push(b.tx);
                    self.slot_ty.push(b.ty);
                }
            }
            let last = self.segments[n - 2];
            self.slot_tx.push(last.tx);
            self.slot_ty.push(last.ty);
        }

        let median_spacing_m = if compute_median {
            let m_len = seg_lens.len();
            let mid = m_len / 2;
            if m_len % 2 == 1 {
                *seg_lens
                    .select_nth_unstable_by(mid, |a, b| a.total_cmp(b))
                    .1
            } else {
                let (left, hi_val, _) = seg_lens.select_nth_unstable_by(mid, |a, b| a.total_cmp(b));
                let hi = *hi_val;
                let lo = left
                    .iter()
                    .copied()
                    .fold(f64::NEG_INFINITY, |acc, v| if v > acc { v } else { acc });
                0.5 * (lo + hi)
            }
        } else {
            cum_s / ((n - 1) as f64)
        };

        self.is_straight = is_straight;
        self.is_chord_monotonic = chord_monotonic;
        self.max_chord_dev_m = max_dev;
        self.ax0 = ax0;
        self.ay0 = ay0;
        self.tx0 = tx0;
        self.ty0 = ty0;
        self.total_length_m = cum_s;
        self.median_spacing_m = median_spacing_m;

        Ok(())
    }

    /// Evaluates squared distance and `(along_track_m, cross_track_m)` on segment `k`.
    #[inline(always)]
    fn eval_segment(&self, k: usize, x_m: f64, y_m: f64) -> (f64, f64, f64) {
        let num_segs = self.segments.len();
        let seg = self.segments[k];
        let rx = x_m - seg.ax;
        let ry = y_m - seg.ay;
        let u_raw = rx * seg.tx + ry * seg.ty;
        let u = if num_segs == 1 {
            u_raw
        } else if k == 0 {
            if u_raw < seg.len {
                u_raw
            } else {
                seg.len
            }
        } else if k == num_segs - 1 {
            if u_raw > 0.0 {
                u_raw
            } else {
                0.0
            }
        } else if u_raw < 0.0 {
            0.0
        } else if u_raw > seg.len {
            seg.len
        } else {
            u_raw
        };

        let dx = rx - u * seg.tx;
        let dy = ry - u * seg.ty;
        let d2 = dx * dx + dy * dy;
        let n_val = -seg.ty * rx + seg.tx * ry;
        (d2, seg.s0 + u, n_val)
    }

    /// Exact outward chord-bounded segment search starting from initial segment `k0`.
    #[inline]
    fn project_chord_monotonic_from(&self, x_m: f64, y_m: f64, u_q: f64, k0: usize) -> (RowCoord, usize) {
        let num_segs = self.segments.len();
        let (mut best_d2, mut best_s, mut best_n) = self.eval_segment(k0, x_m, y_m);
        let mut best_k = k0;

        let mut k = k0 + 1;
        while k < num_segs {
            let du = self.slot_chord_u[k] - u_q;
            if du > 0.0 && du * du >= best_d2 {
                break;
            }
            let (d2, s, n_val) = self.eval_segment(k, x_m, y_m);
            if d2 < best_d2 {
                best_d2 = d2;
                best_s = s;
                best_n = n_val;
                best_k = k;
            }
            k += 1;
        }

        let mut kl = k0;
        while kl > 0 {
            kl -= 1;
            let du = u_q - self.slot_chord_u[kl + 1];
            if du > 0.0 && du * du >= best_d2 {
                break;
            }
            let (d2, s, n_val) = self.eval_segment(kl, x_m, y_m);
            if d2 < best_d2 || (d2 == best_d2 && kl < best_k) {
                best_d2 = d2;
                best_s = s;
                best_n = n_val;
                best_k = kl;
            }
        }

        (
            RowCoord {
                along_track_m: best_s,
                cross_track_m: best_n,
            },
            best_k,
        )
    }

    /// Projects a world ENU point `(x_m, y_m)` onto the row polyline.
    ///
    /// Extrapolates linearly along the first/last segment tangents before `P_0` or beyond `P_{N-1}`
    /// so global GNSS shifts near row ends do not collapse onto the endpoints.
    pub fn project(&self, x_m: f64, y_m: f64) -> Result<RowCoord, AlignError> {
        if !x_m.is_finite() || !y_m.is_finite() {
            return Err(AlignError::NonFiniteInput);
        }
        Ok(self.project_unchecked(x_m, y_m))
    }

    /// Fast projection for already-validated finite ENU coordinates.
    #[inline]
    pub fn project_unchecked(&self, x_m: f64, y_m: f64) -> RowCoord {
        if self.is_straight {
            let rx = x_m - self.ax0;
            let ry = y_m - self.ay0;
            return RowCoord {
                along_track_m: rx * self.tx0 + ry * self.ty0,
                cross_track_m: -self.ty0 * rx + self.tx0 * ry,
            };
        }

        if self.is_chord_monotonic {
            let u_q = (x_m - self.ax0) * self.tx0 + (y_m - self.ay0) * self.ty0;
            let num_segs = self.segments.len();
            let k0 = self
                .slot_chord_u
                .partition_point(|&u| u <= u_q)
                .saturating_sub(1)
                .min(num_segs - 1);
            return self.project_chord_monotonic_from(x_m, y_m, u_q, k0).0;
        }

        self.project_full_scan(x_m, y_m)
    }

    /// Fast hinted projection for already-validated finite ENU coordinates along ordered
    /// or nearly-ordered detection streams. Updates `hint` to the winning segment index.
    #[inline]
    pub fn project_unchecked_hinted(&self, x_m: f64, y_m: f64, hint: &mut usize) -> RowCoord {
        if self.is_straight {
            let rx = x_m - self.ax0;
            let ry = y_m - self.ay0;
            return RowCoord {
                along_track_m: rx * self.tx0 + ry * self.ty0,
                cross_track_m: -self.ty0 * rx + self.tx0 * ry,
            };
        }

        if self.is_chord_monotonic {
            let u_q = (x_m - self.ax0) * self.tx0 + (y_m - self.ay0) * self.ty0;
            let num_segs = self.segments.len();
            let mut k0 = (*hint).min(num_segs - 1);

            let mut steps = 0u8;
            if u_q >= self.slot_chord_u[k0 + 1] {
                while k0 + 1 < num_segs && u_q >= self.slot_chord_u[k0 + 1] {
                    k0 += 1;
                    steps += 1;
                    if steps >= 8 {
                        k0 = self
                            .slot_chord_u
                            .partition_point(|&u| u <= u_q)
                            .saturating_sub(1)
                            .min(num_segs - 1);
                        break;
                    }
                }
            } else if u_q < self.slot_chord_u[k0] {
                while k0 > 0 && u_q < self.slot_chord_u[k0] {
                    k0 -= 1;
                    steps += 1;
                    if steps >= 8 {
                        k0 = self
                            .slot_chord_u
                            .partition_point(|&u| u <= u_q)
                            .saturating_sub(1)
                            .min(num_segs - 1);
                        break;
                    }
                }
            }

            let (coord, best_k) = self.project_chord_monotonic_from(x_m, y_m, u_q, k0);
            *hint = best_k;
            return coord;
        }

        self.project_full_scan(x_m, y_m)
    }

    /// Validates and batch-projects detections onto this row frame using SIMD affine
    /// projection on straight/chord-monotonic rows when `simd` is enabled.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn project_detections_batch(
        &self,
        detections: &[TrunkDetection],
        out: &mut Vec<RowCoord>,
        #[cfg(feature = "simd")] xs_buf: &mut Vec<f64>,
        #[cfg(feature = "simd")] ys_buf: &mut Vec<f64>,
        #[cfg(feature = "simd")] s_buf: &mut Vec<f64>,
        #[cfg(feature = "simd")] n_buf: &mut Vec<f64>,
    ) -> Result<(), AlignError> {
        let m = detections.len();
        out.clear();
        out.reserve(m);

        #[cfg(feature = "simd")]
        if self.is_straight && m >= 4 {
            xs_buf.clear();
            ys_buf.clear();
            xs_buf.reserve(m);
            ys_buf.reserve(m);
            for det in detections {
                if !det.x_m.is_finite()
                    || !det.y_m.is_finite()
                    || det.caliper_m.is_infinite()
                    || !det.confidence.is_finite()
                {
                    return Err(AlignError::NonFiniteInput);
                }
                xs_buf.push(det.x_m);
                ys_buf.push(det.y_m);
            }
            s_buf.resize(m, 0.0);
            n_buf.resize(m, 0.0);
            let b_u = -(self.ax0 * self.tx0 + self.ay0 * self.ty0);
            let b_n = self.ax0 * self.ty0 - self.ay0 * self.tx0;
            crate::simd::project_affine_f64_batch(
                xs_buf,
                ys_buf,
                self.tx0,
                self.ty0,
                b_u,
                b_n,
                s_buf,
                n_buf,
            );
            for i in 0..m {
                out.push(RowCoord {
                    along_track_m: s_buf[i],
                    cross_track_m: n_buf[i],
                });
            }
            return Ok(());
        }

        let mut hint = 0usize;
        for det in detections {
            if !det.x_m.is_finite()
                || !det.y_m.is_finite()
                || det.caliper_m.is_infinite()
                || !det.confidence.is_finite()
            {
                return Err(AlignError::NonFiniteInput);
            }
            out.push(self.project_unchecked_hinted(det.x_m, det.y_m, &mut hint));
        }
        Ok(())
    }

    fn project_full_scan(&self, x_m: f64, y_m: f64) -> RowCoord {
        let mut best_d2 = f64::INFINITY;
        let mut best_s = 0.0_f64;
        let mut best_n = 0.0_f64;
        for k in 0..self.segments.len() {
            let (d2, s, n_val) = self.eval_segment(k, x_m, y_m);
            if d2 < best_d2 {
                best_d2 = d2;
                best_s = s;
                best_n = n_val;
            }
        }
        RowCoord {
            along_track_m: best_s,
            cross_track_m: best_n,
        }
    }

    /// Evaluates the centerline world ENU point `(x_m, y_m)` and unit tangent `(tx, ty)` at `s`.
    pub fn sample_at_s(&self, s: f64) -> (f64, f64, f64, f64) {
        if self.is_straight {
            return (
                self.ax0 + s * self.tx0,
                self.ay0 + s * self.ty0,
                self.tx0,
                self.ty0,
            );
        }
        if self.segments.len() == 1 || s <= 0.0 {
            let seg = self.segments[0];
            return (seg.ax + s * seg.tx, seg.ay + s * seg.ty, seg.tx, seg.ty);
        }
        if s >= self.total_length_m {
            let seg = self.segments[self.segments.len() - 1];
            let u = s - seg.s0;
            return (seg.ax + u * seg.tx, seg.ay + u * seg.ty, seg.tx, seg.ty);
        }
        let idx = self
            .slot_s
            .partition_point(|&sv| sv <= s)
            .saturating_sub(1)
            .min(self.segments.len() - 1);
        let seg = self.segments[idx];
        let u = s - seg.s0;
        (seg.ax + u * seg.tx, seg.ay + u * seg.ty, seg.tx, seg.ty)
    }

    /// Ordered planting slots (ascending `slot_index`).
    #[inline]
    pub fn slots(&self) -> &[PlantingSlot] {
        &self.slots
    }

    /// Cumulative along-track coordinate `s` (metres) for each ordered slot.
    #[inline]
    pub fn slot_s(&self) -> &[f64] {
        &self.slot_s
    }

    /// Unit tangent X component at each ordered slot.
    #[inline]
    pub fn slot_tx(&self) -> &[f64] {
        &self.slot_tx
    }

    /// Unit tangent Y component at each ordered slot.
    #[inline]
    pub fn slot_ty(&self) -> &[f64] {
        &self.slot_ty
    }

    /// Total polyline length in metres.
    #[inline]
    pub fn total_length_m(&self) -> f64 {
        self.total_length_m
    }

    /// Median consecutive slot spacing in metres.
    #[inline]
    pub fn median_spacing_m(&self) -> f64 {
        self.median_spacing_m
    }

    #[inline]
    pub(crate) fn is_straight(&self) -> bool {
        self.is_straight
    }

    #[inline]
    pub(crate) fn is_chord_monotonic(&self) -> bool {
        self.is_chord_monotonic
    }

    #[inline]
    pub(crate) fn max_chord_dev_m(&self) -> f64 {
        self.max_chord_dev_m
    }

    #[inline]
    pub(crate) fn slot_chord_u(&self) -> &[f64] {
        &self.slot_chord_u
    }

    #[inline]
    pub(crate) fn slot_caliper(&self) -> &[f32] {
        &self.slot_caliper
    }

    #[inline]
    pub(crate) fn slot_flags(&self) -> &[u8] {
        &self.slot_flags
    }

    #[inline]
    pub(crate) fn chord_basis(&self) -> (f64, f64, f64, f64) {
        (self.ax0, self.ay0, self.tx0, self.ty0)
    }
}
