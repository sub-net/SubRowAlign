//! Right-handed local metric ENU row-frame polyline projection.
//!
//! Spatial orientation contract:
//! - `along_track_m` (`s`): cumulative arc-length along the row polyline from `P_0`,
//!   increasing with `slot_index` (`>= 0` on the row).
//! - `cross_track_m` (`n`): signed perpendicular distance to the row centerline,
//!   positive to the **left** of the forward travel unit tangent `t = (dx, dy) / ||(dx, dy)||`:
//!   `n = -t_y * (x - p_x) + t_x * (y - p_y)`.

use alloc::vec::Vec;

use crate::types::{AlignError, PlantingSlot};

#[inline(always)]
pub(crate) fn abs_f64(x: f64) -> f64 {
    f64::from_bits(x.to_bits() & 0x7FFF_FFFF_FFFF_FFFF)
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
#[derive(Clone, Debug)]
pub struct RowFrame {
    /// Ordered slots sorted ascending by `slot_index`.
    slots: Vec<PlantingSlot>,
    /// Cumulative arc-length `s` for each ordered slot (`s[0] == 0.0`).
    slot_s: Vec<f64>,
    /// Unit forward tangent `(tx, ty)` at each ordered slot.
    slot_tx: Vec<f64>,
    slot_ty: Vec<f64>,
    /// Polyline segments connecting consecutive ordered slots.
    segments: Vec<RowSegment>,
    /// True if all slots are collinear along `(ax0, ay0) + s * (tx0, ty0)` within 1e-6 m.
    is_straight: bool,
    /// First slot coordinates and unit chord tangent for O(1) straight-row projection.
    ax0: f64,
    ay0: f64,
    tx0: f64,
    ty0: f64,
    /// Total arc-length of the row polyline in metres.
    total_length_m: f64,
    /// Median consecutive slot spacing in metres.
    median_spacing_m: f64,
}

impl RowFrame {
    /// Builds a row polyline frame from planting slots.
    ///
    /// Rejects fewer than 2 slots, non-finite coordinates, duplicate `slot_index` or `slot_id`,
    /// or degenerate (zero-length) segments.
    pub fn from_slots(input_slots: &[PlantingSlot]) -> Result<Self, AlignError> {
        if input_slots.len() < 2 {
            return Err(AlignError::InsufficientSlots);
        }

        let mut slots = Vec::with_capacity(input_slots.len());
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
            slots.push(slot);
        }

        if !already_sorted {
            slots.sort_by_key(|s| s.slot_index);
            for pair in slots.windows(2) {
                if pair[0].slot_index == pair[1].slot_index {
                    return Err(AlignError::InvalidSlotOrder);
                }
            }
        }

        // Fast-path check for strictly increasing slot_id (common case), fallback to sort check.
        let mut ids_strictly_inc = true;
        for pair in slots.windows(2) {
            if pair[1].slot_id <= pair[0].slot_id {
                ids_strictly_inc = false;
                break;
            }
        }
        if !ids_strictly_inc {
            let mut ids: Vec<u64> = slots.iter().map(|s| s.slot_id).collect();
            ids.sort_unstable();
            for pair in ids.windows(2) {
                if pair[0] == pair[1] {
                    return Err(AlignError::InvalidSlotOrder);
                }
            }
        }

        let n = slots.len();
        let mut segments = Vec::with_capacity(n - 1);
        let mut slot_s = Vec::with_capacity(n);
        let mut seg_lens = Vec::with_capacity(n - 1);

        let mut cum_s = 0.0_f64;
        slot_s.push(0.0);

        for k in 0..(n - 1) {
            let a = slots[k];
            let b = slots[k + 1];
            let dx = b.x_m - a.x_m;
            let dy = b.y_m - a.y_m;
            let len = libm::sqrt(dx * dx + dy * dy);
            if !len.is_finite() || len <= 1e-9 {
                return Err(AlignError::DegenerateRowGeometry);
            }
            let inv_len = 1.0 / len;
            let tx = dx * inv_len;
            let ty = dy * inv_len;
            segments.push(RowSegment {
                ax: a.x_m,
                ay: a.y_m,
                tx,
                ty,
                len,
                s0: cum_s,
            });
            seg_lens.push(len);
            cum_s += len;
            slot_s.push(cum_s);
        }

        if !cum_s.is_finite() || cum_s <= 1e-9 {
            return Err(AlignError::DegenerateRowGeometry);
        }

        // Check whether all vertices are collinear along the chord P_0 -> P_{N-1}.
        let ax0 = slots[0].x_m;
        let ay0 = slots[0].y_m;
        let chord_dx = slots[n - 1].x_m - ax0;
        let chord_dy = slots[n - 1].y_m - ay0;
        let chord_len = libm::sqrt(chord_dx * chord_dx + chord_dy * chord_dy);
        let (is_straight, tx0, ty0) = if chord_len > 1e-9
            && abs_f64(cum_s - chord_len) <= 1e-6 * cum_s.max(1.0)
        {
            let ctx = chord_dx / chord_len;
            let cty = chord_dy / chord_len;
            let mut straight = true;
            for seg in &segments {
                if seg.tx * ctx + seg.ty * cty < 1.0 - 1e-10 {
                    straight = false;
                    break;
                }
            }
            if straight {
                for slot in &slots {
                    let n_off = -cty * (slot.x_m - ax0) + ctx * (slot.y_m - ay0);
                    if abs_f64(n_off) > 1e-6 {
                        straight = false;
                        break;
                    }
                }
            }
            (straight, ctx, cty)
        } else {
            (false, segments[0].tx, segments[0].ty)
        };

        // Compute per-slot smoothed forward unit tangents.
        let mut slot_tx = Vec::with_capacity(n);
        let mut slot_ty = Vec::with_capacity(n);
        if is_straight {
            slot_tx.resize(n, tx0);
            slot_ty.resize(n, ty0);
        } else {
            for k in 0..n {
                let (tx, ty) = if k == 0 {
                    (segments[0].tx, segments[0].ty)
                } else if k == n - 1 {
                    let last = segments[n - 2];
                    (last.tx, last.ty)
                } else {
                    let a = segments[k - 1];
                    let b = segments[k];
                    let sx = a.tx + b.tx;
                    let sy = a.ty + b.ty;
                    let norm = libm::sqrt(sx * sx + sy * sy);
                    if norm > 1e-9 {
                        (sx / norm, sy / norm)
                    } else {
                        (b.tx, b.ty)
                    }
                };
                slot_tx.push(tx);
                slot_ty.push(ty);
            }
        }

        seg_lens.sort_by(|a, b| a.total_cmp(b));
        let mid = seg_lens.len() / 2;
        let median_spacing_m = if seg_lens.len() % 2 == 1 {
            seg_lens[mid]
        } else {
            0.5 * (seg_lens[mid - 1] + seg_lens[mid])
        };

        Ok(Self {
            slots,
            slot_s,
            slot_tx,
            slot_ty,
            segments,
            is_straight,
            ax0,
            ay0,
            tx0,
            ty0,
            total_length_m: cum_s,
            median_spacing_m,
        })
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

        let num_segs = self.segments.len();
        let mut best_d2 = f64::INFINITY;
        let mut best_s = 0.0_f64;
        let mut best_n = 0.0_f64;

        for (k, seg) in self.segments.iter().enumerate() {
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

            let px = seg.ax + u * seg.tx;
            let py = seg.ay + u * seg.ty;
            let dx = x_m - px;
            let dy = y_m - py;
            let d2 = dx * dx + dy * dy;

            if d2 < best_d2 {
                best_d2 = d2;
                best_s = seg.s0 + u;
                // Left-of-forward signed perpendicular distance:
                // n = -t_y * (x - p_x) + t_x * (y - p_y).
                best_n = -seg.ty * rx + seg.tx * ry;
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
}
