//! Stage 4 — Online trunk-width-augmented particle filter (`SeeTree`, `arxiv:2504.10764`).
//!
//! Tracks a planar robot pose `(x_m, y_m, theta_rad)` in a local right-handed metric ENU
//! coordinate frame against a surveyed planting-slot catalog using swappable odometry steps
//! and robot-frame trunk observations (`+x` forward, `+y` left) with optional caliper widths.
//!
//! Performance architecture:
//! - Pre-dilated 1-cell dense spatial grid with compact 16-byte `GridSlot`s (4 slots per 64-byte
//!   L1 cache line): each cell directly stores the contiguous slice of all slots within
//!   `max_obs_dist_m` of its AABB (sorted by descending `row_idx`), turning every lookup into
//!   ONE direct array index with zero `3x3` cell loops (`GridStorage::Hashed` fallback for huge
//!   or sparse maps).
//! - Particle-parallel Structure-of-Arrays (SoA) SIMD kernels (`src/simd.rs`, 8-wide AVX2+FMA /
//!   4-wide SSE4.1, NEON, WASM SIMD128) evaluating 8 (or 4) particles simultaneously per
//!   observation with hoisted scalar caliper Huber NLL, register-resident 2-row tracking,
//!   1-trig half-step vectorized `predict`, vectorized `fast_exp_neg_f32` weight tempering,
//!   and vectorized moment estimation.

use alloc::vec;
use alloc::vec::Vec;
use core::f64::consts::{PI, TAU};

use crate::math::{
    abs_f32, abs_f64, fast_floor_f32, fast_sincos_f64, fast_sqrt_f32, fast_sqrt_f64, FastRng,
};
#[cfg(not(feature = "simd"))]
use crate::math::{fast_exp_neg_f32, fast_sincos_f32, wrap_angle_f32};
use crate::types::{
    AlignError, LocalTrunkObs, OdomStep, Particle, PlantingSlot, Pose2D, PoseEstimate, PoseStd,
    SeeTreeConfig,
};

/// Maximum cell count for the pre-dilated 1-cell dense spatial grid before falling back
/// to an open-addressed spatial hash table.
const MAX_DILATED_GRID_CELLS: u64 = 65_536;
const MAX_DILATED_INPUT_SLOTS: usize = 20_000;
/// Cap on replicated dilated-grid entries before falling back to the spatial hash.
const MAX_DILATED_REPLICATED_SLOTS: u64 = 131_072;

/// Huber transition threshold in standard deviations for trunk position and caliper residuals.
pub(crate) const HUBER_DELTA_F32: f32 = 2.5;
pub(crate) const HALF_HUBER_DELTA_F32: f32 = 0.5 * HUBER_DELTA_F32;
pub(crate) const NO_ROW: u32 = u32::MAX;
/// Minimum positive physical tolerance/sigma (metres) so `f64 -> f32` never underflows to `0.0`.
const MIN_POSITIVE_TOL_M: f64 = 1e-12;

/// Compact 16-byte cache-friendly catalog planting slot in local `f32` coordinates relative
/// to `(origin_x, origin_y)` (4 slots per 64-byte L1 cache line).
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct GridSlot {
    pub(crate) x_rel: f32,
    pub(crate) y_rel: f32,
    /// `<= 0.0` if prior caliper is unavailable.
    pub(crate) prior_caliper_m: f32,
    /// Dense internal row index into `SpatialGrid::unique_row_ids` (guaranteed `< NO_ROW`).
    pub(crate) row_idx: u32,
}

const _: () = assert!(core::mem::size_of::<GridSlot>() == 16);

#[derive(Clone, Copy, Debug, Default)]
struct HashBucket {
    key: u64,
    start: u32,
    end: u32,
}

#[derive(Clone, Debug)]
enum GridStorage {
    /// Pre-dilated 1-cell dense grid: cell `(cx, cy)` directly contains every `GridSlot` whose
    /// Euclidean distance to the cell AABB is `<= max_obs_dist_m`.
    DilatedDense { nx: u32, ny: u32, offsets: Vec<u32> },
    /// Open-addressed 2D spatial hash fallback for very large or sparse maps.
    Hashed {
        mask: usize,
        buckets: Vec<HashBucket>,
    },
}

/// O(1) 2D spatial grid built from catalog `PlantingSlot`s in compact 16-byte `GridSlot`s.
#[derive(Clone, Debug)]
struct SpatialGrid {
    origin_x: f64,
    origin_y: f64,
    inv_cell_m: f32,
    /// Sorted unique external `row_id`s; `GridSlot::row_idx` indexes into this table.
    unique_row_ids: Vec<u32>,
    slots: Vec<GridSlot>,
    storage: GridStorage,
}

#[inline(always)]
fn pack_cell_key(cx: i32, cy: i32) -> u64 {
    ((cx as u32 as u64) << 32) | (cy as u32 as u64)
}

#[inline(always)]
fn hash_cell_key(key: u64) -> usize {
    let mut z = key.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    (z ^ (z >> 31)) as usize
}

/// Converts a floored axis span into a cell count without overflowing `i64`.
#[inline]
fn dilated_axis_cells_from_f64_floor(floored: f64) -> u64 {
    if !floored.is_finite() {
        return u64::MAX;
    }
    let n = if floored >= i64::MAX as f64 {
        i64::MAX
    } else if floored <= i64::MIN as f64 {
        i64::MIN
    } else {
        floored as i64
    };
    n.saturating_add(1).max(1) as u64
}

/// Converts an `i32` floored axis span into a cell count without overflowing.
#[inline]
fn dilated_axis_cells_from_i32_floor(floored: i32) -> u64 {
    (floored as i64).saturating_add(1).max(1) as u64
}

/// Saturating `floor(v) as i32` for hash-bucket keys computed from stored `f32` coords.
#[inline(always)]
fn hash_cell_index_f32(v: f32) -> i32 {
    if v.is_nan() {
        return 0;
    }
    if !v.is_finite() {
        return if v.is_sign_negative() {
            i32::MIN
        } else {
            i32::MAX
        };
    }
    let i = v as i32;
    i.saturating_sub(i32::from(v < (i as f32)))
}

/// Expands `[w - r, w + r]` by at most 2 ULPs while the 1-D match predicate still holds.
#[inline]
fn tightened_axis_bounds(w: f32, r: f32, max_d2: f32) -> (f32, f32) {
    let mut lo = w - r;
    let mut hi = w + r;
    for _ in 0..2 {
        let prev = lo.next_down();
        if prev.is_finite() && (w - prev) * (w - prev) <= max_d2 {
            lo = prev;
        } else {
            break;
        }
    }
    for _ in 0..2 {
        let next = hi.next_up();
        if next.is_finite() && (next - w) * (next - w) <= max_d2 {
            hi = next;
        } else {
            break;
        }
    }
    let lo = if lo.is_finite() { lo } else { f32::MIN };
    let hi = if hi.is_finite() { hi } else { f32::MAX };
    (lo, hi)
}

/// Inclusive cell-span length, or `0` when the bounds are inverted.
#[inline]
fn hash_cell_span(min_c: i32, max_c: i32) -> u64 {
    if max_c < min_c {
        0
    } else {
        (max_c as i64 - min_c as i64 + 1) as u64
    }
}

/// Precomputed constants for branch-lean `f32` observation likelihood evaluation.
#[derive(Clone, Copy, Debug)]
pub(crate) struct MatchParams {
    pub(crate) max_dist_m: f32,
    pub(crate) max_dist_sq: f32,
    pub(crate) inv_sigma_pos: f32,
    pub(crate) inv_sigma_pos2: f32,
    pub(crate) huber_pos_sq: f32,
    pub(crate) inv_sigma_width: f32,
    pub(crate) outlier_nll_floor: f32,
}

impl MatchParams {
    #[inline]
    fn from_cfg(cfg: &SeeTreeConfig) -> Self {
        let max_dist_m = (cfg.max_obs_dist_m as f32).max(1e-12_f32);
        let sigma_pos = (cfg.sigma_pos_m as f32).max(1e-12_f32);
        let sigma_width = (cfg.sigma_width_m as f32).max(1e-12_f32);
        let inv_sigma_pos = 1.0 / sigma_pos;
        let huber_pos = HUBER_DELTA_F32 * sigma_pos;
        Self {
            max_dist_m,
            max_dist_sq: max_dist_m * max_dist_m,
            inv_sigma_pos,
            inv_sigma_pos2: inv_sigma_pos * inv_sigma_pos,
            huber_pos_sq: huber_pos * huber_pos,
            inv_sigma_width: 1.0 / sigma_width,
            outlier_nll_floor: cfg.outlier_nll_floor as f32,
        }
    }
}

/// Huberized negative log-likelihood for scalar residual `r` in `f32`.
#[inline(always)]
pub(crate) fn huber_nll_f32(r: f32) -> f32 {
    let ar = abs_f32(r);
    if ar <= HUBER_DELTA_F32 {
        0.5 * ar * ar
    } else {
        HUBER_DELTA_F32 * (ar - HALF_HUBER_DELTA_F32)
    }
}

/// Evaluates a contiguous dilated cell slice with caliper likelihood (hoisted branch).
#[inline(always)]
pub(crate) fn eval_cell_caliper_scalar(
    cell_slots: &[GridSlot],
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

    for slot in cell_slots {
        let dx = wx - slot.x_rel;
        let dy = wy - slot.y_rel;
        let d2 = dx * dx + dy * dy;
        if d2 > max_d2 {
            continue;
        }
        let nll_pos = if d2 <= huber_sq {
            0.5 * d2 * inv_sp2
        } else {
            HUBER_DELTA_F32 * (fast_sqrt_f32(d2) * inv_sp - HALF_HUBER_DELTA_F32)
        };
        if nll_pos > best_nll {
            continue;
        }
        let nll_w = if slot.prior_caliper_m > 0.0 {
            huber_nll_f32((obs_caliper - slot.prior_caliper_m) * inv_sw)
        } else {
            0.5
        };
        let nll = nll_pos + nll_w;
        if nll < best_nll || (nll == best_nll && slot.row_idx > best_row) {
            best_nll = nll;
            best_row = slot.row_idx;
            best_d2 = d2;
        }
    }

    *best = (best_nll, best_row, best_d2);
}

/// Evaluates a contiguous dilated cell slice without caliper (position-only, minimal branches).
#[inline(always)]
pub(crate) fn eval_cell_pos_only_scalar(
    cell_slots: &[GridSlot],
    wx: f32,
    wy: f32,
    mp: &MatchParams,
    best: &mut (f32, u32, f32),
) {
    let mut best_local_d2 = best.2;
    let mut found_row = best.1;

    for slot in cell_slots {
        let dx = wx - slot.x_rel;
        let dy = wy - slot.y_rel;
        let d2 = dx * dx + dy * dy;
        if d2 < best_local_d2 || (d2 == best_local_d2 && slot.row_idx > found_row) {
            best_local_d2 = d2;
            found_row = slot.row_idx;
        }
    }

    if found_row != best.1 || best_local_d2 < best.2 {
        let nll_pos = if best_local_d2 <= mp.huber_pos_sq {
            0.5 * best_local_d2 * mp.inv_sigma_pos2
        } else {
            HUBER_DELTA_F32
                * (fast_sqrt_f32(best_local_d2) * mp.inv_sigma_pos - HALF_HUBER_DELTA_F32)
        };
        if nll_pos < best.0 || (nll_pos == best.0 && best.1 != NO_ROW && found_row > best.1) {
            *best = (nll_pos, found_row, best_local_d2);
        }
    }
}

impl SpatialGrid {
    fn build(input_slots: &[PlantingSlot], cfg: &SeeTreeConfig) -> Self {
        let has_occupied = input_slots.iter().any(|s| !s.is_expected_empty());
        let r = cfg.max_obs_dist_m;
        let r_f32 = r as f32;
        let r2_pad = r_f32 * r_f32 * 1.0005 + 1e-6;
        let r_box = {
            let expanded = libm::sqrtf(r2_pad).next_up();
            if expanded.is_finite() {
                expanded
            } else {
                r_f32
            }
        };

        let mut min_x = f64::INFINITY;
        let mut min_y = f64::INFINITY;
        let mut max_x = f64::NEG_INFINITY;
        let mut max_y = f64::NEG_INFINITY;
        let mut occ_count = 0usize;
        let mut unique_row_ids: Vec<u32> = Vec::new();

        for s in input_slots {
            if has_occupied && s.is_expected_empty() {
                continue;
            }
            occ_count += 1;
            if unique_row_ids.last().copied() != Some(s.row_id) {
                unique_row_ids.push(s.row_id);
            }
            if s.x_m < min_x {
                min_x = s.x_m;
            }
            if s.x_m > max_x {
                max_x = s.x_m;
            }
            if s.y_m < min_y {
                min_y = s.y_m;
            }
            if s.y_m > max_y {
                max_y = s.y_m;
            }
        }
        unique_row_ids.sort_unstable();
        unique_row_ids.dedup();
        let map_row_id = |row_id: u32, cache: &mut Option<(u32, u32)>| -> u32 {
            if let Some((prev_id, prev_idx)) = *cache {
                if prev_id == row_id {
                    return prev_idx;
                }
            }
            let idx = unique_row_ids.binary_search(&row_id).unwrap_or(0) as u32;
            *cache = Some((row_id, idx));
            idx
        };
        if occ_count == 0 || !min_x.is_finite() {
            min_x = 0.0;
            min_y = 0.0;
            max_x = 0.0;
            max_y = 0.0;
        }

        // Choose cell size for 1-cell pre-dilated lookup so each cell holds ~1-4 slots.
        // Prefer 1.0 m cells so a converged 8-particle chunk more often shares one cell.
        let dilated_cell_m = cfg.grid_cell_m.clamp(0.4, 1.0).max(r.min(1.0));
        let origin_x_dil = min_x - r;
        let origin_y_dil = min_y - r;
        let span_x_m = (max_x - min_x) + 2.0 * r;
        let span_y_m = (max_y - min_y) + 2.0 * r;
        let cell_f32 = dilated_cell_m as f32;
        let inv_cell_f32 = 1.0 / cell_f32;
        // Lookup uses f32 coords. Size the grid so the farthest dilated f32 sample stays in-range.
        let max_x_rel_f32 = ((max_x - origin_x_dil) as f32) + r_f32;
        let max_y_rel_f32 = ((max_y - origin_y_dil) as f32) + r_f32;
        let finite_dilated = span_x_m.is_finite()
            && span_y_m.is_finite()
            && max_x_rel_f32.is_finite()
            && max_y_rel_f32.is_finite();
        let (nx_u64, ny_u64, total_cells) = if finite_dilated {
            let nx_f64 = dilated_axis_cells_from_f64_floor(libm::floor(span_x_m / dilated_cell_m));
            let ny_f64 = dilated_axis_cells_from_f64_floor(libm::floor(span_y_m / dilated_cell_m));
            let nx_f32 =
                dilated_axis_cells_from_i32_floor(fast_floor_f32(max_x_rel_f32 * inv_cell_f32));
            let ny_f32 =
                dilated_axis_cells_from_i32_floor(fast_floor_f32(max_y_rel_f32 * inv_cell_f32));
            let nx_u64 = nx_f64.max(nx_f32);
            let ny_u64 = ny_f64.max(ny_f32);
            (nx_u64, ny_u64, nx_u64.saturating_mul(ny_u64))
        } else {
            (u64::MAX, u64::MAX, u64::MAX)
        };
        // Keep every map that master hashes on the hash path, even when 1.0 m cells fit.
        let base_cell_m = r.min(cfg.grid_cell_m).clamp(0.4, 1.0);
        let base_total_cells = if span_x_m.is_finite() && span_y_m.is_finite() {
            let base_nx = dilated_axis_cells_from_f64_floor(libm::floor(span_x_m / base_cell_m));
            let base_ny = dilated_axis_cells_from_f64_floor(libm::floor(span_y_m / base_cell_m));
            base_nx.saturating_mul(base_ny)
        } else {
            u64::MAX
        };

        if finite_dilated
            && total_cells <= MAX_DILATED_GRID_CELLS
            && base_total_cells <= MAX_DILATED_GRID_CELLS
            && occ_count <= MAX_DILATED_INPUT_SLOTS
        {
            let nx = nx_u64 as u32;
            let ny = ny_u64 as u32;
            let nx_i = nx as i32;
            let ny_i = ny as i32;
            let cell_count = total_cells as usize;

            let mut local_slots = Vec::with_capacity(occ_count);
            let mut row_cache: Option<(u32, u32)> = None;
            for s in input_slots {
                if has_occupied && s.is_expected_empty() {
                    continue;
                }
                local_slots.push(GridSlot {
                    x_rel: (s.x_m - origin_x_dil) as f32,
                    y_rel: (s.y_m - origin_y_dil) as f32,
                    prior_caliper_m: if s.has_valid_caliper() {
                        s.prior_caliper_m
                    } else {
                        0.0
                    },
                    row_idx: map_row_id(s.row_id, &mut row_cache),
                });
            }

            // Pass 1: count slots whose circle of radius `r` intersects each cell's AABB.
            // Abort as soon as replication exceeds the cap so a huge radius cannot scan
            // `O(occ_count * nx * ny)` cells before falling back to the hash table.
            let max_replicated =
                MAX_DILATED_REPLICATED_SLOTS.min((occ_count as u64).saturating_mul(64).max(16_384));
            let mut counts = vec![0u32; cell_count];
            let mut running = 0u64;
            'count_slots: for gs in &local_slots {
                let cx0 = hash_cell_index_f32((gs.x_rel - r_box) * inv_cell_f32).max(0);
                let cx1 = hash_cell_index_f32((gs.x_rel + r_box) * inv_cell_f32).min(nx_i - 1);
                let cy0 = hash_cell_index_f32((gs.y_rel - r_box) * inv_cell_f32).max(0);
                let cy1 = hash_cell_index_f32((gs.y_rel + r_box) * inv_cell_f32).min(ny_i - 1);
                for cy in cy0..=cy1 {
                    let y_lo = (cy as f32) * cell_f32;
                    let y_hi = y_lo + cell_f32;
                    let dy = if gs.y_rel < y_lo {
                        y_lo - gs.y_rel
                    } else if gs.y_rel > y_hi {
                        gs.y_rel - y_hi
                    } else {
                        0.0
                    };
                    let dy2 = dy * dy;
                    if dy2 > r2_pad {
                        continue;
                    }
                    let row_base = (cy as usize) * (nx as usize);
                    for cx in cx0..=cx1 {
                        let x_lo = (cx as f32) * cell_f32;
                        let x_hi = x_lo + cell_f32;
                        let dx = if gs.x_rel < x_lo {
                            x_lo - gs.x_rel
                        } else if gs.x_rel > x_hi {
                            gs.x_rel - x_hi
                        } else {
                            0.0
                        };
                        if dx * dx + dy2 <= r2_pad {
                            counts[row_base + cx as usize] += 1;
                            running = running.saturating_add(1);
                            if running > max_replicated {
                                break 'count_slots;
                            }
                        }
                    }
                }
            }

            if running <= max_replicated && running <= u32::MAX as u64 {
                let mut offsets = vec![0u32; cell_count + 1];
                let mut prefix = 0u64;
                for i in 0..cell_count {
                    offsets[i] = prefix as u32;
                    prefix = prefix.saturating_add(counts[i] as u64);
                }
                offsets[cell_count] = running as u32;

                // Pass 2: fill contiguous dilated cell slices.
                let mut cursor = offsets[..cell_count].to_vec();
                let mut slots = vec![GridSlot::default(); running as usize];
                for gs in &local_slots {
                    let cx0 = hash_cell_index_f32((gs.x_rel - r_box) * inv_cell_f32).max(0);
                    let cx1 = hash_cell_index_f32((gs.x_rel + r_box) * inv_cell_f32).min(nx_i - 1);
                    let cy0 = hash_cell_index_f32((gs.y_rel - r_box) * inv_cell_f32).max(0);
                    let cy1 = hash_cell_index_f32((gs.y_rel + r_box) * inv_cell_f32).min(ny_i - 1);
                    for cy in cy0..=cy1 {
                        let y_lo = (cy as f32) * cell_f32;
                        let y_hi = y_lo + cell_f32;
                        let dy = if gs.y_rel < y_lo {
                            y_lo - gs.y_rel
                        } else if gs.y_rel > y_hi {
                            gs.y_rel - y_hi
                        } else {
                            0.0
                        };
                        let dy2 = dy * dy;
                        if dy2 > r2_pad {
                            continue;
                        }
                        let row_base = (cy as usize) * (nx as usize);
                        for cx in cx0..=cx1 {
                            let x_lo = (cx as f32) * cell_f32;
                            let x_hi = x_lo + cell_f32;
                            let dx = if gs.x_rel < x_lo {
                                x_lo - gs.x_rel
                            } else if gs.x_rel > x_hi {
                                gs.x_rel - x_hi
                            } else {
                                0.0
                            };
                            if dx * dx + dy2 <= r2_pad {
                                let idx = row_base + cx as usize;
                                let dst = cursor[idx] as usize;
                                slots[dst] = *gs;
                                cursor[idx] += 1;
                            }
                        }
                    }
                }

                // Scan larger row_idx first. Equal-distance ties then keep the larger
                // row, which matches master on the equidistant 10/20 reproducer.
                for cy in 0..ny {
                    let row_base = (cy as usize) * (nx as usize);
                    for cx in 0..nx {
                        let idx = row_base + cx as usize;
                        let start = offsets[idx] as usize;
                        let end = offsets[idx + 1] as usize;
                        if end - start > 1 {
                            slots[start..end]
                                .sort_unstable_by_key(|slot| core::cmp::Reverse(slot.row_idx));
                        }
                    }
                }

                return Self {
                    origin_x: origin_x_dil,
                    origin_y: origin_y_dil,
                    inv_cell_m: inv_cell_f32,
                    unique_row_ids,
                    slots,
                    storage: GridStorage::DilatedDense { nx, ny, offsets },
                };
            }
        }

        // Open-addressed spatial hash fallback for huge/sparse maps.
        // Keep master's dense origin when master would have selected DilatedDense,
        // even if this branch hashes after f32 extent expansion or the replication cap.
        let baseline_dense = base_total_cells <= MAX_DILATED_GRID_CELLS
            && occ_count <= MAX_DILATED_INPUT_SLOTS
            && origin_x_dil.is_finite()
            && origin_y_dil.is_finite();
        let hash_cell_m = cfg.grid_cell_m.max(r);
        let inv_cell_f32 = (1.0 / hash_cell_m) as f32;
        let origin_x = if baseline_dense { origin_x_dil } else { min_x };
        let origin_y = if baseline_dense { origin_y_dil } else { min_y };

        let mut tagged: Vec<(i32, i32, GridSlot)> = Vec::with_capacity(occ_count);
        let mut row_cache: Option<(u32, u32)> = None;
        for s in input_slots {
            if has_occupied && s.is_expected_empty() {
                continue;
            }
            let x_rel = (s.x_m - origin_x) as f32;
            let y_rel = (s.y_m - origin_y) as f32;
            let cx = hash_cell_index_f32(x_rel * inv_cell_f32);
            let cy = hash_cell_index_f32(y_rel * inv_cell_f32);
            tagged.push((
                cx,
                cy,
                GridSlot {
                    x_rel,
                    y_rel,
                    prior_caliper_m: if s.has_valid_caliper() {
                        s.prior_caliper_m
                    } else {
                        0.0
                    },
                    row_idx: map_row_id(s.row_id, &mut row_cache),
                },
            ));
        }

        tagged.sort_unstable_by_key(|&(cx, cy, _)| pack_cell_key(cx, cy));
        let mut slots = Vec::with_capacity(tagged.len());
        let mut runs: Vec<(u64, u32, u32)> = Vec::new();
        let mut i = 0usize;
        while i < tagged.len() {
            let key = pack_cell_key(tagged[i].0, tagged[i].1);
            let start = i as u32;
            while i < tagged.len() && pack_cell_key(tagged[i].0, tagged[i].1) == key {
                slots.push(tagged[i].2);
                i += 1;
            }
            runs.push((key, start, i as u32));
        }

        let cap = (runs.len().saturating_mul(2)).next_power_of_two().max(16);
        let mask = cap - 1;
        let mut buckets = vec![HashBucket::default(); cap];
        for (key, start, end) in runs {
            let mut pos = hash_cell_key(key) & mask;
            while buckets[pos].end != 0 {
                pos = (pos + 1) & mask;
            }
            buckets[pos] = HashBucket { key, start, end };
        }

        Self {
            origin_x,
            origin_y,
            inv_cell_m: inv_cell_f32,
            unique_row_ids,
            slots,
            storage: GridStorage::Hashed { mask, buckets },
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    fn best_match_hashed_f32(
        &self,
        mask: usize,
        buckets: &[HashBucket],
        wx: f32,
        wy: f32,
        obs_caliper: f32,
        has_obs_caliper: bool,
        mp: &MatchParams,
    ) -> (f32, u32, f32) {
        let mut best = (mp.outlier_nll_floor, NO_ROW, mp.max_dist_sq);
        if !mp.max_dist_sq.is_finite() || self.inv_cell_m == 0.0 {
            return self.scan_slots_linear_f32(wx, wy, obs_caliper, has_obs_caliper, mp, best);
        }

        let (lo_x, hi_x) = tightened_axis_bounds(wx, mp.max_dist_m, mp.max_dist_sq);
        let (lo_y, hi_y) = tightened_axis_bounds(wy, mp.max_dist_m, mp.max_dist_sq);
        let min_cx = hash_cell_index_f32(lo_x * self.inv_cell_m);
        let max_cx = hash_cell_index_f32(hi_x * self.inv_cell_m);
        let min_cy = hash_cell_index_f32(lo_y * self.inv_cell_m);
        let max_cy = hash_cell_index_f32(hi_y * self.inv_cell_m);
        let visit_cells =
            hash_cell_span(min_cx, max_cx).saturating_mul(hash_cell_span(min_cy, max_cy));
        if visit_cells > 64 && visit_cells >= self.slots.len() as u64 {
            return self.scan_slots_linear_f32(wx, wy, obs_caliper, has_obs_caliper, mp, best);
        }

        for cy in min_cy..=max_cy {
            for cx in min_cx..=max_cx {
                let key = pack_cell_key(cx, cy);
                let mut pos = hash_cell_key(key) & mask;
                loop {
                    let b = buckets[pos];
                    if b.end == 0 {
                        break;
                    }
                    if b.key == key {
                        let slice = &self.slots[b.start as usize..b.end as usize];
                        if has_obs_caliper {
                            eval_cell_caliper_scalar(slice, wx, wy, obs_caliper, mp, &mut best);
                        } else {
                            eval_cell_pos_only_scalar(slice, wx, wy, mp, &mut best);
                        }
                        break;
                    }
                    pos = (pos + 1) & mask;
                }
            }
        }
        best
    }

    #[inline(always)]
    fn scan_slots_linear_f32(
        &self,
        wx: f32,
        wy: f32,
        obs_caliper: f32,
        has_obs_caliper: bool,
        mp: &MatchParams,
        mut best: (f32, u32, f32),
    ) -> (f32, u32, f32) {
        if has_obs_caliper {
            eval_cell_caliper_scalar(&self.slots, wx, wy, obs_caliper, mp, &mut best);
        } else {
            eval_cell_pos_only_scalar(&self.slots, wx, wy, mp, &mut best);
        }
        best
    }
}

/// Wraps an angle in radians into `(-PI, PI]` with a single-step fast path.
#[inline(always)]
fn wrap_angle(mut a: f64) -> f64 {
    if a > PI {
        a -= TAU;
        if a > PI {
            return wrap_angle_slow(a);
        }
    } else if a <= -PI {
        a += TAU;
        if a <= -PI {
            return wrap_angle_slow(a);
        }
    }
    a
}

#[cold]
#[inline(never)]
fn wrap_angle_slow(a: f64) -> f64 {
    if !a.is_finite() {
        return 0.0;
    }
    let mut r = libm::remainder(a, TAU);
    if r <= -PI {
        r += TAU;
    } else if r > PI {
        r -= TAU;
    }
    r.clamp(-PI, PI)
}

/// Records an observation vote for a 3rd+ distinct row on `lane`, using the 2-slot inline
/// array first and spilling any 5th+ distinct row into the reusable `spill` buffer so no
/// row identity is ever dropped.
#[inline(always)]
pub(crate) fn record_extra_row(
    lane: u8,
    rid: u32,
    d2: f32,
    extra_rows: &mut [(u32, u16, f32); 2],
    elen: &mut usize,
    spill: &mut Vec<(u8, u32, u16, f32)>,
    any_spill: &mut bool,
) {
    for entry in &mut extra_rows[..*elen] {
        if entry.0 == rid {
            entry.1 = entry.1.saturating_add(1);
            entry.2 += d2;
            return;
        }
    }
    if *elen < extra_rows.len() {
        extra_rows[*elen] = (rid, 1, d2);
        *elen += 1;
        return;
    }
    if !*any_spill {
        spill.clear();
        *any_spill = true;
    }
    for entry in spill.iter_mut() {
        if entry.0 == lane && entry.1 == rid {
            entry.2 = entry.2.saturating_add(1);
            entry.3 += d2;
            return;
        }
    }
    spill.push((lane, rid, 1, d2));
}

/// Resolves the dominant `(row_idx, count, d2_sum)` across `r0`, `r1`, inline `extra`, and
/// any spilled 5th+ distinct rows for `lane`.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub(crate) fn resolve_dominant_row(
    lane: u8,
    r0: u32,
    c0: u16,
    d0: f32,
    r1: u32,
    c1: u16,
    d1: f32,
    extra: &[(u32, u16, f32)],
    spill: &[(u8, u32, u16, f32)],
    any_spill: bool,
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
    if any_spill {
        for &(slane, rid, cnt, d2_sum) in spill {
            if slane == lane
                && (cnt > dom_count
                    || (cnt == dom_count
                        && (d2_sum < dom_d2 || (d2_sum == dom_d2 && rid < dom_row))))
            {
                dom_row = rid;
                dom_count = cnt;
                dom_d2 = d2_sum;
            }
        }
    }
    (dom_row, dom_count, dom_d2)
}

/// Pre-validated observation stored in compact `f32` scratch to avoid per-step allocations.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ValidObs {
    pub(crate) x_m: f32,
    pub(crate) y_m: f32,
    pub(crate) caliper_m: f32,
    pub(crate) conf_weight: f32,
    pub(crate) has_caliper: bool,
}

/// Per-row vote accumulator for deterministic `matched_row_id` inference.
#[derive(Clone, Copy, Debug)]
struct RowVote {
    row_idx: u32,
    weight_sum: f64,
    weighted_d2_sum: f64,
}

/// Online trunk-width-augmented particle filter (`SeeTree`, `arxiv:2504.10764`).
///
/// Maintains a deterministic set of planar pose hypotheses `(x_m, y_m, theta_rad, weight)`
/// against a local 2D spatial grid of surveyed `PlantingSlot` landmarks.
#[derive(Clone, Debug)]
pub struct SeeTreeFilter {
    cfg: SeeTreeConfig,
    match_params: MatchParams,
    grid: SpatialGrid,
    // Public-facing AoS view kept synced for `&[Particle]` callers.
    particles: Vec<Particle>,
    // Contiguous SoA particle storage for vectorized predict/update/estimate hot loops.
    xs: Vec<f64>,
    ys: Vec<f64>,
    px_rel: Vec<f32>,
    py_rel: Vec<f32>,
    thetas_f32: Vec<f32>,
    cos_f32: Vec<f32>,
    sin_f32: Vec<f32>,
    weights_f32: Vec<f32>,
    log_w_f32: Vec<f32>,
    // Deterministic 128-layer Ziggurat RNG.
    rng: FastRng,
    in_headland: bool,
    matched_row_id: Option<u32>,
    // Pre-allocated scratch buffers so `predict` and `update` perform zero heap allocations.
    scratch_particles: Vec<Particle>,
    scratch_xs: Vec<f64>,
    scratch_ys: Vec<f64>,
    scratch_px_rel: Vec<f32>,
    scratch_py_rel: Vec<f32>,
    scratch_thetas_f32: Vec<f32>,
    scratch_cos_f32: Vec<f32>,
    scratch_sin_f32: Vec<f32>,
    noise_ds: Vec<f32>,
    noise_dlat: Vec<f32>,
    noise_dth: Vec<f32>,
    step_ll_f32: Vec<f32>,
    trial_w_f32: Vec<f32>,
    particle_row: Vec<u32>,
    particle_matches: Vec<u16>,
    particle_d2_sum: Vec<f32>,
    valid_obs: Vec<ValidObs>,
    row_votes: Vec<RowVote>,
    extra_row_spill: Vec<(u8, u32, u16, f32)>,
}

impl SeeTreeFilter {
    /// Creates a new `SeeTreeFilter` using [`SeeTreeConfig::default()`].
    ///
    /// Rejects empty `slots`, `num_particles == 0`, negative standard deviations,
    /// or non-finite coordinates / pose parameters.
    pub fn new(
        slots: &[PlantingSlot],
        init_pose: Pose2D,
        init_std: PoseStd,
        num_particles: usize,
        seed: u64,
    ) -> Result<Self, AlignError> {
        Self::with_config(
            slots,
            init_pose,
            init_std,
            num_particles,
            seed,
            SeeTreeConfig::default(),
        )
    }

    /// Creates a new `SeeTreeFilter` with explicit [`SeeTreeConfig`].
    pub fn with_config(
        slots: &[PlantingSlot],
        init_pose: Pose2D,
        init_std: PoseStd,
        num_particles: usize,
        seed: u64,
        cfg: SeeTreeConfig,
    ) -> Result<Self, AlignError> {
        if slots.is_empty() {
            return Err(AlignError::InsufficientSlots);
        }
        if num_particles == 0 {
            return Err(AlignError::InvalidConfig);
        }
        validate_init_inputs(slots, init_pose, init_std, cfg)?;

        let grid = SpatialGrid::build(slots, &cfg);
        let match_params = MatchParams::from_cfg(&cfg);
        let ox = grid.origin_x;
        let oy = grid.origin_y;

        let mut rng = FastRng::new(seed);
        let inv_n = 1.0 / (num_particles as f64);
        let inv_n_f32 = inv_n as f32;
        let init_log_w = -libm::log(num_particles as f64) as f32;

        let mut particles = Vec::with_capacity(num_particles);
        let mut xs = Vec::with_capacity(num_particles);
        let mut ys = Vec::with_capacity(num_particles);
        let mut px_rel = Vec::with_capacity(num_particles);
        let mut py_rel = Vec::with_capacity(num_particles);
        let mut thetas_f32 = Vec::with_capacity(num_particles);
        let mut cos_f32 = Vec::with_capacity(num_particles);
        let mut sin_f32 = Vec::with_capacity(num_particles);
        let weights_f32 = vec![inv_n_f32; num_particles];
        let log_w_f32 = vec![init_log_w; num_particles];

        for _ in 0..num_particles {
            let x_m = init_pose.x_m + rng.next_normal() * init_std.x_m;
            let y_m = init_pose.y_m + rng.next_normal() * init_std.y_m;
            let theta_rad =
                wrap_angle(init_pose.theta_rad + rng.next_normal() * init_std.theta_rad);
            let (s, c) = fast_sincos_f64(theta_rad);

            particles.push(Particle {
                x_m,
                y_m,
                theta_rad,
                weight: inv_n,
            });
            xs.push(x_m);
            ys.push(y_m);
            px_rel.push((x_m - ox) as f32);
            py_rel.push((y_m - oy) as f32);
            thetas_f32.push(theta_rad as f32);
            cos_f32.push(c as f32);
            sin_f32.push(s as f32);
        }

        let zero_p = Particle {
            x_m: 0.0,
            y_m: 0.0,
            theta_rad: 0.0,
            weight: inv_n,
        };

        Ok(Self {
            cfg,
            match_params,
            grid,
            particles,
            xs,
            ys,
            px_rel,
            py_rel,
            thetas_f32,
            cos_f32,
            sin_f32,
            weights_f32,
            log_w_f32,
            rng,
            in_headland: false,
            matched_row_id: None,
            scratch_particles: vec![zero_p; num_particles],
            scratch_xs: vec![0.0; num_particles],
            scratch_ys: vec![0.0; num_particles],
            scratch_px_rel: vec![0.0; num_particles],
            scratch_py_rel: vec![0.0; num_particles],
            scratch_thetas_f32: vec![0.0; num_particles],
            scratch_cos_f32: vec![0.0; num_particles],
            scratch_sin_f32: vec![0.0; num_particles],
            noise_ds: vec![0.0; num_particles],
            noise_dlat: vec![0.0; num_particles],
            noise_dth: vec![0.0; num_particles],
            step_ll_f32: vec![0.0; num_particles],
            trial_w_f32: vec![0.0; num_particles],
            particle_row: vec![NO_ROW; num_particles],
            particle_matches: vec![0; num_particles],
            particle_d2_sum: vec![0.0; num_particles],
            valid_obs: Vec::with_capacity(32),
            row_votes: Vec::with_capacity(16),
            extra_row_spill: Vec::new(),
        })
    }

    /// Propagates all particles forward using an incremental odometry step.
    ///
    /// Uses midpoint heading integration (accurate through curved headland U-turns),
    /// vectorized polynomial `sincos_f32` when `simd` is enabled, and 128-layer Ziggurat
    /// Gaussian noise. Non-finite odometry inputs are ignored cleanly.
    pub fn predict(&mut self, odom: OdomStep) {
        if !odom.ds_m.is_finite() || !odom.dtheta_rad.is_finite() || !odom.dlat_m.is_finite() {
            return;
        }

        let entering_headland = odom.in_headland && !self.in_headland;
        self.in_headland = odom.in_headland;
        if entering_headland {
            self.matched_row_id = None;
        }

        let trans_mag = fast_sqrt_f64(odom.ds_m * odom.ds_m + odom.dlat_m * odom.dlat_m);
        let rot_mag = abs_f64(odom.dtheta_rad);
        if trans_mag == 0.0 && rot_mag == 0.0 {
            return;
        }

        let base_scale = fast_sqrt_f64((trans_mag + 0.5 * rot_mag).max(0.04));
        let noise_scale = if self.in_headland {
            base_scale * self.cfg.headland_noise_scale
        } else {
            base_scale
        };

        let sig_s = self.cfg.sigma_s_m * noise_scale;
        let sig_lat = self.cfg.sigma_lat_m * noise_scale;
        let sig_theta = self.cfg.sigma_theta_rad * noise_scale;
        let ox = self.grid.origin_x;
        let oy = self.grid.origin_y;

        for ((ds, dlat), dth) in self
            .noise_ds
            .iter_mut()
            .zip(self.noise_dlat.iter_mut())
            .zip(self.noise_dth.iter_mut())
        {
            *ds = (odom.ds_m + self.rng.next_normal() * sig_s) as f32;
            *dlat = (odom.dlat_m + self.rng.next_normal() * sig_lat) as f32;
            *dth = (odom.dtheta_rad + self.rng.next_normal() * sig_theta) as f32;
        }

        #[cfg(feature = "simd")]
        crate::simd::predict_particles_batch(
            &mut self.xs,
            &mut self.ys,
            &mut self.px_rel,
            &mut self.py_rel,
            &mut self.thetas_f32,
            &mut self.cos_f32,
            &mut self.sin_f32,
            &mut self.particles,
            &self.noise_ds,
            &self.noise_dlat,
            &self.noise_dth,
            ox,
            oy,
        );

        #[cfg(not(feature = "simd"))]
        for i in 0..self.xs.len() {
            let th = self.thetas_f32[i];
            let dt = self.noise_dth[i];
            let (sm, cm) = fast_sincos_f32(th + 0.5 * dt);
            let th_new = wrap_angle_f32(th + dt);
            let (sn, cn) = fast_sincos_f32(th_new);
            let dx = cm * self.noise_ds[i] - sm * self.noise_dlat[i];
            let dy = sm * self.noise_ds[i] + cm * self.noise_dlat[i];
            let x = self.xs[i] + dx as f64;
            let y = self.ys[i] + dy as f64;
            self.xs[i] = x;
            self.ys[i] = y;
            self.px_rel[i] = (x - ox) as f32;
            self.py_rel[i] = (y - oy) as f32;
            self.thetas_f32[i] = th_new;
            self.cos_f32[i] = cn;
            self.sin_f32[i] = sn;
            self.particles[i].x_m = x;
            self.particles[i].y_m = y;
            self.particles[i].theta_rad = th_new as f64;
        }
    }

    /// Incorporates robot-frame trunk observations (`+x` forward, `+y` left) into particle weights,
    /// performs adaptive-tempered weighting + low-variance systematic resampling, updates
    /// headland re-lock / `matched_row_id`, and returns the posterior [`PoseEstimate`].
    pub fn update(&mut self, observed_trunks_robot_frame: &[LocalTrunkObs]) -> PoseEstimate {
        self.valid_obs.clear();
        for obs in observed_trunks_robot_frame {
            if !obs.x_m.is_finite() || !obs.y_m.is_finite() {
                continue;
            }
            if obs.caliper_m.is_infinite() {
                continue;
            }
            let conf_weight = if obs.confidence.is_finite() {
                if obs.confidence <= 0.0 {
                    continue;
                }
                obs.confidence.clamp(0.2, 1.0)
            } else if obs.confidence.is_nan() {
                1.0
            } else {
                continue;
            };
            let has_caliper = obs.has_valid_caliper();
            self.valid_obs.push(ValidObs {
                x_m: obs.x_m as f32,
                y_m: obs.y_m as f32,
                caliper_m: if has_caliper { obs.caliper_m } else { 0.0 },
                conf_weight,
                has_caliper,
            });
        }

        if self.valid_obs.is_empty() {
            return self.estimate();
        }

        let n = self.xs.len();
        let mp = self.match_params;

        let (min_ll, max_ll) = match &self.grid.storage {
            GridStorage::DilatedDense { nx, ny, offsets } => {
                #[cfg(feature = "simd")]
                {
                    crate::simd::eval_particles_dilated(
                        &self.px_rel,
                        &self.py_rel,
                        &self.cos_f32,
                        &self.sin_f32,
                        &self.valid_obs,
                        *nx,
                        *ny,
                        self.grid.inv_cell_m,
                        offsets,
                        &self.grid.slots,
                        &mp,
                        &mut self.step_ll_f32,
                        &mut self.particle_row,
                        &mut self.particle_matches,
                        &mut self.particle_d2_sum,
                        &mut self.extra_row_spill,
                    )
                }
                #[cfg(not(feature = "simd"))]
                {
                    eval_particles_dilated_scalar_local(
                        &self.px_rel,
                        &self.py_rel,
                        &self.cos_f32,
                        &self.sin_f32,
                        &self.valid_obs,
                        *nx,
                        *ny,
                        self.grid.inv_cell_m,
                        offsets,
                        &self.grid.slots,
                        &mp,
                        &mut self.step_ll_f32,
                        &mut self.particle_row,
                        &mut self.particle_matches,
                        &mut self.particle_d2_sum,
                        &mut self.extra_row_spill,
                    )
                }
            }
            GridStorage::Hashed { mask, buckets } => {
                let mut min_ll = f32::INFINITY;
                let mut max_ll = f32::NEG_INFINITY;
                for i in 0..n {
                    let px = self.px_rel[i];
                    let py = self.py_rel[i];
                    let c = self.cos_f32[i];
                    let s = self.sin_f32[i];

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

                    for obs in &self.valid_obs {
                        let wx = px + c * obs.x_m - s * obs.y_m;
                        let wy = py + s * obs.x_m + c * obs.y_m;
                        let (nll, matched_row, d2) = self.grid.best_match_hashed_f32(
                            *mask,
                            buckets,
                            wx,
                            wy,
                            obs.caliper_m,
                            obs.has_caliper,
                            &mp,
                        );
                        ll -= obs.conf_weight * nll;
                        if matched_row != NO_ROW {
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
                                    &mut self.extra_row_spill,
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
                        &self.extra_row_spill,
                        any_spill,
                    );

                    self.step_ll_f32[i] = ll;
                    self.particle_row[i] = dom_row;
                    self.particle_matches[i] = total_matches;
                    self.particle_d2_sum[i] = if dom_count > 0 {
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
        };

        // Compute posterior weights with adaptive tempering floor using direct `log_w_f32`.
        let n_f = n as f64;
        let min_step_n_eff = (0.08 * n_f).max(2.0).min(0.5 * n_f);
        let mut chosen_alpha = 1.0_f32;
        let (mut n_eff, mut max_lw, mut sum_w) = evaluate_tempered_weights_dispatch(
            &self.log_w_f32,
            &self.step_ll_f32,
            1.0,
            &mut self.trial_w_f32,
        );

        if n > 2 && n_eff < min_step_n_eff && ((max_ll - min_ll) as f64) > 1e-6 {
            let mut lo = 0.05_f32;
            let mut hi = 1.0_f32;
            let mut best_alpha = lo;
            let mut best_res: Option<(f64, f32, f64)> = None;
            let target_hi = 1.25 * min_step_n_eff;

            for _ in 0..6 {
                let mid = 0.5 * (lo + hi);
                let res = evaluate_tempered_weights_dispatch(
                    &self.log_w_f32,
                    &self.step_ll_f32,
                    mid,
                    &mut self.trial_w_f32,
                );
                if res.0 >= min_step_n_eff {
                    best_alpha = mid;
                    best_res = Some(res);
                    if res.0 <= target_hi {
                        break;
                    }
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            chosen_alpha = best_alpha;
            let res = if let Some(r) = best_res {
                if abs_f32(best_alpha - 0.5 * (lo + hi)) > 1e-6 {
                    evaluate_tempered_weights_dispatch(
                        &self.log_w_f32,
                        &self.step_ll_f32,
                        best_alpha,
                        &mut self.trial_w_f32,
                    )
                } else {
                    r
                }
            } else {
                evaluate_tempered_weights_dispatch(
                    &self.log_w_f32,
                    &self.step_ll_f32,
                    best_alpha,
                    &mut self.trial_w_f32,
                )
            };
            n_eff = res.0;
            max_lw = res.1;
            sum_w = res.2;
        }

        core::mem::swap(&mut self.weights_f32, &mut self.trial_w_f32);

        // Infer matched_row_id and headland re-lock from weighted trunk matches.
        self.update_row_lock();

        // Compute weighted posterior estimate before resampling introduces Monte Carlo variance.
        let estimate = compute_estimate_dispatch(
            &self.xs,
            &self.ys,
            &self.px_rel,
            &self.py_rel,
            &self.thetas_f32,
            &self.cos_f32,
            &self.sin_f32,
            &self.weights_f32,
            self.grid.origin_x,
            self.grid.origin_y,
            n_eff,
            self.matched_row_id,
            self.in_headland,
        );

        // Low-variance systematic resampling when N_eff drops below resample_ratio * N_p.
        if n > 1 && n_eff < self.cfg.resample_ratio * n_f {
            self.systematic_resample();
        } else {
            for (p, &w) in self.particles.iter_mut().zip(self.weights_f32.iter()) {
                p.weight = w as f64;
            }
            if sum_w > 0.0 && sum_w.is_finite() {
                let log_norm = max_lw + libm::log(sum_w) as f32;
                for (lw_slot, &ll) in self.log_w_f32.iter_mut().zip(self.step_ll_f32.iter()) {
                    let lw = *lw_slot + chosen_alpha * ll - log_norm;
                    *lw_slot = if lw > -80.0 { lw } else { -80.0 };
                }
            } else {
                self.log_w_f32.fill(-libm::log(n_f) as f32);
            }
        }

        estimate
    }

    /// True when the catalog uses the open-addressed spatial hash fallback.
    #[cfg(test)]
    pub(crate) fn grid_is_hashed(&self) -> bool {
        matches!(self.grid.storage, GridStorage::Hashed { .. })
    }

    /// Number of stored catalog slots after dilation or hashing.
    #[cfg(test)]
    pub(crate) fn grid_slots_len(&self) -> usize {
        self.grid.slots.len()
    }

    /// Returns the current posterior pose estimate computed from the particle cloud.
    pub fn estimate(&self) -> PoseEstimate {
        #[cfg(feature = "simd")]
        let sum_w2 = crate::simd::sum_w2_f32(&self.weights_f32);
        #[cfg(not(feature = "simd"))]
        let sum_w2 = {
            let mut s = 0.0_f64;
            for &w in &self.weights_f32 {
                let wf = w as f64;
                s += wf * wf;
            }
            s
        };
        let n_eff = if sum_w2 > 0.0 { 1.0 / sum_w2 } else { 0.0 };
        compute_estimate_dispatch(
            &self.xs,
            &self.ys,
            &self.px_rel,
            &self.py_rel,
            &self.thetas_f32,
            &self.cos_f32,
            &self.sin_f32,
            &self.weights_f32,
            self.grid.origin_x,
            self.grid.origin_y,
            n_eff,
            self.matched_row_id,
            self.in_headland,
        )
    }

    /// Returns the number of particles in the filter.
    #[inline]
    pub fn particle_count(&self) -> usize {
        self.particles.len()
    }

    /// Returns a read-only slice of all particles in the filter.
    #[inline]
    pub fn particles(&self) -> &[Particle] {
        &self.particles
    }

    /// Returns the active [`SeeTreeConfig`].
    #[inline]
    pub fn config(&self) -> &SeeTreeConfig {
        &self.cfg
    }

    fn update_row_lock(&mut self) {
        self.row_votes.clear();
        let mut weighted_matches = 0.0;
        let mut total_vote_w = 0.0;

        // Register-resident 2-row fast accumulator (avoids Vec scans for 99.9% of orchard frames).
        let mut r0 = NO_ROW;
        let mut w0 = 0.0_f64;
        let mut d0 = 0.0_f64;
        let mut r1 = NO_ROW;
        let mut w1 = 0.0_f64;
        let mut d1 = 0.0_f64;

        for i in 0..self.weights_f32.len() {
            let m_u16 = self.particle_matches[i];
            if m_u16 == 0 {
                continue;
            }
            let w = self.weights_f32[i] as f64;
            if w <= 0.0 {
                continue;
            }
            let vote_w = w * (m_u16 as f64);
            weighted_matches += vote_w;
            let rid = self.particle_row[i];
            if rid == NO_ROW {
                continue;
            }
            let d2_w = vote_w * (self.particle_d2_sum[i] as f64);
            total_vote_w += vote_w;
            if rid == r0 {
                w0 += vote_w;
                d0 += d2_w;
            } else if r0 == NO_ROW {
                r0 = rid;
                w0 = vote_w;
                d0 = d2_w;
            } else if rid == r1 {
                w1 += vote_w;
                d1 += d2_w;
            } else if r1 == NO_ROW {
                r1 = rid;
                w1 = vote_w;
                d1 = d2_w;
            } else {
                let mut found = false;
                for rv in &mut self.row_votes {
                    if rv.row_idx == rid {
                        rv.weight_sum += vote_w;
                        rv.weighted_d2_sum += d2_w;
                        found = true;
                        break;
                    }
                }
                if !found {
                    self.row_votes.push(RowVote {
                        row_idx: rid,
                        weight_sum: vote_w,
                        weighted_d2_sum: d2_w,
                    });
                }
            }
        }

        if r0 == NO_ROW || total_vote_w <= 0.0 {
            return;
        }

        let mut best = RowVote {
            row_idx: r0,
            weight_sum: w0,
            weighted_d2_sum: d0,
        };
        if r1 != NO_ROW {
            let rv = RowVote {
                row_idx: r1,
                weight_sum: w1,
                weighted_d2_sum: d1,
            };
            let close_tie = abs_f64(rv.weight_sum - best.weight_sum) <= 0.05 * total_vote_w;
            if rv.weight_sum > best.weight_sum && !close_tie {
                best = rv;
            } else if close_tie {
                let rv_d2 = rv.weighted_d2_sum / rv.weight_sum.max(1e-12);
                let best_d2 = best.weighted_d2_sum / best.weight_sum.max(1e-12);
                if rv_d2 < best_d2 || (rv_d2 == best_d2 && rv.row_idx < best.row_idx) {
                    best = rv;
                }
            }
        }
        for &rv in &self.row_votes {
            let close_tie = abs_f64(rv.weight_sum - best.weight_sum) <= 0.05 * total_vote_w;
            if rv.weight_sum > best.weight_sum && !close_tie {
                best = rv;
            } else if close_tie {
                let rv_d2 = rv.weighted_d2_sum / rv.weight_sum.max(1e-12);
                let best_d2 = best.weighted_d2_sum / best.weight_sum.max(1e-12);
                if rv_d2 < best_d2 || (rv_d2 == best_d2 && rv.row_idx < best.row_idx) {
                    best = rv;
                }
            }
        }

        let winning_share = best.weight_sum / total_vote_w;
        let winning_row_id = self.grid.unique_row_ids[best.row_idx as usize];
        if self.in_headland {
            if weighted_matches >= 1.75 && winning_share >= 0.45 {
                self.in_headland = false;
                self.matched_row_id = Some(winning_row_id);
            }
        } else if weighted_matches >= 0.75 && winning_share >= 0.35 {
            self.matched_row_id = Some(winning_row_id);
        }
    }

    fn systematic_resample(&mut self) {
        let n = self.xs.len();
        let inv_n = 1.0 / (n as f64);
        let inv_n_f32 = inv_n as f32;
        let u0 = self.rng.next_f64() * inv_n;

        let mut cdf = self.weights_f32[0] as f64;
        let mut idx = 0usize;

        for m in 0..n {
            let u = u0 + (m as f64) * inv_n;
            while u > cdf && idx + 1 < n {
                idx += 1;
                cdf += self.weights_f32[idx] as f64;
            }
            let x = self.xs[idx];
            let y = self.ys[idx];
            let t = self.thetas_f32[idx];
            self.scratch_xs[m] = x;
            self.scratch_ys[m] = y;
            self.scratch_px_rel[m] = self.px_rel[idx];
            self.scratch_py_rel[m] = self.py_rel[idx];
            self.scratch_thetas_f32[m] = t;
            self.scratch_cos_f32[m] = self.cos_f32[idx];
            self.scratch_sin_f32[m] = self.sin_f32[idx];
            self.scratch_particles[m] = Particle {
                x_m: x,
                y_m: y,
                theta_rad: t as f64,
                weight: inv_n,
            };
        }

        core::mem::swap(&mut self.particles, &mut self.scratch_particles);
        core::mem::swap(&mut self.xs, &mut self.scratch_xs);
        core::mem::swap(&mut self.ys, &mut self.scratch_ys);
        core::mem::swap(&mut self.px_rel, &mut self.scratch_px_rel);
        core::mem::swap(&mut self.py_rel, &mut self.scratch_py_rel);
        core::mem::swap(&mut self.thetas_f32, &mut self.scratch_thetas_f32);
        core::mem::swap(&mut self.cos_f32, &mut self.scratch_cos_f32);
        core::mem::swap(&mut self.sin_f32, &mut self.scratch_sin_f32);

        self.weights_f32.fill(inv_n_f32);
        self.log_w_f32.fill(-libm::log(n as f64) as f32);
    }
}

#[cfg(not(feature = "simd"))]
#[allow(clippy::too_many_arguments)]
fn eval_particles_dilated_scalar_local(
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

#[inline]
fn evaluate_tempered_weights_dispatch(
    prev_log_w: &[f32],
    step_ll: &[f32],
    alpha: f32,
    out_w: &mut [f32],
) -> (f64, f32, f64) {
    #[cfg(feature = "simd")]
    {
        crate::simd::evaluate_tempered_weights(prev_log_w, step_ll, alpha, out_w)
    }
    #[cfg(not(feature = "simd"))]
    {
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
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn compute_estimate_dispatch(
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
    n_eff: f64,
    matched_row_id: Option<u32>,
    in_headland: bool,
) -> PoseEstimate {
    #[cfg(feature = "simd")]
    let (x_mean, y_mean, theta_mean, var_x, var_y, var_theta) =
        crate::simd::compute_estimate_moments(
            xs, ys, px_rel, py_rel, thetas_f32, cos_f32, sin_f32, weights, origin_x, origin_y,
        );

    #[cfg(not(feature = "simd"))]
    let (x_mean, y_mean, theta_mean, var_x, var_y, var_theta) = {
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
    };

    PoseEstimate {
        pose: Pose2D {
            x_m: x_mean,
            y_m: y_mean,
            theta_rad: theta_mean,
        },
        std: PoseStd {
            x_m: fast_sqrt_f64(var_x.max(0.0)),
            y_m: fast_sqrt_f64(var_y.max(0.0)),
            theta_rad: fast_sqrt_f64(var_theta.max(0.0)),
        },
        n_eff,
        matched_row_id,
        in_headland,
    }
}

fn validate_init_inputs(
    slots: &[PlantingSlot],
    init_pose: Pose2D,
    init_std: PoseStd,
    cfg: SeeTreeConfig,
) -> Result<(), AlignError> {
    if !init_pose.x_m.is_finite()
        || !init_pose.y_m.is_finite()
        || !init_pose.theta_rad.is_finite()
        || !init_std.x_m.is_finite()
        || !init_std.y_m.is_finite()
        || !init_std.theta_rad.is_finite()
    {
        return Err(AlignError::NonFiniteInput);
    }
    if init_std.x_m < 0.0 || init_std.y_m < 0.0 || init_std.theta_rad < 0.0 {
        return Err(AlignError::InvalidConfig);
    }

    if !cfg.sigma_s_m.is_finite()
        || !cfg.sigma_lat_m.is_finite()
        || !cfg.sigma_theta_rad.is_finite()
        || !cfg.sigma_pos_m.is_finite()
        || !cfg.sigma_width_m.is_finite()
        || !cfg.max_obs_dist_m.is_finite()
        || !cfg.outlier_nll_floor.is_finite()
        || !cfg.resample_ratio.is_finite()
        || !cfg.grid_cell_m.is_finite()
        || !cfg.headland_noise_scale.is_finite()
    {
        return Err(AlignError::NonFiniteInput);
    }
    if cfg.sigma_s_m < 0.0
        || cfg.sigma_lat_m < 0.0
        || cfg.sigma_theta_rad < 0.0
        || cfg.sigma_pos_m < MIN_POSITIVE_TOL_M
        || cfg.sigma_width_m < MIN_POSITIVE_TOL_M
        || cfg.max_obs_dist_m < MIN_POSITIVE_TOL_M
        || cfg.outlier_nll_floor < MIN_POSITIVE_TOL_M
        || cfg.resample_ratio < 0.0
        || cfg.resample_ratio > 1.0
        || cfg.grid_cell_m < MIN_POSITIVE_TOL_M
        || cfg.headland_noise_scale < 0.0
    {
        return Err(AlignError::InvalidConfig);
    }

    for s in slots {
        if !s.x_m.is_finite() || !s.y_m.is_finite() || s.prior_caliper_m.is_infinite() {
            return Err(AlignError::NonFiniteInput);
        }
    }

    Ok(())
}

#[cfg(test)]
mod grid_regression_tests {
    use super::*;
    use crate::types::{LocalTrunkObs, Pose2D, PoseStd};

    fn slot(id: u64, row: u32, x: f64, y: f64, cal: f32) -> PlantingSlot {
        PlantingSlot {
            slot_id: id,
            row_id: row,
            slot_index: 0,
            x_m: x,
            y_m: y,
            prior_caliper_m: cal,
            flags: 0,
        }
    }

    fn lock_row(
        slots: &[PlantingSlot],
        obs_y: f64,
        r: f64,
        sigma: f64,
        n: usize,
        caliper_m: f32,
        grid_cell_m: f64,
    ) -> Option<u32> {
        let cfg = SeeTreeConfig {
            max_obs_dist_m: r,
            sigma_pos_m: sigma,
            grid_cell_m,
            ..SeeTreeConfig::default()
        };
        let mut filter = SeeTreeFilter::with_config(
            slots,
            Pose2D {
                x_m: 0.0,
                y_m: 0.0,
                theta_rad: 0.0,
            },
            PoseStd {
                x_m: 0.0,
                y_m: 0.0,
                theta_rad: 0.0,
            },
            n,
            1,
            cfg,
        )
        .expect("filter");
        filter
            .update(&[LocalTrunkObs {
                x_m: 0.0,
                y_m: obs_y,
                caliper_m,
                confidence: 1.0,
            }])
            .matched_row_id
    }

    #[test]
    fn dilated_grid_keeps_f32_boundary_observation() {
        let slots = [
            slot(1, 10, 0.0, 0.0, 0.10),
            slot(2, 20, 0.0, 0.49999999, 0.10),
        ];
        for n in [1_usize, 8, 11] {
            assert_eq!(
                lock_row(&slots, 1.24999998, 0.75, 0.25, n, 0.10, 1.5),
                Some(20),
                "n={n}"
            );
        }
    }

    #[test]
    fn equidistant_trunks_keep_master_tie_row() {
        let slots = [slot(1, 10, 0.0, 0.0, 0.10), slot(2, 20, 0.0, 0.25, 0.10)];
        for n in [1_usize, 8, 11] {
            assert_eq!(
                lock_row(&slots, 0.125, 0.75, 0.25, n, 0.10, 1.5),
                Some(20),
                "caliper n={n}"
            );
            assert_eq!(
                lock_row(&slots, 0.125, 0.75, 0.25, n, f32::NAN, 1.5),
                Some(20),
                "pos-only n={n}"
            );
        }
    }

    #[test]
    fn huge_dilation_falls_back_to_spatial_hash() {
        let mut slots = Vec::with_capacity(100);
        for i in 0..100 {
            slots.push(PlantingSlot {
                slot_id: (i as u64) + 1,
                row_id: 1,
                slot_index: i as u32,
                x_m: (i as f64) * 0.05,
                y_m: 0.0,
                prior_caliper_m: 0.10,
                flags: 0,
            });
        }
        let cfg = SeeTreeConfig {
            max_obs_dist_m: 52.0,
            grid_cell_m: 0.4,
            ..SeeTreeConfig::default()
        };
        let filter = SeeTreeFilter::with_config(
            &slots,
            Pose2D {
                x_m: 0.0,
                y_m: 0.0,
                theta_rad: 0.0,
            },
            PoseStd {
                x_m: 0.0,
                y_m: 0.0,
                theta_rad: 0.0,
            },
            8,
            1,
            cfg,
        )
        .expect("filter");
        assert!(
            filter.grid_is_hashed(),
            "100 slots with r=52 m must use the hash fallback"
        );
        assert!(
            filter.grid_slots_len() <= 100,
            "hash fallback must store one slot per catalog entry, got {}",
            filter.grid_slots_len()
        );
        assert!(
            filter.grid_slots_len() * core::mem::size_of::<GridSlot>() < 14 * 1024 * 1024,
            "dilated replication must not pin 14 MB"
        );
    }

    fn make_filter(
        slots: &[PlantingSlot],
        pose: Pose2D,
        n: usize,
        cfg: SeeTreeConfig,
    ) -> SeeTreeFilter {
        SeeTreeFilter::with_config(
            slots,
            pose,
            PoseStd {
                x_m: 0.0,
                y_m: 0.0,
                theta_rad: 0.0,
            },
            n,
            1,
            cfg,
        )
        .expect("filter")
    }

    fn lock_obs(filter: &mut SeeTreeFilter, obs_x: f64, obs_y: f64, caliper_m: f32) -> Option<u32> {
        filter
            .update(&[LocalTrunkObs {
                x_m: obs_x,
                y_m: obs_y,
                caliper_m,
                confidence: 1.0,
            }])
            .matched_row_id
    }

    #[test]
    fn hashed_master_map_keeps_boundary_row_20() {
        let cfg = SeeTreeConfig {
            max_obs_dist_m: 0.75,
            sigma_pos_m: 0.25,
            grid_cell_m: 1.5,
            ..SeeTreeConfig::default()
        };
        let y_slots = [
            slot(1, 10, 0.0, 0.0, 0.10),
            slot(2, 20, 0.0, 126.45, 0.10),
            slot(3, 5, 200.0, 200.0, 0.10),
        ];
        let x_slots = [
            slot(1, 10, 0.0, 0.0, 0.10),
            slot(2, 20, 126.45, 0.0, 0.10),
            slot(3, 5, 200.0, 200.0, 0.10),
        ];
        for n in [1_usize, 8, 11] {
            let mut y_filter = make_filter(
                &y_slots,
                Pose2D {
                    x_m: 0.0,
                    y_m: 127.6,
                    theta_rad: 0.0,
                },
                n,
                cfg,
            );
            assert!(
                y_filter.grid_is_hashed(),
                "master-hashed Y map must stay hashed for n={n}"
            );
            assert_eq!(
                lock_obs(&mut y_filter, 0.0, -0.400005, 0.10),
                Some(20),
                "Y orientation n={n}"
            );

            let mut x_filter = make_filter(
                &x_slots,
                Pose2D {
                    x_m: 127.6,
                    y_m: 0.0,
                    theta_rad: 0.0,
                },
                n,
                cfg,
            );
            assert!(
                x_filter.grid_is_hashed(),
                "master-hashed X map must stay hashed for n={n}"
            );
            assert_eq!(
                lock_obs(&mut x_filter, -0.400005, 0.0, 0.10),
                Some(20),
                "X orientation n={n}"
            );
        }
    }

    fn tie_slots(order_20_first: bool, hashed: bool) -> Vec<PlantingSlot> {
        let a = slot(1, 10, 0.0, 1.375, 0.10);
        let b = slot(2, 20, 0.0, 1.625, 0.10);
        let mut slots = if order_20_first {
            vec![b, a]
        } else {
            vec![a, b]
        };
        if hashed {
            slots.push(slot(3, 1, 0.0, 0.0, 0.10));
            slots.push(slot(4, 1, 300.0, 300.0, 0.10));
        }
        slots
    }

    #[test]
    fn equidistant_hash_and_dense_ties_keep_row_20() {
        let cfg = SeeTreeConfig {
            max_obs_dist_m: 0.75,
            sigma_pos_m: 0.25,
            grid_cell_m: 1.5,
            ..SeeTreeConfig::default()
        };
        for hashed in [false, true] {
            for order_20_first in [false, true] {
                let slots = tie_slots(order_20_first, hashed);
                for n in [1_usize, 8, 11] {
                    for caliper_m in [0.10_f32, f32::NAN] {
                        let mut filter = make_filter(
                            &slots,
                            Pose2D {
                                x_m: 0.0,
                                y_m: 0.0,
                                theta_rad: 0.0,
                            },
                            n,
                            cfg,
                        );
                        assert_eq!(
                            filter.grid_is_hashed(),
                            hashed,
                            "storage hashed={hashed} order20={order_20_first} n={n}"
                        );
                        assert_eq!(
                            lock_obs(&mut filter, 0.0, 1.5, caliper_m),
                            Some(20),
                            "hashed={hashed} order20={order_20_first} n={n} cal={caliper_m}"
                        );
                    }
                }
            }
        }
    }

    fn dense_catalog_20k() -> Vec<PlantingSlot> {
        let mut slots = Vec::with_capacity(20_000);
        let mut slot_id = 1u64;
        for iy in 0..100 {
            for ix in 0..200 {
                slots.push(PlantingSlot {
                    slot_id,
                    row_id: (iy as u32) + 1,
                    slot_index: ix as u32,
                    x_m: (ix as f64) * 0.05,
                    y_m: (iy as f64) * 0.05,
                    prior_caliper_m: 0.10,
                    flags: 0,
                });
                slot_id += 1;
            }
        }
        slots
    }

    #[test]
    fn twenty_thousand_slot_large_radius_uses_hash_fallback() {
        let slots = dense_catalog_20k();
        for r in [52.0_f64, 122.0] {
            let cfg = SeeTreeConfig {
                max_obs_dist_m: r,
                grid_cell_m: 0.4,
                ..SeeTreeConfig::default()
            };
            let filter = make_filter(
                &slots,
                Pose2D {
                    x_m: 0.0,
                    y_m: 0.0,
                    theta_rad: 0.0,
                },
                8,
                cfg,
            );
            assert!(
                filter.grid_is_hashed(),
                "20,000-slot catalog with r={r} m must use the hash fallback"
            );
            assert_eq!(filter.grid_slots_len(), 20_000);
        }
    }

    #[test]
    fn dense_eligible_high_replication_aborts_to_hash() {
        let mut slots = Vec::with_capacity(150);
        for i in 0..150 {
            slots.push(PlantingSlot {
                slot_id: (i as u64) + 1,
                row_id: 1,
                slot_index: i as u32,
                x_m: (i as f64) * 0.05,
                y_m: 0.0,
                prior_caliper_m: 0.10,
                flags: 0,
            });
        }
        let cfg = SeeTreeConfig {
            max_obs_dist_m: 8.0,
            grid_cell_m: 0.4,
            ..SeeTreeConfig::default()
        };
        let filter = make_filter(
            &slots,
            Pose2D {
                x_m: 0.0,
                y_m: 0.0,
                theta_rad: 0.0,
            },
            8,
            cfg,
        );
        assert!(
            filter.grid_is_hashed(),
            "dense-eligible high-replication map must abort to the hash fallback"
        );
        assert_eq!(filter.grid_slots_len(), 150);
    }

    #[test]
    fn extreme_finite_radii_construct_without_panic() {
        let slots = [slot(1, 10, 0.0, 0.0, 0.10), slot(2, 20, 1.0, 0.0, 0.10)];
        for r in [1e19_f64, f64::MAX] {
            let cfg = SeeTreeConfig {
                max_obs_dist_m: r,
                grid_cell_m: 1.5,
                ..SeeTreeConfig::default()
            };
            let filter = make_filter(
                &slots,
                Pose2D {
                    x_m: 0.0,
                    y_m: 0.0,
                    theta_rad: 0.0,
                },
                1,
                cfg,
            );
            assert!(
                filter.grid_is_hashed(),
                "extreme radius {r} must fall back to the hash table"
            );
        }
    }

    fn m4_slot(id: u64, row: u32, x: f64, y: f64) -> PlantingSlot {
        slot(id, row, x, y, 0.10)
    }

    fn m4_cfg(grid_cell_m: f64) -> SeeTreeConfig {
        SeeTreeConfig {
            max_obs_dist_m: 0.75,
            sigma_pos_m: 0.25,
            outlier_nll_floor: 6.0,
            grid_cell_m,
            ..SeeTreeConfig::default()
        }
    }

    fn m4_lock(slots: &[PlantingSlot], n: usize, grid_cell_m: f64) -> (bool, Option<u32>) {
        let mut filter = make_filter(
            slots,
            Pose2D {
                x_m: 0.0,
                y_m: 129.000008,
                theta_rad: 0.0,
            },
            n,
            m4_cfg(grid_cell_m),
        );
        let hashed = filter.grid_is_hashed();
        let row = lock_obs(&mut filter, 0.0, -1.0, 0.10);
        (hashed, row)
    }

    fn m4_extent_catalog(far_xy: f64) -> Vec<PlantingSlot> {
        vec![
            m4_slot(1, 1, 0.0, 0.0),
            m4_slot(2, 20, 0.0, 127.250009),
            m4_slot(3, 5, far_xy, far_xy),
        ]
    }

    fn m4_replication_catalog(distant_count: usize) -> Vec<PlantingSlot> {
        let mut slots = vec![
            m4_slot(1, 1, 0.0, 0.0),
            m4_slot(2, 20, 0.0, 127.250009),
            m4_slot(3, 5, 210.0, 150.0),
        ];
        for k in 0..distant_count {
            slots.push(PlantingSlot {
                slot_id: (k as u64) + 4,
                row_id: 100 + (k / 200) as u32,
                slot_index: (k % 200) as u32,
                x_m: 10.75 + (k % 200) as f64,
                y_m: 0.75 + (k / 200) as f64,
                prior_caliper_m: 0.10,
                flags: 0,
            });
        }
        slots
    }

    #[test]
    fn hashed_f32_extent_fallback_keeps_boundary_row_20() {
        let fail_slots = m4_extent_catalog(190.499999);
        let control_slots = m4_extent_catalog(190.49);
        for n in [1_usize, 8, 11] {
            let (hashed, row) = m4_lock(&fail_slots, n, 0.75);
            assert!(
                hashed,
                "f32 extent expansion must fall back to hash for n={n}"
            );
            assert_eq!(
                row,
                Some(20),
                "f32 extent fallback must lock row 20 for n={n}"
            );

            let (_control_hashed, control_row) = m4_lock(&control_slots, n, 0.75);
            assert_eq!(
                control_row,
                Some(20),
                "extent control must lock row 20 for n={n}"
            );
        }
    }

    #[test]
    fn hashed_replication_cap_fallback_keeps_boundary_row_20() {
        let fail_slots = m4_replication_catalog(15_000);
        let control_slots = m4_replication_catalog(14_000);
        for n in [1_usize, 8, 11] {
            let (hashed, row) = m4_lock(&fail_slots, n, 1.5);
            assert!(hashed, "replication cap must fall back to hash for n={n}");
            assert_eq!(
                row,
                Some(20),
                "replication-cap fallback must lock row 20 for n={n}"
            );

            let (_control_hashed, control_row) = m4_lock(&control_slots, n, 1.5);
            assert_eq!(
                control_row,
                Some(20),
                "replication control must lock row 20 for n={n}"
            );
        }
    }

    fn m5_lock(slots: &[PlantingSlot], n: usize, cfg: SeeTreeConfig) -> (bool, Option<u32>) {
        m5_lock_at(
            slots,
            Pose2D {
                x_m: 0.0,
                y_m: 3.99999997,
                theta_rad: 0.0,
            },
            n,
            cfg,
        )
    }

    fn m5_lock_at(
        slots: &[PlantingSlot],
        pose: Pose2D,
        n: usize,
        cfg: SeeTreeConfig,
    ) -> (bool, Option<u32>) {
        let mut filter = make_filter(slots, pose, n, cfg);
        let hashed = filter.grid_is_hashed();
        let row = lock_obs(&mut filter, 0.0, -1.0, 0.10);
        (hashed, row)
    }

    fn m5_extent_catalog(far_xy: f64) -> Vec<PlantingSlot> {
        vec![
            m4_slot(1, 1, 0.0, 0.0),
            m4_slot(2, 20, 0.0, 2.24999999),
            m4_slot(3, 5, far_xy, far_xy),
        ]
    }

    fn m5_replication_catalog(distant_count: usize) -> Vec<PlantingSlot> {
        let mut slots = vec![
            m4_slot(1, 1, 0.0, 0.0),
            m4_slot(2, 20, 0.0, 2.24999999),
            m4_slot(3, 5, 210.0, 150.0),
        ];
        for k in 0..distant_count {
            slots.push(PlantingSlot {
                slot_id: (k as u64) + 4,
                row_id: 100 + (k / 200) as u32,
                slot_index: (k % 200) as u32,
                x_m: 10.75 + (k % 200) as f64,
                y_m: 0.75 + (k / 200) as f64,
                prior_caliper_m: 0.10,
                flags: 0,
            });
        }
        slots
    }

    fn m5_translated_extent_catalog() -> Vec<PlantingSlot> {
        let mut slots = m5_extent_catalog(190.499999);
        for slot in &mut slots {
            slot.x_m -= 32.0;
            slot.y_m -= 256.0;
        }
        slots.push(PlantingSlot {
            slot_id: 4,
            row_id: 99,
            slot_index: 0,
            x_m: 1.0e6,
            y_m: 1.0e6,
            prior_caliper_m: 0.10,
            flags: crate::types::FLAG_EXPECTED_EMPTY,
        });
        slots
    }

    #[test]
    fn hashed_f32_extent_fallback_keeps_mixed_precision_row_20() {
        let fail_slots = m5_extent_catalog(190.499999);
        let control_slots = m5_extent_catalog(190.49);
        for n in [1_usize, 8, 11] {
            let (hashed, row) = m5_lock(&fail_slots, n, m4_cfg(0.75));
            assert!(
                hashed,
                "mixed-precision f32 extent expansion must fall back to hash for n={n}"
            );
            assert_eq!(
                row,
                Some(20),
                "mixed-precision extent fallback must lock row 20 for n={n}"
            );

            let (_control_hashed, control_row) = m5_lock(&control_slots, n, m4_cfg(0.75));
            assert_eq!(
                control_row,
                Some(20),
                "mixed-precision extent control must lock row 20 for n={n}"
            );
        }
    }

    #[test]
    fn hashed_replication_cap_fallback_keeps_mixed_precision_row_20() {
        let fail_slots = m5_replication_catalog(15_000);
        let control_slots = m5_replication_catalog(14_000);
        for n in [1_usize, 8, 11] {
            let (hashed, row) = m5_lock(&fail_slots, n, m4_cfg(1.5));
            assert!(
                hashed,
                "mixed-precision replication cap must fall back to hash for n={n}"
            );
            assert_eq!(
                row,
                Some(20),
                "mixed-precision replication-cap fallback must lock row 20 for n={n}"
            );

            let (_control_hashed, control_row) = m5_lock(&control_slots, n, m4_cfg(1.5));
            assert_eq!(
                control_row,
                Some(20),
                "mixed-precision replication control must lock row 20 for n={n}"
            );
        }
    }

    #[test]
    fn hashed_translated_catalog_keeps_mixed_precision_row_20() {
        let slots = m5_translated_extent_catalog();
        let pose = Pose2D {
            x_m: -32.0,
            y_m: 3.99999997 - 256.0,
            theta_rad: 0.0,
        };
        for n in [1_usize, 8, 11] {
            let (hashed, row) = m5_lock_at(&slots, pose, n, m4_cfg(0.75));
            assert!(
                hashed,
                "translated mixed-precision catalog must fall back to hash for n={n}"
            );
            assert_eq!(
                row,
                Some(20),
                "translated mixed-precision catalog must lock row 20 for n={n}"
            );
        }
    }

    #[test]
    fn hashed_extreme_radius_update_locks_row_20() {
        let slots = m5_extent_catalog(190.499999);
        for r in [1e39_f64, f64::MAX, 1e19] {
            let cfg = SeeTreeConfig {
                max_obs_dist_m: r,
                sigma_pos_m: 0.25,
                outlier_nll_floor: 6.0,
                grid_cell_m: 0.75,
                ..SeeTreeConfig::default()
            };
            for n in [1_usize, 8, 11] {
                let (hashed, row) = m5_lock_at(
                    &slots,
                    Pose2D {
                        x_m: 0.0,
                        y_m: 3.99999997,
                        theta_rad: 0.0,
                    },
                    n,
                    cfg,
                );
                assert!(
                    hashed,
                    "extreme radius {r} must use hash fallback for n={n}"
                );
                assert_eq!(
                    row,
                    Some(20),
                    "extreme radius {r} must lock row 20 for n={n}"
                );
            }
        }
    }
}
