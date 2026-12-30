//! Stage 4 — Online trunk-width-augmented particle filter (`SeeTree`, `arxiv:2504.10764`).
//!
//! Tracks a planar robot pose `(x_m, y_m, theta_rad)` in a local right-handed metric ENU
//! coordinate frame against a surveyed planting-slot catalog using swappable odometry steps
//! and robot-frame trunk observations (`+x` forward, `+y` left) with optional caliper widths.
//!
//! Performance architecture (safe `#![no_std]` + `#![forbid(unsafe_code)]`):
//! - Pre-dilated 1-cell dense spatial grid: each cell directly stores the contiguous slice of
//!   all 16-byte `f32` `GridSlot`s within `max_obs_dist_m` of its AABB (sorted by distance to cell
//!   center), turning every `(particle, obs)` lookup into ONE direct array index with zero `3x3`
//!   cell loops, zero `libm::floor` calls, and 100% mathematical equivalence (`GridStorage::Hashed`
//!   fallback for huge/sparse maps).
//! - Structure-of-Arrays (SoA) particle layout with 8-wide `predict` (1-trig half-step angle
//!   addition + 128-layer Ziggurat normals), 4-wide `evaluate_tempered_weights` (`fast_exp_neg_f64`
//!   + direct `log_w`), and 4-wide `compute_estimate_soa` (zero trig calls).
//! - Hoisted caliper vs pos-only cell evaluators with zero-`sqrt` quadratic Huber core.

use alloc::vec;
use alloc::vec::Vec;
use core::f64::consts::{PI, TAU};

use crate::math::{
    abs_f32, abs_f64, fast_exp_neg_f64, fast_floor_f32, fast_sincos_f64, fast_sincos_small_f64,
    fast_sqrt_f32, fast_sqrt_f64, FastRng,
};
use crate::types::{
    AlignError, LocalTrunkObs, OdomStep, Particle, PlantingSlot, Pose2D, PoseEstimate, PoseStd,
    SeeTreeConfig,
};

/// Maximum cell count for the pre-dilated 1-cell dense spatial grid before falling back
/// to an open-addressed spatial hash table.
const MAX_DILATED_GRID_CELLS: u64 = 65_536;
const MAX_DILATED_INPUT_SLOTS: usize = 20_000;

/// Huber transition threshold in standard deviations for trunk position and caliper residuals.
const HUBER_DELTA_F32: f32 = 2.5;
const HALF_HUBER_DELTA_F32: f32 = 0.5 * HUBER_DELTA_F32;
const NO_ROW: u32 = u32::MAX;

/// Compact 16-byte cache-friendly catalog planting slot in local `f32` coordinates relative
/// to `(origin_x, origin_y)` (4 slots per 64-byte L1 cache line).
#[derive(Clone, Copy, Debug, Default)]
struct GridSlot {
    x_rel: f32,
    y_rel: f32,
    /// `<= 0.0` if prior caliper is unavailable.
    prior_caliper_m: f32,
    row_id: u32,
}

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
    DilatedDense {
        nx: u32,
        ny: u32,
        offsets: Vec<u32>,
    },
    /// Open-addressed 2D spatial hash fallback for very large or sparse maps.
    Hashed {
        mask: usize,
        buckets: Vec<HashBucket>,
    },
}

/// O(1) 2D spatial grid built from catalog `PlantingSlot`s in local `f32` coordinates.
#[derive(Clone, Debug)]
struct SpatialGrid {
    origin_x: f64,
    origin_y: f64,
    inv_cell_m: f32,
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

/// Precomputed constants for branch-lean `f32` observation likelihood evaluation.
#[derive(Clone, Copy, Debug)]
struct MatchParams {
    max_dist_m: f32,
    max_dist_sq: f32,
    inv_sigma_pos: f32,
    inv_sigma_pos2: f32,
    huber_pos_sq: f32,
    inv_sigma_width: f32,
    outlier_nll_floor: f32,
}

impl MatchParams {
    #[inline]
    fn from_cfg(cfg: &SeeTreeConfig) -> Self {
        let max_dist_m = cfg.max_obs_dist_m as f32;
        let sigma_pos = cfg.sigma_pos_m as f32;
        let inv_sigma_pos = 1.0 / sigma_pos;
        let huber_pos = HUBER_DELTA_F32 * sigma_pos;
        Self {
            max_dist_m,
            max_dist_sq: max_dist_m * max_dist_m,
            inv_sigma_pos,
            inv_sigma_pos2: inv_sigma_pos * inv_sigma_pos,
            huber_pos_sq: huber_pos * huber_pos,
            inv_sigma_width: 1.0 / (cfg.sigma_width_m as f32),
            outlier_nll_floor: cfg.outlier_nll_floor as f32,
        }
    }
}

/// Huberized negative log-likelihood for scalar residual `r` in `f32`.
#[inline(always)]
fn huber_nll_f32(r: f32) -> f32 {
    let ar = abs_f32(r);
    if ar <= HUBER_DELTA_F32 {
        0.5 * ar * ar
    } else {
        HUBER_DELTA_F32 * (ar - HALF_HUBER_DELTA_F32)
    }
}

/// Evaluates a contiguous dilated cell slice with caliper likelihood (hoisted branch).
#[inline(always)]
fn eval_cell_caliper(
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
        if nll_pos >= best_nll {
            continue;
        }
        let nll_w = if slot.prior_caliper_m > 0.0 {
            huber_nll_f32((obs_caliper - slot.prior_caliper_m) * inv_sw)
        } else {
            0.5
        };
        let nll = nll_pos + nll_w;
        if nll < best_nll {
            best_nll = nll;
            best_row = slot.row_id;
            best_d2 = d2;
        }
    }

    *best = (best_nll, best_row, best_d2);
}

/// Evaluates a contiguous dilated cell slice without caliper (position-only, minimal branches).
#[inline(always)]
fn eval_cell_pos_only(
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
        if d2 < best_local_d2 {
            best_local_d2 = d2;
            found_row = slot.row_id;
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

impl SpatialGrid {
    fn build(input_slots: &[PlantingSlot], cfg: &SeeTreeConfig) -> Self {
        let has_occupied = input_slots.iter().any(|s| !s.is_expected_empty());
        let r = cfg.max_obs_dist_m;
        let r_f32 = r as f32;
        let r2_pad = r_f32 * r_f32 * 1.0005 + 1e-6;

        let mut min_x = f64::INFINITY;
        let mut min_y = f64::INFINITY;
        let mut max_x = f64::NEG_INFINITY;
        let mut max_y = f64::NEG_INFINITY;
        let mut occ_count = 0usize;

        for s in input_slots {
            if has_occupied && s.is_expected_empty() {
                continue;
            }
            occ_count += 1;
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
        if occ_count == 0 || !min_x.is_finite() {
            min_x = 0.0;
            min_y = 0.0;
            max_x = 0.0;
            max_y = 0.0;
        }

        // Choose fine cell size for 1-cell pre-dilated lookup so each cell holds ~1-4 slots.
        let dilated_cell_m = r.min(cfg.grid_cell_m).clamp(0.4, 1.0);
        let origin_x_dil = min_x - r;
        let origin_y_dil = min_y - r;
        let span_x_m = (max_x - min_x) + 2.0 * r;
        let span_y_m = (max_y - min_y) + 2.0 * r;
        let nx_u64 = (libm::floor(span_x_m / dilated_cell_m) as i64 + 1).max(1) as u64;
        let ny_u64 = (libm::floor(span_y_m / dilated_cell_m) as i64 + 1).max(1) as u64;
        let total_cells = nx_u64.saturating_mul(ny_u64);

        if total_cells <= MAX_DILATED_GRID_CELLS && occ_count <= MAX_DILATED_INPUT_SLOTS {
            let nx = nx_u64 as u32;
            let ny = ny_u64 as u32;
            let nx_i = nx as i32;
            let ny_i = ny as i32;
            let cell_f32 = dilated_cell_m as f32;
            let inv_cell_f32 = 1.0 / cell_f32;
            let cell_count = total_cells as usize;

            let mut local_slots = Vec::with_capacity(occ_count);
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
                    row_id: s.row_id,
                });
            }

            // Pass 1: count slots whose circle of radius `r` intersects each cell's AABB.
            let mut counts = vec![0u32; cell_count];
            for gs in &local_slots {
                let cx0 = fast_floor_f32((gs.x_rel - r_f32) * inv_cell_f32).max(0);
                let cx1 = fast_floor_f32((gs.x_rel + r_f32) * inv_cell_f32).min(nx_i - 1);
                let cy0 = fast_floor_f32((gs.y_rel - r_f32) * inv_cell_f32).max(0);
                let cy1 = fast_floor_f32((gs.y_rel + r_f32) * inv_cell_f32).min(ny_i - 1);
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
                        }
                    }
                }
            }

            let mut offsets = vec![0u32; cell_count + 1];
            let mut running = 0u32;
            for i in 0..cell_count {
                offsets[i] = running;
                running += counts[i];
            }
            offsets[cell_count] = running;

            // Pass 2: fill contiguous dilated cell slices.
            let mut cursor = offsets[..cell_count].to_vec();
            let mut slots = vec![GridSlot::default(); running as usize];
            for gs in &local_slots {
                let cx0 = fast_floor_f32((gs.x_rel - r_f32) * inv_cell_f32).max(0);
                let cx1 = fast_floor_f32((gs.x_rel + r_f32) * inv_cell_f32).min(nx_i - 1);
                let cy0 = fast_floor_f32((gs.y_rel - r_f32) * inv_cell_f32).max(0);
                let cy1 = fast_floor_f32((gs.y_rel + r_f32) * inv_cell_f32).min(ny_i - 1);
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

            // Sort each non-trivial cell's slice by squared distance to cell center so the most
            // likely match is checked first (maximizes early `nll_pos >= best_nll` pruning).
            for cy in 0..ny {
                let cy_mid = (cy as f32 + 0.5) * cell_f32;
                let row_base = (cy as usize) * (nx as usize);
                for cx in 0..nx {
                    let idx = row_base + cx as usize;
                    let start = offsets[idx] as usize;
                    let end = offsets[idx + 1] as usize;
                    if end - start > 1 {
                        let cx_mid = (cx as f32 + 0.5) * cell_f32;
                        slots[start..end].sort_unstable_by(|a, b| {
                            let da = (a.x_rel - cx_mid) * (a.x_rel - cx_mid)
                                + (a.y_rel - cy_mid) * (a.y_rel - cy_mid);
                            let db = (b.x_rel - cx_mid) * (b.x_rel - cx_mid)
                                + (b.y_rel - cy_mid) * (b.y_rel - cy_mid);
                            da.total_cmp(&db)
                        });
                    }
                }
            }

            return Self {
                origin_x: origin_x_dil,
                origin_y: origin_y_dil,
                inv_cell_m: inv_cell_f32,
                slots,
                storage: GridStorage::DilatedDense { nx, ny, offsets },
            };
        }

        // Open-addressed spatial hash fallback for huge/sparse maps.
        let hash_cell_m = cfg.grid_cell_m.max(r);
        let inv_cell_f64 = 1.0 / hash_cell_m;
        let inv_cell_f32 = inv_cell_f64 as f32;
        let origin_x = min_x;
        let origin_y = min_y;

        let mut tagged: Vec<(i32, i32, GridSlot)> = Vec::with_capacity(occ_count);
        for s in input_slots {
            if has_occupied && s.is_expected_empty() {
                continue;
            }
            let xr = s.x_m - origin_x;
            let yr = s.y_m - origin_y;
            let cx = libm::floor(xr * inv_cell_f64) as i32;
            let cy = libm::floor(yr * inv_cell_f64) as i32;
            tagged.push((
                cx,
                cy,
                GridSlot {
                    x_rel: xr as f32,
                    y_rel: yr as f32,
                    prior_caliper_m: if s.has_valid_caliper() {
                        s.prior_caliper_m
                    } else {
                        0.0
                    },
                    row_id: s.row_id,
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
            slots,
            storage: GridStorage::Hashed { mask, buckets },
        }
    }

    /// Finds the best matching slot within `mp.max_dist_m` minimizing joint position + caliper NLL.
    ///
    /// On the pre-dilated dense grid, this performs ONE direct cell lookup with zero `floor`
    /// calls and zero neighbor-cell loops.
    #[inline(always)]
    fn best_match_f32(
        &self,
        wx: f32,
        wy: f32,
        obs_caliper: f32,
        has_obs_caliper: bool,
        mp: &MatchParams,
    ) -> (f32, u32, f32) {
        let mut best = (mp.outlier_nll_floor, NO_ROW, mp.max_dist_sq);

        match &self.storage {
            GridStorage::DilatedDense { nx, ny, offsets } => {
                if wx >= 0.0 && wy >= 0.0 {
                    let cx = (wx * self.inv_cell_m) as u32;
                    let cy = (wy * self.inv_cell_m) as u32;
                    if cx < *nx && cy < *ny {
                        let idx = (cy as usize) * (*nx as usize) + (cx as usize);
                        let start = offsets[idx] as usize;
                        let end = offsets[idx + 1] as usize;
                        if start < end {
                            let slice = &self.slots[start..end];
                            if has_obs_caliper {
                                eval_cell_caliper(slice, wx, wy, obs_caliper, mp, &mut best);
                            } else {
                                eval_cell_pos_only(slice, wx, wy, mp, &mut best);
                            }
                        }
                    }
                }
            }
            GridStorage::Hashed { mask, buckets } => {
                let min_cx = fast_floor_f32((wx - mp.max_dist_m) * self.inv_cell_m);
                let max_cx = fast_floor_f32((wx + mp.max_dist_m) * self.inv_cell_m);
                let min_cy = fast_floor_f32((wy - mp.max_dist_m) * self.inv_cell_m);
                let max_cy = fast_floor_f32((wy + mp.max_dist_m) * self.inv_cell_m);

                for cy in min_cy..=max_cy {
                    for cx in min_cx..=max_cx {
                        let key = pack_cell_key(cx, cy);
                        let mut pos = hash_cell_key(key) & *mask;
                        loop {
                            let b = buckets[pos];
                            if b.end == 0 {
                                break;
                            }
                            if b.key == key {
                                let slice = &self.slots[b.start as usize..b.end as usize];
                                if has_obs_caliper {
                                    eval_cell_caliper(slice, wx, wy, obs_caliper, mp, &mut best);
                                } else {
                                    eval_cell_pos_only(slice, wx, wy, mp, &mut best);
                                }
                                break;
                            }
                            pos = (pos + 1) & *mask;
                        }
                    }
                }
            }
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
fn wrap_angle_slow(mut a: f64) -> f64 {
    while a > PI {
        a -= TAU;
    }
    while a <= -PI {
        a += TAU;
    }
    a
}

/// Pre-validated observation stored in compact `f32` scratch to avoid per-step allocations.
#[derive(Clone, Copy, Debug)]
struct ValidObs {
    x_m: f32,
    y_m: f32,
    caliper_m: f32,
    conf_weight: f32,
    has_caliper: bool,
}

/// Per-row vote accumulator for deterministic `matched_row_id` inference.
#[derive(Clone, Copy, Debug)]
struct RowVote {
    row_id: u32,
    weight_sum: f64,
    weighted_d2_sum: f64,
}

/// Online trunk-width-augmented particle filter (`SeeTree`, `arxiv:2504.10764`).
///
/// Maintains a deterministic set of planar pose hypotheses `(x_m, y_m, theta_rad, weight)`
/// against a local 2D spatial grid hash of surveyed `PlantingSlot` landmarks.
#[derive(Clone, Debug)]
pub struct SeeTreeFilter {
    cfg: SeeTreeConfig,
    match_params: MatchParams,
    grid: SpatialGrid,
    // Public-facing AoS view kept synced for `&[Particle]` callers.
    particles: Vec<Particle>,
    // Contiguous SoA particle storage for auto-vectorized predict/update/estimate hot loops.
    xs: Vec<f64>,
    ys: Vec<f64>,
    thetas: Vec<f64>,
    weights: Vec<f64>,
    log_w: Vec<f64>,
    cos_t: Vec<f64>,
    sin_t: Vec<f64>,
    px_rel: Vec<f32>,
    py_rel: Vec<f32>,
    cos_f32: Vec<f32>,
    sin_f32: Vec<f32>,
    // Deterministic 128-layer Ziggurat RNG.
    rng: FastRng,
    in_headland: bool,
    matched_row_id: Option<u32>,
    // Pre-allocated scratch buffers so `predict` and `update` perform zero heap allocations.
    scratch_particles: Vec<Particle>,
    scratch_xs: Vec<f64>,
    scratch_ys: Vec<f64>,
    scratch_thetas: Vec<f64>,
    scratch_cos_t: Vec<f64>,
    scratch_sin_t: Vec<f64>,
    scratch_px_rel: Vec<f32>,
    scratch_py_rel: Vec<f32>,
    scratch_cos_f32: Vec<f32>,
    scratch_sin_f32: Vec<f32>,
    step_ll: Vec<f64>,
    trial_w: Vec<f64>,
    particle_row: Vec<u32>,
    particle_matches: Vec<u16>,
    particle_d2_sum: Vec<f32>,
    valid_obs: Vec<ValidObs>,
    row_votes: Vec<RowVote>,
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
        let init_log_w = -libm::log(num_particles as f64);

        let mut particles = Vec::with_capacity(num_particles);
        let mut xs = Vec::with_capacity(num_particles);
        let mut ys = Vec::with_capacity(num_particles);
        let mut thetas = Vec::with_capacity(num_particles);
        let weights = vec![inv_n; num_particles];
        let log_w = vec![init_log_w; num_particles];
        let mut cos_t = Vec::with_capacity(num_particles);
        let mut sin_t = Vec::with_capacity(num_particles);
        let mut px_rel = Vec::with_capacity(num_particles);
        let mut py_rel = Vec::with_capacity(num_particles);
        let mut cos_f32 = Vec::with_capacity(num_particles);
        let mut sin_f32 = Vec::with_capacity(num_particles);

        for _ in 0..num_particles {
            let x_m = init_pose.x_m + rng.next_normal() * init_std.x_m;
            let y_m = init_pose.y_m + rng.next_normal() * init_std.y_m;
            let theta_rad = wrap_angle(init_pose.theta_rad + rng.next_normal() * init_std.theta_rad);
            let (s, c) = fast_sincos_f64(theta_rad);

            particles.push(Particle {
                x_m,
                y_m,
                theta_rad,
                weight: inv_n,
            });
            xs.push(x_m);
            ys.push(y_m);
            thetas.push(theta_rad);
            cos_t.push(c);
            sin_t.push(s);
            px_rel.push((x_m - ox) as f32);
            py_rel.push((y_m - oy) as f32);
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
            thetas,
            weights,
            log_w,
            cos_t,
            sin_t,
            px_rel,
            py_rel,
            cos_f32,
            sin_f32,
            rng,
            in_headland: false,
            matched_row_id: None,
            scratch_particles: vec![zero_p; num_particles],
            scratch_xs: vec![0.0; num_particles],
            scratch_ys: vec![0.0; num_particles],
            scratch_thetas: vec![0.0; num_particles],
            scratch_cos_t: vec![0.0; num_particles],
            scratch_sin_t: vec![0.0; num_particles],
            scratch_px_rel: vec![0.0; num_particles],
            scratch_py_rel: vec![0.0; num_particles],
            scratch_cos_f32: vec![0.0; num_particles],
            scratch_sin_f32: vec![0.0; num_particles],
            step_ll: vec![0.0; num_particles],
            trial_w: vec![0.0; num_particles],
            particle_row: vec![NO_ROW; num_particles],
            particle_matches: vec![0; num_particles],
            particle_d2_sum: vec![0.0; num_particles],
            valid_obs: Vec::with_capacity(32),
            row_votes: Vec::with_capacity(16),
        })
    }

    /// Propagates all particles forward using an incremental odometry step.
    ///
    /// Uses midpoint heading integration (accurate through curved headland U-turns),
    /// 8-wide SIMD-friendly SoA chunks, 1-trig half-step angle addition, and 128-layer
    /// Ziggurat Gaussian noise. Non-finite odometry inputs are ignored cleanly.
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
        let n = self.xs.len();

        // 8-wide chunked SoA loop: computes trig ONCE per particle (at theta_mid) and derives
        // `(sin_new, cos_new)` via cheap small-angle half-step addition.
        let chunks = n / 8;
        for blk in 0..chunks {
            let base = blk * 8;
            let mut ds = [0.0_f64; 8];
            let mut dlat = [0.0_f64; 8];
            let mut dth = [0.0_f64; 8];
            for k in 0..8 {
                ds[k] = odom.ds_m + self.rng.next_normal() * sig_s;
                dlat[k] = odom.dlat_m + self.rng.next_normal() * sig_lat;
                dth[k] = odom.dtheta_rad + self.rng.next_normal() * sig_theta;
            }

            let mut sm = [0.0_f64; 8];
            let mut cm = [0.0_f64; 8];
            let mut sn = [0.0_f64; 8];
            let mut cn = [0.0_f64; 8];
            let mut th_new = [0.0_f64; 8];
            for k in 0..8 {
                let th = self.thetas[base + k];
                let half_dt = 0.5 * dth[k];
                let (s0, c0) = fast_sincos_f64(th + half_dt);
                let (sh, ch) = fast_sincos_small_f64(half_dt);
                sm[k] = s0;
                cm[k] = c0;
                sn[k] = s0 * ch + c0 * sh;
                cn[k] = c0 * ch - s0 * sh;
                th_new[k] = wrap_angle(th + dth[k]);
            }

            for k in 0..8 {
                let idx = base + k;
                let x = self.xs[idx] + cm[k] * ds[k] - sm[k] * dlat[k];
                let y = self.ys[idx] + sm[k] * ds[k] + cm[k] * dlat[k];
                let t = th_new[k];
                self.xs[idx] = x;
                self.ys[idx] = y;
                self.thetas[idx] = t;
                self.cos_t[idx] = cn[k];
                self.sin_t[idx] = sn[k];
                self.px_rel[idx] = (x - ox) as f32;
                self.py_rel[idx] = (y - oy) as f32;
                self.cos_f32[idx] = cn[k] as f32;
                self.sin_f32[idx] = sn[k] as f32;
                self.particles[idx].x_m = x;
                self.particles[idx].y_m = y;
                self.particles[idx].theta_rad = t;
            }
        }

        for idx in (chunks * 8)..n {
            let ds = odom.ds_m + self.rng.next_normal() * sig_s;
            let dlat = odom.dlat_m + self.rng.next_normal() * sig_lat;
            let dth = odom.dtheta_rad + self.rng.next_normal() * sig_theta;
            let th = self.thetas[idx];
            let half_dt = 0.5 * dth;
            let (sm, cm) = fast_sincos_f64(th + half_dt);
            let (sh, ch) = fast_sincos_small_f64(half_dt);
            let sn = sm * ch + cm * sh;
            let cn = cm * ch - sm * sh;
            let t = wrap_angle(th + dth);
            let x = self.xs[idx] + cm * ds - sm * dlat;
            let y = self.ys[idx] + sm * ds + cm * dlat;

            self.xs[idx] = x;
            self.ys[idx] = y;
            self.thetas[idx] = t;
            self.cos_t[idx] = cn;
            self.sin_t[idx] = sn;
            self.px_rel[idx] = (x - ox) as f32;
            self.py_rel[idx] = (y - oy) as f32;
            self.cos_f32[idx] = cn as f32;
            self.sin_f32[idx] = sn as f32;
            self.particles[idx].x_m = x;
            self.particles[idx].y_m = y;
            self.particles[idx].theta_rad = t;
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
            let conf_weight = if obs.confidence.is_finite() && obs.confidence > 0.0 {
                obs.confidence.clamp(0.2, 1.0)
            } else {
                1.0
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
        let max_dist_sq_f32 = mp.max_dist_sq;
        let obs_slice = &self.valid_obs;

        let mut min_ll = f64::INFINITY;
        let mut max_ll = f64::NEG_INFINITY;

        // Evaluate all particles using contiguous L1-resident `f32` SoA arrays + 1-cell dilated grid.
        for i in 0..n {
            let px = self.px_rel[i];
            let py = self.py_rel[i];
            let c = self.cos_f32[i];
            let s = self.sin_f32[i];

            let mut ll = 0.0_f32;
            let mut total_matches: u16 = 0;

            // Register-resident 2-row fast tracker (covers >99% of orchard frames without array loop).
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

                let (nll, matched_row, d2) =
                    self.grid
                        .best_match_f32(wx, wy, obs.caliper_m, obs.has_caliper, &mp);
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

            let mut dom_row = r0;
            let mut dom_count = c0;
            let mut dom_d2 = d0;
            if r1 != NO_ROW
                && (c1 > dom_count
                    || (c1 == dom_count && (d1 < dom_d2 || (d1 == dom_d2 && r1 < dom_row))))
            {
                dom_row = r1;
                dom_count = c1;
                dom_d2 = d1;
            }
            if extra_len > 0 {
                for &(rid, cnt, d2_sum) in &extra_rows[..extra_len] {
                    if cnt > dom_count
                        || (cnt == dom_count
                            && (d2_sum < dom_d2 || (d2_sum == dom_d2 && rid < dom_row)))
                    {
                        dom_row = rid;
                        dom_count = cnt;
                        dom_d2 = d2_sum;
                    }
                }
            }

            let ll_f64 = ll as f64;
            self.step_ll[i] = ll_f64;
            self.particle_row[i] = dom_row;
            self.particle_matches[i] = total_matches;
            self.particle_d2_sum[i] = if dom_count > 0 {
                dom_d2 / (dom_count as f32)
            } else {
                max_dist_sq_f32
            };

            if ll_f64 < min_ll {
                min_ll = ll_f64;
            }
            if ll_f64 > max_ll {
                max_ll = ll_f64;
            }
        }

        // Compute posterior weights with adaptive tempering floor using direct `log_w`.
        let n_f = n as f64;
        let min_step_n_eff = (0.08 * n_f).max(2.0).min(0.5 * n_f);
        let mut chosen_alpha = 1.0_f64;
        let (mut n_eff, mut max_lw, mut sum_w) =
            evaluate_tempered_weights(&self.log_w, &self.step_ll, 1.0, &mut self.trial_w);

        if n > 2 && n_eff < min_step_n_eff && (max_ll - min_ll) > 1e-9 {
            let mut lo = 0.05;
            let mut hi = 1.0;
            let mut best_alpha = lo;
            let mut best_res: Option<(f64, f64, f64)> = None;
            let target_hi = 1.25 * min_step_n_eff;

            for _ in 0..6 {
                let mid = 0.5 * (lo + hi);
                let res =
                    evaluate_tempered_weights(&self.log_w, &self.step_ll, mid, &mut self.trial_w);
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
                if (best_alpha - 0.5 * (lo + hi)).abs() > 1e-12 {
                    evaluate_tempered_weights(
                        &self.log_w,
                        &self.step_ll,
                        best_alpha,
                        &mut self.trial_w,
                    )
                } else {
                    r
                }
            } else {
                evaluate_tempered_weights(&self.log_w, &self.step_ll, best_alpha, &mut self.trial_w)
            };
            n_eff = res.0;
            max_lw = res.1;
            sum_w = res.2;
        }

        self.weights.copy_from_slice(&self.trial_w);

        // Infer matched_row_id and headland re-lock from weighted trunk matches.
        self.update_row_lock();

        // Compute exact weighted posterior estimate before resampling introduces Monte Carlo variance.
        let estimate = compute_estimate_soa(
            &self.xs,
            &self.ys,
            &self.thetas,
            &self.cos_t,
            &self.sin_t,
            &self.weights,
            n_eff,
            self.matched_row_id,
            self.in_headland,
        );

        // Low-variance systematic resampling when N_eff drops below resample_ratio * N_p.
        if n > 1 && n_eff < self.cfg.resample_ratio * n_f {
            self.systematic_resample();
        } else {
            for i in 0..n {
                self.particles[i].weight = self.weights[i];
            }
            if sum_w > 0.0 && sum_w.is_finite() {
                let log_norm = max_lw + libm::log(sum_w);
                for i in 0..n {
                    let lw = self.log_w[i] + chosen_alpha * self.step_ll[i] - log_norm;
                    self.log_w[i] = if lw > -700.0 { lw } else { -700.0 };
                }
            } else {
                self.log_w.fill(-libm::log(n_f));
            }
        }

        estimate
    }

    /// Returns the current posterior pose estimate computed from the particle cloud.
    pub fn estimate(&self) -> PoseEstimate {
        let mut sum_w2 = 0.0;
        for &w in &self.weights {
            sum_w2 += w * w;
        }
        let n_eff = if sum_w2 > 0.0 { 1.0 / sum_w2 } else { 0.0 };
        compute_estimate_soa(
            &self.xs,
            &self.ys,
            &self.thetas,
            &self.cos_t,
            &self.sin_t,
            &self.weights,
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

        for i in 0..self.weights.len() {
            let w = self.weights[i];
            let m = self.particle_matches[i] as f64;
            weighted_matches += w * m;
            let rid = self.particle_row[i];
            if rid != NO_ROW && m > 0.0 {
                let vote_w = w * m;
                let d2_w = vote_w * (self.particle_d2_sum[i] as f64);
                total_vote_w += vote_w;
                let mut found = false;
                for rv in &mut self.row_votes {
                    if rv.row_id == rid {
                        rv.weight_sum += vote_w;
                        rv.weighted_d2_sum += d2_w;
                        found = true;
                        break;
                    }
                }
                if !found {
                    self.row_votes.push(RowVote {
                        row_id: rid,
                        weight_sum: vote_w,
                        weighted_d2_sum: d2_w,
                    });
                }
            }
        }

        if self.row_votes.is_empty() || total_vote_w <= 0.0 {
            return;
        }

        let mut best = self.row_votes[0];
        for &rv in &self.row_votes[1..] {
            let close_tie = abs_f64(rv.weight_sum - best.weight_sum) <= 0.05 * total_vote_w;
            if rv.weight_sum > best.weight_sum && !close_tie {
                best = rv;
            } else if close_tie {
                let rv_d2 = rv.weighted_d2_sum / rv.weight_sum.max(1e-12);
                let best_d2 = best.weighted_d2_sum / best.weight_sum.max(1e-12);
                if rv_d2 < best_d2 || (rv_d2 == best_d2 && rv.row_id < best.row_id) {
                    best = rv;
                }
            }
        }

        let winning_share = best.weight_sum / total_vote_w;
        if self.in_headland {
            if weighted_matches >= 1.75 && winning_share >= 0.45 {
                self.in_headland = false;
                self.matched_row_id = Some(best.row_id);
            }
        } else if weighted_matches >= 0.75 && winning_share >= 0.35 {
            self.matched_row_id = Some(best.row_id);
        }
    }

    fn systematic_resample(&mut self) {
        let n = self.xs.len();
        let inv_n = 1.0 / (n as f64);
        let u0 = self.rng.next_f64() * inv_n;

        let mut cdf = self.weights[0];
        let mut idx = 0usize;

        for m in 0..n {
            let u = u0 + (m as f64) * inv_n;
            while u > cdf && idx + 1 < n {
                idx += 1;
                cdf += self.weights[idx];
            }
            let x = self.xs[idx];
            let y = self.ys[idx];
            let t = self.thetas[idx];
            self.scratch_xs[m] = x;
            self.scratch_ys[m] = y;
            self.scratch_thetas[m] = t;
            self.scratch_cos_t[m] = self.cos_t[idx];
            self.scratch_sin_t[m] = self.sin_t[idx];
            self.scratch_px_rel[m] = self.px_rel[idx];
            self.scratch_py_rel[m] = self.py_rel[idx];
            self.scratch_cos_f32[m] = self.cos_f32[idx];
            self.scratch_sin_f32[m] = self.sin_f32[idx];
            self.scratch_particles[m] = Particle {
                x_m: x,
                y_m: y,
                theta_rad: t,
                weight: inv_n,
            };
        }

        core::mem::swap(&mut self.particles, &mut self.scratch_particles);
        core::mem::swap(&mut self.xs, &mut self.scratch_xs);
        core::mem::swap(&mut self.ys, &mut self.scratch_ys);
        core::mem::swap(&mut self.thetas, &mut self.scratch_thetas);
        core::mem::swap(&mut self.cos_t, &mut self.scratch_cos_t);
        core::mem::swap(&mut self.sin_t, &mut self.scratch_sin_t);
        core::mem::swap(&mut self.px_rel, &mut self.scratch_px_rel);
        core::mem::swap(&mut self.py_rel, &mut self.scratch_py_rel);
        core::mem::swap(&mut self.cos_f32, &mut self.scratch_cos_f32);
        core::mem::swap(&mut self.sin_f32, &mut self.scratch_sin_f32);

        self.weights.fill(inv_n);
        self.log_w.fill(-libm::log(n as f64));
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
        || cfg.sigma_pos_m <= 0.0
        || cfg.sigma_width_m <= 0.0
        || cfg.max_obs_dist_m <= 0.0
        || cfg.outlier_nll_floor <= 0.0
        || cfg.resample_ratio < 0.0
        || cfg.resample_ratio > 1.0
        || cfg.grid_cell_m <= 0.0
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

/// Evaluates normalized posterior weights `w_i ∝ exp(prev_log_w[i] + alpha * step_ll[i])`
/// using 4-wide SIMD-friendly chunks and branchless `fast_exp_neg_f64`.
///
/// Returns `(n_eff, max_lw, sum_w)`.
fn evaluate_tempered_weights(
    prev_log_w: &[f64],
    step_ll: &[f64],
    alpha: f64,
    out_w: &mut [f64],
) -> (f64, f64, f64) {
    let n = prev_log_w.len();
    let chunks = n / 4;

    let mut m = [f64::NEG_INFINITY; 4];
    for c in 0..chunks {
        let base = c * 4;
        for k in 0..4 {
            let lw = prev_log_w[base + k] + alpha * step_ll[base + k];
            if lw > m[k] {
                m[k] = lw;
            }
        }
    }
    let mut max_lw = m[0].max(m[1]).max(m[2].max(m[3]));
    for i in (chunks * 4)..n {
        let lw = prev_log_w[i] + alpha * step_ll[i];
        if lw > max_lw {
            max_lw = lw;
        }
    }

    let mut s_acc = [0.0_f64; 4];
    for c in 0..chunks {
        let base = c * 4;
        for k in 0..4 {
            let x = prev_log_w[base + k] + alpha * step_ll[base + k] - max_lw;
            let w = fast_exp_neg_f64(x);
            out_w[base + k] = w;
            s_acc[k] += w;
        }
    }
    let mut sum_w = (s_acc[0] + s_acc[1]) + (s_acc[2] + s_acc[3]);
    for i in (chunks * 4)..n {
        let w = fast_exp_neg_f64(prev_log_w[i] + alpha * step_ll[i] - max_lw);
        out_w[i] = w;
        sum_w += w;
    }

    if sum_w <= 0.0 || !sum_w.is_finite() {
        let inv_n = 1.0 / (n as f64);
        out_w.fill(inv_n);
        return (n as f64, max_lw, 0.0);
    }

    let inv_sum = 1.0 / sum_w;
    let mut w2_acc = [0.0_f64; 4];
    for c in 0..chunks {
        let base = c * 4;
        for k in 0..4 {
            let wn = out_w[base + k] * inv_sum;
            out_w[base + k] = wn;
            w2_acc[k] += wn * wn;
        }
    }
    let mut sum_w2 = (w2_acc[0] + w2_acc[1]) + (w2_acc[2] + w2_acc[3]);
    for w in &mut out_w[(chunks * 4)..n] {
        *w *= inv_sum;
        sum_w2 += (*w) * (*w);
    }

    let n_eff = if sum_w2 > 0.0 { 1.0 / sum_w2 } else { n as f64 };
    (n_eff, max_lw, sum_w)
}

/// Computes weighted mean pose (circular mean via cached `cos_t`/`sin_t`, zero trig calls)
/// and weighted standard deviations using 4-wide SIMD-friendly SoA reductions.
#[allow(clippy::too_many_arguments)]
fn compute_estimate_soa(
    xs: &[f64],
    ys: &[f64],
    thetas: &[f64],
    cos_t: &[f64],
    sin_t: &[f64],
    weights: &[f64],
    n_eff: f64,
    matched_row_id: Option<u32>,
    in_headland: bool,
) -> PoseEstimate {
    let n = weights.len();
    let chunks = n / 4;

    let mut xm = [0.0_f64; 4];
    let mut ym = [0.0_f64; 4];
    let mut sm = [0.0_f64; 4];
    let mut cm = [0.0_f64; 4];

    for c in 0..chunks {
        let base = c * 4;
        for k in 0..4 {
            let w = weights[base + k];
            xm[k] += w * xs[base + k];
            ym[k] += w * ys[base + k];
            sm[k] += w * sin_t[base + k];
            cm[k] += w * cos_t[base + k];
        }
    }

    let mut x_mean = (xm[0] + xm[1]) + (xm[2] + xm[3]);
    let mut y_mean = (ym[0] + ym[1]) + (ym[2] + ym[3]);
    let mut sin_sum = (sm[0] + sm[1]) + (sm[2] + sm[3]);
    let mut cos_sum = (cm[0] + cm[1]) + (cm[2] + cm[3]);

    for i in (chunks * 4)..n {
        let w = weights[i];
        x_mean += w * xs[i];
        y_mean += w * ys[i];
        sin_sum += w * sin_t[i];
        cos_sum += w * cos_t[i];
    }

    let theta_mean = libm::atan2(sin_sum, cos_sum);

    let mut vx = [0.0_f64; 4];
    let mut vy = [0.0_f64; 4];
    let mut vt = [0.0_f64; 4];
    for c in 0..chunks {
        let base = c * 4;
        for k in 0..4 {
            let w = weights[base + k];
            let dx = xs[base + k] - x_mean;
            let dy = ys[base + k] - y_mean;
            let dth = wrap_angle(thetas[base + k] - theta_mean);
            vx[k] += w * dx * dx;
            vy[k] += w * dy * dy;
            vt[k] += w * dth * dth;
        }
    }

    let mut var_x = (vx[0] + vx[1]) + (vx[2] + vx[3]);
    let mut var_y = (vy[0] + vy[1]) + (vy[2] + vy[3]);
    let mut var_theta = (vt[0] + vt[1]) + (vt[2] + vt[3]);

    for i in (chunks * 4)..n {
        let w = weights[i];
        let dx = xs[i] - x_mean;
        let dy = ys[i] - y_mean;
        let dth = wrap_angle(thetas[i] - theta_mean);
        var_x += w * dx * dx;
        var_y += w * dy * dy;
        var_theta += w * dth * dth;
    }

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
