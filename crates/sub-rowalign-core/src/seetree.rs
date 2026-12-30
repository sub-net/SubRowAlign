//! Stage 4 — Online trunk-width-augmented particle filter (`SeeTree`, `arxiv:2504.10764`).
//!
//! Tracks a planar robot pose `(x_m, y_m, theta_rad)` in a local right-handed metric ENU
//! coordinate frame against a surveyed planting-slot catalog using swappable odometry steps
//! and robot-frame trunk observations (`+x` forward, `+y` left) with optional caliper widths.

use alloc::vec;
use alloc::vec::Vec;
use core::f64::consts::{PI, TAU};

use crate::types::{
    AlignError, LocalTrunkObs, OdomStep, Particle, PlantingSlot, Pose2D, PoseEstimate, PoseStd,
    SeeTreeConfig,
};

/// Maximum cell count for the direct-indexed dense 2D spatial grid before falling back
/// to an open-addressed spatial hash table.
const MAX_DENSE_GRID_CELLS: u64 = 131_072;

/// Huber transition threshold in standard deviations for trunk position and caliper residuals.
const HUBER_DELTA: f64 = 2.5;

/// Deterministic SplitMix64 PRNG with cached Box-Muller Gaussian sampling (`no_std`).
#[derive(Clone, Debug)]
struct SplitMix64 {
    state: u64,
    spare_normal: Option<f64>,
}

impl SplitMix64 {
    #[inline]
    fn new(seed: u64) -> Self {
        Self {
            state: seed,
            spare_normal: None,
        }
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// Uniform sample in `[0.0, 1.0)`.
    #[inline]
    fn next_f64(&mut self) -> f64 {
        const SCALE: f64 = 1.0 / ((1u64 << 53) as f64);
        ((self.next_u64() >> 11) as f64) * SCALE
    }

    /// Standard normal `N(0, 1)` sample via Box-Muller transform.
    #[inline]
    fn next_normal(&mut self) -> f64 {
        if let Some(z) = self.spare_normal.take() {
            return z;
        }
        let u1 = self.next_f64().max(1e-15);
        let u2 = self.next_f64();
        let r = libm::sqrt(-2.0 * libm::log(u1));
        let phi = TAU * u2;
        self.spare_normal = Some(r * libm::sin(phi));
        r * libm::cos(phi)
    }
}

/// Compact cache-friendly representation of a catalog planting slot inside the spatial grid.
#[derive(Clone, Copy, Debug)]
struct GridSlot {
    x_m: f64,
    y_m: f64,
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
    Dense {
        min_cx: i32,
        min_cy: i32,
        nx: i32,
        ny: i32,
        offsets: Vec<u32>,
    },
    Hashed {
        mask: usize,
        buckets: Vec<HashBucket>,
    },
}

/// O(1) 2D spatial grid hash built from catalog `PlantingSlot`s.
#[derive(Clone, Debug)]
struct SpatialGrid {
    inv_cell_m: f64,
    slots: Vec<GridSlot>,
    storage: GridStorage,
}

#[inline]
fn pack_cell_key(cx: i32, cy: i32) -> u64 {
    ((cx as u32 as u64) << 32) | (cy as u32 as u64)
}

#[inline]
fn hash_cell_key(key: u64) -> usize {
    let mut z = key.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    (z ^ (z >> 31)) as usize
}

impl SpatialGrid {
    fn build(input_slots: &[PlantingSlot], cell_m: f64) -> Self {
        let inv_cell_m = 1.0 / cell_m;
        let has_occupied = input_slots.iter().any(|s| !s.is_expected_empty());

        let mut tagged: Vec<(i32, i32, GridSlot)> = Vec::with_capacity(input_slots.len());
        let mut min_cx = i32::MAX;
        let mut max_cx = i32::MIN;
        let mut min_cy = i32::MAX;
        let mut max_cy = i32::MIN;

        for s in input_slots {
            if has_occupied && s.is_expected_empty() {
                continue;
            }
            let cx = libm::floor(s.x_m * inv_cell_m) as i32;
            let cy = libm::floor(s.y_m * inv_cell_m) as i32;
            if cx < min_cx {
                min_cx = cx;
            }
            if cx > max_cx {
                max_cx = cx;
            }
            if cy < min_cy {
                min_cy = cy;
            }
            if cy > max_cy {
                max_cy = cy;
            }
            let cal = if s.has_valid_caliper() {
                s.prior_caliper_m
            } else {
                0.0
            };
            tagged.push((
                cx,
                cy,
                GridSlot {
                    x_m: s.x_m,
                    y_m: s.y_m,
                    prior_caliper_m: cal,
                    row_id: s.row_id,
                },
            ));
        }

        let span_x = (max_cx as i64 - min_cx as i64 + 1).max(1) as u64;
        let span_y = (max_cy as i64 - min_cy as i64 + 1).max(1) as u64;
        let total_cells = span_x.saturating_mul(span_y);

        if total_cells <= MAX_DENSE_GRID_CELLS {
            let nx = span_x as i32;
            let ny = span_y as i32;
            let cell_count = total_cells as usize;
            let mut counts = vec![0u32; cell_count];
            for &(cx, cy, _) in &tagged {
                let idx = ((cy - min_cy) * nx + (cx - min_cx)) as usize;
                counts[idx] += 1;
            }

            let mut offsets = vec![0u32; cell_count + 1];
            let mut running = 0u32;
            for i in 0..cell_count {
                offsets[i] = running;
                running += counts[i];
            }
            offsets[cell_count] = running;

            let mut cursor = offsets[..cell_count].to_vec();
            let mut slots = vec![
                GridSlot {
                    x_m: 0.0,
                    y_m: 0.0,
                    prior_caliper_m: 0.0,
                    row_id: 0,
                };
                tagged.len()
            ];
            for (cx, cy, gs) in tagged {
                let idx = ((cy - min_cy) * nx + (cx - min_cx)) as usize;
                let dst = cursor[idx] as usize;
                slots[dst] = gs;
                cursor[idx] += 1;
            }

            Self {
                inv_cell_m,
                slots,
                storage: GridStorage::Dense {
                    min_cx,
                    min_cy,
                    nx,
                    ny,
                    offsets,
                },
            }
        } else {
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
                inv_cell_m,
                slots,
                storage: GridStorage::Hashed { mask, buckets },
            }
        }
    }

    #[inline]
    fn cell_slice(&self, cx: i32, cy: i32) -> &[GridSlot] {
        match &self.storage {
            GridStorage::Dense {
                min_cx,
                min_cy,
                nx,
                ny,
                offsets,
            } => {
                let rx = cx - *min_cx;
                let ry = cy - *min_cy;
                if rx < 0 || rx >= *nx || ry < 0 || ry >= *ny {
                    return &[];
                }
                let idx = (ry * *nx + rx) as usize;
                let start = offsets[idx] as usize;
                let end = offsets[idx + 1] as usize;
                &self.slots[start..end]
            }
            GridStorage::Hashed { mask, buckets } => {
                let key = pack_cell_key(cx, cy);
                let mut pos = hash_cell_key(key) & *mask;
                loop {
                    let b = buckets[pos];
                    if b.end == 0 {
                        return &[];
                    }
                    if b.key == key {
                        return &self.slots[b.start as usize..b.end as usize];
                    }
                    pos = (pos + 1) & *mask;
                }
            }
        }
    }

    /// Finds the best matching slot within `max_dist_m` minimizing joint position + caliper NLL.
    ///
    /// Returns `(best_nll, matched_row_id, dist_sq)` where `matched_row_id` is `Some(row_id)`
    /// when a catalog slot falls within `max_dist_m` and beats `outlier_nll_floor`.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn best_match(
        &self,
        wx: f64,
        wy: f64,
        obs_caliper: f64,
        has_obs_caliper: bool,
        max_dist_m: f64,
        max_dist_sq: f64,
        inv_sigma_pos: f64,
        inv_sigma_width: f64,
        outlier_nll_floor: f64,
    ) -> (f64, Option<u32>, f64) {
        let min_cx = libm::floor((wx - max_dist_m) * self.inv_cell_m) as i32;
        let max_cx = libm::floor((wx + max_dist_m) * self.inv_cell_m) as i32;
        let min_cy = libm::floor((wy - max_dist_m) * self.inv_cell_m) as i32;
        let max_cy = libm::floor((wy + max_dist_m) * self.inv_cell_m) as i32;

        let mut best_nll = outlier_nll_floor;
        let mut best_row: Option<u32> = None;
        let mut best_d2 = max_dist_sq;

        for cy in min_cy..=max_cy {
            for cx in min_cx..=max_cx {
                for slot in self.cell_slice(cx, cy) {
                    let dx = wx - slot.x_m;
                    let dy = wy - slot.y_m;
                    let d2 = dx * dx + dy * dy;
                    if d2 > max_dist_sq {
                        continue;
                    }
                    let d_pos = libm::sqrt(d2);
                    let nll_pos = huber_nll(d_pos * inv_sigma_pos);
                    let nll_w = if has_obs_caliper {
                        if slot.prior_caliper_m > 0.0 {
                            let dw = obs_caliper - (slot.prior_caliper_m as f64);
                            huber_nll(dw * inv_sigma_width)
                        } else {
                            // Neutral expected NLL when catalog caliper is absent.
                            0.5
                        }
                    } else {
                        0.0
                    };
                    let nll = nll_pos + nll_w;
                    if nll < best_nll {
                        best_nll = nll;
                        best_row = Some(slot.row_id);
                        best_d2 = d2;
                    }
                }
            }
        }

        (best_nll, best_row, best_d2)
    }
}

/// Huberized negative log-likelihood `0.5 * r^2` for `|r| <= delta`, linear tail beyond.
#[inline]
fn huber_nll(r: f64) -> f64 {
    let ar = libm::fabs(r);
    if ar <= HUBER_DELTA {
        0.5 * ar * ar
    } else {
        HUBER_DELTA * (ar - 0.5 * HUBER_DELTA)
    }
}

/// Wraps an angle in radians into `(-PI, PI]`.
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

/// Pre-validated observation stored in a reusable scratch buffer to avoid per-step allocations.
#[derive(Clone, Copy, Debug)]
struct ValidObs {
    x_m: f64,
    y_m: f64,
    caliper_m: f64,
    has_caliper: bool,
    conf_weight: f64,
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
    grid: SpatialGrid,
    particles: Vec<Particle>,
    rng: SplitMix64,
    in_headland: bool,
    matched_row_id: Option<u32>,
    // Pre-allocated scratch buffers so `predict` and `update` perform zero heap allocations.
    scratch_particles: Vec<Particle>,
    prev_log_w: Vec<f64>,
    step_ll: Vec<f64>,
    trial_w: Vec<f64>,
    particle_row: Vec<Option<u32>>,
    particle_matches: Vec<u16>,
    particle_d2_sum: Vec<f64>,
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

        let effective_cell_m = cfg.grid_cell_m.max(cfg.max_obs_dist_m);
        let grid = SpatialGrid::build(slots, effective_cell_m);

        let mut rng = SplitMix64::new(seed);
        let inv_n = 1.0 / (num_particles as f64);
        let mut particles = Vec::with_capacity(num_particles);
        for _ in 0..num_particles {
            let x_m = init_pose.x_m + rng.next_normal() * init_std.x_m;
            let y_m = init_pose.y_m + rng.next_normal() * init_std.y_m;
            let theta_rad = wrap_angle(init_pose.theta_rad + rng.next_normal() * init_std.theta_rad);
            particles.push(Particle {
                x_m,
                y_m,
                theta_rad,
                weight: inv_n,
            });
        }

        Ok(Self {
            cfg,
            grid,
            particles,
            rng,
            in_headland: false,
            matched_row_id: None,
            scratch_particles: Vec::with_capacity(num_particles),
            prev_log_w: vec![0.0; num_particles],
            step_ll: vec![0.0; num_particles],
            trial_w: vec![0.0; num_particles],
            particle_row: vec![None; num_particles],
            particle_matches: vec![0; num_particles],
            particle_d2_sum: vec![0.0; num_particles],
            valid_obs: Vec::with_capacity(32),
            row_votes: Vec::with_capacity(16),
        })
    }

    /// Propagates all particles forward using an incremental odometry step.
    ///
    /// Uses midpoint heading integration (accurate through curved headland U-turns)
    /// and scales motion diffusion with step magnitude and `headland_noise_scale`.
    /// Non-finite odometry inputs are ignored cleanly without corrupting particle state.
    pub fn predict(&mut self, odom: OdomStep) {
        if !odom.ds_m.is_finite() || !odom.dtheta_rad.is_finite() || !odom.dlat_m.is_finite() {
            return;
        }

        let entering_headland = odom.in_headland && !self.in_headland;
        self.in_headland = odom.in_headland;
        if entering_headland {
            self.matched_row_id = None;
        }

        let trans_mag = libm::sqrt(odom.ds_m * odom.ds_m + odom.dlat_m * odom.dlat_m);
        let rot_mag = libm::fabs(odom.dtheta_rad);
        if trans_mag == 0.0 && rot_mag == 0.0 {
            return;
        }

        // Diffusion scales with sqrt(step_magnitude) so total variance is consistent across
        // step discretizations while preserving configured sigma at 1 m unit steps.
        let base_scale = libm::sqrt((trans_mag + 0.5 * rot_mag).max(0.04));
        let noise_scale = if self.in_headland {
            base_scale * self.cfg.headland_noise_scale
        } else {
            base_scale
        };

        let sig_s = self.cfg.sigma_s_m * noise_scale;
        let sig_lat = self.cfg.sigma_lat_m * noise_scale;
        let sig_theta = self.cfg.sigma_theta_rad * noise_scale;

        for p in &mut self.particles {
            let ds = odom.ds_m + self.rng.next_normal() * sig_s;
            let dlat = odom.dlat_m + self.rng.next_normal() * sig_lat;
            let dtheta = odom.dtheta_rad + self.rng.next_normal() * sig_theta;

            let theta_mid = p.theta_rad + 0.5 * dtheta;
            let c = libm::cos(theta_mid);
            let s = libm::sin(theta_mid);

            p.x_m += c * ds - s * dlat;
            p.y_m += s * ds + c * dlat;
            p.theta_rad = wrap_angle(p.theta_rad + dtheta);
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
                (obs.confidence as f64).clamp(0.2, 1.0)
            } else {
                1.0
            };
            let has_caliper = obs.has_valid_caliper();
            self.valid_obs.push(ValidObs {
                x_m: obs.x_m,
                y_m: obs.y_m,
                caliper_m: if has_caliper { obs.caliper_m as f64 } else { 0.0 },
                has_caliper,
                conf_weight,
            });
        }

        if self.valid_obs.is_empty() {
            return self.estimate();
        }

        let n = self.particles.len();
        let max_dist_m = self.cfg.max_obs_dist_m;
        let max_dist_sq = max_dist_m * max_dist_m;
        let inv_sigma_pos = 1.0 / self.cfg.sigma_pos_m;
        let inv_sigma_width = 1.0 / self.cfg.sigma_width_m;
        let outlier_floor = self.cfg.outlier_nll_floor;

        let mut min_ll = f64::INFINITY;
        let mut max_ll = f64::NEG_INFINITY;

        for i in 0..n {
            let p = self.particles[i];
            let c = libm::cos(p.theta_rad);
            let s = libm::sin(p.theta_rad);

            let mut ll = 0.0;
            // Track up to 4 distinct matched row IDs per particle without allocation.
            let mut local_rows: [(u32, u16, f64); 4] = [(0, 0, 0.0); 4];
            let mut local_row_len = 0usize;
            let mut total_matches: u16 = 0;

            for obs in &self.valid_obs {
                let wx = p.x_m + c * obs.x_m - s * obs.y_m;
                let wy = p.y_m + s * obs.x_m + c * obs.y_m;

                let (nll, matched_row, d2) = self.grid.best_match(
                    wx,
                    wy,
                    obs.caliper_m,
                    obs.has_caliper,
                    max_dist_m,
                    max_dist_sq,
                    inv_sigma_pos,
                    inv_sigma_width,
                    outlier_floor,
                );
                ll -= obs.conf_weight * nll;

                if let Some(rid) = matched_row {
                    total_matches = total_matches.saturating_add(1);
                    let mut found = false;
                    for entry in &mut local_rows[..local_row_len] {
                        if entry.0 == rid {
                            entry.1 = entry.1.saturating_add(1);
                            entry.2 += d2;
                            found = true;
                            break;
                        }
                    }
                    if !found && local_row_len < local_rows.len() {
                        local_rows[local_row_len] = (rid, 1, d2);
                        local_row_len += 1;
                    }
                }
            }

            let mut dom_row: Option<u32> = None;
            let mut dom_count: u16 = 0;
            let mut dom_d2 = f64::INFINITY;
            for &(rid, cnt, d2_sum) in &local_rows[..local_row_len] {
                if cnt > dom_count
                    || (cnt == dom_count && (d2_sum < dom_d2 || (d2_sum == dom_d2 && Some(rid) < dom_row)))
                {
                    dom_row = Some(rid);
                    dom_count = cnt;
                    dom_d2 = d2_sum;
                }
            }

            self.step_ll[i] = ll;
            self.particle_row[i] = dom_row;
            self.particle_matches[i] = total_matches;
            self.particle_d2_sum[i] = if dom_count > 0 {
                dom_d2 / (dom_count as f64)
            } else {
                max_dist_sq
            };

            if ll < min_ll {
                min_ll = ll;
            }
            if ll > max_ll {
                max_ll = ll;
            }
        }

        // Convert previous weights to log-space for numerically stable update.
        for i in 0..n {
            let w = self.particles[i].weight;
            self.prev_log_w[i] = if w > 1e-300 { libm::log(w) } else { -700.0 };
        }

        // Compute posterior weights with adaptive tempering floor so a single noisy or
        // coarse-initialization frame never collapses the cloud onto one periodic alias.
        let n_f = n as f64;
        let min_step_n_eff = (0.08 * n_f).max(2.0).min(0.5 * n_f);
        let mut n_eff = evaluate_tempered_weights(
            &self.prev_log_w,
            &self.step_ll,
            1.0,
            &mut self.trial_w,
        );

        if n > 2 && n_eff < min_step_n_eff && (max_ll - min_ll) > 1e-9 {
            let mut lo = 0.05;
            let mut hi = 1.0;
            let mut best_alpha = lo;
            for _ in 0..8 {
                let mid = 0.5 * (lo + hi);
                let eff = evaluate_tempered_weights(
                    &self.prev_log_w,
                    &self.step_ll,
                    mid,
                    &mut self.trial_w,
                );
                if eff >= min_step_n_eff {
                    best_alpha = mid;
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            n_eff = evaluate_tempered_weights(
                &self.prev_log_w,
                &self.step_ll,
                best_alpha,
                &mut self.trial_w,
            );
        }

        for i in 0..n {
            self.particles[i].weight = self.trial_w[i];
        }

        // Infer matched_row_id and headland re-lock from weighted trunk matches.
        self.update_row_lock();

        // Compute exact weighted posterior estimate before resampling introduces Monte Carlo variance.
        let estimate = compute_estimate(&self.particles, n_eff, self.matched_row_id, self.in_headland);

        // Low-variance systematic resampling when N_eff drops below resample_ratio * N_p.
        if n > 1 && n_eff < self.cfg.resample_ratio * n_f {
            self.systematic_resample();
        }

        estimate
    }

    /// Returns the current posterior pose estimate computed from the particle cloud.
    pub fn estimate(&self) -> PoseEstimate {
        let mut sum_w2 = 0.0;
        for p in &self.particles {
            sum_w2 += p.weight * p.weight;
        }
        let n_eff = if sum_w2 > 0.0 { 1.0 / sum_w2 } else { 0.0 };
        compute_estimate(&self.particles, n_eff, self.matched_row_id, self.in_headland)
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

        for i in 0..self.particles.len() {
            let w = self.particles[i].weight;
            let m = self.particle_matches[i] as f64;
            weighted_matches += w * m;
            if let Some(rid) = self.particle_row[i] {
                if m > 0.0 {
                    let vote_w = w * m;
                    let d2_w = vote_w * self.particle_d2_sum[i];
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
        }

        if self.row_votes.is_empty() || total_vote_w <= 0.0 {
            return;
        }

        let mut best = self.row_votes[0];
        for &rv in &self.row_votes[1..] {
            let close_tie = libm::fabs(rv.weight_sum - best.weight_sum) <= 0.05 * total_vote_w;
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
            // Re-lock onto the target row entry once >= ~2 trunks match consistently.
            if weighted_matches >= 1.75 && winning_share >= 0.45 {
                self.in_headland = false;
                self.matched_row_id = Some(best.row_id);
            }
        } else if weighted_matches >= 0.75 && winning_share >= 0.35 {
            self.matched_row_id = Some(best.row_id);
        }
    }

    fn systematic_resample(&mut self) {
        let n = self.particles.len();
        let inv_n = 1.0 / (n as f64);
        let u0 = self.rng.next_f64() * inv_n;

        let mut cdf = self.particles[0].weight;
        let mut idx = 0usize;
        self.scratch_particles.clear();

        for m in 0..n {
            let u = u0 + (m as f64) * inv_n;
            while u > cdf && idx + 1 < n {
                idx += 1;
                cdf += self.particles[idx].weight;
            }
            let mut p = self.particles[idx];
            p.weight = inv_n;
            self.scratch_particles.push(p);
        }

        core::mem::swap(&mut self.particles, &mut self.scratch_particles);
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
/// and returns the effective sample size `N_eff = 1 / sum(w_i^2)`.
fn evaluate_tempered_weights(
    prev_log_w: &[f64],
    step_ll: &[f64],
    alpha: f64,
    out_w: &mut [f64],
) -> f64 {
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
        let w = libm::exp(prev_log_w[i] + alpha * step_ll[i] - max_lw);
        out_w[i] = w;
        sum_w += w;
    }

    if sum_w <= 0.0 || !sum_w.is_finite() {
        let inv_n = 1.0 / (n as f64);
        for w in out_w.iter_mut() {
            *w = inv_n;
        }
        return n as f64;
    }

    let inv_sum = 1.0 / sum_w;
    let mut sum_w2 = 0.0;
    for w in out_w.iter_mut() {
        *w *= inv_sum;
        sum_w2 += (*w) * (*w);
    }

    if sum_w2 > 0.0 {
        1.0 / sum_w2
    } else {
        n as f64
    }
}

/// Computes weighted mean pose (circular mean for heading) and weighted standard deviations.
fn compute_estimate(
    particles: &[Particle],
    n_eff: f64,
    matched_row_id: Option<u32>,
    in_headland: bool,
) -> PoseEstimate {
    let mut x_mean = 0.0;
    let mut y_mean = 0.0;
    let mut sin_sum = 0.0;
    let mut cos_sum = 0.0;

    for p in particles {
        x_mean += p.weight * p.x_m;
        y_mean += p.weight * p.y_m;
        sin_sum += p.weight * libm::sin(p.theta_rad);
        cos_sum += p.weight * libm::cos(p.theta_rad);
    }

    let theta_mean = libm::atan2(sin_sum, cos_sum);

    let mut var_x = 0.0;
    let mut var_y = 0.0;
    let mut var_theta = 0.0;
    for p in particles {
        let dx = p.x_m - x_mean;
        let dy = p.y_m - y_mean;
        let dth = wrap_angle(p.theta_rad - theta_mean);
        var_x += p.weight * dx * dx;
        var_y += p.weight * dy * dy;
        var_theta += p.weight * dth * dth;
    }

    PoseEstimate {
        pose: Pose2D {
            x_m: x_mean,
            y_m: y_mean,
            theta_rad: theta_mean,
        },
        std: PoseStd {
            x_m: libm::sqrt(var_x.max(0.0)),
            y_m: libm::sqrt(var_y.max(0.0)),
            theta_rad: libm::sqrt(var_theta.max(0.0)),
        },
        n_eff,
        matched_row_id,
        in_headland,
    }
}
