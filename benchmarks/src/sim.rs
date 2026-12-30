//! Deterministic synthetic orchard dataset generators for comparative benchmarks.
//!
//! Covers straight and curved polyline planting rows, multi-tree consecutive gaps
//! (3-tree and 5-tree), spurious trellis posts, GNSS drift, heading skew, replants,
//! and online robot trunk observations (with spurious posts and headland U-turns).

use sub_rowalign_core::{LocalTrunkObs, PlantingSlot, Pose2D, TrunkDetection};

/// Deterministic SplitMix64 PRNG for reproducible benchmark datasets.
#[derive(Clone, Debug)]
pub struct Rng {
    state: u64,
    spare_normal: Option<f64>,
}

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self {
            state: seed,
            spare_normal: None,
        }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform sample in `[0.0, 1.0)`.
    #[inline]
    pub fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    /// Uniform sample in `[lo, hi)`.
    #[inline]
    pub fn range_f64(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.next_f64()
    }

    /// Standard normal `N(0, 1)` via cached Box-Muller transform.
    pub fn next_gaussian(&mut self) -> f64 {
        if let Some(z) = self.spare_normal.take() {
            return z;
        }
        let u1 = self.next_f64().max(1e-12);
        let u2 = self.next_f64();
        let r = (-2.0 * u1.ln()).sqrt();
        let phi = core::f64::consts::TAU * u2;
        self.spare_normal = Some(r * phi.sin());
        r * phi.cos()
    }

    /// Clamped Gaussian noise within `[-limit, limit]`.
    pub fn gaussian_clamped(&mut self, std: f64, limit: f64) -> f64 {
        if std <= 0.0 || limit <= 0.0 {
            return 0.0;
        }
        (self.next_gaussian() * std).clamp(-limit, limit)
    }
}

/// Ground-truth correspondence metadata for a simulated row.
#[derive(Clone, Debug)]
pub struct RowGroundTruth {
    /// True `(detection_id, slot_id)` pairs.
    pub pairs: Vec<(u64, u64)>,
    /// Slot IDs of known replants (present with reduced caliper).
    pub replant_slot_ids: Vec<u64>,
    /// First present slot ID immediately following each forced consecutive gap.
    pub gap_after_slot_ids: Vec<u64>,
}

/// Configuration for generating a single synthetic planting row.
#[derive(Clone, Copy, Debug)]
pub struct RowSimConfig {
    pub row_id: u32,
    pub y_base: f64,
    pub slots_per_row: u32,
    pub spacing_m: f64,
    /// Sinusoidal lateral curve amplitude in metres (`0.0` = straight row).
    pub curve_amplitude_m: f64,
    pub missing_rate: f64,
    /// Number of consecutive missing trees in forced interior gaps (`0`, `3`, or `5`).
    pub forced_gap_len: usize,
    pub spurious_rate: f64,
    pub gnss_bias_m: f64,
    pub jitter_m: f64,
    pub heading_skew_deg: f64,
    pub replant_count: usize,
    pub replant_drop_ratio: f32,
    pub slot_id_start: u64,
    pub det_id_start: u64,
}

/// Generates one synthetic planting row (straight or curved polyline), detections, and ground truth.
pub fn generate_row(
    cfg: &RowSimConfig,
    rng: &mut Rng,
) -> (Vec<PlantingSlot>, Vec<TrunkDetection>, RowGroundTruth) {
    let n = cfg.slots_per_row as usize;
    let mut slots = Vec::with_capacity(n);
    let mut missing_mask = vec![false; n];

    // Generate centerline coordinates with true arc-length spacing ≈ spacing_m.
    let approx_len = ((n.saturating_sub(1)) as f64) * cfg.spacing_m;
    let mut x_cur = 0.0_f64;
    let mut y_center = Vec::with_capacity(n);
    let mut tangents = Vec::with_capacity(n);

    for idx in 0..n {
        let phase = if approx_len > 1e-6 {
            core::f64::consts::TAU * (x_cur / approx_len)
        } else {
            0.0
        };
        let dy_dx = if approx_len > 1e-6 && cfg.curve_amplitude_m != 0.0 {
            cfg.curve_amplitude_m * (core::f64::consts::TAU / approx_len) * phase.cos()
        } else {
            0.0
        };
        let norm = (1.0 + dy_dx * dy_dx).sqrt();
        let tx = 1.0 / norm;
        let ty = dy_dx / norm;
        let yc = cfg.y_base + cfg.curve_amplitude_m * phase.sin();

        let lateral_slot_jitter = rng.gaussian_clamped(0.015, 0.03);
        let x_m = x_cur - ty * lateral_slot_jitter;
        let y_m = yc + tx * lateral_slot_jitter;
        let prior_caliper_m = rng.range_f64(0.065, 0.160) as f32;

        slots.push(PlantingSlot {
            slot_id: cfg.slot_id_start + idx as u64,
            row_id: cfg.row_id,
            slot_index: idx as u32,
            x_m,
            y_m,
            prior_caliper_m,
            flags: 0,
        });
        y_center.push((x_cur, yc));
        tangents.push((tx, ty));

        // Advance along tangent by spacing_m so consecutive arc-length ≈ spacing_m.
        x_cur += cfg.spacing_m * tx;
    }

    // Reserve explicit consecutive interior gaps to stress cascade-shift resistance.
    let mut gap_after_slot_ids = Vec::new();
    let mut protected = vec![false; n];
    if cfg.forced_gap_len > 0 && n >= 40 {
        let g_len = cfg.forced_gap_len;
        let gap_starts = [n / 4, (n * 3) / 5];
        for &g in &gap_starts {
            if g >= 4 && g + g_len + 3 < n {
                for offset in 0..g_len {
                    missing_mask[g + offset] = true;
                }
                for offset in [g - 2, g - 1, g + g_len, g + g_len + 1] {
                    missing_mask[offset] = false;
                    protected[offset] = true;
                }
                gap_after_slot_ids.push(slots[g + g_len].slot_id);
            }
        }
    }

    // Fill remaining random missing rate while keeping end anchors intact.
    let target_missing = ((n as f64) * cfg.missing_rate).round() as usize;
    let mut current_missing = missing_mask.iter().filter(|&&m| m).count();
    let mut attempts = 0usize;
    while current_missing < target_missing && attempts < n * 10 {
        attempts += 1;
        let idx = (rng.next_u64() as usize) % n;
        if idx < 2 || idx + 2 >= n || protected[idx] || missing_mask[idx] {
            continue;
        }
        missing_mask[idx] = true;
        current_missing += 1;
    }

    // Select replant slots among present trees.
    let present_indices: Vec<usize> = (0..n).filter(|&i| !missing_mask[i]).collect();
    let mut is_replant = vec![false; n];
    let mut replant_slot_ids = Vec::new();
    let n_replants = cfg.replant_count.min(present_indices.len() / 4);
    if n_replants > 0 {
        let step = (present_indices.len() / (n_replants + 1)).max(1);
        for k in 0..n_replants {
            let slot_idx = present_indices[((k + 1) * step).min(present_indices.len() - 1)];
            if !is_replant[slot_idx] {
                is_replant[slot_idx] = true;
                replant_slot_ids.push(slots[slot_idx].slot_id);
            }
        }
    }

    // Apply global 2D rigid GNSS corruption around the row midpoint.
    let theta = cfg.heading_skew_deg.to_radians();
    let cos_t = theta.cos();
    let sin_t = theta.sin();
    let mid_idx = n / 2;
    let (mid_x, mid_y) = y_center[mid_idx];
    let (chord_tx, chord_ty) = {
        let dx = slots[n - 1].x_m - slots[0].x_m;
        let dy = slots[n - 1].y_m - slots[0].y_m;
        let len = (dx * dx + dy * dy).sqrt().max(1e-9);
        (dx / len, dy / len)
    };

    let mut detections = Vec::with_capacity(n);
    let mut pairs = Vec::with_capacity(n);
    let mut next_det_id = cfg.det_id_start;

    for (idx, slot) in slots.iter().enumerate() {
        if missing_mask[idx] {
            continue;
        }
        let lx = slot.x_m - mid_x;
        let ly = slot.y_m - mid_y;
        let rx = cos_t * lx - sin_t * ly + mid_x - cfg.gnss_bias_m * chord_tx;
        let ry = sin_t * lx + cos_t * ly + mid_y - cfg.gnss_bias_m * chord_ty;

        let jx = rng.gaussian_clamped(cfg.jitter_m * 0.5, cfg.jitter_m);
        let jy = rng.gaussian_clamped(cfg.jitter_m * 0.5, cfg.jitter_m);

        let caliper_m = if is_replant[idx] {
            (slot.prior_caliper_m * (1.0 - cfg.replant_drop_ratio)).max(0.015)
        } else {
            (slot.prior_caliper_m + rng.gaussian_clamped(0.006, 0.015) as f32).max(0.02)
        };

        let det_id = next_det_id;
        next_det_id += 1;
        detections.push(TrunkDetection {
            detection_id: det_id,
            x_m: rx + jx,
            y_m: ry + jy,
            caliper_m,
            confidence: rng.range_f64(0.82, 0.99) as f32,
        });
        pairs.push((det_id, slot.slot_id));
    }

    // Inject spurious trellis posts placed laterally off-center along the row polyline.
    let n_spurious = ((n as f64) * cfg.spurious_rate).round() as usize;
    for _ in 0..n_spurious {
        let base_idx = (rng.next_u64() as usize) % n.saturating_sub(1).max(1);
        let frac = rng.next_f64();
        let (ax, ay) = y_center[base_idx];
        let (bx, by) = y_center[(base_idx + 1).min(n - 1)];
        let px = ax + frac * (bx - ax);
        let py = ay + frac * (by - ay);
        let (tx, ty) = tangents[base_idx];
        let sign = if (rng.next_u64() & 1) == 0 { 1.0 } else { -1.0 };
        let lat = sign * rng.range_f64(0.32, 0.62);
        let sx = px - ty * lat;
        let sy = py + tx * lat;

        let lx = sx - mid_x;
        let ly = sy - mid_y;
        let rx = cos_t * lx - sin_t * ly + mid_x - cfg.gnss_bias_m * chord_tx;
        let ry = sin_t * lx + cos_t * ly + mid_y - cfg.gnss_bias_m * chord_ty;

        let det_id = next_det_id;
        next_det_id += 1;
        detections.push(TrunkDetection {
            detection_id: det_id,
            x_m: rx,
            y_m: ry,
            caliper_m: rng.range_f64(0.04, 0.08) as f32,
            confidence: rng.range_f64(0.45, 0.85) as f32,
        });
    }

    // Deterministic scan order along global X.
    detections.sort_by(|a, b| a.x_m.total_cmp(&b.x_m));

    (
        slots,
        detections,
        RowGroundTruth {
            pairs,
            replant_slot_ids,
            gap_after_slot_ids,
        },
    )
}

/// Observes nearby catalog trunks in the robot frame (`+x` forward, `+y` left),
/// optionally adding unmapped spurious trellis-post observations.
#[allow(clippy::too_many_arguments)]
pub fn observe_local_trunks(
    slots: &[PlantingSlot],
    pose: Pose2D,
    max_range_m: f64,
    max_trunks: usize,
    pos_noise_m: f64,
    width_noise_m: f64,
    spurious_posts: usize,
    rng: &mut Rng,
) -> Vec<LocalTrunkObs> {
    let c = pose.theta_rad.cos();
    let s = pose.theta_rad.sin();
    let r2_max = max_range_m * max_range_m;

    let mut candidates: Vec<(f64, &PlantingSlot)> = Vec::new();
    for slot in slots {
        let dx = slot.x_m - pose.x_m;
        let dy = slot.y_m - pose.y_m;
        let d2 = dx * dx + dy * dy;
        if d2 <= r2_max {
            candidates.push((d2, slot));
        }
    }
    candidates.sort_by(|a, b| a.0.total_cmp(&b.0));
    candidates.truncate(max_trunks);

    let mut obs = Vec::with_capacity(candidates.len() + spurious_posts);
    for (_, slot) in candidates {
        let dx = slot.x_m - pose.x_m;
        let dy = slot.y_m - pose.y_m;
        let lx = c * dx + s * dy + rng.gaussian_clamped(pos_noise_m, 3.0 * pos_noise_m);
        let ly = -s * dx + c * dy + rng.gaussian_clamped(pos_noise_m, 3.0 * pos_noise_m);
        let caliper = if slot.has_valid_caliper() {
            (slot.prior_caliper_m
                + rng.gaussian_clamped(width_noise_m, 3.0 * width_noise_m) as f32)
            .max(0.015)
        } else {
            0.0
        };
        obs.push(LocalTrunkObs {
            x_m: lx,
            y_m: ly,
            caliper_m: caliper,
            confidence: 0.95,
        });
    }

    for _ in 0..spurious_posts {
        let lx = rng.range_f64(-max_range_m * 0.8, max_range_m * 0.8);
        let side = if (rng.next_u64() & 1) == 0 { 1.0 } else { -1.0 };
        let ly = side * rng.range_f64(0.9, 2.4);
        obs.push(LocalTrunkObs {
            x_m: lx,
            y_m: ly,
            caliper_m: rng.range_f64(0.04, 0.08) as f32,
            confidence: 0.70,
        });
    }

    obs
}
