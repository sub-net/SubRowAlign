//! Deterministic synthetic orchard and row-crop dataset generator.

use serde::{Deserialize, Serialize};
use sub_rowalign_core::{
    LocalTrunkObs, OdomStep, PlantingSlot, Pose2D, PoseStd, SeeTreeConfig, TrunkDetection,
};

/// Deterministic SplitMix64 PRNG for reproducible synthetic scenarios.
#[derive(Clone, Debug)]
pub struct Rng {
    state: u64,
}

impl Rng {
    pub fn new(seed: u64) -> Self {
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

    /// Uniform in `[0.0, 1.0)`.
    #[inline]
    pub fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    /// Uniform in `[lo, hi)`.
    #[inline]
    pub fn range_f64(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.next_f64()
    }

    /// Standard normal `N(0, 1)` via Box-Muller transform.
    pub fn next_gaussian(&mut self) -> f64 {
        let u1 = self.next_f64().max(1e-12);
        let u2 = self.next_f64();
        (-2.0 * u1.ln()).sqrt() * (core::f64::consts::TAU * u2).cos()
    }

    /// Clamped Gaussian noise within `[-|limit|, |limit|]`.
    pub fn gaussian_clamped(&mut self, std: f64, limit: f64) -> f64 {
        let lim = limit.abs();
        if lim == 0.0 || !lim.is_finite() || !std.is_finite() {
            return 0.0;
        }
        (self.next_gaussian() * std.abs()).clamp(-lim, lim)
    }
}

/// Parameters controlling synthetic orchard dataset generation.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SimParams {
    pub seed: u64,
    pub rows: u32,
    pub slots_per_row: u32,
    pub spacing_m: f64,
    pub row_spacing_m: f64,
    pub missing_rate: f64,
    pub force_three_tree_gaps: bool,
    pub spurious_rate: f64,
    pub gnss_bias_m: f64,
    pub jitter_m: f64,
    pub heading_skew_deg: f64,
    pub replant_count: usize,
    pub replant_drop_ratio: f32,
}

impl SimParams {
    /// Validate simulation parameters before generating a dataset.
    pub fn validate(&self) -> Result<(), String> {
        if self.rows == 0 || self.slots_per_row < 2 {
            return Err("simulate requires --rows >= 1 and --slots-per-row >= 2".into());
        }
        if !self.spacing_m.is_finite() || self.spacing_m <= 0.0 {
            return Err("simulate requires finite --spacing > 0".into());
        }
        if !self.row_spacing_m.is_finite() || self.row_spacing_m <= 0.0 {
            return Err("simulate requires finite --row-spacing > 0".into());
        }
        if !self.missing_rate.is_finite() || !(0.0..=1.0).contains(&self.missing_rate) {
            return Err("simulate requires finite --missing-rate in [0.0, 1.0]".into());
        }
        if !self.spurious_rate.is_finite() || self.spurious_rate < 0.0 {
            return Err("simulate requires finite --spurious-rate >= 0".into());
        }
        if !self.gnss_bias_m.is_finite() || self.gnss_bias_m < 0.0 {
            return Err("simulate requires finite --gnss-bias >= 0".into());
        }
        if !self.jitter_m.is_finite() || self.jitter_m < 0.0 {
            return Err("simulate requires finite --jitter >= 0".into());
        }
        if !self.heading_skew_deg.is_finite() {
            return Err("simulate requires finite --heading-skew".into());
        }
        if !self.replant_drop_ratio.is_finite() || !(0.0..=1.0).contains(&self.replant_drop_ratio) {
            return Err("simulate requires finite --replant-drop in [0.0, 1.0]".into());
        }
        Ok(())
    }
}

impl Default for SimParams {
    fn default() -> Self {
        Self {
            seed: 42,
            rows: 2,
            slots_per_row: 100,
            spacing_m: 0.9,
            row_spacing_m: 3.4,
            missing_rate: 0.15,
            force_three_tree_gaps: true,
            spurious_rate: 0.10,
            gnss_bias_m: 1.5,
            jitter_m: 0.10,
            heading_skew_deg: 1.8,
            replant_count: 5,
            replant_drop_ratio: 0.50,
        }
    }
}

/// Ground-truth correspondence metadata for a simulated dataset.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct GroundTruthPair {
    pub detection_id: u64,
    pub slot_id: u64,
    pub row_id: u32,
    pub is_replant: bool,
}

/// Ground truth emitted alongside synthetic datasets for accuracy scoring.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SimGroundTruth {
    pub pairs: Vec<GroundTruthPair>,
    pub missing_slot_ids: Vec<u64>,
    pub spurious_detection_ids: Vec<u64>,
    pub replant_slot_ids: Vec<u64>,
    pub three_gap_after_slot_ids: Vec<u64>,
}

/// One step in a synthetic online localization trajectory.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LocalizeStep {
    pub odom: OdomStep,
    pub observations: Vec<LocalTrunkObs>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub true_pose: Option<Pose2D>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub true_row_id: Option<u32>,
}

/// Online localization input sequence embedded in a simulated dataset.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LocalizeSequence {
    pub init_pose: Pose2D,
    pub init_std: PoseStd,
    pub num_particles: usize,
    pub seed: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub config: Option<SeeTreeConfig>,
    pub steps: Vec<LocalizeStep>,
}

/// Full JSON dataset generated by `sub-rowalign simulate`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SimulatedDataset {
    pub meta: SimParams,
    pub slots: Vec<PlantingSlot>,
    pub detections: Vec<TrunkDetection>,
    pub ground_truth: SimGroundTruth,
    pub localize: LocalizeSequence,
}

/// Configuration for generating a single synthetic planting row.
#[derive(Clone, Copy, Debug)]
pub struct RowSimConfig {
    pub row_id: u32,
    pub y_base: f64,
    pub slots_per_row: u32,
    pub spacing_m: f64,
    pub missing_rate: f64,
    pub force_three_tree_gaps: bool,
    pub spurious_rate: f64,
    pub gnss_bias_m: f64,
    pub jitter_m: f64,
    pub heading_skew_deg: f64,
    pub replant_count: usize,
    pub replant_drop_ratio: f32,
    pub slot_id_start: u64,
    pub det_id_start: u64,
}

/// Generate a single row of slots, detections, and ground truth.
pub fn generate_row(
    cfg: &RowSimConfig,
    rng: &mut Rng,
) -> (Vec<PlantingSlot>, Vec<TrunkDetection>, SimGroundTruth) {
    let row_id = cfg.row_id;
    let y_base = cfg.y_base;
    let slots_per_row = cfg.slots_per_row;
    let spacing_m = cfg.spacing_m;
    let missing_rate = cfg.missing_rate;
    let force_three_tree_gaps = cfg.force_three_tree_gaps;
    let spurious_rate = cfg.spurious_rate;
    let gnss_bias_m = cfg.gnss_bias_m;
    let jitter_m = cfg.jitter_m;
    let heading_skew_deg = cfg.heading_skew_deg;
    let replant_count = cfg.replant_count;
    let replant_drop_ratio = cfg.replant_drop_ratio;
    let slot_id_start = cfg.slot_id_start;
    let det_id_start = cfg.det_id_start;
    let mut slots = Vec::with_capacity(slots_per_row as usize);
    let mut missing_mask = vec![false; slots_per_row as usize];

    for idx in 0..slots_per_row {
        let x_m = (idx as f64) * spacing_m;
        let y_m = y_base + rng.gaussian_clamped(0.015, 0.03);
        let prior_caliper_m = rng.range_f64(0.065, 0.160) as f32;
        slots.push(PlantingSlot {
            slot_id: slot_id_start + u64::from(idx),
            row_id,
            slot_index: idx,
            x_m,
            y_m,
            prior_caliper_m,
            flags: 0,
        });
    }

    // Reserve explicit 3-tree consecutive gaps in the interior so cascade shifts are tested.
    let mut three_gap_after = Vec::new();
    let mut protected = vec![false; slots_per_row as usize];
    if force_three_tree_gaps && slots_per_row >= 40 {
        let gap_starts = [
            (slots_per_row / 4) as usize,
            ((slots_per_row * 3) / 5) as usize,
        ];
        for &g in &gap_starts {
            if g >= 4 && g + 6 < slots_per_row as usize {
                for offset in 0..3 {
                    missing_mask[g + offset] = true;
                }
                // Keep immediate flanking trees present so gap boundaries are crisp.
                for offset in [g - 2, g - 1, g + 3, g + 4] {
                    missing_mask[offset] = false;
                    protected[offset] = true;
                }
                three_gap_after.push(slots[g + 3].slot_id);
            }
        }
    }

    // Fill remaining random missing rate while avoiding erasing anchors at ends.
    let target_missing = ((slots_per_row as f64) * missing_rate).round() as usize;
    let mut current_missing = missing_mask.iter().filter(|&&m| m).count();
    let mut attempts = 0usize;
    while current_missing < target_missing && attempts < (slots_per_row as usize) * 8 {
        attempts += 1;
        let idx = (rng.next_u64() as usize) % (slots_per_row as usize);
        if idx < 2 || idx + 2 >= slots_per_row as usize || protected[idx] || missing_mask[idx] {
            continue;
        }
        missing_mask[idx] = true;
        current_missing += 1;
    }

    // Select replant slots among present trees.
    let present_indices: Vec<usize> = (0..slots_per_row as usize)
        .filter(|&i| !missing_mask[i])
        .collect();
    let mut is_replant = vec![false; slots_per_row as usize];
    let mut replant_slot_ids = Vec::new();
    let n_replants = replant_count.min(present_indices.len() / 4);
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

    let theta = heading_skew_deg.to_radians();
    let cos_t = theta.cos();
    let sin_t = theta.sin();
    let row_mid_x = 0.5 * ((slots_per_row.saturating_sub(1) as f64) * spacing_m);

    // Apply inverse of the shift that align_row will recover:
    // True slot is at s_slot; detection is shifted by -gnss_bias_m along track and rotated by -theta.
    let mut detections = Vec::with_capacity(slots_per_row as usize);
    let mut pairs = Vec::new();
    let mut missing_slot_ids = Vec::new();
    let mut spurious_detection_ids = Vec::new();
    let mut next_det_id = det_id_start;

    for (idx, slot) in slots.iter().enumerate() {
        if missing_mask[idx] {
            missing_slot_ids.push(slot.slot_id);
            continue;
        }
        let lx = slot.x_m - row_mid_x;
        let ly = slot.y_m - y_base;
        let rx = cos_t * lx - sin_t * ly + row_mid_x - gnss_bias_m;
        let ry = sin_t * lx + cos_t * ly + y_base;

        let jx = rng.gaussian_clamped(jitter_m * 0.5, jitter_m);
        let jy = rng.gaussian_clamped(jitter_m * 0.5, jitter_m);

        let caliper_m = if is_replant[idx] {
            (slot.prior_caliper_m * (1.0 - replant_drop_ratio)).max(0.015)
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
        pairs.push(GroundTruthPair {
            detection_id: det_id,
            slot_id: slot.slot_id,
            row_id,
            is_replant: is_replant[idx],
        });
    }

    // Inject spurious trellis-post detections (placed off-center or in mid-gap positions).
    let n_spurious = ((slots_per_row as f64) * spurious_rate).round() as usize;
    let max_x = (slots_per_row.saturating_sub(1) as f64) * spacing_m;
    for _ in 0..n_spurious {
        let sx = rng.range_f64(0.0, max_x.max(spacing_m));
        // Place posts slightly laterally displaced or between trees so they act as false positives.
        let sign = if (rng.next_u64() & 1) == 0 { 1.0 } else { -1.0 };
        let lat = sign * rng.range_f64(0.32, 0.62);
        let lx = sx - row_mid_x;
        let rx = cos_t * lx - sin_t * lat + row_mid_x - gnss_bias_m;
        let ry = sin_t * lx + cos_t * lat + y_base;

        let det_id = next_det_id;
        next_det_id += 1;
        detections.push(TrunkDetection {
            detection_id: det_id,
            x_m: rx,
            y_m: ry,
            caliper_m: rng.range_f64(0.04, 0.08) as f32,
            confidence: rng.range_f64(0.45, 0.85) as f32,
        });
        spurious_detection_ids.push(det_id);
    }

    // Sort detections deterministically by x_m to simulate scan order.
    detections.sort_by(|a, b| a.x_m.total_cmp(&b.x_m));

    let gt = SimGroundTruth {
        pairs,
        missing_slot_ids,
        spurious_detection_ids,
        replant_slot_ids,
        three_gap_after_slot_ids: three_gap_after,
    };
    (slots, detections, gt)
}

/// Observe nearby catalog trunks from a true robot pose in the robot frame (`+x` forward, `+y` left).
pub fn observe_local_trunks(
    slots: &[PlantingSlot],
    pose: Pose2D,
    max_range_m: f64,
    max_trunks: usize,
    pos_noise_m: f64,
    width_noise_m: f64,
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

    let mut obs = Vec::with_capacity(candidates.len());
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
    obs
}

/// Parameters for generating a synthetic online SeeTree localization sequence.
#[derive(Clone, Copy, Debug)]
pub struct LocalizeGenConfig {
    pub rows: u32,
    pub slots_per_row: u32,
    pub spacing_m: f64,
    pub row_spacing_m: f64,
    pub init_err_x: f64,
    pub init_err_y: f64,
    pub init_err_theta_rad: f64,
    pub seed: u64,
}

/// Generate a synthetic online SeeTree localization trajectory (with optional headland U-turn).
pub fn generate_localize_sequence(
    slots: &[PlantingSlot],
    cfg: &LocalizeGenConfig,
    rng: &mut Rng,
) -> LocalizeSequence {
    let rows = cfg.rows;
    let slots_per_row = cfg.slots_per_row;
    let spacing_m = cfg.spacing_m;
    let row_spacing_m = cfg.row_spacing_m;
    let init_err_x = cfg.init_err_x;
    let init_err_y = cfg.init_err_y;
    let init_err_theta_rad = cfg.init_err_theta_rad;
    let seed = cfg.seed;
    let step_m = 0.45;
    let row_len = ((slots_per_row.saturating_sub(1) as f64) * spacing_m).min(18.0);
    let drive_steps = ((row_len / step_m).floor() as usize).max(12);

    // Start along row 0 (offset slightly into the alley on the +y side, or near row 0).
    let start_y = if rows >= 2 {
        0.35 * row_spacing_m
    } else {
        0.6
    };
    let mut true_pose = Pose2D {
        x_m: 1.5,
        y_m: start_y,
        theta_rad: 0.0,
    };
    let init_pose = Pose2D {
        x_m: true_pose.x_m + init_err_x,
        y_m: true_pose.y_m + init_err_y,
        theta_rad: true_pose.theta_rad + init_err_theta_rad,
    };

    let mut steps = Vec::new();

    // Leg 1: traverse row 0 in +x direction.
    for _ in 0..drive_steps {
        let ds = step_m;
        true_pose.x_m += ds * true_pose.theta_rad.cos();
        true_pose.y_m += ds * true_pose.theta_rad.sin();

        let odom = OdomStep {
            ds_m: ds + rng.gaussian_clamped(0.015, 0.04),
            dtheta_rad: rng.gaussian_clamped(0.004, 0.015),
            dlat_m: rng.gaussian_clamped(0.005, 0.015),
            in_headland: false,
        };
        let observations = observe_local_trunks(slots, true_pose, 4.5, 8, 0.04, 0.008, rng);
        steps.push(LocalizeStep {
            odom,
            observations,
            true_pose: Some(true_pose),
            true_row_id: Some(0),
        });
    }

    // Headland U-turn to row 1 if at least 2 rows exist.
    if rows >= 2 {
        // Exit row into headland.
        for _ in 0..4 {
            let ds = 0.5;
            true_pose.x_m += ds * true_pose.theta_rad.cos();
            true_pose.y_m += ds * true_pose.theta_rad.sin();
            steps.push(LocalizeStep {
                odom: OdomStep {
                    ds_m: ds + rng.gaussian_clamped(0.02, 0.05),
                    dtheta_rad: rng.gaussian_clamped(0.006, 0.02),
                    dlat_m: 0.0,
                    in_headland: true,
                },
                observations: Vec::new(),
                true_pose: Some(true_pose),
                true_row_id: None,
            });
        }

        // Semicircular 180-degree U-turn of diameter = row_spacing_m (radius = 0.5 * row_spacing_m).
        let turn_steps = 16usize;
        let radius = 0.5 * row_spacing_m;
        let dtheta = core::f64::consts::PI / (turn_steps as f64);
        let arc_ds = radius * dtheta;
        for _ in 0..turn_steps {
            let mid_theta = true_pose.theta_rad + 0.5 * dtheta;
            true_pose.x_m += arc_ds * mid_theta.cos();
            true_pose.y_m += arc_ds * mid_theta.sin();
            true_pose.theta_rad += dtheta;
            steps.push(LocalizeStep {
                odom: OdomStep {
                    ds_m: arc_ds + rng.gaussian_clamped(0.02, 0.05),
                    dtheta_rad: dtheta + rng.gaussian_clamped(0.006, 0.02),
                    dlat_m: 0.0,
                    in_headland: true,
                },
                observations: Vec::new(),
                true_pose: Some(true_pose),
                true_row_id: None,
            });
        }

        // Re-enter row 1 heading in -x direction (theta = pi).
        let reentry_steps = (drive_steps / 2).max(12);
        for step_idx in 0..reentry_steps {
            let ds = step_m;
            true_pose.x_m += ds * true_pose.theta_rad.cos();
            true_pose.y_m += ds * true_pose.theta_rad.sin();
            let in_headland = step_idx < 3;
            let observations = if in_headland {
                Vec::new()
            } else {
                observe_local_trunks(slots, true_pose, 4.5, 8, 0.04, 0.008, rng)
            };
            steps.push(LocalizeStep {
                odom: OdomStep {
                    ds_m: ds + rng.gaussian_clamped(0.015, 0.04),
                    dtheta_rad: rng.gaussian_clamped(0.004, 0.015),
                    dlat_m: rng.gaussian_clamped(0.005, 0.015),
                    in_headland,
                },
                observations,
                true_pose: Some(true_pose),
                true_row_id: if in_headland { None } else { Some(1) },
            });
        }
    }

    LocalizeSequence {
        init_pose,
        init_std: PoseStd {
            x_m: 1.5,
            y_m: 0.5,
            theta_rad: 0.18,
        },
        num_particles: 512,
        seed,
        config: None,
        steps,
    }
}

/// Generate a complete multi-row synthetic dataset.
pub fn generate_dataset(params: &SimParams) -> SimulatedDataset {
    let mut rng = Rng::new(params.seed);
    let mut slots = Vec::new();
    let mut detections = Vec::new();
    let mut all_pairs = Vec::new();
    let mut all_missing = Vec::new();
    let mut all_spurious = Vec::new();
    let mut all_replants = Vec::new();
    let mut all_three_gaps = Vec::new();

    let mut next_slot_id = 1u64;
    let mut next_det_id = 1u64;

    for row_id in 0..params.rows {
        let y_base = (row_id as f64) * params.row_spacing_m;
        let sign = if (row_id & 1) == 0 { 1.0 } else { -1.0 };
        let (r_slots, r_dets, r_gt) = generate_row(
            &RowSimConfig {
                row_id,
                y_base,
                slots_per_row: params.slots_per_row,
                spacing_m: params.spacing_m,
                missing_rate: params.missing_rate,
                force_three_tree_gaps: params.force_three_tree_gaps,
                spurious_rate: params.spurious_rate,
                gnss_bias_m: sign * params.gnss_bias_m,
                jitter_m: params.jitter_m,
                heading_skew_deg: sign * params.heading_skew_deg,
                replant_count: params.replant_count,
                replant_drop_ratio: params.replant_drop_ratio,
                slot_id_start: next_slot_id,
                det_id_start: next_det_id,
            },
            &mut rng,
        );
        next_slot_id += r_slots.len() as u64;
        next_det_id += r_dets.len() as u64;
        slots.extend(r_slots);
        detections.extend(r_dets);
        all_pairs.extend(r_gt.pairs);
        all_missing.extend(r_gt.missing_slot_ids);
        all_spurious.extend(r_gt.spurious_detection_ids);
        all_replants.extend(r_gt.replant_slot_ids);
        all_three_gaps.extend(r_gt.three_gap_after_slot_ids);
    }

    let localize = generate_localize_sequence(
        &slots,
        &LocalizeGenConfig {
            rows: params.rows,
            slots_per_row: params.slots_per_row,
            spacing_m: params.spacing_m,
            row_spacing_m: params.row_spacing_m,
            init_err_x: 1.2,
            init_err_y: -0.35,
            init_err_theta_rad: 0.10,
            seed: params.seed ^ 0xA5A5_5A5A_1234_5678,
        },
        &mut rng,
    );

    SimulatedDataset {
        meta: params.clone(),
        slots,
        detections,
        ground_truth: SimGroundTruth {
            pairs: all_pairs,
            missing_slot_ids: all_missing,
            spurious_detection_ids: all_spurious,
            replant_slot_ids: all_replants,
            three_gap_after_slot_ids: all_three_gaps,
        },
        localize,
    }
}
