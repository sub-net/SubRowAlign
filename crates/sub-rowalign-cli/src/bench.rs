//! Performance benchmarks and CI gates (`sub-rowalign bench`).

use std::hint::black_box;
use std::time::Instant;

use serde::Serialize;
use sub_rowalign_core::{
    align_row, AlignConfig, OdomStep, PlantingSlot, Pose2D, PoseStd, SeeTreeConfig, SeeTreeFilter,
    TrunkDetection,
};

use crate::sim::{generate_row, observe_local_trunks, Rng, RowSimConfig};

pub const BATCH_GATE_MS: f64 = 150.0;
pub const SEETREE_STEP_GATE_MS: f64 = 1.0;

#[derive(Debug, Serialize)]
pub struct BenchReport {
    pub batch_total_slots: usize,
    pub batch_rows: usize,
    pub batch_median_ms: f64,
    pub batch_gate_ms: f64,
    pub batch_passed: bool,
    pub seetree_particles: usize,
    pub seetree_visible_trunks: usize,
    pub seetree_steps: usize,
    pub seetree_mean_step_ms: f64,
    pub seetree_gate_ms: f64,
    pub seetree_passed: bool,
    pub all_passed: bool,
}

/// Run the full-orchard batch registration and online SeeTree particle filter benchmarks.
pub fn run_bench(rounds: usize) -> Result<BenchReport, String> {
    let rounds = rounds.max(1);

    // 1. Full-orchard batch registration: exactly 18,892 slots across 100 rows
    //    (92 rows x 189 slots + 8 rows x 188 slots = 17,388 + 1,504 = 18,892).
    let mut rng = Rng::new(0xB34C_4000_0000_0001u64);
    let mut rows_data: Vec<(Vec<PlantingSlot>, Vec<TrunkDetection>)> = Vec::with_capacity(100);
    let mut total_slots = 0usize;
    let mut next_slot_id = 1u64;
    let mut next_det_id = 1u64;

    for row_idx in 0..100u32 {
        let count = if row_idx < 92 { 189 } else { 188 };
        let (slots, dets, _) = generate_row(
            &RowSimConfig {
                row_id: row_idx,
                y_base: (row_idx as f64) * 3.4,
                slots_per_row: count,
                spacing_m: 0.9,
                missing_rate: 0.12,
                force_three_tree_gaps: true,
                spurious_rate: 0.08,
                gnss_bias_m: 1.4,
                jitter_m: 0.09,
                heading_skew_deg: 1.5,
                replant_count: 3,
                replant_drop_ratio: 0.50,
                slot_id_start: next_slot_id,
                det_id_start: next_det_id,
            },
            &mut rng,
        );
        next_slot_id += slots.len() as u64;
        next_det_id += dets.len() as u64;
        total_slots += slots.len();
        rows_data.push((slots, dets));
    }

    let cfg = AlignConfig {
        nominal_spacing_m: 0.9,
        ..AlignConfig::default()
    };

    // Warmup one full pass.
    for (slots, dets) in &rows_data {
        let res = align_row(black_box(slots), black_box(dets), black_box(&cfg))
            .map_err(|e| format!("bench batch warmup failed: {e}"))?;
        black_box(res.assignments.len());
    }

    let mut batch_times_ms = Vec::with_capacity(rounds);
    for _ in 0..rounds {
        let t0 = Instant::now();
        let mut total_assigned = 0usize;
        for (slots, dets) in &rows_data {
            let res = align_row(black_box(slots), black_box(dets), black_box(&cfg))
                .map_err(|e| format!("bench batch failed: {e}"))?;
            total_assigned += res.assignments.len();
        }
        black_box(total_assigned);
        batch_times_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    batch_times_ms.sort_by(|a, b| a.total_cmp(b));
    let batch_median_ms = batch_times_ms[batch_times_ms.len() / 2];

    // 2. Online SeeTree particle filter: 512 particles, 8 visible trunks per step.
    let mut map_slots = Vec::with_capacity(1000);
    for (slots, _) in rows_data.iter().take(6) {
        map_slots.extend_from_slice(slots);
    }

    let mut pose = Pose2D {
        x_m: 10.0,
        y_m: 1.7,
        theta_rad: 0.0,
    };
    let mut pf = SeeTreeFilter::with_config(
        &map_slots,
        pose,
        PoseStd {
            x_m: 0.8,
            y_m: 0.3,
            theta_rad: 0.08,
        },
        512,
        0x5345_4554_B34C_0001u64,
        SeeTreeConfig::default(),
    )
    .map_err(|e| format!("bench SeeTree init failed: {e}"))?;

    // Pre-generate 220 steps (20 warmup + 200 measured) with 8 visible trunks each.
    let warmup_steps = 20usize;
    let measured_steps = 200usize;
    let mut step_inputs = Vec::with_capacity(warmup_steps + measured_steps);
    for _ in 0..(warmup_steps + measured_steps) {
        pose.x_m += 0.4;
        if pose.x_m > 150.0 {
            pose.x_m = 10.0;
        }
        let obs = observe_local_trunks(&map_slots, pose, 5.5, 8, 0.04, 0.008, &mut rng);
        step_inputs.push((
            OdomStep {
                ds_m: 0.4,
                dtheta_rad: 0.0,
                dlat_m: 0.0,
                in_headland: false,
            },
            obs,
        ));
    }

    for (odom, obs) in step_inputs.iter().take(warmup_steps) {
        pf.predict(black_box(*odom));
        black_box(pf.update(black_box(obs)));
    }

    let t0 = Instant::now();
    for (odom, obs) in step_inputs.iter().skip(warmup_steps) {
        pf.predict(black_box(*odom));
        black_box(pf.update(black_box(obs)));
    }
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let seetree_mean_step_ms = elapsed_ms / (measured_steps as f64);

    let batch_passed = batch_median_ms < BATCH_GATE_MS;
    let seetree_passed = seetree_mean_step_ms < SEETREE_STEP_GATE_MS;

    Ok(BenchReport {
        batch_total_slots: total_slots,
        batch_rows: rows_data.len(),
        batch_median_ms,
        batch_gate_ms: BATCH_GATE_MS,
        batch_passed,
        seetree_particles: 512,
        seetree_visible_trunks: 8,
        seetree_steps: measured_steps,
        seetree_mean_step_ms,
        seetree_gate_ms: SEETREE_STEP_GATE_MS,
        seetree_passed,
        all_passed: batch_passed && seetree_passed,
    })
}
