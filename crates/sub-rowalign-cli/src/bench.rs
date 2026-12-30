//! Performance benchmarks and CI gates (`sub-rowalign bench`).

use std::hint::black_box;
use std::time::Instant;

use serde::Serialize;
use sub_rowalign_core::{
    active_simd_backend, align_row, align_row_profiled, align_row_with_scratch,
    align_rows_parallel, AlignConfig, OdomStep, PlantingSlot, Pose2D, PoseStd, RowAlignWorkspace,
    SeeTreeConfig, SeeTreeFilter, TrunkDetection,
};

use crate::sim::{generate_row, observe_local_trunks, Rng, RowSimConfig};

pub const BATCH_GATE_MS: f64 = 25.0;
pub const SEETREE_STEP_GATE_MS: f64 = 0.20;

#[derive(Debug, Clone, Copy, Serialize)]
pub struct LatencyStats {
    pub min_ms: f64,
    pub p50_ms: f64,
    pub p95_ms: f64,
    pub max_ms: f64,
    pub mean_ms: f64,
}

fn compute_stats(samples: &mut [f64]) -> LatencyStats {
    samples.sort_by(|a, b| a.total_cmp(b));
    let n = samples.len();
    let min_ms = samples[0];
    let max_ms = samples[n - 1];
    let p50_ms = samples[n / 2];
    let p95_idx = (((n - 1) as f64) * 0.95).ceil() as usize;
    let p95_ms = samples[p95_idx.min(n - 1)];
    let mean_ms = samples.iter().sum::<f64>() / (n as f64);
    LatencyStats {
        min_ms,
        p50_ms,
        p95_ms,
        max_ms,
        mean_ms,
    }
}

#[derive(Debug, Clone, Copy, Serialize)]
pub struct BatchProfileMs {
    pub frame_ms: f64,
    pub project_ms: f64,
    pub ransac_ms: f64,
    pub transform_ms: f64,
    pub graph_ms: f64,
    pub dtw_ms: f64,
}

#[derive(Debug, Serialize)]
pub struct BenchReport {
    pub simd_backend: String,
    pub batch_total_slots: usize,
    pub batch_rows: usize,
    pub batch_median_ms: f64,
    pub batch_stats: LatencyStats,
    pub batch_slots_per_sec: f64,
    pub batch_workspace_median_ms: f64,
    pub batch_workspace_stats: LatencyStats,
    pub batch_workspace_slots_per_sec: f64,
    pub batch_profile_ms: BatchProfileMs,
    pub batch_parallel_threads: usize,
    pub batch_parallel_median_ms: f64,
    pub batch_parallel_stats: LatencyStats,
    pub batch_parallel_slots_per_sec: f64,
    pub batch_gate_ms: f64,
    pub batch_passed: bool,
    pub seetree_particles: usize,
    pub seetree_visible_trunks: usize,
    pub seetree_steps: usize,
    pub seetree_mean_step_ms: f64,
    pub seetree_step_stats: LatencyStats,
    pub seetree_steps_per_sec: f64,
    pub seetree_gate_ms: f64,
    pub seetree_passed: bool,
    pub seetree_4096_particles: usize,
    pub seetree_4096_steps: usize,
    pub seetree_4096_mean_step_ms: f64,
    pub seetree_4096_step_stats: LatencyStats,
    pub seetree_4096_steps_per_sec: f64,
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
    let batch_stats = compute_stats(&mut batch_times_ms);
    let batch_median_ms = batch_stats.p50_ms;
    let batch_slots_per_sec = if batch_median_ms > 0.0 {
        (total_slots as f64) / (batch_median_ms / 1000.0)
    } else {
        0.0
    };

    // 1b. Same 100-row orchard reusing a single RowAlignWorkspace across rows.
    let mut ws = RowAlignWorkspace::with_capacity(200, 220);
    for (slots, dets) in &rows_data {
        let res = align_row_with_scratch(black_box(slots), black_box(dets), black_box(&cfg), &mut ws)
            .map_err(|e| format!("bench batch workspace warmup failed: {e}"))?;
        black_box(res.assignments.len());
    }
    let mut batch_ws_times_ms = Vec::with_capacity(rounds);
    for _ in 0..rounds {
        let t0 = Instant::now();
        let mut total_assigned = 0usize;
        for (slots, dets) in &rows_data {
            let res =
                align_row_with_scratch(black_box(slots), black_box(dets), black_box(&cfg), &mut ws)
                    .map_err(|e| format!("bench batch workspace failed: {e}"))?;
            total_assigned += res.assignments.len();
        }
        black_box(total_assigned);
        batch_ws_times_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    let batch_workspace_stats = compute_stats(&mut batch_ws_times_ms);
    let batch_workspace_median_ms = batch_workspace_stats.p50_ms;
    let batch_workspace_slots_per_sec = if batch_workspace_median_ms > 0.0 {
        (total_slots as f64) / (batch_workspace_median_ms / 1000.0)
    } else {
        0.0
    };

    // 1b-prof. Single-pass per-stage profile breakdown across the 100 rows (outside timed rounds).
    let mut prof_frame_ns = 0u64;
    let mut prof_project_ns = 0u64;
    let mut prof_ransac_ns = 0u64;
    let mut prof_transform_ns = 0u64;
    let mut prof_graph_ns = 0u64;
    let mut prof_dtw_ns = 0u64;
    for (slots, dets) in &rows_data {
        let (res, bd) =
            align_row_profiled(black_box(slots), black_box(dets), black_box(&cfg), &mut ws)
                .map_err(|e| format!("bench batch profile failed: {e}"))?;
        black_box(res.assignments.len());
        prof_frame_ns += bd.frame_ns;
        prof_project_ns += bd.project_ns;
        prof_ransac_ns += bd.ransac_ns;
        prof_transform_ns += bd.transform_ns;
        prof_graph_ns += bd.graph_ns;
        prof_dtw_ns += bd.dtw_ns;
    }
    let batch_profile_ms = BatchProfileMs {
        frame_ms: (prof_frame_ns as f64) / 1_000_000.0,
        project_ms: (prof_project_ns as f64) / 1_000_000.0,
        ransac_ms: (prof_ransac_ns as f64) / 1_000_000.0,
        transform_ms: (prof_transform_ns as f64) / 1_000_000.0,
        graph_ms: (prof_graph_ns as f64) / 1_000_000.0,
        dtw_ms: (prof_dtw_ns as f64) / 1_000_000.0,
    };

    // 1c. Same 100-row orchard across available CPU cores via align_rows_parallel (capped at 20).
    let batch_parallel_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(rows_data.len().div_ceil(4))
        .clamp(1, 20)
        .min(rows_data.len());
    let row_refs: Vec<(&[PlantingSlot], &[TrunkDetection])> = rows_data
        .iter()
        .map(|(slots, dets)| (slots.as_slice(), dets.as_slice()))
        .collect();
    {
        let res = align_rows_parallel(black_box(&row_refs), black_box(&cfg), 0)
            .map_err(|e| format!("bench batch parallel warmup failed: {e}"))?;
        black_box(res.len());
    }
    let mut batch_par_times_ms = Vec::with_capacity(rounds);
    for _ in 0..rounds {
        let t0 = Instant::now();
        let res = align_rows_parallel(black_box(&row_refs), black_box(&cfg), 0)
            .map_err(|e| format!("bench batch parallel failed: {e}"))?;
        let total_assigned: usize = res.iter().map(|r| r.assignments.len()).sum();
        black_box(total_assigned);
        batch_par_times_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    let batch_parallel_stats = compute_stats(&mut batch_par_times_ms);
    let batch_parallel_median_ms = batch_parallel_stats.p50_ms;
    let batch_parallel_slots_per_sec = if batch_parallel_median_ms > 0.0 {
        (total_slots as f64) / (batch_parallel_median_ms / 1000.0)
    } else {
        0.0
    };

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

    let mut step_times_ms = Vec::with_capacity(measured_steps);
    let t0 = Instant::now();
    for (odom, obs) in step_inputs.iter().skip(warmup_steps) {
        let ts = Instant::now();
        pf.predict(black_box(*odom));
        black_box(pf.update(black_box(obs)));
        step_times_ms.push(ts.elapsed().as_secs_f64() * 1000.0);
    }
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let seetree_mean_step_ms = elapsed_ms / (measured_steps as f64);
    let seetree_step_stats = compute_stats(&mut step_times_ms);
    let seetree_steps_per_sec = if seetree_mean_step_ms > 0.0 {
        1000.0 / seetree_mean_step_ms
    } else {
        0.0
    };

    // 2b. Wide-prior global SeeTree particle filter: 4,096 particles, 8 visible trunks per step.
    let mut pf_4096 = SeeTreeFilter::with_config(
        &map_slots,
        Pose2D {
            x_m: 10.0,
            y_m: 1.7,
            theta_rad: 0.0,
        },
        PoseStd {
            x_m: 15.0,
            y_m: 5.0,
            theta_rad: 0.50,
        },
        4096,
        0x5345_4554_B34C_4096u64,
        SeeTreeConfig::default(),
    )
    .map_err(|e| format!("bench SeeTree 4096p init failed: {e}"))?;

    let warmup_4096 = 5usize;
    let measured_4096 = 50usize;
    for (odom, obs) in step_inputs.iter().take(warmup_4096) {
        pf_4096.predict(black_box(*odom));
        black_box(pf_4096.update(black_box(obs)));
    }
    let mut step_4096_times_ms = Vec::with_capacity(measured_4096);
    let t0_4096 = Instant::now();
    for (odom, obs) in step_inputs.iter().skip(warmup_4096).take(measured_4096) {
        let ts = Instant::now();
        pf_4096.predict(black_box(*odom));
        black_box(pf_4096.update(black_box(obs)));
        step_4096_times_ms.push(ts.elapsed().as_secs_f64() * 1000.0);
    }
    let elapsed_4096_ms = t0_4096.elapsed().as_secs_f64() * 1000.0;
    let seetree_4096_mean_step_ms = elapsed_4096_ms / (measured_4096 as f64);
    let seetree_4096_step_stats = compute_stats(&mut step_4096_times_ms);
    let seetree_4096_steps_per_sec = if seetree_4096_mean_step_ms > 0.0 {
        1000.0 / seetree_4096_mean_step_ms
    } else {
        0.0
    };

    let batch_passed = batch_median_ms < BATCH_GATE_MS;
    let seetree_passed = seetree_mean_step_ms < SEETREE_STEP_GATE_MS;

    Ok(BenchReport {
        simd_backend: active_simd_backend().to_string(),
        batch_total_slots: total_slots,
        batch_rows: rows_data.len(),
        batch_median_ms,
        batch_stats,
        batch_slots_per_sec,
        batch_workspace_median_ms,
        batch_workspace_stats,
        batch_workspace_slots_per_sec,
        batch_profile_ms,
        batch_parallel_threads,
        batch_parallel_median_ms,
        batch_parallel_stats,
        batch_parallel_slots_per_sec,
        batch_gate_ms: BATCH_GATE_MS,
        batch_passed,
        seetree_particles: 512,
        seetree_visible_trunks: 8,
        seetree_steps: measured_steps,
        seetree_mean_step_ms,
        seetree_step_stats,
        seetree_steps_per_sec,
        seetree_gate_ms: SEETREE_STEP_GATE_MS,
        seetree_passed,
        seetree_4096_particles: 4096,
        seetree_4096_steps: measured_4096,
        seetree_4096_mean_step_ms,
        seetree_4096_step_stats,
        seetree_4096_steps_per_sec,
        all_passed: batch_passed && seetree_passed,
    })
}
