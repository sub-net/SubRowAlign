//! `sub-rowalign-compare` — Standalone comparative accuracy and speed benchmark suite.
//!
//! Compares `SubRowAlign` (`sub-rowalign-core`) head-to-head against native Rust crates
//! (`kiddo`, `nalgebra`, `pathfinding`, `dtw_rs`) and a classic brute-force particle filter
//! on identical deterministic seeded datasets across 5 accuracy scenarios and 2 speed suites.

mod baselines;
mod sim;

use std::collections::{HashMap, HashSet};
use std::env;
use std::hint::black_box;
use std::time::Instant;

use serde::Serialize;
use sub_rowalign_core::{
    active_simd_backend, align_row, align_row_with_scratch, align_rows_parallel, AlignConfig,
    LocalTrunkObs, MatchStatus, OdomStep, PlantingSlot, Pose2D, PoseStd, RowAlignWorkspace,
    SeeTreeConfig, SeeTreeFilter, TrunkDetection,
};

use crate::baselines::{
    dtw_standard_align, hungarian_raw_align, hungarian_shift_comp_align, kiddo_icp_align,
    kiddo_nn_align, nalgebra_svd_icp_align, MatchPairs, NaiveBruteForcePf,
};
use crate::sim::{generate_row, observe_local_trunks, Rng, RowGroundTruth, RowSimConfig};

#[derive(Clone, Debug, Serialize)]
struct ScenarioMethodRow {
    method: String,
    precision: f64,
    recall: f64,
    f1: f64,
    cascade_shifts: usize,
    replants_detected: Option<usize>,
    replants_expected: usize,
    runtime_ms: f64,
}

#[derive(Clone, Debug, Serialize)]
struct ScenarioReport {
    scenario: String,
    description: String,
    rows: usize,
    total_slots: usize,
    results: Vec<ScenarioMethodRow>,
}

#[derive(Clone, Debug, Serialize)]
struct SeeTreeMethodRow {
    method: String,
    converged: usize,
    trials: usize,
    convergence_rate: f64,
    final_rmse_m: f64,
    uturn_retained: usize,
    uturn_trials: usize,
    uturn_rate: f64,
    mean_step_ms: f64,
}

#[derive(Clone, Debug, Serialize)]
struct BatchSpeedRow {
    method: String,
    median_ms: f64,
    slots_per_sec: f64,
    batch_f1: f64,
    time_ratio_vs_subrowalign: f64,
}

#[derive(Clone, Debug, Serialize)]
struct PfSpeedRow {
    method: String,
    particles: usize,
    trunks: usize,
    steps: usize,
    mean_step_ms: f64,
    steps_per_sec: f64,
    speedup_vs_brute_force: f64,
}

#[derive(Clone, Debug, Serialize)]
struct FullCompareReport {
    simd_backend: String,
    parallel_threads: usize,
    rounds: usize,
    accuracy_scenarios: Vec<ScenarioReport>,
    seetree_online: Vec<SeeTreeMethodRow>,
    batch_speed_18892: Vec<BatchSpeedRow>,
    pf_speed_512x8: Vec<PfSpeedRow>,
    seetree_global_4096p: Vec<PfSpeedRow>,
}

struct BatchDatasetRow {
    slots: Vec<PlantingSlot>,
    detections: Vec<TrunkDetection>,
    gt: RowGroundTruth,
}

fn main() {
    let mut rounds = 5usize;
    let mut json_only = false;
    let mut md_only = false;

    let args: Vec<String> = env::args().skip(1).collect();
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--rounds" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    rounds = v.parse::<usize>().unwrap_or(5).max(1);
                }
            }
            "--json-only" => json_only = true,
            "--md-only" => md_only = true,
            "--help" | "-h" => {
                println!(
                    "sub-rowalign-compare [--rounds N] [--json-only] [--md-only]\n\
                     Runs 5 accuracy scenarios + full-orchard 18,892-slot batch speed + 512p x 8t PF speed."
                );
                return;
            }
            other => {
                eprintln!("unknown flag: {other}");
                std::process::exit(2);
            }
        }
        i += 1;
    }

    let scenarios = vec![
        run_batch_scenario(
            "clean_0.9m",
            "5 rows x 200 slots, 0.9 m spacing, 0% missing, 0% spurious, +/-0.3 m bias, +/-0.05 m jitter, 0 deg skew",
            build_clean_scenario(),
        ),
        run_batch_scenario(
            "gap_stress_0.9m",
            "5 rows x 200 slots, 0.9 m spacing, 15% missing (3-tree gaps), 10% spurious, +/-1.8 m bias, +/-0.12 m jitter, +/-2 deg skew",
            build_gap_stress_scenario(),
        ),
        run_batch_scenario(
            "torture_5gap_drift",
            "5 curved rows x 200 slots, 0.9 m spacing, 20% missing (5-tree gaps), 18% spurious, +/-2.8 m bias, +/-0.15 m jitter, +/-3 deg skew",
            build_torture_scenario(),
        ),
        run_batch_scenario(
            "replant_caliper",
            "2 rows x 150 slots, 0.9 m spacing, 10 known replants (50% caliper drop), 10% missing, 8% spurious, +/-1.5 m bias, +/-1.5 deg skew",
            build_replant_scenario(),
        ),
    ];

    let seetree_online = run_seetree_online_scenario();
    let batch_speed_18892 = run_batch_speed_18892(rounds);
    let pf_speed_512x8 = run_pf_speed_bench(512, 20, 200, PoseStd { x_m: 0.8, y_m: 0.3, theta_rad: 0.08 });
    let seetree_global_4096p = run_pf_speed_bench(4096, 5, 50, PoseStd { x_m: 15.0, y_m: 5.0, theta_rad: 0.50 });

    let report = FullCompareReport {
        simd_backend: active_simd_backend().to_string(),
        parallel_threads: std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1),
        rounds,
        accuracy_scenarios: scenarios,
        seetree_online,
        batch_speed_18892,
        pf_speed_512x8,
        seetree_global_4096p,
    };

    if !json_only {
        print_markdown(&report);
    }
    if !md_only {
        if !json_only {
            println!("\n```json");
        }
        println!(
            "{}",
            serde_json::to_string_pretty(&report).expect("serialize benchmark JSON")
        );
        if !json_only {
            println!("```");
        }
    }
}

fn build_clean_scenario() -> Vec<BatchDatasetRow> {
    let mut rng = Rng::new(0xC1EA_0900_0000_0001u64);
    let biases = [0.30, -0.30, 0.25, -0.25, 0.30];
    (0..5u32)
        .map(|r| {
            let (slots, detections, gt) = generate_row(
                &RowSimConfig {
                    row_id: r,
                    y_base: (r as f64) * 3.4,
                    slots_per_row: 200,
                    spacing_m: 0.9,
                    curve_amplitude_m: 0.0,
                    missing_rate: 0.0,
                    forced_gap_len: 0,
                    spurious_rate: 0.0,
                    gnss_bias_m: biases[r as usize],
                    jitter_m: 0.05,
                    heading_skew_deg: 0.0,
                    replant_count: 0,
                    replant_drop_ratio: 0.0,
                    slot_id_start: u64::from(r) * 1000 + 1,
                    det_id_start: u64::from(r) * 1000 + 1,
                },
                &mut rng,
            );
            BatchDatasetRow {
                slots,
                detections,
                gt,
            }
        })
        .collect()
}

fn build_gap_stress_scenario() -> Vec<BatchDatasetRow> {
    let mut rng = Rng::new(0x2026_0900_CAFE_BABEu64);
    let biases = [1.8, -1.8, 1.4, -1.5, 1.8];
    let skews = [2.0, -2.0, 1.5, -1.8, 2.0];
    (0..5u32)
        .map(|r| {
            let (slots, detections, gt) = generate_row(
                &RowSimConfig {
                    row_id: r,
                    y_base: (r as f64) * 3.4,
                    slots_per_row: 200,
                    spacing_m: 0.9,
                    curve_amplitude_m: 0.0,
                    missing_rate: 0.15,
                    forced_gap_len: 3,
                    spurious_rate: 0.10,
                    gnss_bias_m: biases[r as usize],
                    jitter_m: 0.12,
                    heading_skew_deg: skews[r as usize],
                    replant_count: 0,
                    replant_drop_ratio: 0.0,
                    slot_id_start: u64::from(r) * 1000 + 1,
                    det_id_start: u64::from(r) * 1000 + 1,
                },
                &mut rng,
            );
            BatchDatasetRow {
                slots,
                detections,
                gt,
            }
        })
        .collect()
}

fn build_torture_scenario() -> Vec<BatchDatasetRow> {
    let mut rng = Rng::new(0x7087_08E5_6A95_0001u64);
    let biases = [2.8, -2.8, 2.5, -2.6, 2.8];
    let skews = [3.0, -3.0, 2.6, -2.8, 3.0];
    let curves = [2.2, -2.0, 2.5, -1.8, 2.2];
    (0..5u32)
        .map(|r| {
            let (slots, detections, gt) = generate_row(
                &RowSimConfig {
                    row_id: r,
                    y_base: (r as f64) * 3.8,
                    slots_per_row: 200,
                    spacing_m: 0.9,
                    curve_amplitude_m: curves[r as usize],
                    missing_rate: 0.20,
                    forced_gap_len: 5,
                    spurious_rate: 0.18,
                    gnss_bias_m: biases[r as usize],
                    jitter_m: 0.15,
                    heading_skew_deg: skews[r as usize],
                    replant_count: 0,
                    replant_drop_ratio: 0.0,
                    slot_id_start: u64::from(r) * 1000 + 1,
                    det_id_start: u64::from(r) * 1000 + 1,
                },
                &mut rng,
            );
            BatchDatasetRow {
                slots,
                detections,
                gt,
            }
        })
        .collect()
}

fn build_replant_scenario() -> Vec<BatchDatasetRow> {
    let mut rng = Rng::new(0x5245_504C_414E_5410u64);
    let biases = [1.5, -1.5];
    let skews = [1.5, -1.5];
    (0..2u32)
        .map(|r| {
            let (slots, detections, gt) = generate_row(
                &RowSimConfig {
                    row_id: r,
                    y_base: (r as f64) * 3.4,
                    slots_per_row: 150,
                    spacing_m: 0.9,
                    curve_amplitude_m: 0.0,
                    missing_rate: 0.10,
                    forced_gap_len: 3,
                    spurious_rate: 0.08,
                    gnss_bias_m: biases[r as usize],
                    jitter_m: 0.10,
                    heading_skew_deg: skews[r as usize],
                    replant_count: 5,
                    replant_drop_ratio: 0.50,
                    slot_id_start: u64::from(r) * 1000 + 1,
                    det_id_start: u64::from(r) * 1000 + 1,
                },
                &mut rng,
            );
            BatchDatasetRow {
                slots,
                detections,
                gt,
            }
        })
        .collect()
}

fn score_method(
    dataset: &[BatchDatasetRow],
    predictions: &[(MatchPairs, HashSet<u64>)],
) -> (f64, f64, f64, usize, usize, usize) {
    let mut tp = 0usize;
    let mut fp = 0usize;
    let mut fn_cnt = 0usize;
    let mut cascade_shifts = 0usize;
    let mut replants_detected = 0usize;
    let mut replants_expected = 0usize;

    for (row, (pairs, replant_flagged)) in dataset.iter().zip(predictions.iter()) {
        let gt_map: HashMap<u64, u64> = row.gt.pairs.iter().copied().collect();
        let gt_by_slot: HashMap<u64, u64> = row.gt.pairs.iter().map(|&(d, s)| (s, d)).collect();
        let pred_map: HashMap<u64, u64> = pairs.iter().copied().collect();
        let pred_by_slot: HashMap<u64, u64> = pairs.iter().map(|&(d, s)| (s, d)).collect();

        for (&det_id, &slot_id) in &pred_map {
            if gt_map.get(&det_id) == Some(&slot_id) {
                tp += 1;
            } else {
                fp += 1;
            }
        }
        for (&det_id, &slot_id) in &gt_map {
            if pred_map.get(&det_id) != Some(&slot_id) {
                fn_cnt += 1;
            }
        }
        for &after_slot in &row.gt.gap_after_slot_ids {
            if let Some(&expected_det) = gt_by_slot.get(&after_slot) {
                if pred_by_slot.get(&after_slot) != Some(&expected_det) {
                    cascade_shifts += 1;
                }
            }
        }
        replants_expected += row.gt.replant_slot_ids.len();
        for &r_slot in &row.gt.replant_slot_ids {
            if replant_flagged.contains(&r_slot) {
                replants_detected += 1;
            }
        }
    }

    let precision = if tp + fp > 0 {
        (tp as f64) / ((tp + fp) as f64)
    } else {
        0.0
    };
    let recall = if tp + fn_cnt > 0 {
        (tp as f64) / ((tp + fn_cnt) as f64)
    } else {
        0.0
    };
    let f1 = if precision + recall > 0.0 {
        2.0 * precision * recall / (precision + recall)
    } else {
        0.0
    };

    (
        precision,
        recall,
        f1,
        cascade_shifts,
        replants_detected,
        replants_expected,
    )
}

fn run_batch_scenario(name: &str, description: &str, dataset: Vec<BatchDatasetRow>) -> ScenarioReport {
    let spacing_m = 0.9;
    let max_match_m = 0.45 * spacing_m;
    let cfg = AlignConfig {
        nominal_spacing_m: spacing_m,
        ..AlignConfig::default()
    };

    let mut results = Vec::new();

    // 1. SubRowAlign
    {
        let t0 = Instant::now();
        let preds: Vec<(MatchPairs, HashSet<u64>)> = dataset
            .iter()
            .enumerate()
            .map(|(idx, row)| {
                let rcfg = AlignConfig {
                    seed: cfg.seed ^ (idx as u64),
                    ..cfg
                };
                let res = align_row(&row.slots, &row.detections, &rcfg).expect("align_row");
                let pairs: MatchPairs = res
                    .assignments
                    .iter()
                    .map(|a| (a.detection_id, a.slot_id))
                    .collect();
                let replants: HashSet<u64> = res
                    .assignments
                    .iter()
                    .filter(|a| a.status == MatchStatus::SuspectedReplant)
                    .map(|a| a.slot_id)
                    .collect();
                (pairs, replants)
            })
            .collect();
        let runtime_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let (p, r, f1, cs, rd, re) = score_method(&dataset, &preds);
        results.push(ScenarioMethodRow {
            method: "SubRowAlign".to_string(),
            precision: p,
            recall: r,
            f1,
            cascade_shifts: cs,
            replants_detected: Some(rd),
            replants_expected: re,
            runtime_ms,
        });
    }

    // 1b. SubRowAlign (geom-only, matched gate): caliper stripped, weight_caliper = 0,
    //     max_cross_track_m = max_match_m = 0.405 m for apples-to-apples comparison
    //     against geometry-only circular-gate baselines.
    {
        let geom_rows: Vec<(Vec<PlantingSlot>, Vec<TrunkDetection>)> = dataset
            .iter()
            .map(|row| {
                let slots = row
                    .slots
                    .iter()
                    .map(|s| PlantingSlot {
                        prior_caliper_m: f32::NAN,
                        ..*s
                    })
                    .collect();
                let dets = row
                    .detections
                    .iter()
                    .map(|d| TrunkDetection {
                        caliper_m: f32::NAN,
                        ..*d
                    })
                    .collect();
                (slots, dets)
            })
            .collect();
        let geom_cfg = AlignConfig {
            weight_caliper: 0.0,
            max_match_m,
            max_cross_track_m: max_match_m,
            ..cfg
        };
        let t0 = Instant::now();
        let preds: Vec<(MatchPairs, HashSet<u64>)> = geom_rows
            .iter()
            .enumerate()
            .map(|(idx, (slots, dets))| {
                let rcfg = AlignConfig {
                    seed: geom_cfg.seed ^ (idx as u64),
                    ..geom_cfg
                };
                let res = align_row(slots, dets, &rcfg).expect("align_row geom-only");
                let pairs: MatchPairs = res
                    .assignments
                    .iter()
                    .map(|a| (a.detection_id, a.slot_id))
                    .collect();
                (pairs, HashSet::new())
            })
            .collect();
        let runtime_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let (p, r, f1, cs, _rd, re) = score_method(&dataset, &preds);
        results.push(ScenarioMethodRow {
            method: "SubRowAlign (geom-only, matched gate)".to_string(),
            precision: p,
            recall: r,
            f1,
            cascade_shifts: cs,
            replants_detected: None,
            replants_expected: re,
            runtime_ms,
        });
    }

    // Helper for geometry-only competing crates.
    let mut eval_baseline = |label: &str, f: fn(&[PlantingSlot], &[TrunkDetection], f64) -> MatchPairs| {
        let t0 = Instant::now();
        let preds: Vec<(MatchPairs, HashSet<u64>)> = dataset
            .iter()
            .map(|row| (f(&row.slots, &row.detections, max_match_m), HashSet::new()))
            .collect();
        let runtime_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let (p, r, f1, cs, _rd, re) = score_method(&dataset, &preds);
        results.push(ScenarioMethodRow {
            method: label.to_string(),
            precision: p,
            recall: r,
            f1,
            cascade_shifts: cs,
            replants_detected: None,
            replants_expected: re,
            runtime_ms,
        });
    };

    eval_baseline("kiddo NN", kiddo_nn_align);
    eval_baseline("kiddo ICP", kiddo_icp_align);
    eval_baseline("nalgebra SVD-ICP", nalgebra_svd_icp_align);
    eval_baseline("pathfinding Hungarian (raw)", hungarian_raw_align);
    eval_baseline("pathfinding Hungarian (shift-comp)", hungarian_shift_comp_align);
    eval_baseline("dtw_rs Standard DTW", dtw_standard_align);

    let total_slots = dataset.iter().map(|r| r.slots.len()).sum();
    ScenarioReport {
        scenario: name.to_string(),
        description: description.to_string(),
        rows: dataset.len(),
        total_slots,
        results,
    }
}

fn build_seetree_orchard_map() -> (Vec<PlantingSlot>, u32, u32, f64, f64) {
    let mut map_rng = Rng::new(0x5345_4554_5245_4500u64);
    let rows = 6u32;
    let slots_per_row = 60u32;
    let spacing_m = 0.9;
    let row_spacing_m = 3.4;
    let mut slots = Vec::with_capacity((rows * slots_per_row) as usize);
    let mut next_id = 1u64;
    for r in 0..rows {
        let y_base = (r as f64) * row_spacing_m;
        for idx in 0..slots_per_row {
            slots.push(PlantingSlot {
                slot_id: next_id,
                row_id: r,
                slot_index: idx,
                x_m: (idx as f64) * spacing_m + map_rng.gaussian_clamped(0.04, 0.08),
                y_m: y_base + map_rng.gaussian_clamped(0.03, 0.06),
                prior_caliper_m: map_rng.range_f64(0.055, 0.175) as f32,
                flags: 0,
            });
            next_id += 1;
        }
    }
    (slots, rows, slots_per_row, spacing_m, row_spacing_m)
}

#[derive(Clone)]
struct OnlineTrialData {
    init_pose: Pose2D,
    init_std: PoseStd,
    seed: u64,
    steps: Vec<(OdomStep, Vec<LocalTrunkObs>)>,
    final_true_pose: Pose2D,
    expected_row_after_uturn: Option<u32>,
}

fn strip_caliper(obs: &[LocalTrunkObs]) -> Vec<LocalTrunkObs> {
    obs.iter()
        .map(|o| LocalTrunkObs {
            caliper_m: f32::NAN,
            ..*o
        })
        .collect()
}

fn run_seetree_online_scenario() -> Vec<SeeTreeMethodRow> {
    let (slots, rows, slots_per_row, spacing_m, row_spacing_m) = build_seetree_orchard_map();
    let mut rng = Rng::new(0x7777_8888_9999_AAAAu64);

    // Pre-generate 100 convergence trials (±2.0 m along, ±0.5 m cross, ±10 deg heading,
    // 6.0 m travel in 15 x 0.4 m steps + 1 spurious post per frame).
    let trials = 100usize;
    let mut conv_trials = Vec::with_capacity(trials);
    for t in 0..trials {
        let target_row = (t as u32) % (rows - 1);
        let y_alley = (target_row as f64) * row_spacing_m + 0.5 * row_spacing_m;
        let mut true_pose = Pose2D {
            x_m: 6.0 + rng.range_f64(0.0, 20.0),
            y_m: y_alley,
            theta_rad: 0.0,
        };
        let init_pose = Pose2D {
            x_m: true_pose.x_m + rng.range_f64(-2.0, 2.0),
            y_m: true_pose.y_m + rng.range_f64(-0.5, 0.5),
            theta_rad: true_pose.theta_rad + rng.range_f64(-10.0_f64.to_radians(), 10.0_f64.to_radians()),
        };
        let init_std = PoseStd {
            x_m: 1.5,
            y_m: 0.45,
            theta_rad: 10.0_f64.to_radians(),
        };
        let mut steps = Vec::with_capacity(15);
        for _ in 0..15 {
            let ds = 0.4;
            true_pose.x_m += ds;
            let odom = OdomStep {
                ds_m: ds + rng.gaussian_clamped(0.015, 0.04),
                dtheta_rad: rng.gaussian_clamped(0.004, 0.015),
                dlat_m: rng.gaussian_clamped(0.005, 0.015),
                in_headland: false,
            };
            let obs = observe_local_trunks(&slots, true_pose, 4.5, 8, 0.04, 0.008, 1, &mut rng);
            steps.push((odom, obs));
        }
        conv_trials.push(OnlineTrialData {
            init_pose,
            init_std,
            seed: 0xBEEF_0000 + t as u64,
            steps,
            final_true_pose: true_pose,
            expected_row_after_uturn: None,
        });
    }

    // Pre-generate 10 headland U-turn trials.
    let uturn_trials = 10usize;
    let mut uturn_data = Vec::with_capacity(uturn_trials);
    for u in 0..uturn_trials {
        let start_row = (u as u32) % (rows - 2);
        let next_row = start_row + 1;
        let y_start = (start_row as f64) * row_spacing_m + 0.35 * row_spacing_m;
        let mut true_pose = Pose2D {
            x_m: ((slots_per_row - 10) as f64) * spacing_m,
            y_m: y_start,
            theta_rad: 0.0,
        };
        let init_pose = Pose2D {
            x_m: true_pose.x_m + rng.range_f64(-0.5, 0.5),
            y_m: true_pose.y_m + rng.range_f64(-0.15, 0.15),
            theta_rad: rng.range_f64(-0.05, 0.05),
        };
        let init_std = PoseStd {
            x_m: 0.6,
            y_m: 0.25,
            theta_rad: 0.08,
        };
        let mut steps = Vec::new();
        for _ in 0..16 {
            let ds = 0.45;
            true_pose.x_m += ds;
            steps.push((
                OdomStep {
                    ds_m: ds + rng.gaussian_clamped(0.01, 0.03),
                    dtheta_rad: rng.gaussian_clamped(0.003, 0.01),
                    dlat_m: 0.0,
                    in_headland: false,
                },
                observe_local_trunks(&slots, true_pose, 4.5, 8, 0.04, 0.008, 1, &mut rng),
            ));
        }
        for _ in 0..4 {
            let ds = 0.5;
            true_pose.x_m += ds;
            steps.push((
                OdomStep {
                    ds_m: ds + rng.gaussian_clamped(0.02, 0.05),
                    dtheta_rad: rng.gaussian_clamped(0.005, 0.015),
                    dlat_m: 0.0,
                    in_headland: true,
                },
                Vec::new(),
            ));
        }
        let turn_steps = 16usize;
        let radius = 0.5 * row_spacing_m;
        let dtheta = core::f64::consts::PI / (turn_steps as f64);
        let arc_ds = radius * dtheta;
        for _ in 0..turn_steps {
            let mid = true_pose.theta_rad + 0.5 * dtheta;
            true_pose.x_m += arc_ds * mid.cos();
            true_pose.y_m += arc_ds * mid.sin();
            true_pose.theta_rad += dtheta;
            steps.push((
                OdomStep {
                    ds_m: arc_ds + rng.gaussian_clamped(0.02, 0.05),
                    dtheta_rad: dtheta + rng.gaussian_clamped(0.005, 0.015),
                    dlat_m: 0.0,
                    in_headland: true,
                },
                Vec::new(),
            ));
        }
        for step in 0..16 {
            let ds = 0.45;
            true_pose.x_m += ds * true_pose.theta_rad.cos();
            true_pose.y_m += ds * true_pose.theta_rad.sin();
            let in_headland = step < 3;
            let obs = if in_headland {
                Vec::new()
            } else {
                observe_local_trunks(&slots, true_pose, 4.5, 8, 0.04, 0.008, 1, &mut rng)
            };
            steps.push((
                OdomStep {
                    ds_m: ds + rng.gaussian_clamped(0.015, 0.04),
                    dtheta_rad: rng.gaussian_clamped(0.003, 0.012),
                    dlat_m: 0.0,
                    in_headland,
                },
                obs,
            ));
        }
        uturn_data.push(OnlineTrialData {
            init_pose,
            init_std,
            seed: 0xCAFE_0000 + u as u64,
            steps,
            final_true_pose: true_pose,
            expected_row_after_uturn: Some(next_row),
        });
    }

    let cfg = SeeTreeConfig::default();

    vec![
        // 1. SubRowAlign::SeeTreeFilter (spatial grid + caliper width)
        eval_seetree_variant(
            "SubRowAlign::SeeTreeFilter",
            &slots,
            &conv_trials,
            &uturn_data,
            row_spacing_m,
            cfg,
            false,
            false,
        ),
        // 2. Position-only PF (spatial grid, no caliper width)
        eval_seetree_variant(
            "Pos-Only PF (no caliper)",
            &slots,
            &conv_trials,
            &uturn_data,
            row_spacing_m,
            cfg,
            true,
            false,
        ),
        // 3. Naive brute-force PF (no spatial grid, no caliper width)
        eval_seetree_variant(
            "Naive Brute-Force PF (MCL)",
            &slots,
            &conv_trials,
            &uturn_data,
            row_spacing_m,
            cfg,
            true,
            true,
        ),
    ]
}

#[allow(clippy::too_many_arguments)]
fn eval_seetree_variant(
    label: &str,
    slots: &[PlantingSlot],
    conv_trials: &[OnlineTrialData],
    uturn_trials: &[OnlineTrialData],
    row_spacing_m: f64,
    cfg: SeeTreeConfig,
    drop_caliper: bool,
    brute_force: bool,
) -> SeeTreeMethodRow {
    // Pre-strip caliper observations outside timing so Pos-Only PF has zero allocation overhead.
    type StepSeq = Vec<(OdomStep, Vec<LocalTrunkObs>)>;
    let prepared_conv: Option<Vec<StepSeq>> = if drop_caliper && !brute_force {
        Some(
            conv_trials
                .iter()
                .map(|tr| {
                    tr.steps
                        .iter()
                        .map(|(odom, obs)| (*odom, strip_caliper(obs)))
                        .collect()
                })
                .collect(),
        )
    } else {
        None
    };

    let mut converged = 0usize;
    let mut sq_err_sum = 0.0_f64;
    let mut total_steps = 0usize;
    let t0 = Instant::now();

    for (ti, tr) in conv_trials.iter().enumerate() {
        let steps_slice: &[(OdomStep, Vec<LocalTrunkObs>)] = match &prepared_conv {
            Some(stripped) => &stripped[ti],
            None => &tr.steps,
        };
        let last_est = if brute_force {
            let mut pf = NaiveBruteForcePf::new(slots, tr.init_pose, tr.init_std, 512, tr.seed, cfg);
            let mut est = pf.estimate();
            for (odom, obs) in steps_slice {
                pf.predict(*odom);
                est = pf.update(obs);
                total_steps += 1;
            }
            est
        } else {
            let mut pf = SeeTreeFilter::with_config(slots, tr.init_pose, tr.init_std, 512, tr.seed, cfg)
                .expect("SeeTreeFilter init");
            let mut est = pf.estimate();
            for (odom, obs) in steps_slice {
                pf.predict(*odom);
                est = pf.update(obs);
                total_steps += 1;
            }
            est
        };

        let err_sq = (last_est.pose.x_m - tr.final_true_pose.x_m).powi(2)
            + (last_est.pose.y_m - tr.final_true_pose.y_m).powi(2);
        sq_err_sum += err_sq;
        if err_sq.sqrt() < 0.20 {
            converged += 1;
        }
    }

    let elapsed_conv_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let mut uturn_retained = 0usize;
    for tr in uturn_trials {
        let next_row = tr.expected_row_after_uturn.unwrap_or(1);
        let last_est = if brute_force {
            let mut pf = NaiveBruteForcePf::new(slots, tr.init_pose, tr.init_std, 512, tr.seed, cfg);
            let mut est = pf.estimate();
            for (odom, obs) in &tr.steps {
                pf.predict(*odom);
                est = pf.update(obs);
            }
            est
        } else {
            let mut pf = SeeTreeFilter::with_config(slots, tr.init_pose, tr.init_std, 512, tr.seed, cfg)
                .expect("SeeTreeFilter U-turn init");
            let mut est = pf.estimate();
            for (odom, obs) in &tr.steps {
                pf.predict(*odom);
                if drop_caliper {
                    let stripped = strip_caliper(obs);
                    est = pf.update(&stripped);
                } else {
                    est = pf.update(obs);
                }
            }
            est
        };

        let est_err_y = (last_est.pose.y_m - tr.final_true_pose.y_m).abs();
        let row_ok = est_err_y < 0.45 * row_spacing_m
            && (last_est.matched_row_id == Some(next_row)
                || last_est.matched_row_id == Some(next_row + 1));
        if row_ok {
            uturn_retained += 1;
        }
    }

    SeeTreeMethodRow {
        method: label.to_string(),
        converged,
        trials: conv_trials.len(),
        convergence_rate: (converged as f64) / (conv_trials.len() as f64),
        final_rmse_m: (sq_err_sum / (conv_trials.len().max(1) as f64)).sqrt(),
        uturn_retained,
        uturn_trials: uturn_trials.len(),
        uturn_rate: (uturn_retained as f64) / (uturn_trials.len() as f64),
        mean_step_ms: elapsed_conv_ms / (total_steps.max(1) as f64),
    }
}

fn run_batch_speed_18892(rounds: usize) -> Vec<BatchSpeedRow> {
    // Exact 18,892-slot full-orchard dataset (92 rows x 189 + 8 rows x 188 = 18,892).
    let mut rng = Rng::new(0xB34C_4000_0000_0001u64);
    let mut dataset = Vec::with_capacity(100);
    let mut next_slot_id = 1u64;
    let mut next_det_id = 1u64;
    let mut total_slots = 0usize;

    for row_idx in 0..100u32 {
        let count = if row_idx < 92 { 189 } else { 188 };
        let (slots, detections, gt) = generate_row(
            &RowSimConfig {
                row_id: row_idx,
                y_base: (row_idx as f64) * 3.4,
                slots_per_row: count,
                spacing_m: 0.9,
                curve_amplitude_m: 0.0,
                missing_rate: 0.12,
                forced_gap_len: 3,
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
        next_det_id += detections.len() as u64;
        total_slots += slots.len();
        dataset.push(BatchDatasetRow {
            slots,
            detections,
            gt,
        });
    }
    assert_eq!(total_slots, 18_892);

    let spacing_m = 0.9;
    let max_match_m = 0.45 * spacing_m;
    let cfg = AlignConfig {
        nominal_spacing_m: spacing_m,
        ..AlignConfig::default()
    };

    let mut rows_out = Vec::new();

    // 1. SubRowAlign
    let subrowalign_ms = {
        // Warmup + accuracy score
        let preds: Vec<(MatchPairs, HashSet<u64>)> = dataset
            .iter()
            .map(|row| {
                let res = align_row(black_box(&row.slots), black_box(&row.detections), black_box(&cfg))
                    .expect("align_row");
                (
                    res.assignments
                        .iter()
                        .map(|a| (a.detection_id, a.slot_id))
                        .collect(),
                    HashSet::new(),
                )
            })
            .collect();
        let (_, _, f1, _, _, _) = score_method(&dataset, &preds);

        let mut times = Vec::with_capacity(rounds);
        for _ in 0..rounds {
            let t0 = Instant::now();
            let mut total = 0usize;
            for row in &dataset {
                let res = align_row(black_box(&row.slots), black_box(&row.detections), black_box(&cfg))
                    .expect("align_row");
                total += res.assignments.len();
            }
            black_box(total);
            times.push(t0.elapsed().as_secs_f64() * 1000.0);
        }
        times.sort_by(|a, b| a.total_cmp(b));
        let median_ms = times[times.len() / 2];
        rows_out.push(BatchSpeedRow {
            method: "SubRowAlign".to_string(),
            median_ms,
            slots_per_sec: (total_slots as f64) / (median_ms / 1000.0),
            batch_f1: f1,
            time_ratio_vs_subrowalign: 1.0,
        });
        median_ms
    };

    // 1b. SubRowAlign (reusable RowAlignWorkspace)
    {
        let mut ws = RowAlignWorkspace::with_capacity(200, 220);
        let preds: Vec<(MatchPairs, HashSet<u64>)> = dataset
            .iter()
            .map(|row| {
                let res = align_row_with_scratch(
                    black_box(&row.slots),
                    black_box(&row.detections),
                    black_box(&cfg),
                    &mut ws,
                )
                .expect("align_row_with_scratch");
                (
                    res.assignments
                        .iter()
                        .map(|a| (a.detection_id, a.slot_id))
                        .collect(),
                    HashSet::new(),
                )
            })
            .collect();
        let (_, _, f1, _, _, _) = score_method(&dataset, &preds);

        let mut times = Vec::with_capacity(rounds);
        for _ in 0..rounds {
            let t0 = Instant::now();
            let mut total = 0usize;
            for row in &dataset {
                let res = align_row_with_scratch(
                    black_box(&row.slots),
                    black_box(&row.detections),
                    black_box(&cfg),
                    &mut ws,
                )
                .expect("align_row_with_scratch");
                total += res.assignments.len();
            }
            black_box(total);
            times.push(t0.elapsed().as_secs_f64() * 1000.0);
        }
        times.sort_by(|a, b| a.total_cmp(b));
        let median_ms = times[times.len() / 2];
        rows_out.push(BatchSpeedRow {
            method: "SubRowAlign (workspace)".to_string(),
            median_ms,
            slots_per_sec: (total_slots as f64) / (median_ms / 1000.0),
            batch_f1: f1,
            time_ratio_vs_subrowalign: median_ms / subrowalign_ms.max(1e-9),
        });
    }

    // 1c. SubRowAlign (parallel across all available CPU threads via align_rows_parallel)
    {
        let row_refs: Vec<(&[PlantingSlot], &[TrunkDetection])> = dataset
            .iter()
            .map(|row| (row.slots.as_slice(), row.detections.as_slice()))
            .collect();
        let warmup_res = align_rows_parallel(black_box(&row_refs), black_box(&cfg), 0)
            .expect("align_rows_parallel");
        let preds: Vec<(MatchPairs, HashSet<u64>)> = warmup_res
            .iter()
            .map(|res| {
                (
                    res.assignments
                        .iter()
                        .map(|a| (a.detection_id, a.slot_id))
                        .collect(),
                    HashSet::new(),
                )
            })
            .collect();
        let (_, _, f1, _, _, _) = score_method(&dataset, &preds);

        let mut times = Vec::with_capacity(rounds);
        for _ in 0..rounds {
            let t0 = Instant::now();
            let res = align_rows_parallel(black_box(&row_refs), black_box(&cfg), 0)
                .expect("align_rows_parallel");
            let total: usize = res.iter().map(|r| r.assignments.len()).sum();
            black_box(total);
            times.push(t0.elapsed().as_secs_f64() * 1000.0);
        }
        times.sort_by(|a, b| a.total_cmp(b));
        let median_ms = times[times.len() / 2];
        rows_out.push(BatchSpeedRow {
            method: "SubRowAlign (parallel)".to_string(),
            median_ms,
            slots_per_sec: (total_slots as f64) / (median_ms / 1000.0),
            batch_f1: f1,
            time_ratio_vs_subrowalign: median_ms / subrowalign_ms.max(1e-9),
        });
    }

    let mut bench_baseline = |label: &str, f: fn(&[PlantingSlot], &[TrunkDetection], f64) -> MatchPairs| {
        let preds: Vec<(MatchPairs, HashSet<u64>)> = dataset
            .iter()
            .map(|row| {
                (
                    f(black_box(&row.slots), black_box(&row.detections), max_match_m),
                    HashSet::new(),
                )
            })
            .collect();
        let (_, _, f1, _, _, _) = score_method(&dataset, &preds);

        let mut times = Vec::with_capacity(rounds);
        for _ in 0..rounds {
            let t0 = Instant::now();
            let mut total = 0usize;
            for row in &dataset {
                let pairs = f(black_box(&row.slots), black_box(&row.detections), max_match_m);
                total += pairs.len();
            }
            black_box(total);
            times.push(t0.elapsed().as_secs_f64() * 1000.0);
        }
        times.sort_by(|a, b| a.total_cmp(b));
        let median_ms = times[times.len() / 2];
        rows_out.push(BatchSpeedRow {
            method: label.to_string(),
            median_ms,
            slots_per_sec: (total_slots as f64) / (median_ms / 1000.0),
            batch_f1: f1,
            time_ratio_vs_subrowalign: median_ms / subrowalign_ms.max(1e-9),
        });
    };

    bench_baseline("kiddo NN", kiddo_nn_align);
    bench_baseline("kiddo ICP", kiddo_icp_align);
    bench_baseline("nalgebra SVD-ICP", nalgebra_svd_icp_align);
    bench_baseline("pathfinding Hungarian (raw)", hungarian_raw_align);
    bench_baseline("pathfinding Hungarian (shift-comp)", hungarian_shift_comp_align);
    bench_baseline("dtw_rs Standard DTW", dtw_standard_align);

    rows_out
}

fn run_pf_speed_bench(
    num_particles: usize,
    warmup_steps: usize,
    measured_steps: usize,
    init_std: PoseStd,
) -> Vec<PfSpeedRow> {
    // 6-row orchard map (~1,134 slots, matching sub-rowalign bench).
    let mut rng = Rng::new(0xB34C_5345_4554_0001u64 ^ (num_particles as u64));
    let mut map_slots = Vec::with_capacity(1134);
    let mut next_slot_id = 1u64;
    for r in 0..6u32 {
        let (slots, _, _) = generate_row(
            &RowSimConfig {
                row_id: r,
                y_base: (r as f64) * 3.4,
                slots_per_row: 189,
                spacing_m: 0.9,
                curve_amplitude_m: 0.0,
                missing_rate: 0.0,
                forced_gap_len: 0,
                spurious_rate: 0.0,
                gnss_bias_m: 0.0,
                jitter_m: 0.0,
                heading_skew_deg: 0.0,
                replant_count: 0,
                replant_drop_ratio: 0.0,
                slot_id_start: next_slot_id,
                det_id_start: 1,
            },
            &mut rng,
        );
        next_slot_id += slots.len() as u64;
        map_slots.extend(slots);
    }

    let mut pose = Pose2D {
        x_m: 10.0,
        y_m: 1.7,
        theta_rad: 0.0,
    };
    let mut step_inputs = Vec::with_capacity(warmup_steps + measured_steps);
    for _ in 0..(warmup_steps + measured_steps) {
        pose.x_m += 0.4;
        if pose.x_m > 150.0 {
            pose.x_m = 10.0;
        }
        let obs = observe_local_trunks(&map_slots, pose, 5.5, 8, 0.04, 0.008, 0, &mut rng);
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

    let init_pose = Pose2D {
        x_m: 10.0,
        y_m: 1.7,
        theta_rad: 0.0,
    };
    let cfg = SeeTreeConfig::default();

    // 1. SubRowAlign::SeeTreeFilter
    let seetree_ms = {
        let mut pf = SeeTreeFilter::with_config(
            &map_slots,
            init_pose,
            init_std,
            num_particles,
            0x5345_4554_B34C_0001u64,
            cfg,
        )
        .expect("SeeTreeFilter init");
        for (odom, obs) in step_inputs.iter().take(warmup_steps) {
            pf.predict(black_box(*odom));
            black_box(pf.update(black_box(obs)));
        }
        let t0 = Instant::now();
        for (odom, obs) in step_inputs.iter().skip(warmup_steps) {
            pf.predict(black_box(*odom));
            black_box(pf.update(black_box(obs)));
        }
        (t0.elapsed().as_secs_f64() * 1000.0) / (measured_steps as f64)
    };

    // 2. Pos-Only PF (spatial grid, caliper stripped)
    let stripped_steps: Vec<(OdomStep, Vec<LocalTrunkObs>)> = step_inputs
        .iter()
        .map(|(odom, obs)| (*odom, strip_caliper(obs)))
        .collect();
    let pos_only_ms = {
        let mut pf = SeeTreeFilter::with_config(
            &map_slots,
            init_pose,
            init_std,
            num_particles,
            0x5345_4554_B34C_0001u64,
            cfg,
        )
        .expect("SeeTreeFilter init");
        for (odom, obs) in stripped_steps.iter().take(warmup_steps) {
            pf.predict(black_box(*odom));
            black_box(pf.update(black_box(obs)));
        }
        let t0 = Instant::now();
        for (odom, obs) in stripped_steps.iter().skip(warmup_steps) {
            pf.predict(black_box(*odom));
            black_box(pf.update(black_box(obs)));
        }
        (t0.elapsed().as_secs_f64() * 1000.0) / (measured_steps as f64)
    };

    // 3. Naive Brute-Force PF (no spatial grid, no caliper)
    let brute_ms = {
        let mut pf = NaiveBruteForcePf::new(
            &map_slots,
            init_pose,
            init_std,
            num_particles,
            0x5345_4554_B34C_0001u64,
            cfg,
        );
        for (odom, obs) in step_inputs.iter().take(warmup_steps) {
            pf.predict(black_box(*odom));
            black_box(pf.update(black_box(obs)));
        }
        let t0 = Instant::now();
        for (odom, obs) in step_inputs.iter().skip(warmup_steps) {
            pf.predict(black_box(*odom));
            black_box(pf.update(black_box(obs)));
        }
        (t0.elapsed().as_secs_f64() * 1000.0) / (measured_steps as f64)
    };

    vec![
        PfSpeedRow {
            method: "SubRowAlign::SeeTreeFilter".to_string(),
            particles: num_particles,
            trunks: 8,
            steps: measured_steps,
            mean_step_ms: seetree_ms,
            steps_per_sec: 1000.0 / seetree_ms.max(1e-9),
            speedup_vs_brute_force: brute_ms / seetree_ms.max(1e-9),
        },
        PfSpeedRow {
            method: "Pos-Only PF (spatial grid, no caliper)".to_string(),
            particles: num_particles,
            trunks: 8,
            steps: measured_steps,
            mean_step_ms: pos_only_ms,
            steps_per_sec: 1000.0 / pos_only_ms.max(1e-9),
            speedup_vs_brute_force: brute_ms / pos_only_ms.max(1e-9),
        },
        PfSpeedRow {
            method: "Naive Brute-Force PF (no grid, no caliper)".to_string(),
            particles: num_particles,
            trunks: 8,
            steps: measured_steps,
            mean_step_ms: brute_ms,
            steps_per_sec: 1000.0 / brute_ms.max(1e-9),
            speedup_vs_brute_force: 1.0,
        },
    ]
}

fn print_markdown(report: &FullCompareReport) {
    println!("# SubRowAlign Comparative Benchmark Report\n");
    println!(
        "- **Active SIMD backend:** `{}` | **Available CPU threads:** `{}`\n",
        report.simd_backend, report.parallel_threads
    );
    println!(
        "Published reference context (field benchmarks on separate hardware/datasets):\n\
         - **Tree-SLAM (`arxiv:2507.12093`)**: cascade-graph semantic SLAM reports up to 99.0% recall (leafless pear, 0.18 m mean error), 85.4% recall (leafed pear), and 84.6% recall (leafless apple vs 44.6% baseline).\n\
         - **SeeTree (`arxiv:2504.10764`)**: trunk-width particle filter reports 99% convergence (800 field trials) and 99% headland turn tracking (860 trials across 43 row changes), with trunk width reducing convergence distance by 45% and convergence error by 31%.\n"
    );

    for sc in &report.accuracy_scenarios {
        println!("## Accuracy Scenario: `{}`", sc.scenario);
        println!("{} ({} rows, {} slots)\n", sc.description, sc.rows, sc.total_slots);
        println!("| Method | Precision | Recall | F1 | Cascade Shifts | Replants | Runtime (ms) |");
        println!("| --- | ---: | ---: | ---: | ---: | ---: | ---: |");
        for row in &sc.results {
            let replant_str = if row.replants_expected > 0 {
                match row.replants_detected {
                    Some(rd) => format!("{}/{}", rd, row.replants_expected),
                    None => "n/a".to_string(),
                }
            } else {
                "-".to_string()
            };
            println!(
                "| {} | {:.2}% | {:.2}% | {:.2}% | {} | {} | {:.2} |",
                row.method,
                row.precision * 100.0,
                row.recall * 100.0,
                row.f1 * 100.0,
                row.cascade_shifts,
                replant_str,
                row.runtime_ms
            );
        }
        println!();
    }

    println!("## Online Localization Scenario: `seetree_online`");
    println!(
        "100 trials (+/-2.0 m along, +/-0.5 m cross, +/-10 deg heading, 6 m travel, 1 spurious post/frame) + 10 headland U-turns\n"
    );
    println!("| Method | Converged (<0.20 m) | RMSE (m) | U-Turn Retention | Mean Step (ms) |");
    println!("| --- | ---: | ---: | ---: | ---: |");
    for row in &report.seetree_online {
        println!(
            "| {} | {}/{} ({:.1}%) | {:.3} | {}/{} ({:.1}%) | {:.4} |",
            row.method,
            row.converged,
            row.trials,
            row.convergence_rate * 100.0,
            row.final_rmse_m,
            row.uturn_retained,
            row.uturn_trials,
            row.uturn_rate * 100.0,
            row.mean_step_ms
        );
    }
    println!();

    println!(
        "## Speed Benchmark: Full-Orchard 18,892-Slot Batch Registration (100 rows, {} rounds median)",
        report.rounds
    );
    println!("| Method | Median (ms) | Throughput (slots/s) | Batch F1 | Ratio vs SubRowAlign |");
    println!("| --- | ---: | ---: | ---: | ---: |");
    for row in &report.batch_speed_18892 {
        println!(
            "| {} | {:.2} | {:.0} | {:.2}% | {:.2}x |",
            row.method,
            row.median_ms,
            row.slots_per_sec,
            row.batch_f1 * 100.0,
            row.time_ratio_vs_subrowalign
        );
    }
    println!();

    println!("## Speed Benchmark: Online Particle Filter Latency (512 particles x 8 trunks, 1,134-slot map, 200 steps)");
    println!("| Method | Mean Step (ms/step) | Rate (steps/s) | Speedup vs Brute-Force |");
    println!("| --- | ---: | ---: | ---: |");
    for row in &report.pf_speed_512x8 {
        println!(
            "| {} | {:.4} | {:.0} | {:.2}x |",
            row.method, row.mean_step_ms, row.steps_per_sec, row.speedup_vs_brute_force
        );
    }
    println!();

    println!("## Speed Benchmark: `seetree_global_4096p` Kidnapped-Robot / Wide-Prior PF Latency (4,096 particles x 8 trunks, 1,134-slot map, 50 steps)");
    println!("| Method | Mean Step (ms/step) | Rate (steps/s) | Speedup vs Brute-Force |");
    println!("| --- | ---: | ---: | ---: |");
    for row in &report.seetree_global_4096p {
        println!(
            "| {} | {:.4} | {:.0} | {:.2}x |",
            row.method, row.mean_step_ms, row.steps_per_sec, row.speedup_vs_brute_force
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn smoke_all_batch_and_pf_baselines_on_small_row() {
        let mut rng = Rng::new(0x500E_1234u64);
        let (slots, dets, gt) = generate_row(
            &RowSimConfig {
                row_id: 0,
                y_base: 0.0,
                slots_per_row: 40,
                spacing_m: 0.9,
                curve_amplitude_m: 0.0,
                missing_rate: 0.0,
                forced_gap_len: 0,
                spurious_rate: 0.0,
                gnss_bias_m: 0.25,
                jitter_m: 0.04,
                heading_skew_deg: 0.0,
                replant_count: 2,
                replant_drop_ratio: 0.50,
                slot_id_start: 1,
                det_id_start: 1,
            },
            &mut rng,
        );
        let row = vec![BatchDatasetRow {
            slots: slots.clone(),
            detections: dets.clone(),
            gt,
        }];
        let report = run_batch_scenario("smoke_clean", "small clean row", row);
        assert_eq!(report.results.len(), 8);
        for r in &report.results {
            assert!(
                r.f1 > 0.95,
                "fair baseline {} should score >95% F1 on clean small-bias row, got {:.2}%",
                r.method,
                r.f1 * 100.0
            );
        }
        assert_eq!(report.results[0].replants_detected, Some(2));
        assert_eq!(report.results[1].method, "SubRowAlign (geom-only, matched gate)");
        assert_eq!(report.results[1].replants_detected, None);
        assert_eq!(report.results[2].replants_detected, None);

        // Smoke-test all 3 PF variants on a 5-step run.
        let pose = Pose2D {
            x_m: 5.0,
            y_m: 0.8,
            theta_rad: 0.0,
        };
        let std = PoseStd {
            x_m: 0.3,
            y_m: 0.2,
            theta_rad: 0.05,
        };
        let cfg = SeeTreeConfig::default();
        let mut st = SeeTreeFilter::with_config(&slots, pose, std, 64, 7, cfg).expect("st");
        let mut bf = NaiveBruteForcePf::new(&slots, pose, std, 64, 7, cfg);
        for step in 0..5 {
            let p_true = Pose2D {
                x_m: 5.0 + (step as f64) * 0.4,
                y_m: 0.8,
                theta_rad: 0.0,
            };
            let odom = OdomStep {
                ds_m: 0.4,
                dtheta_rad: 0.0,
                dlat_m: 0.0,
                in_headland: false,
            };
            let obs = observe_local_trunks(&slots, p_true, 4.5, 6, 0.03, 0.006, 1, &mut rng);
            st.predict(odom);
            bf.predict(odom);
            let e1 = st.update(&obs);
            let e2 = bf.update(&obs);
            assert!(e1.pose.x_m.is_finite() && e2.pose.x_m.is_finite());
        }
    }

    #[test]
    fn smoke_torture_curved_5gap_subrowalign() {
        let mut rng = Rng::new(0x7087_08E5_0001u64);
        let (slots, dets, gt) = generate_row(
            &RowSimConfig {
                row_id: 0,
                y_base: 0.0,
                slots_per_row: 120,
                spacing_m: 0.9,
                curve_amplitude_m: 2.0,
                missing_rate: 0.20,
                forced_gap_len: 5,
                spurious_rate: 0.18,
                gnss_bias_m: 2.8,
                jitter_m: 0.15,
                heading_skew_deg: 3.0,
                replant_count: 0,
                replant_drop_ratio: 0.0,
                slot_id_start: 1,
                det_id_start: 1,
            },
            &mut rng,
        );
        let cfg = AlignConfig {
            nominal_spacing_m: 0.9,
            ..AlignConfig::default()
        };
        let res = align_row(&slots, &dets, &cfg).expect("torture align_row");
        let pairs: MatchPairs = res
            .assignments
            .iter()
            .map(|a| (a.detection_id, a.slot_id))
            .collect();
        let row = vec![BatchDatasetRow {
            slots,
            detections: dets,
            gt,
        }];
        let (p, r, f1, cs, _, _) = score_method(&row, &[(pairs, HashSet::new())]);
        assert!(
            p >= 0.95 && r >= 0.95 && cs == 0,
            "SubRowAlign torture smoke: p={:.2}% r={:.2}% f1={:.2}% cascade_shifts={}",
            p * 100.0,
            r * 100.0,
            f1 * 100.0,
            cs
        );
    }
}
