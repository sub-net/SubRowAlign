//! End-to-end synthetic accuracy verification suite (`sub-rowalign verify`).

use std::collections::{HashMap, HashSet};

use serde::Serialize;
use sub_rowalign_core::{
    align_row, AlignConfig, AlignError, MatchStatus, OdomStep, PlantingSlot, Pose2D, PoseStd,
    SeeTreeConfig, SeeTreeFilter, TrunkDetection,
};

use crate::sim::{generate_row, observe_local_trunks, Rng, RowSimConfig};

#[derive(Debug, Serialize)]
pub struct VerifyReport {
    pub orientation_and_determinism_ok: bool,
    pub gap_stress_precision: f64,
    pub gap_stress_recall: f64,
    pub gap_stress_cascade_shifts: usize,
    pub gap_stress_ok: bool,
    pub replant_detected: usize,
    pub replant_expected: usize,
    pub replant_ok: bool,
    pub seetree_trials: usize,
    pub seetree_converged: usize,
    pub seetree_convergence_rate: f64,
    pub seetree_uturn_trials: usize,
    pub seetree_uturn_retained: usize,
    pub seetree_uturn_retention_rate: f64,
    pub seetree_ok: bool,
    pub all_passed: bool,
}

struct SeeTreeVerifyMetrics {
    trials: usize,
    converged: usize,
    conv_rate: f64,
    uturn_trials: usize,
    uturn_retained: usize,
    uturn_rate: f64,
    ok: bool,
}

/// Run all end-to-end synthetic accuracy gates.
pub fn run_verify() -> Result<VerifyReport, String> {
    let orientation_ok = check_orientation_and_determinism()?;
    let (precision, recall, cascade_shifts, gap_ok) = check_gap_stress()?;
    let (replant_detected, replant_expected, replant_ok) = check_replant_detection()?;
    let st = check_seetree_convergence()?;

    let all_passed = orientation_ok && gap_ok && replant_ok && st.ok;

    Ok(VerifyReport {
        orientation_and_determinism_ok: orientation_ok,
        gap_stress_precision: precision,
        gap_stress_recall: recall,
        gap_stress_cascade_shifts: cascade_shifts,
        gap_stress_ok: gap_ok,
        replant_detected,
        replant_expected,
        replant_ok,
        seetree_trials: st.trials,
        seetree_converged: st.converged,
        seetree_convergence_rate: st.conv_rate,
        seetree_uturn_trials: st.uturn_trials,
        seetree_uturn_retained: st.uturn_retained,
        seetree_uturn_retention_rate: st.uturn_rate,
        seetree_ok: st.ok,
        all_passed,
    })
}

fn check_orientation_and_determinism() -> Result<bool, String> {
    // 6-slot straight row heading +East (0, 0) -> (5, 0) with 1.0 m spacing.
    // 3 asymmetric landmarks:
    //   det 100 near slot 0 (s=0.0, n=0.0)
    //   det 101 left of row (+y) near slot 2 (s=2.0, n=+0.15)
    //   det 102 right of row (-y) near slot 4 (s=4.0, n=-0.18), across missing slot 3
    let slots: Vec<PlantingSlot> = (0..6)
        .map(|i| PlantingSlot {
            slot_id: (i + 1) as u64,
            row_id: 0,
            slot_index: i as u32,
            x_m: i as f64,
            y_m: 0.0,
            prior_caliper_m: 0.10,
            flags: 0,
        })
        .collect();
    let dets = vec![
        TrunkDetection {
            detection_id: 100,
            x_m: 0.02,
            y_m: 0.0,
            caliper_m: 0.10,
            confidence: 0.99,
        },
        TrunkDetection {
            detection_id: 101,
            x_m: 2.01,
            y_m: 0.15,
            caliper_m: 0.10,
            confidence: 0.99,
        },
        TrunkDetection {
            detection_id: 102,
            x_m: 3.98,
            y_m: -0.18,
            caliper_m: 0.10,
            confidence: 0.99,
        },
    ];

    let cfg = AlignConfig::default();
    let r1 = align_row(&slots, &dets, &cfg).map_err(|e| format!("orientation align failed: {e}"))?;
    let r2 = align_row(&slots, &dets, &cfg).map_err(|e| format!("determinism align failed: {e}"))?;
    if r1 != r2 {
        return Ok(false);
    }

    let by_det: HashMap<u64, _> = r1.assignments.iter().map(|a| (a.detection_id, a)).collect();
    let (Some(a0), Some(a1), Some(a2)) = (by_det.get(&100), by_det.get(&101), by_det.get(&102)) else {
        return Ok(false);
    };

    let slots_ok = a0.slot_id == 1 && a1.slot_id == 3 && a2.slot_id == 5;
    let along_ok = a0.along_track_m < a1.along_track_m && a1.along_track_m < a2.along_track_m;
    let cross_ok = a1.cross_track_m > 0.05 && a2.cross_track_m < -0.05;

    // NaN/Inf rejection check.
    let bad_det = vec![TrunkDetection {
        detection_id: 999,
        x_m: f64::NAN,
        y_m: 0.0,
        caliper_m: 0.10,
        confidence: 0.9,
    }];
    let nan_rejected = matches!(align_row(&slots, &bad_det, &cfg), Err(AlignError::NonFiniteInput));

    Ok(slots_ok && along_ok && cross_ok && nan_rejected)
}

fn check_gap_stress() -> Result<(f64, f64, usize, bool), String> {
    let mut rng = Rng::new(0x2026_0900_CAFE_BABEu64);
    let mut total_tp = 0usize;
    let mut total_fp = 0usize;
    let mut total_fn = 0usize;
    let mut cascade_shifts = 0usize;

    let biases = [1.8, -1.8, 1.4, -1.5, 1.8];
    let skews = [2.0, -2.0, 1.5, -1.8, 2.0];

    for row_idx in 0..5u32 {
        let (slots, detections, gt) = generate_row(
            &RowSimConfig {
                row_id: row_idx,
                y_base: (row_idx as f64) * 3.4,
                slots_per_row: 200,
                spacing_m: 0.9,
                missing_rate: 0.15,
                force_three_tree_gaps: true,
                spurious_rate: 0.10,
                gnss_bias_m: biases[row_idx as usize],
                jitter_m: 0.12,
                heading_skew_deg: skews[row_idx as usize],
                replant_count: 0,
                replant_drop_ratio: 0.0,
                slot_id_start: u64::from(row_idx) * 1000 + 1,
                det_id_start: u64::from(row_idx) * 1000 + 1,
            },
            &mut rng,
        );

        let cfg = AlignConfig {
            nominal_spacing_m: 0.9,
            seed: 0x1000 + u64::from(row_idx),
            ..AlignConfig::default()
        };
        let res = align_row(&slots, &detections, &cfg)
            .map_err(|e| format!("gap stress row {row_idx} failed: {e}"))?;

        let gt_map: HashMap<u64, u64> = gt
            .pairs
            .iter()
            .map(|p| (p.detection_id, p.slot_id))
            .collect();
        let pred_map: HashMap<u64, u64> = res
            .assignments
            .iter()
            .map(|a| (a.detection_id, a.slot_id))
            .collect();
        let pred_by_slot: HashMap<u64, u64> = res
            .assignments
            .iter()
            .map(|a| (a.slot_id, a.detection_id))
            .collect();

        for (&det_id, &slot_id) in &pred_map {
            if gt_map.get(&det_id) == Some(&slot_id) {
                total_tp += 1;
            } else {
                total_fp += 1;
            }
        }
        for (&det_id, &slot_id) in &gt_map {
            if pred_map.get(&det_id) != Some(&slot_id) {
                total_fn += 1;
            }
        }

        // Check zero off-by-one cascade shifts immediately after 3-tree gaps.
        let gt_by_slot: HashMap<u64, u64> = gt
            .pairs
            .iter()
            .map(|p| (p.slot_id, p.detection_id))
            .collect();
        for &after_slot in &gt.three_gap_after_slot_ids {
            if let Some(&expected_det) = gt_by_slot.get(&after_slot) {
                if pred_by_slot.get(&after_slot) != Some(&expected_det) {
                    cascade_shifts += 1;
                }
            }
        }
    }

    let precision = if total_tp + total_fp > 0 {
        (total_tp as f64) / ((total_tp + total_fp) as f64)
    } else {
        0.0
    };
    let recall = if total_tp + total_fn > 0 {
        (total_tp as f64) / ((total_tp + total_fn) as f64)
    } else {
        0.0
    };
    let ok = precision >= 0.985 && recall >= 0.980 && cascade_shifts == 0;
    Ok((precision, recall, cascade_shifts, ok))
}

fn check_replant_detection() -> Result<(usize, usize, bool), String> {
    let mut rng = Rng::new(0x5245_504C_414E_5401u64);
    let (slots, detections, gt) = generate_row(
        &RowSimConfig {
            row_id: 0,
            y_base: 0.0,
            slots_per_row: 120,
            spacing_m: 0.9,
            missing_rate: 0.10,
            force_three_tree_gaps: true,
            spurious_rate: 0.08,
            gnss_bias_m: 1.2,
            jitter_m: 0.08,
            heading_skew_deg: 1.5,
            replant_count: 5,
            replant_drop_ratio: 0.50,
            slot_id_start: 1,
            det_id_start: 1,
        },
        &mut rng,
    );

    let cfg = AlignConfig {
        nominal_spacing_m: 0.9,
        ..AlignConfig::default()
    };
    let res = align_row(&slots, &detections, &cfg)
        .map_err(|e| format!("replant align failed: {e}"))?;

    let expected_set: HashSet<u64> = gt.replant_slot_ids.iter().copied().collect();
    let mut detected_exact = 0usize;
    for a in &res.assignments {
        if expected_set.contains(&a.slot_id) && a.status == MatchStatus::SuspectedReplant {
            detected_exact += 1;
        }
    }

    let expected_count = expected_set.len();
    let ok = expected_count == 5 && detected_exact == 5;
    Ok((detected_exact, expected_count, ok))
}

fn check_seetree_convergence() -> Result<SeeTreeVerifyMetrics, String> {
    // Build a 6-row synthetic orchard (6 rows x 60 trees, 0.9 m in-row, 3.4 m inter-row)
    // with distinct trunk calipers so SeeTree's position + width likelihood disambiguates tightly.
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

    let trials = 100usize;
    let mut converged = 0usize;
    let mut trial_rng = Rng::new(0x7777_8888_9999_AAAAu64);

    for t in 0..trials {
        let target_row = (t as u32) % (rows - 1);
        let y_alley = (target_row as f64) * row_spacing_m + 0.5 * row_spacing_m;
        let mut true_pose = Pose2D {
            x_m: 6.0 + trial_rng.range_f64(0.0, 20.0),
            y_m: y_alley,
            theta_rad: 0.0,
        };

        let err_x = trial_rng.range_f64(-2.0, 2.0);
        let err_y = trial_rng.range_f64(-0.5, 0.5);
        let err_theta = trial_rng.range_f64(-10.0_f64.to_radians(), 10.0_f64.to_radians());

        let init_pose = Pose2D {
            x_m: true_pose.x_m + err_x,
            y_m: true_pose.y_m + err_y,
            theta_rad: true_pose.theta_rad + err_theta,
        };
        let init_std = PoseStd {
            x_m: 1.5,
            y_m: 0.45,
            theta_rad: 10.0_f64.to_radians(),
        };

        let mut pf = SeeTreeFilter::with_config(
            &slots,
            init_pose,
            init_std,
            512,
            0xBEEF_0000 + t as u64,
            SeeTreeConfig::default(),
        )
        .map_err(|e| format!("SeeTree init trial {t} failed: {e}"))?;

        // Travel 6.0 m in 15 steps of 0.4 m.
        let mut last_est = pf.estimate();
        for _ in 0..15 {
            let ds = 0.4;
            true_pose.x_m += ds;
            pf.predict(OdomStep {
                ds_m: ds + trial_rng.gaussian_clamped(0.015, 0.04),
                dtheta_rad: trial_rng.gaussian_clamped(0.004, 0.015),
                dlat_m: trial_rng.gaussian_clamped(0.005, 0.015),
                in_headland: false,
            });
            let obs = observe_local_trunks(&slots, true_pose, 4.5, 8, 0.04, 0.008, &mut trial_rng);
            last_est = pf.update(&obs);
        }

        let err_m = ((last_est.pose.x_m - true_pose.x_m).powi(2)
            + (last_est.pose.y_m - true_pose.y_m).powi(2))
        .sqrt();
        if err_m < 0.20 {
            converged += 1;
        }
    }

    // 10 simulated headland U-turns across parallel rows (each trial checks row retention after U-turn).
    let uturn_trials = 10usize;
    let mut uturn_retained = 0usize;
    for u in 0..uturn_trials {
        let start_row = (u as u32) % (rows - 2);
        let next_row = start_row + 1;
        let y_start = (start_row as f64) * row_spacing_m + 0.35 * row_spacing_m;
        let mut true_pose = Pose2D {
            x_m: ((slots_per_row - 10) as f64) * spacing_m,
            y_m: y_start,
            theta_rad: 0.0,
        };

        let mut pf = SeeTreeFilter::with_config(
            &slots,
            Pose2D {
                x_m: true_pose.x_m + trial_rng.range_f64(-0.5, 0.5),
                y_m: true_pose.y_m + trial_rng.range_f64(-0.15, 0.15),
                theta_rad: trial_rng.range_f64(-0.05, 0.05),
            },
            PoseStd {
                x_m: 0.6,
                y_m: 0.25,
                theta_rad: 0.08,
            },
            512,
            0xCAFE_0000 + u as u64,
            SeeTreeConfig::default(),
        )
        .map_err(|e| format!("SeeTree U-turn trial {u} failed: {e}"))?;

        // Drive to end of start_row.
        for _ in 0..16 {
            let ds = 0.45;
            true_pose.x_m += ds;
            pf.predict(OdomStep {
                ds_m: ds + trial_rng.gaussian_clamped(0.01, 0.03),
                dtheta_rad: trial_rng.gaussian_clamped(0.003, 0.01),
                dlat_m: 0.0,
                in_headland: false,
            });
            let obs = observe_local_trunks(&slots, true_pose, 4.5, 8, 0.04, 0.008, &mut trial_rng);
            let _ = pf.update(&obs);
        }

        // Exit into headland.
        for _ in 0..4 {
            let ds = 0.5;
            true_pose.x_m += ds;
            pf.predict(OdomStep {
                ds_m: ds + trial_rng.gaussian_clamped(0.02, 0.05),
                dtheta_rad: trial_rng.gaussian_clamped(0.005, 0.015),
                dlat_m: 0.0,
                in_headland: true,
            });
            let _ = pf.update(&[]);
        }

        // Semicircular U-turn from y_start to y_start + row_spacing_m.
        let turn_steps = 16usize;
        let radius = 0.5 * row_spacing_m;
        let dtheta = core::f64::consts::PI / (turn_steps as f64);
        let arc_ds = radius * dtheta;
        for _ in 0..turn_steps {
            let mid = true_pose.theta_rad + 0.5 * dtheta;
            true_pose.x_m += arc_ds * mid.cos();
            true_pose.y_m += arc_ds * mid.sin();
            true_pose.theta_rad += dtheta;
            pf.predict(OdomStep {
                ds_m: arc_ds + trial_rng.gaussian_clamped(0.02, 0.05),
                dtheta_rad: dtheta + trial_rng.gaussian_clamped(0.005, 0.015),
                dlat_m: 0.0,
                in_headland: true,
            });
            let _ = pf.update(&[]);
        }

        // Re-enter next_row heading -x.
        let mut last_est = pf.estimate();
        for step in 0..16 {
            let ds = 0.45;
            true_pose.x_m += ds * true_pose.theta_rad.cos();
            true_pose.y_m += ds * true_pose.theta_rad.sin();
            let in_headland = step < 3;
            pf.predict(OdomStep {
                ds_m: ds + trial_rng.gaussian_clamped(0.015, 0.04),
                dtheta_rad: trial_rng.gaussian_clamped(0.003, 0.012),
                dlat_m: 0.0,
                in_headland,
            });
            let obs = if in_headland {
                Vec::new()
            } else {
                observe_local_trunks(&slots, true_pose, 4.5, 8, 0.04, 0.008, &mut trial_rng)
            };
            last_est = pf.update(&obs);
        }

        let est_err_y = (last_est.pose.y_m - true_pose.y_m).abs();
        let row_ok = est_err_y < 0.45 * row_spacing_m
            && (last_est.matched_row_id == Some(next_row)
                || last_est.matched_row_id == Some(next_row + 1));
        if row_ok {
            uturn_retained += 1;
        }
    }

    let conv_rate = (converged as f64) / (trials as f64);
    let uturn_rate = (uturn_retained as f64) / (uturn_trials as f64);
    let seetree_ok = conv_rate >= 0.98 && uturn_rate >= 0.98;
    Ok(SeeTreeVerifyMetrics {
        trials,
        converged,
        conv_rate,
        uturn_trials,
        uturn_retained,
        uturn_rate,
        ok: seetree_ok,
    })
}
