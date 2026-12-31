//! Integration and stress tests for `SeeTreeFilter` (`arxiv:2504.10764`).

use core::f64::consts::{PI, TAU};
use sub_rowalign_core::{
    AlignError, LocalTrunkObs, OdomStep, PlantingSlot, Pose2D, PoseStd, SeeTreeConfig,
    SeeTreeFilter, FLAG_EXPECTED_EMPTY,
};

struct TestRng {
    state: u64,
    spare: Option<f64>,
}

impl TestRng {
    fn new(seed: u64) -> Self {
        Self {
            state: seed,
            spare: None,
        }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    fn uniform(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.next_f64()
    }

    fn normal(&mut self) -> f64 {
        if let Some(z) = self.spare.take() {
            return z;
        }
        let u1 = self.next_f64().max(1e-15);
        let u2 = self.next_f64();
        let r = (-2.0 * u1.ln()).sqrt();
        let phi = TAU * u2;
        self.spare = Some(r * phi.sin());
        r * phi.cos()
    }
}

fn wrap_angle(mut a: f64) -> f64 {
    while a > PI {
        a -= TAU;
    }
    while a <= -PI {
        a += TAU;
    }
    a
}

/// Builds a synthetic multi-row orchard catalog in local right-handed ENU metres.
///
/// Each row runs along +East (`x`), separated by `row_spacing_m` along +North (`y`),
/// with distinct trunk calipers (0.04 m..0.14 m) and slight natural planting jitter.
fn build_synthetic_orchard(
    num_rows: u32,
    trees_per_row: u32,
    tree_spacing_m: f64,
    row_spacing_m: f64,
    seed: u64,
) -> Vec<PlantingSlot> {
    let mut rng = TestRng::new(seed);
    let mut slots = Vec::with_capacity((num_rows * trees_per_row) as usize);
    let mut slot_id = 1u64;

    for row_id in 0..num_rows {
        let row_y = (row_id as f64) * row_spacing_m;
        for idx in 0..trees_per_row {
            let x_m = (idx as f64) * tree_spacing_m + rng.normal() * 0.03;
            let y_m = row_y + rng.normal() * 0.025;
            let prior_caliper_m = rng.uniform(0.04, 0.14) as f32;
            slots.push(PlantingSlot {
                slot_id,
                row_id,
                slot_index: idx,
                x_m,
                y_m,
                prior_caliper_m,
                flags: 0,
            });
            slot_id += 1;
        }
    }
    slots
}

struct SensorSpec {
    max_forward_m: f64,
    max_lateral_m: f64,
    pos_noise_m: f64,
    caliper_noise_m: f64,
    spurious_posts: usize,
}

/// Simulates robot-frame (`+x` forward, `+y` left) trunk detections visible inside a sensor window.
fn observe_trunks(
    slots: &[PlantingSlot],
    true_pose: Pose2D,
    sensor: SensorSpec,
    rng: &mut TestRng,
) -> Vec<LocalTrunkObs> {
    let c = true_pose.theta_rad.cos();
    let s = true_pose.theta_rad.sin();
    let mut obs = Vec::new();

    for slot in slots {
        if slot.is_expected_empty() {
            continue;
        }
        let dx = slot.x_m - true_pose.x_m;
        let dy = slot.y_m - true_pose.y_m;
        // World ENU -> robot frame (+x forward, +y left).
        let lx = c * dx + s * dy;
        let ly = -s * dx + c * dy;

        if lx >= -0.5 && lx <= sensor.max_forward_m && ly.abs() <= sensor.max_lateral_m {
            let cal =
                (slot.prior_caliper_m as f64 + rng.normal() * sensor.caliper_noise_m).max(0.015);
            obs.push(LocalTrunkObs {
                x_m: lx + rng.normal() * sensor.pos_noise_m,
                y_m: ly + rng.normal() * sensor.pos_noise_m,
                caliper_m: cal as f32,
                confidence: 0.95,
            });
        }
    }

    for _ in 0..sensor.spurious_posts {
        obs.push(LocalTrunkObs {
            x_m: rng.uniform(0.2, sensor.max_forward_m),
            y_m: rng.uniform(-sensor.max_lateral_m, sensor.max_lateral_m),
            caliper_m: rng.uniform(0.03, 0.08) as f32,
            confidence: 0.7,
        });
    }

    obs
}

fn step_true_pose(pose: Pose2D, ds_m: f64, dlat_m: f64, dtheta_rad: f64) -> Pose2D {
    let theta_mid = pose.theta_rad + 0.5 * dtheta_rad;
    let c = theta_mid.cos();
    let s = theta_mid.sin();
    Pose2D {
        x_m: pose.x_m + c * ds_m - s * dlat_m,
        y_m: pose.y_m + s * ds_m + c * dlat_m,
        theta_rad: wrap_angle(pose.theta_rad + dtheta_rad),
    }
}

#[test]
fn seetree_100_trials_convergence_within_6m() {
    let tree_spacing_m = 1.0;
    let row_spacing_m = 3.2;
    let slots = build_synthetic_orchard(5, 40, tree_spacing_m, row_spacing_m, 0xA11C_E5EE);

    let total_trials = 100usize;
    let mut converged = 0usize;
    let mut rmse_sum = 0.0;

    for trial in 0..total_trials {
        let mut rng = TestRng::new(0x00C0_FFEE_0000 + trial as u64);

        // True robot starts inside Row 2 alley (observing Row 2 trunks on its right/left).
        let target_row_id = 2u32;
        let row_y = (target_row_id as f64) * row_spacing_m;
        let mut true_pose = Pose2D {
            x_m: 10.0,
            y_m: row_y + 1.1,
            theta_rad: 0.0,
        };

        // Initial pose error across +/-2.0 m along-track, +/-0.5 m cross-track, +/-10 deg heading.
        let err_x = rng.uniform(-2.0, 2.0);
        let err_y = rng.uniform(-0.5, 0.5);
        let err_theta = rng.uniform(-10.0_f64.to_radians(), 10.0_f64.to_radians());
        let init_pose = Pose2D {
            x_m: true_pose.x_m + err_x,
            y_m: true_pose.y_m + err_y,
            theta_rad: wrap_angle(true_pose.theta_rad + err_theta),
        };
        let init_std = PoseStd {
            x_m: 1.25,
            y_m: 0.35,
            theta_rad: 0.12,
        };

        let mut filter =
            SeeTreeFilter::new(&slots, init_pose, init_std, 512, 0x517E_0000 + trial as u64)
                .expect("valid filter");

        // Travel 6.0 m in 20 steps of 0.30 m.
        let step_ds = 0.30;
        let num_steps = 20usize;
        let mut final_est = filter.estimate();

        for _ in 0..num_steps {
            true_pose = step_true_pose(true_pose, step_ds, 0.0, 0.0);
            let odom = OdomStep {
                ds_m: step_ds + rng.normal() * 0.015,
                dtheta_rad: rng.normal() * 0.005,
                dlat_m: rng.normal() * 0.008,
                in_headland: false,
            };
            filter.predict(odom);

            // Observe trunks along Row 2 (right side of robot, ~1.1 m away) within 5.5 m ahead.
            let obs = observe_trunks(
                &slots,
                true_pose,
                SensorSpec {
                    max_forward_m: 5.5,
                    max_lateral_m: 1.5,
                    pos_noise_m: 0.03,
                    caliper_noise_m: 0.008,
                    spurious_posts: 0,
                },
                &mut rng,
            );
            final_est = filter.update(&obs);
        }

        let pos_err = ((final_est.pose.x_m - true_pose.x_m).powi(2)
            + (final_est.pose.y_m - true_pose.y_m).powi(2))
        .sqrt();
        rmse_sum += pos_err;
        if pos_err < 0.20 && final_est.matched_row_id == Some(target_row_id) {
            converged += 1;
        }
    }

    let rate = (converged as f64) / (total_trials as f64);
    let mean_err = rmse_sum / (total_trials as f64);
    eprintln!("SeeTree 100-trial convergence: {converged}/{total_trials} ({:.1}%), mean pos err = {mean_err:.4} m", rate * 100.0);
    assert!(
        converged >= 98,
        "SeeTree convergence rate {converged}/{total_trials} ({:.1}%) is below 98% gate",
        rate * 100.0
    );
}

#[test]
fn seetree_headland_uturn_row_retention() {
    let tree_spacing_m = 1.0;
    let row_spacing_m = 3.2;
    let num_rows = 12u32;
    let trees_per_row = 20u32;
    let slots = build_synthetic_orchard(
        num_rows,
        trees_per_row,
        tree_spacing_m,
        row_spacing_m,
        0xBEEF_1234,
    );

    let trials = 10usize;
    let uturns_per_trial = 10usize;
    let total_turns = trials * uturns_per_trial;
    let mut retained_turns = 0usize;

    for trial in 0..trials {
        let mut rng = TestRng::new(0x7000_0000 + trial as u64);
        // Start locked inside Row 0, heading +East (+x).
        let mut true_pose = Pose2D {
            x_m: 12.0,
            y_m: 0.0,
            theta_rad: 0.0,
        };
        let mut filter = SeeTreeFilter::new(
            &slots,
            true_pose,
            PoseStd {
                x_m: 0.15,
                y_m: 0.10,
                theta_rad: 0.03,
            },
            512,
            0x9000_0000 + trial as u64,
        )
        .expect("valid filter");

        // Drive to end of Row 0 first.
        for _ in 0..24 {
            true_pose = step_true_pose(true_pose, 0.30, 0.0, 0.0);
            filter.predict(OdomStep {
                ds_m: 0.30 + rng.normal() * 0.01,
                dtheta_rad: rng.normal() * 0.004,
                dlat_m: rng.normal() * 0.005,
                in_headland: false,
            });
            let obs = observe_trunks(
                &slots,
                true_pose,
                SensorSpec {
                    max_forward_m: 5.0,
                    max_lateral_m: 1.4,
                    pos_noise_m: 0.03,
                    caliper_noise_m: 0.008,
                    spurious_posts: 0,
                },
                &mut rng,
            );
            filter.update(&obs);
        }

        // Perform 10 consecutive headland U-turns: Row 0 -> Row 1 -> ... -> Row 10.
        for turn_idx in 0..uturns_per_trial {
            let next_row_id = (turn_idx + 1) as u32;
            let turn_sign = if turn_idx % 2 == 0 { 1.0 } else { -1.0 };

            // Exit slightly past the row end into the headland.
            for _ in 0..4 {
                true_pose = step_true_pose(true_pose, 0.35, 0.0, 0.0);
                filter.predict(OdomStep {
                    ds_m: 0.35 + rng.normal() * 0.015,
                    dtheta_rad: rng.normal() * 0.005,
                    dlat_m: rng.normal() * 0.008,
                    in_headland: true,
                });
                let est = filter.update(&[]);
                assert!(est.in_headland);
            }

            // Execute 180-degree semicircle U-turn with radius R = row_spacing_m / 2.
            let arc_steps = 18usize;
            let radius = 0.5 * row_spacing_m;
            let ds_arc = (PI * radius) / (arc_steps as f64);
            let dtheta_arc = (turn_sign * PI) / (arc_steps as f64);
            let heading_bias = rng.uniform(-0.0025, 0.0025);

            for _ in 0..arc_steps {
                true_pose = step_true_pose(true_pose, ds_arc, 0.0, dtheta_arc);
                filter.predict(OdomStep {
                    ds_m: ds_arc + rng.normal() * 0.015,
                    dtheta_rad: dtheta_arc + heading_bias + rng.normal() * 0.006,
                    dlat_m: rng.normal() * 0.008,
                    in_headland: true,
                });
                filter.update(&[]);
            }

            // Re-enter the next row and drive while seeing the first 2-4+ trunks.
            // Filter stays in_headland until update() re-locks on the entry trunks!
            let mut est = filter.estimate();
            for step in 0..18 {
                true_pose = step_true_pose(true_pose, 0.35, 0.0, 0.0);
                filter.predict(OdomStep {
                    ds_m: 0.35 + rng.normal() * 0.012,
                    dtheta_rad: rng.normal() * 0.005,
                    dlat_m: rng.normal() * 0.006,
                    in_headland: step < 4,
                });
                let obs = observe_trunks(
                    &slots,
                    true_pose,
                    SensorSpec {
                        max_forward_m: 4.5,
                        max_lateral_m: 1.4,
                        pos_noise_m: 0.03,
                        caliper_noise_m: 0.008,
                        spurious_posts: 0,
                    },
                    &mut rng,
                );
                est = filter.update(&obs);
            }

            if est.matched_row_id == Some(next_row_id) && !est.in_headland {
                retained_turns += 1;
            }

            // Drive the rest of the row to reach the far headland for the next U-turn.
            let target_x = if next_row_id % 2 == 1 {
                0.0
            } else {
                (trees_per_row - 1) as f64
            };
            while (true_pose.x_m - target_x).abs() > 0.4 {
                true_pose = step_true_pose(true_pose, 0.40, 0.0, 0.0);
                filter.predict(OdomStep {
                    ds_m: 0.40 + rng.normal() * 0.012,
                    dtheta_rad: rng.normal() * 0.004,
                    dlat_m: rng.normal() * 0.006,
                    in_headland: false,
                });
                let obs = observe_trunks(
                    &slots,
                    true_pose,
                    SensorSpec {
                        max_forward_m: 5.0,
                        max_lateral_m: 1.4,
                        pos_noise_m: 0.03,
                        caliper_noise_m: 0.008,
                        spurious_posts: 0,
                    },
                    &mut rng,
                );
                filter.update(&obs);
            }
        }
    }

    let rate = (retained_turns as f64) / (total_turns as f64);
    eprintln!(
        "SeeTree headland U-turn row retention: {retained_turns}/{total_turns} ({:.1}%)",
        rate * 100.0
    );
    assert!(
        retained_turns >= (total_turns * 98) / 100,
        "Headland U-turn row retention {retained_turns}/{total_turns} ({:.1}%) is below 98% gate",
        rate * 100.0
    );
}

#[test]
fn seetree_determinism_identical_trajectory() {
    let slots = build_synthetic_orchard(3, 25, 1.0, 3.0, 0xDE7E_1234);
    let init_pose = Pose2D {
        x_m: 4.5,
        y_m: 3.1,
        theta_rad: 0.05,
    };
    let init_std = PoseStd::default();

    let run = || {
        let mut rng = TestRng::new(0x5555_AAAA);
        let mut true_pose = Pose2D {
            x_m: 4.0,
            y_m: 3.0,
            theta_rad: 0.0,
        };
        let mut filter = SeeTreeFilter::new(&slots, init_pose, init_std, 512, 0x1234_5678)
            .expect("valid filter");
        let mut traj = Vec::new();
        for _ in 0..15 {
            true_pose = step_true_pose(true_pose, 0.35, 0.0, 0.0);
            filter.predict(OdomStep {
                ds_m: 0.35,
                dtheta_rad: 0.0,
                dlat_m: 0.0,
                in_headland: false,
            });
            let obs = observe_trunks(
                &slots,
                true_pose,
                SensorSpec {
                    max_forward_m: 5.0,
                    max_lateral_m: 1.4,
                    pos_noise_m: 0.02,
                    caliper_noise_m: 0.005,
                    spurious_posts: 1,
                },
                &mut rng,
            );
            traj.push(filter.update(&obs));
        }
        traj
    };

    let traj_a = run();
    let traj_b = run();
    assert_eq!(traj_a, traj_b);
}

#[test]
fn seetree_outlier_trellis_post_resilience() {
    let slots = build_synthetic_orchard(3, 30, 1.0, 3.2, 0x0071_1E12);
    let mut rng = TestRng::new(0x0071_9999);
    let mut true_pose = Pose2D {
        x_m: 6.0,
        y_m: 3.2,
        theta_rad: 0.0,
    };
    let mut filter = SeeTreeFilter::new(
        &slots,
        Pose2D {
            x_m: 6.6,
            y_m: 3.4,
            theta_rad: 0.06,
        },
        PoseStd {
            x_m: 0.8,
            y_m: 0.3,
            theta_rad: 0.10,
        },
        512,
        0x4242_4242,
    )
    .expect("valid filter");

    // Inject 4 unmapped spurious trellis posts every single frame alongside real trunks.
    let mut est = filter.estimate();
    for _ in 0..20 {
        true_pose = step_true_pose(true_pose, 0.30, 0.0, 0.0);
        filter.predict(OdomStep {
            ds_m: 0.30,
            dtheta_rad: 0.0,
            dlat_m: 0.0,
            in_headland: false,
        });
        let obs = observe_trunks(
            &slots,
            true_pose,
            SensorSpec {
                max_forward_m: 5.0,
                max_lateral_m: 1.4,
                pos_noise_m: 0.03,
                caliper_noise_m: 0.008,
                spurious_posts: 4,
            },
            &mut rng,
        );
        est = filter.update(&obs);
        assert!(
            est.pose.x_m.is_finite() && est.pose.y_m.is_finite() && est.pose.theta_rad.is_finite()
        );
        assert!(est.n_eff.is_finite() && est.n_eff >= 1.0);
    }

    let pos_err =
        ((est.pose.x_m - true_pose.x_m).powi(2) + (est.pose.y_m - true_pose.y_m).powi(2)).sqrt();
    assert!(
        pos_err < 0.20,
        "Filter degraded under spurious posts: pos_err = {pos_err:.3} m"
    );
    assert_eq!(est.matched_row_id, Some(1));
}

#[test]
fn seetree_validation_and_orientation_sign() {
    let valid_slots = [
        PlantingSlot {
            slot_id: 1,
            row_id: 7,
            slot_index: 0,
            x_m: 1.0,
            y_m: 0.0,
            prior_caliper_m: 0.08,
            flags: 0,
        },
        PlantingSlot {
            slot_id: 2,
            row_id: 7,
            slot_index: 1,
            x_m: 1.0,
            y_m: 2.0,
            prior_caliper_m: 0.11,
            flags: 0,
        },
        PlantingSlot {
            slot_id: 3,
            row_id: 7,
            slot_index: 2,
            x_m: 0.0,
            y_m: 3.0,
            prior_caliper_m: 0.06,
            flags: FLAG_EXPECTED_EMPTY,
        },
    ];
    let pose = Pose2D::default();
    let std = PoseStd::default();

    // Empty slots rejected.
    assert_eq!(
        SeeTreeFilter::new(&[], pose, std, 64, 1).unwrap_err(),
        AlignError::InsufficientSlots
    );
    // Zero particles rejected.
    assert_eq!(
        SeeTreeFilter::new(&valid_slots, pose, std, 0, 1).unwrap_err(),
        AlignError::InvalidConfig
    );
    // NaN / Inf in pose, std, slots, config rejected cleanly.
    assert_eq!(
        SeeTreeFilter::new(
            &valid_slots,
            Pose2D {
                x_m: f64::NAN,
                y_m: 0.0,
                theta_rad: 0.0
            },
            std,
            64,
            1
        )
        .unwrap_err(),
        AlignError::NonFiniteInput
    );
    assert_eq!(
        SeeTreeFilter::new(
            &valid_slots,
            pose,
            PoseStd {
                x_m: f64::INFINITY,
                y_m: 0.1,
                theta_rad: 0.1
            },
            64,
            1
        )
        .unwrap_err(),
        AlignError::NonFiniteInput
    );
    assert_eq!(
        SeeTreeFilter::new(
            &valid_slots,
            pose,
            PoseStd {
                x_m: -0.1,
                y_m: 0.1,
                theta_rad: 0.1
            },
            64,
            1
        )
        .unwrap_err(),
        AlignError::InvalidConfig
    );

    let mut bad_slots = valid_slots;
    bad_slots[0].y_m = f64::NEG_INFINITY;
    assert_eq!(
        SeeTreeFilter::new(&bad_slots, pose, std, 64, 1).unwrap_err(),
        AlignError::NonFiniteInput
    );

    let bad_cfg = SeeTreeConfig {
        sigma_pos_m: 0.0,
        ..SeeTreeConfig::default()
    };
    assert_eq!(
        SeeTreeFilter::with_config(&valid_slots, pose, std, 64, 1, bad_cfg).unwrap_err(),
        AlignError::InvalidConfig
    );

    // Verify robot-frame (+x forward, +y left) -> ENU orientation when heading +North (PI/2):
    // Robot at (2.0, 0.0) facing +North (PI/2):
    //   - Trunk at world (1.0, 2.0) is 2.0 m forward (+x) and 1.0 m left (+y) in robot frame.
    //   - Trunk at world (1.0, 0.0) is 0.0 m forward and 1.0 m left (+y) in robot frame.
    let mut filter = SeeTreeFilter::new(
        &valid_slots,
        Pose2D {
            x_m: 2.0,
            y_m: 0.0,
            theta_rad: PI / 2.0,
        },
        PoseStd {
            x_m: 0.0,
            y_m: 0.0,
            theta_rad: 0.0,
        },
        32,
        7,
    )
    .expect("valid filter");

    assert_eq!(filter.particle_count(), 32);
    assert_eq!(filter.particles().len(), 32);

    // Non-finite odom step is ignored cleanly without poisoning particles.
    filter.predict(OdomStep {
        ds_m: f64::NAN,
        dtheta_rad: 0.0,
        dlat_m: 0.0,
        in_headland: false,
    });
    let est = filter.update(&[
        LocalTrunkObs {
            x_m: 2.0,
            y_m: 1.0,
            caliper_m: 0.11,
            confidence: 1.0,
        },
        LocalTrunkObs {
            x_m: 0.0,
            y_m: 1.0,
            caliper_m: 0.08,
            confidence: 1.0,
        },
        // Non-finite observation must be skipped cleanly.
        LocalTrunkObs {
            x_m: f64::NAN,
            y_m: 0.0,
            caliper_m: 0.08,
            confidence: 1.0,
        },
    ]);
    assert!((est.pose.x_m - 2.0).abs() < 1e-9);
    assert!((est.pose.y_m - 0.0).abs() < 1e-9);
    assert!((est.pose.theta_rad - PI / 2.0).abs() < 1e-9);
    assert_eq!(est.matched_row_id, Some(7));
}

#[test]
fn seetree_sparse_hashed_grid_and_asymmetric_orientation() {
    // Place two distant clusters (> 1500 m apart) to force the open-addressed HashedGrid path,
    // with 3 asymmetric landmarks around (0, 0) to verify right-handed ENU + robot (+x fwd, +y left).
    let slots = [
        PlantingSlot {
            slot_id: 1,
            row_id: 3,
            slot_index: 0,
            x_m: 2.0,
            y_m: 0.0,
            prior_caliper_m: 0.07,
            flags: 0,
        },
        PlantingSlot {
            slot_id: 2,
            row_id: 3,
            slot_index: 1,
            x_m: 3.5,
            y_m: 1.2, // left (+y) of +East heading
            prior_caliper_m: 0.12,
            flags: 0,
        },
        PlantingSlot {
            slot_id: 3,
            row_id: 3,
            slot_index: 2,
            x_m: 5.0,
            y_m: -0.9, // right (-y) of +East heading
            prior_caliper_m: 0.05,
            flags: 0,
        },
        PlantingSlot {
            slot_id: 99,
            row_id: 99,
            slot_index: 0,
            x_m: 2000.0,
            y_m: 2000.0,
            prior_caliper_m: 0.09,
            flags: 0,
        },
    ];

    // True pose at origin facing +East (theta = 0). Start with biased pose and confirm lock-on.
    let mut filter = SeeTreeFilter::new(
        &slots,
        Pose2D {
            x_m: 0.35,
            y_m: -0.25,
            theta_rad: 0.08,
        },
        PoseStd {
            x_m: 0.6,
            y_m: 0.4,
            theta_rad: 0.12,
        },
        256,
        0x50A5_E001,
    )
    .expect("valid sparse hashed grid filter");

    let obs = [
        LocalTrunkObs {
            x_m: 2.0,
            y_m: 0.0,
            caliper_m: 0.07,
            confidence: 1.0,
        },
        LocalTrunkObs {
            x_m: 3.5,
            y_m: 1.2,
            caliper_m: 0.12,
            confidence: 1.0,
        },
        LocalTrunkObs {
            x_m: 5.0,
            y_m: -0.9,
            caliper_m: 0.05,
            confidence: 1.0,
        },
    ];

    let mut est = filter.estimate();
    for _ in 0..8 {
        filter.predict(OdomStep {
            ds_m: 0.0,
            dtheta_rad: 0.0,
            dlat_m: 0.0,
            in_headland: false,
        });
        est = filter.update(&obs);
    }

    let err = (est.pose.x_m.powi(2) + est.pose.y_m.powi(2)).sqrt();
    assert!(
        err < 0.15,
        "Sparse hashed grid failed asymmetric orientation convergence: err = {err:.3} m, pose = {:?}",
        est.pose
    );
    assert!(est.pose.theta_rad.abs() < 0.08);
    assert_eq!(est.matched_row_id, Some(3));
}

#[test]
fn seetree_huge_init_heading_wraps_in_o1_without_hanging() {
    // Fix 3 regression: init_pose.theta_rad = +/-1e20 previously caused an infinite loop in
    // `wrap_angle_slow` because `1e20 - TAU == 1e20` in f64.
    let slots = build_synthetic_orchard(2, 10, 1.0, 3.0, 0x3333_0001);
    for &huge_theta in &[1e20_f64, -1e20_f64, 1e100_f64, -1e100_f64] {
        let filter = SeeTreeFilter::new(
            &slots,
            Pose2D {
                x_m: 2.0,
                y_m: 0.0,
                theta_rad: huge_theta,
            },
            PoseStd {
                x_m: 0.1,
                y_m: 0.1,
                theta_rad: 0.05,
            },
            64,
            0x1234,
        )
        .expect("huge finite init heading must succeed immediately");
        for p in filter.particles() {
            assert!(
                p.theta_rad.is_finite() && (-PI..=PI).contains(&p.theta_rad),
                "unwrapped heading for {huge_theta}: {}",
                p.theta_rad
            );
        }
        let est = filter.estimate();
        assert!(est.pose.theta_rad.is_finite() && (-PI..=PI).contains(&est.pose.theta_rad));
    }
}

#[test]
fn seetree_six_distinct_rows_visible_simultaneously_no_drop() {
    // Fix 9 regression: 6 distinct rows (0..=5) observed in a single frame.
    // Rows 0..=4 each have 1 matched observation; row 5 (the 6th distinct row!) has 3 matched
    // observations placed AFTER rows 0..=4 so any 4-row cap would drop row 5.
    let mut slots = Vec::new();
    let mut sid = 1u64;
    for r in 0..5u32 {
        slots.push(PlantingSlot {
            slot_id: sid,
            row_id: r,
            slot_index: 0,
            x_m: 1.0 + r as f64 * 1.5,
            y_m: 0.0,
            prior_caliper_m: 0.09,
            flags: 0,
        });
        sid += 1;
    }
    for k in 0..3u32 {
        slots.push(PlantingSlot {
            slot_id: sid,
            row_id: 5,
            slot_index: k,
            x_m: 9.0 + k as f64 * 1.5,
            y_m: 0.0,
            prior_caliper_m: 0.09,
            flags: 0,
        });
        sid += 1;
    }

    let obs: Vec<LocalTrunkObs> = slots
        .iter()
        .map(|s| LocalTrunkObs {
            x_m: s.x_m,
            y_m: s.y_m,
            caliper_m: 0.09,
            confidence: 1.0,
        })
        .collect();

    // Test both DilatedDense grid (SIMD/scalar) AND Hashed grid fallback!
    let mut filter_dense = SeeTreeFilter::new(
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
        32,
        0x6666,
    )
    .unwrap();
    let est_dense = filter_dense.update(&obs);
    assert_eq!(
        est_dense.matched_row_id,
        Some(5),
        "dense grid dropped 6th distinct row vote"
    );

    // Force Hashed grid by adding one distant slot 3000 m away.
    let mut hashed_slots = slots.clone();
    hashed_slots.push(PlantingSlot {
        slot_id: 9999,
        row_id: 99,
        slot_index: 0,
        x_m: 3000.0,
        y_m: 3000.0,
        prior_caliper_m: 0.09,
        flags: 0,
    });
    let mut filter_hashed = SeeTreeFilter::new(
        &hashed_slots,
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
        32,
        0x6667,
    )
    .unwrap();
    let est_hashed = filter_hashed.update(&obs);
    assert_eq!(
        est_hashed.matched_row_id,
        Some(5),
        "hashed grid dropped 6th distinct row vote"
    );
}

#[test]
fn seetree_row_id_u32_max_does_not_collide_with_no_row() {
    // Fix 10 regression: valid row_id = u32::MAX must never collide with internal NO_ROW sentinel.
    let slots = [
        PlantingSlot {
            slot_id: 1,
            row_id: u32::MAX,
            slot_index: 0,
            x_m: 1.0,
            y_m: 0.0,
            prior_caliper_m: 0.09,
            flags: 0,
        },
        PlantingSlot {
            slot_id: 2,
            row_id: u32::MAX,
            slot_index: 1,
            x_m: 2.0,
            y_m: 0.0,
            prior_caliper_m: 0.09,
            flags: 0,
        },
        PlantingSlot {
            slot_id: 3,
            row_id: 42,
            slot_index: 0,
            x_m: 1.0,
            y_m: 5.0,
            prior_caliper_m: 0.09,
            flags: 0,
        },
    ];
    let obs = [
        LocalTrunkObs {
            x_m: 1.0,
            y_m: 0.0,
            caliper_m: 0.09,
            confidence: 1.0,
        },
        LocalTrunkObs {
            x_m: 2.0,
            y_m: 0.0,
            caliper_m: 0.09,
            confidence: 1.0,
        },
    ];

    let mut filter = SeeTreeFilter::new(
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
        32,
        0xFFFF,
    )
    .unwrap();
    let est = filter.update(&obs);
    assert_eq!(est.matched_row_id, Some(u32::MAX));
}

#[test]
fn seetree_zero_confidence_skipped_and_never_outweighs_low_positive_confidence() {
    // Fix 12 regression: confidence == 0.0 must be treated as zero weight (skipped), NOT 1.0!
    // Symmetric setup around x = 0.0:
    // - Slot 1 (row 1) at x = -2.0 (caliper 0.05) supported by obs1 at local x = -1.0, conf = 0.0
    //   (pulls toward x = -1.0 if not skipped).
    // - Slot 2 (row 2) at x = +2.0 (caliper 0.14) supported by obs2 at local x = +1.0, conf = 0.001
    //   (pulls toward x = +1.0 with clamped positive weight 0.2).
    // Without Fix 12, conf=0.0 got weight 1.0 (5x stronger than 0.2) and pulled to x = -1.0 (row 1).
    // With Fix 12, conf=0.0 is skipped and conf=0.001 pulls cleanly to x = +1.0 (row 2)!
    let slots = [
        PlantingSlot {
            slot_id: 1,
            row_id: 1,
            slot_index: 0,
            x_m: -2.0,
            y_m: 0.0,
            prior_caliper_m: 0.05,
            flags: 0,
        },
        PlantingSlot {
            slot_id: 2,
            row_id: 2,
            slot_index: 0,
            x_m: 2.0,
            y_m: 0.0,
            prior_caliper_m: 0.14,
            flags: 0,
        },
    ];

    // 1. Sole confidence = 0.0 observation must be ignored completely (no row lock).
    let mut f_zero = SeeTreeFilter::new(
        &slots,
        Pose2D {
            x_m: -2.0,
            y_m: 0.0,
            theta_rad: 0.0,
        },
        PoseStd {
            x_m: 0.0,
            y_m: 0.0,
            theta_rad: 0.0,
        },
        16,
        0x1010,
    )
    .unwrap();
    let est_zero = f_zero.update(&[LocalTrunkObs {
        x_m: 0.0,
        y_m: 0.0,
        caliper_m: 0.05,
        confidence: 0.0,
    }]);
    assert_eq!(
        est_zero.matched_row_id, None,
        "confidence=0.0 must be skipped"
    );

    // 2. confidence = 0.0 must NEVER outweigh confidence = 0.001.
    let mut f_cmp = SeeTreeFilter::new(
        &slots,
        Pose2D {
            x_m: 0.0,
            y_m: 0.0,
            theta_rad: 0.0,
        },
        PoseStd {
            x_m: 1.0,
            y_m: 0.0,
            theta_rad: 0.0,
        },
        256,
        0x2020,
    )
    .unwrap();
    let obs = [
        LocalTrunkObs {
            x_m: -1.0,
            y_m: 0.0,
            caliper_m: 0.05,
            confidence: 0.0,
        },
        LocalTrunkObs {
            x_m: 1.0,
            y_m: 0.0,
            caliper_m: 0.14,
            confidence: 0.001,
        },
    ];
    let mut est = f_cmp.estimate();
    for _ in 0..8 {
        est = f_cmp.update(&obs);
    }
    assert!(
        est.pose.x_m > 0.7,
        "confidence=0.001 must pull pose toward x=+1.0 (not outweighed by conf=0.0): x={}",
        est.pose.x_m
    );
    assert_eq!(est.matched_row_id, Some(2));

    // 3. NaN confidence (= unavailable) still uses default weight 1.0.
    let mut f_nan = SeeTreeFilter::new(
        &slots,
        Pose2D {
            x_m: -2.0,
            y_m: 0.0,
            theta_rad: 0.0,
        },
        PoseStd {
            x_m: 0.0,
            y_m: 0.0,
            theta_rad: 0.0,
        },
        16,
        0x3030,
    )
    .unwrap();
    let est_nan = f_nan.update(&[LocalTrunkObs {
        x_m: 0.0,
        y_m: 0.0,
        caliper_m: 0.05,
        confidence: f32::NAN,
    }]);
    assert_eq!(est_nan.matched_row_id, Some(1));

    // 4. Tiny SeeTreeConfig sigma (< 1e-12) rejected cleanly (Fix 11).
    let tiny_sigma = SeeTreeConfig {
        sigma_pos_m: 1e-50,
        ..SeeTreeConfig::default()
    };
    assert_eq!(
        SeeTreeFilter::with_config(
            &slots,
            Pose2D::default(),
            PoseStd::default(),
            16,
            1,
            tiny_sigma
        )
        .unwrap_err(),
        AlignError::InvalidConfig
    );
}

fn boundary_slot(id: u64, row: u32, y_m: f64) -> PlantingSlot {
    PlantingSlot {
        slot_id: id,
        row_id: row,
        slot_index: 0,
        x_m: 0.0,
        y_m,
        prior_caliper_m: 0.10,
        flags: 0,
    }
}

fn lock_matched_row(slots: &[PlantingSlot], obs_y: f64, n: usize, caliper_m: f32) -> Option<u32> {
    let cfg = SeeTreeConfig {
        max_obs_dist_m: 0.75,
        sigma_pos_m: 0.25,
        grid_cell_m: 1.5,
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
fn seetree_f32_boundary_observation_locks_row_20() {
    let slots = [boundary_slot(1, 10, 0.0), boundary_slot(2, 20, 0.49999999)];
    for n in [1_usize, 8, 11] {
        assert_eq!(
            lock_matched_row(&slots, 1.24999998, n, 0.10),
            Some(20),
            "boundary obs must lock row 20 for {n} particles"
        );
    }
}

#[test]
fn seetree_equidistant_trunks_keep_master_row_20() {
    let slots = [boundary_slot(1, 10, 0.0), boundary_slot(2, 20, 0.25)];
    for n in [1_usize, 8, 11] {
        assert_eq!(
            lock_matched_row(&slots, 0.125, n, 0.10),
            Some(20),
            "equidistant caliper match must keep master row 20 for {n} particles"
        );
        assert_eq!(
            lock_matched_row(&slots, 0.125, n, f32::NAN),
            Some(20),
            "equidistant pos-only match must keep master row 20 for {n} particles"
        );
    }
}

fn lock_matched_row_at(
    slots: &[PlantingSlot],
    pose: Pose2D,
    obs_x: f64,
    obs_y: f64,
    n: usize,
    caliper_m: f32,
    cfg: SeeTreeConfig,
) -> Option<u32> {
    let mut filter = SeeTreeFilter::with_config(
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
    .expect("filter");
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
fn seetree_hashed_master_map_keeps_boundary_row_20() {
    let cfg = SeeTreeConfig {
        max_obs_dist_m: 0.75,
        sigma_pos_m: 0.25,
        grid_cell_m: 1.5,
        ..SeeTreeConfig::default()
    };
    let y_slots = [
        PlantingSlot {
            slot_id: 1,
            row_id: 10,
            slot_index: 0,
            x_m: 0.0,
            y_m: 0.0,
            prior_caliper_m: 0.10,
            flags: 0,
        },
        PlantingSlot {
            slot_id: 2,
            row_id: 20,
            slot_index: 0,
            x_m: 0.0,
            y_m: 126.45,
            prior_caliper_m: 0.10,
            flags: 0,
        },
        PlantingSlot {
            slot_id: 3,
            row_id: 5,
            slot_index: 0,
            x_m: 200.0,
            y_m: 200.0,
            prior_caliper_m: 0.10,
            flags: 0,
        },
    ];
    let x_slots = [
        PlantingSlot {
            slot_id: 1,
            row_id: 10,
            slot_index: 0,
            x_m: 0.0,
            y_m: 0.0,
            prior_caliper_m: 0.10,
            flags: 0,
        },
        PlantingSlot {
            slot_id: 2,
            row_id: 20,
            slot_index: 0,
            x_m: 126.45,
            y_m: 0.0,
            prior_caliper_m: 0.10,
            flags: 0,
        },
        PlantingSlot {
            slot_id: 3,
            row_id: 5,
            slot_index: 0,
            x_m: 200.0,
            y_m: 200.0,
            prior_caliper_m: 0.10,
            flags: 0,
        },
    ];
    for n in [1_usize, 8, 11] {
        assert_eq!(
            lock_matched_row_at(
                &y_slots,
                Pose2D {
                    x_m: 0.0,
                    y_m: 127.6,
                    theta_rad: 0.0,
                },
                0.0,
                -0.400005,
                n,
                0.10,
                cfg,
            ),
            Some(20),
            "Y orientation must lock row 20 for {n} particles"
        );
        assert_eq!(
            lock_matched_row_at(
                &x_slots,
                Pose2D {
                    x_m: 127.6,
                    y_m: 0.0,
                    theta_rad: 0.0,
                },
                -0.400005,
                0.0,
                n,
                0.10,
                cfg,
            ),
            Some(20),
            "X orientation must lock row 20 for {n} particles"
        );
    }
}

fn tie_catalog(order_20_first: bool, hashed: bool) -> Vec<PlantingSlot> {
    let a = PlantingSlot {
        slot_id: 1,
        row_id: 10,
        slot_index: 0,
        x_m: 0.0,
        y_m: 1.375,
        prior_caliper_m: 0.10,
        flags: 0,
    };
    let b = PlantingSlot {
        slot_id: 2,
        row_id: 20,
        slot_index: 0,
        x_m: 0.0,
        y_m: 1.625,
        prior_caliper_m: 0.10,
        flags: 0,
    };
    let mut slots = if order_20_first {
        vec![b, a]
    } else {
        vec![a, b]
    };
    if hashed {
        slots.push(PlantingSlot {
            slot_id: 3,
            row_id: 1,
            slot_index: 0,
            x_m: 0.0,
            y_m: 0.0,
            prior_caliper_m: 0.10,
            flags: 0,
        });
        slots.push(PlantingSlot {
            slot_id: 4,
            row_id: 1,
            slot_index: 1,
            x_m: 300.0,
            y_m: 300.0,
            prior_caliper_m: 0.10,
            flags: 0,
        });
    }
    slots
}

#[test]
fn seetree_equidistant_hash_and_dense_ties_keep_row_20() {
    let cfg = SeeTreeConfig {
        max_obs_dist_m: 0.75,
        sigma_pos_m: 0.25,
        grid_cell_m: 1.5,
        ..SeeTreeConfig::default()
    };
    for hashed in [false, true] {
        for order_20_first in [false, true] {
            let slots = tie_catalog(order_20_first, hashed);
            for n in [1_usize, 8, 11] {
                for caliper_m in [0.10_f32, f32::NAN] {
                    assert_eq!(
                        lock_matched_row_at(
                            &slots,
                            Pose2D {
                                x_m: 0.0,
                                y_m: 0.0,
                                theta_rad: 0.0,
                            },
                            0.0,
                            1.5,
                            n,
                            caliper_m,
                            cfg,
                        ),
                        Some(20),
                        "hashed={hashed} order20={order_20_first} n={n} cal={caliper_m}"
                    );
                }
            }
        }
    }
}

#[test]
fn seetree_twenty_thousand_slot_large_radius_builds_quickly() {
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
    let budget_ms = 100.0;
    for r in [52.0_f64, 122.0] {
        let cfg = SeeTreeConfig {
            max_obs_dist_m: r,
            grid_cell_m: 0.4,
            ..SeeTreeConfig::default()
        };
        let mut samples_ms = [0.0_f64; 5];
        let mut last_particles = 0usize;
        for sample in &mut samples_ms {
            let t0 = std::time::Instant::now();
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
            *sample = t0.elapsed().as_secs_f64() * 1_000.0;
            last_particles = filter.particle_count();
        }
        samples_ms.sort_by(|a, b| a.partial_cmp(b).unwrap_or(core::cmp::Ordering::Equal));
        let median_ms = samples_ms[2];
        eprintln!("20,000-slot r={r} m build median: {median_ms:.3} ms");
        assert_eq!(
            last_particles, 8,
            "20,000-slot r={r} m build must keep 8 particles"
        );
        assert_eq!(slots.len(), 20_000);
        assert!(
            median_ms < budget_ms,
            "20,000-slot r={r} m build median {median_ms:.3} ms, budget {budget_ms} ms"
        );
    }
}

#[test]
fn seetree_extreme_finite_radii_construct_without_panic() {
    let slots = [
        PlantingSlot {
            slot_id: 1,
            row_id: 10,
            slot_index: 0,
            x_m: 0.0,
            y_m: 0.0,
            prior_caliper_m: 0.10,
            flags: 0,
        },
        PlantingSlot {
            slot_id: 2,
            row_id: 20,
            slot_index: 0,
            x_m: 1.0,
            y_m: 0.0,
            prior_caliper_m: 0.10,
            flags: 0,
        },
    ];
    for r in [1e19_f64, f64::MAX] {
        let cfg = SeeTreeConfig {
            max_obs_dist_m: r,
            grid_cell_m: 1.5,
            ..SeeTreeConfig::default()
        };
        SeeTreeFilter::with_config(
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
            1,
            1,
            cfg,
        )
        .expect("extreme finite radius must construct");
    }
}

fn m4_slot(id: u64, row: u32, x: f64, y: f64) -> PlantingSlot {
    PlantingSlot {
        slot_id: id,
        row_id: row,
        slot_index: 0,
        x_m: x,
        y_m: y,
        prior_caliper_m: 0.10,
        flags: 0,
    }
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

fn m4_lock(slots: &[PlantingSlot], n: usize, grid_cell_m: f64) -> Option<u32> {
    lock_matched_row_at(
        slots,
        Pose2D {
            x_m: 0.0,
            y_m: 129.000008,
            theta_rad: 0.0,
        },
        0.0,
        -1.0,
        n,
        0.10,
        m4_cfg(grid_cell_m),
    )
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
fn seetree_hashed_f32_extent_fallback_keeps_boundary_row_20() {
    let fail_slots = m4_extent_catalog(190.499999);
    let control_slots = m4_extent_catalog(190.49);
    for n in [1_usize, 8, 11] {
        assert_eq!(
            m4_lock(&fail_slots, n, 0.75),
            Some(20),
            "f32 extent fallback must lock row 20 for {n} particles"
        );
        assert_eq!(
            m4_lock(&control_slots, n, 0.75),
            Some(20),
            "extent control must lock row 20 for {n} particles"
        );
    }
}

#[test]
fn seetree_hashed_replication_cap_fallback_keeps_boundary_row_20() {
    let fail_slots = m4_replication_catalog(15_000);
    let control_slots = m4_replication_catalog(14_000);
    for n in [1_usize, 8, 11] {
        assert_eq!(
            m4_lock(&fail_slots, n, 1.5),
            Some(20),
            "replication-cap fallback must lock row 20 for {n} particles"
        );
        assert_eq!(
            m4_lock(&control_slots, n, 1.5),
            Some(20),
            "replication control must lock row 20 for {n} particles"
        );
    }
}

fn m5_lock(slots: &[PlantingSlot], n: usize, grid_cell_m: f64) -> Option<u32> {
    m5_lock_at(
        slots,
        Pose2D {
            x_m: 0.0,
            y_m: 3.99999997,
            theta_rad: 0.0,
        },
        n,
        m4_cfg(grid_cell_m),
    )
}

fn m5_lock_at(slots: &[PlantingSlot], pose: Pose2D, n: usize, cfg: SeeTreeConfig) -> Option<u32> {
    lock_matched_row_at(slots, pose, 0.0, -1.0, n, 0.10, cfg)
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
        flags: FLAG_EXPECTED_EMPTY,
    });
    slots
}

#[test]
fn seetree_hashed_f32_extent_fallback_keeps_mixed_precision_row_20() {
    let fail_slots = m5_extent_catalog(190.499999);
    let control_slots = m5_extent_catalog(190.49);
    for n in [1_usize, 8, 11] {
        assert_eq!(
            m5_lock(&fail_slots, n, 0.75),
            Some(20),
            "mixed-precision extent fallback must lock row 20 for {n} particles"
        );
        assert_eq!(
            m5_lock(&control_slots, n, 0.75),
            Some(20),
            "mixed-precision extent control must lock row 20 for {n} particles"
        );
    }
}

#[test]
fn seetree_hashed_replication_cap_fallback_keeps_mixed_precision_row_20() {
    let fail_slots = m5_replication_catalog(15_000);
    let control_slots = m5_replication_catalog(14_000);
    for n in [1_usize, 8, 11] {
        assert_eq!(
            m5_lock(&fail_slots, n, 1.5),
            Some(20),
            "mixed-precision replication-cap fallback must lock row 20 for {n} particles"
        );
        assert_eq!(
            m5_lock(&control_slots, n, 1.5),
            Some(20),
            "mixed-precision replication control must lock row 20 for {n} particles"
        );
    }
}

#[test]
fn seetree_hashed_translated_catalog_keeps_mixed_precision_row_20() {
    let slots = m5_translated_extent_catalog();
    let pose = Pose2D {
        x_m: -32.0,
        y_m: 3.99999997 - 256.0,
        theta_rad: 0.0,
    };
    for n in [1_usize, 8, 11] {
        assert_eq!(
            m5_lock_at(&slots, pose, n, m4_cfg(0.75)),
            Some(20),
            "translated mixed-precision catalog must lock row 20 for {n} particles"
        );
    }
}

#[test]
fn seetree_hashed_extreme_radius_update_locks_row_20() {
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
            assert_eq!(
                m5_lock_at(
                    &slots,
                    Pose2D {
                        x_m: 0.0,
                        y_m: 3.99999997,
                        theta_rad: 0.0,
                    },
                    n,
                    cfg,
                ),
                Some(20),
                "extreme radius {r} must lock row 20 for {n} particles"
            );
        }
    }
}

fn m6_cfg() -> SeeTreeConfig {
    SeeTreeConfig {
        max_obs_dist_m: 1.0,
        sigma_pos_m: 0.5,
        ..m4_cfg(0.75)
    }
}

fn m6_lock(slots: &[PlantingSlot], pose: Pose2D, obs_x: f64, obs_y: f64, n: usize) -> Option<u32> {
    lock_matched_row_at(slots, pose, obs_x, obs_y, n, 0.10, m6_cfg())
}

#[test]
fn seetree_dense_replication_box_keeps_boundary_row_20() {
    let y_slots = [m4_slot(1, 1, 10.0, 0.0), m4_slot(2, 20, 0.0, 1.0)];
    let x_slots = [m4_slot(1, 1, 0.0, 10.0), m4_slot(2, 20, 1.0, 0.0)];
    let obs = 1.0 - 2f64.powi(-24);
    for n in [1_usize, 8, 11] {
        assert_eq!(
            m6_lock(
                &y_slots,
                Pose2D {
                    x_m: 0.0,
                    y_m: -1.0,
                    theta_rad: 0.0,
                },
                0.0,
                obs,
                n,
            ),
            Some(20),
            "Y orientation must lock row 20 for {n} particles"
        );
        assert_eq!(
            m6_lock(
                &x_slots,
                Pose2D {
                    x_m: -1.0,
                    y_m: 0.0,
                    theta_rad: 0.0,
                },
                obs,
                0.0,
                n,
            ),
            Some(20),
            "X orientation must lock row 20 for {n} particles"
        );
    }
}

fn m7_slots() -> [PlantingSlot; 2] {
    [m4_slot(1, 10, 0.0, 0.0), m4_slot(2, 20, 1500.0, 1500.0)]
}

fn m7_cfg() -> SeeTreeConfig {
    SeeTreeConfig {
        max_obs_dist_m: 1e-6,
        grid_cell_m: 1e-6,
        ..SeeTreeConfig::default()
    }
}

fn m7_zero_obs() -> [LocalTrunkObs; 8] {
    [LocalTrunkObs {
        x_m: 0.0,
        y_m: 0.0,
        caliper_m: 0.10,
        confidence: 1.0,
    }; 8]
}

#[test]
fn seetree_hashed_tiny_cell_lookup_stays_bounded() {
    let slots = m7_slots();
    let pose = Pose2D {
        x_m: 1500.0,
        y_m: 1500.0,
        theta_rad: 0.0,
    };
    let obs = m7_zero_obs();
    let mut filter = SeeTreeFilter::with_config(
        &slots,
        pose,
        PoseStd {
            x_m: 0.0,
            y_m: 0.0,
            theta_rad: 0.0,
        },
        512,
        1,
        m7_cfg(),
    )
    .expect("filter");
    assert_eq!(
        filter.update(&obs).matched_row_id,
        Some(20),
        "tiny-cell hash lookup must lock row 20"
    );

    let mut samples_ms = [0.0_f64; 5];
    for sample in &mut samples_ms {
        let t0 = std::time::Instant::now();
        let row = filter.update(&obs).matched_row_id;
        *sample = t0.elapsed().as_secs_f64() * 1_000.0;
        assert_eq!(row, Some(20), "tiny-cell hash lookup must keep row 20");
    }
    samples_ms.sort_by(|a, b| a.partial_cmp(b).unwrap_or(core::cmp::Ordering::Equal));
    let median_ms = samples_ms[2];
    eprintln!("M7 512x8 tiny-cell update median: {median_ms:.3} ms");
    assert!(
        median_ms < 50.0,
        "M7 tiny-cell update median {median_ms:.3} ms, budget 50 ms"
    );
}

#[test]
fn seetree_hashed_overflowing_radius_sq_keeps_far_slot() {
    let slots = [m4_slot(1, 20, 6.0e19, 0.0)];
    let cfg = SeeTreeConfig {
        max_obs_dist_m: 2.0e19,
        grid_cell_m: 1.5,
        ..SeeTreeConfig::default()
    };
    let zero_std = PoseStd {
        x_m: 0.0,
        y_m: 0.0,
        theta_rad: 0.0,
    };
    let obs = [LocalTrunkObs {
        x_m: 0.0,
        y_m: 0.0,
        caliper_m: 0.10,
        confidence: 1.0,
    }];

    // Query at the slot: d2 is finite while r^2 overflows, so a missed bucket
    // would drop the only catalog entry.
    let mut at_slot = SeeTreeFilter::with_config(
        &slots,
        Pose2D {
            x_m: 6.0e19,
            y_m: 0.0,
            theta_rad: 0.0,
        },
        zero_std,
        1,
        1,
        cfg,
    )
    .expect("filter");
    assert_eq!(
        at_slot.update(&obs).matched_row_id,
        Some(20),
        "overflowing r^2 must still find the colocated slot at 6e19"
    );

    // Query 0 vs slot 6e19: both d2 and r^2 overflow, so the scan must visit
    // the slot without panicking. Infinite d2 cannot beat the NLL floor.
    let mut at_origin = SeeTreeFilter::with_config(
        &slots,
        Pose2D {
            x_m: 0.0,
            y_m: 0.0,
            theta_rad: 0.0,
        },
        zero_std,
        1,
        1,
        cfg,
    )
    .expect("filter");
    let origin_row = at_origin.update(&obs).matched_row_id;
    assert!(
        origin_row.is_none() || origin_row == Some(20),
        "overflowing r^2 query at 0 must not invent a foreign row, got {origin_row:?}"
    );
}
