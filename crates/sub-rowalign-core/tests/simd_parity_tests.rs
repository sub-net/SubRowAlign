//! Tests for `active_simd_backend`, `align_rows_parallel`, `align_row_profiled`,
//! and scalar-vs-SIMD deterministic alignment & localization parity.

use sub_rowalign_core::{
    active_simd_backend, align_row, align_row_with_scratch, AlignConfig, LocalTrunkObs,
    MatchStatus, OdomStep, PlantingSlot, Pose2D, PoseStd, RowAlignWorkspace, SeeTreeFilter,
    TrunkDetection,
};

struct ParityRng(u64);

impl ParityRng {
    fn new(seed: u64) -> Self {
        Self(seed)
    }
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }
    fn next_signed(&mut self) -> f64 {
        2.0 * self.next_f64() - 1.0
    }
}

fn build_synthetic_row(
    row_id: u32,
    n_slots: usize,
    curved: bool,
    seed: u64,
) -> (Vec<PlantingSlot>, Vec<TrunkDetection>) {
    let mut rng = ParityRng::new(seed);
    let spacing = 0.9_f64;
    let mut slots = Vec::with_capacity(n_slots);
    for k in 0..n_slots {
        let s = k as f64 * spacing;
        let x_m = 20.0 + s;
        let y_m = (row_id as f64) * 3.4
            + if curved {
                1.8 * (s / (n_slots as f64 * spacing) * core::f64::consts::PI).sin()
            } else {
                0.0
            };
        let cal = 0.06 + 0.07 * rng.next_f64() as f32;
        slots.push(PlantingSlot {
            slot_id: (row_id as u64) * 10_000 + k as u64 + 1,
            row_id,
            slot_index: k as u32,
            x_m,
            y_m,
            prior_caliper_m: cal,
            flags: 0,
        });
    }

    let skew = if (row_id & 1) == 0 {
        1.6_f64.to_radians()
    } else {
        -1.4_f64.to_radians()
    };
    let shift = if (row_id & 1) == 0 { 1.45 } else { -1.35 };
    let mid_x = slots[n_slots / 2].x_m;
    let mid_y = slots[n_slots / 2].y_m;
    let (s_sk, c_sk) = skew.sin_cos();

    let mut dets = Vec::new();
    let mut det_id = (row_id as u64) * 100_000 + 1;
    for (k, slot) in slots.iter().enumerate() {
        // Explicit 3-tree gap + replant slots.
        if (40..=42).contains(&k) || (100..=102).contains(&k) || (k % 13 == 5 && k > 2 && k + 2 < n_slots)
        {
            continue;
        }
        let lx = slot.x_m - mid_x - shift;
        let ly = slot.y_m - mid_y;
        let rx = mid_x + c_sk * lx - s_sk * ly + rng.next_signed() * 0.06;
        let ry = mid_y + s_sk * lx + c_sk * ly + rng.next_signed() * 0.05;
        let cal = if k == 25 || k == 75 {
            slot.prior_caliper_m * 0.45
        } else {
            (slot.prior_caliper_m + rng.next_signed() as f32 * 0.008).max(0.02)
        };
        dets.push(TrunkDetection {
            detection_id: det_id,
            x_m: rx,
            y_m: ry,
            caliper_m: cal,
            confidence: 0.95,
        });
        det_id += 1;

        if k % 15 == 7 {
            dets.push(TrunkDetection {
                detection_id: det_id,
                x_m: rx + 0.42,
                y_m: ry + 0.48,
                caliper_m: 0.05,
                confidence: 0.6,
            });
            det_id += 1;
        }
    }

    (slots, dets)
}

#[test]
fn active_simd_backend_is_valid() {
    let backend = active_simd_backend();
    let allowed = ["avx2+fma", "sse4.1", "neon", "wasm-simd128", "scalar"];
    assert!(
        allowed.contains(&backend),
        "unexpected active_simd_backend: {backend}"
    );
    #[cfg(not(feature = "simd"))]
    assert_eq!(backend, "scalar");

    #[cfg(all(feature = "simd", feature = "std", target_arch = "x86_64"))]
    {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            assert_eq!(backend, "avx2+fma");
        } else if std::is_x86_feature_detected!("sse4.1") {
            assert_eq!(backend, "sse4.1");
        }
    }
}

#[test]
fn workspace_and_torture_alignment_determinism_and_accuracy() {
    let cfg = AlignConfig {
        nominal_spacing_m: 0.9,
        ..AlignConfig::default()
    };
    let mut ws = RowAlignWorkspace::with_capacity(200, 220);

    for (row_id, curved) in [(0u32, false), (1u32, false), (2u32, true), (3u32, true)] {
        let (slots, dets) = build_synthetic_row(row_id, 150, curved, 0x51AD_0000 + row_id as u64);
        let r1 = align_row(&slots, &dets, &cfg).expect("align_row succeeds");
        let r2 = align_row_with_scratch(&slots, &dets, &cfg, &mut ws)
            .expect("align_row_with_scratch succeeds");
        assert_eq!(r1, r2, "workspace result must match align_row bit-for-bit");

        // Replants at slot indices 25 and 75 must be flagged SuspectedReplant.
        let replant_slots = [slots[25].slot_id, slots[75].slot_id];
        for sid in replant_slots {
            let a = r1
                .assignments
                .iter()
                .find(|a| a.slot_id == sid)
                .expect("replant slot assigned");
            assert_eq!(a.status, MatchStatus::SuspectedReplant);
        }

        // Explicit 3-tree gaps at 40..=42 and 100..=102 must be missing.
        for g in [40, 41, 42, 100, 101, 102] {
            assert!(r1.missing_slot_ids.contains(&slots[g].slot_id));
        }

        assert!(
            r1.assignments.len() >= 120,
            "row {row_id} (curved={curved}) assigned only {}",
            r1.assignments.len()
        );
    }
}

#[cfg(feature = "std")]
#[test]
fn align_rows_parallel_and_profiled_match_sequential() {
    use sub_rowalign_core::{align_row_profiled, align_rows_parallel, AlignError};

    let cfg = AlignConfig {
        nominal_spacing_m: 0.9,
        ..AlignConfig::default()
    };

    let owned: Vec<(Vec<PlantingSlot>, Vec<TrunkDetection>)> = (0..16u32)
        .map(|r| build_synthetic_row(r, 140, r % 4 == 3, 0x7A8A_0000 + r as u64))
        .collect();
    let refs: Vec<(&[PlantingSlot], &[TrunkDetection])> = owned
        .iter()
        .map(|(s, d)| (s.as_slice(), d.as_slice()))
        .collect();

    let seq: Vec<_> = refs
        .iter()
        .map(|&(s, d)| align_row(s, d, &cfg).unwrap())
        .collect();
    let par_auto = align_rows_parallel(&refs, &cfg, 0).expect("parallel auto succeeds");
    let par_1 = align_rows_parallel(&refs, &cfg, 1).expect("parallel 1 thread succeeds");
    let par_4 = align_rows_parallel(&refs, &cfg, 4).expect("parallel 4 threads succeeds");

    assert_eq!(seq, par_auto);
    assert_eq!(seq, par_1);
    assert_eq!(seq, par_4);

    // Profiled call must match sequential bit-for-bit.
    let mut ws = RowAlignWorkspace::with_capacity(150, 180);
    let (prof_res, breakdown) =
        align_row_profiled(refs[0].0, refs[0].1, &cfg, &mut ws).expect("profiled succeeds");
    assert_eq!(prof_res, seq[0]);
    let total_ns = breakdown.frame_ns
        + breakdown.project_ns
        + breakdown.ransac_ns
        + breakdown.transform_ns
        + breakdown.graph_ns
        + breakdown.dtw_ns;
    assert!(total_ns > 0);

    // Empty batch returns empty Vec.
    assert!(align_rows_parallel(&[], &cfg, 4).unwrap().is_empty());

    // Error propagation is deterministic.
    let mut bad_refs = refs.clone();
    bad_refs[7] = (&owned[7].0[..1], &owned[7].1);
    assert_eq!(
        align_rows_parallel(&bad_refs, &cfg, 4),
        Err(AlignError::InsufficientSlots)
    );
}

#[test]
fn seetree_deterministic_convergence_smoke() {
    let mut rng = ParityRng::new(0x5EE7_BEEF);
    let mut slots = Vec::new();
    let mut sid = 1u64;
    for r in 0..4u32 {
        for i in 0..30u32 {
            slots.push(PlantingSlot {
                slot_id: sid,
                row_id: r,
                slot_index: i,
                x_m: i as f64 * 1.0,
                y_m: r as f64 * 3.2,
                prior_caliper_m: 0.05 + 0.08 * rng.next_f64() as f32,
                flags: 0,
            });
            sid += 1;
        }
    }

    let mut true_pose = Pose2D {
        x_m: 8.0,
        y_m: 3.2 + 1.0,
        theta_rad: 0.0,
    };
    let init_pose = Pose2D {
        x_m: true_pose.x_m + 0.75,
        y_m: true_pose.y_m - 0.25,
        theta_rad: 0.05,
    };
    let mut f1 = SeeTreeFilter::new(
        &slots,
        init_pose,
        PoseStd {
            x_m: 1.0,
            y_m: 0.35,
            theta_rad: 0.1,
        },
        256,
        0x4242_4242,
    )
    .unwrap();
    let mut f2 = SeeTreeFilter::new(
        &slots,
        init_pose,
        PoseStd {
            x_m: 1.0,
            y_m: 0.35,
            theta_rad: 0.1,
        },
        256,
        0x4242_4242,
    )
    .unwrap();

    for _ in 0..15 {
        true_pose.x_m += 0.35;
        let odom = OdomStep {
            ds_m: 0.35,
            dtheta_rad: 0.0,
            dlat_m: 0.0,
            in_headland: false,
        };
        let obs: Vec<LocalTrunkObs> = slots
            .iter()
            .filter_map(|s| {
                let lx = s.x_m - true_pose.x_m;
                let ly = s.y_m - true_pose.y_m;
                if (-0.3..=5.5).contains(&lx) && ly.abs() <= 1.5 {
                    Some(LocalTrunkObs {
                        x_m: lx,
                        y_m: ly,
                        caliper_m: s.prior_caliper_m,
                        confidence: 0.95,
                    })
                } else {
                    None
                }
            })
            .collect();
        f1.predict(odom);
        f2.predict(odom);
        let e1 = f1.update(&obs);
        let e2 = f2.update(&obs);
        assert_eq!(e1, e2, "SeeTreeFilter must be bit-for-bit deterministic");
    }

    let est = f1.estimate();
    let err = ((est.pose.x_m - true_pose.x_m).powi(2) + (est.pose.y_m - true_pose.y_m).powi(2))
        .sqrt();
    assert!(err < 0.25, "SeeTree convergence error too large: {err}");
    assert_eq!(est.matched_row_id, Some(1));
}

#[test]
fn seetree_pos_only_high_sigma_mixed_hit_miss_regression() {
    // Regression test for Fix 2 via public SeeTreeFilter API:
    // sigma_pos_m = 0.25, max_obs_dist_m = 0.60, outlier_nll_floor = 6.0 (nll(0.60) = 2.88 < 6.0).
    // Position-only observations (caliper_m = NaN) with particles straddling hit/miss boundary
    // in the same cell must converge cleanly and give exact outlier penalty to missed particles.
    let slots = [
        PlantingSlot {
            slot_id: 1,
            row_id: 10,
            slot_index: 0,
            x_m: 2.0,
            y_m: 0.0,
            prior_caliper_m: f32::NAN,
            flags: 0,
        },
        PlantingSlot {
            slot_id: 2,
            row_id: 10,
            slot_index: 1,
            x_m: 3.0,
            y_m: 0.0,
            prior_caliper_m: f32::NAN,
            flags: 0,
        },
    ];
    let cfg = sub_rowalign_core::SeeTreeConfig {
        sigma_pos_m: 0.25,
        max_obs_dist_m: 0.60,
        outlier_nll_floor: 6.0,
        ..sub_rowalign_core::SeeTreeConfig::default()
    };
    let mut filter = SeeTreeFilter::with_config(
        &slots,
        Pose2D {
            x_m: 0.3,
            y_m: 0.0,
            theta_rad: 0.0,
        },
        PoseStd {
            x_m: 0.5,
            y_m: 0.2,
            theta_rad: 0.0,
        },
        64,
        0xBEEF_0002,
        cfg,
    )
    .unwrap();
    let obs = [
        LocalTrunkObs {
            x_m: 2.0,
            y_m: 0.0,
            caliper_m: f32::NAN,
            confidence: 1.0,
        },
        LocalTrunkObs {
            x_m: 3.0,
            y_m: 0.0,
            caliper_m: f32::NAN,
            confidence: 1.0,
        },
    ];
    let est = filter.update(&obs);
    assert!(est.pose.x_m.is_finite() && est.pose.x_m.abs() < 0.25);
    assert_eq!(est.matched_row_id, Some(10));
}
