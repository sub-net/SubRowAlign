use std::collections::{HashMap, HashSet};

use sub_rowalign_core::{
    align_row, align_row_with_scratch, AlignConfig, AlignError, MatchStatus, PlantingSlot,
    RowAlignWorkspace, RowFrame, TrunkDetection, FLAG_EXPECTED_EMPTY,
};

struct TestRng(u64);

impl TestRng {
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
    /// Uniform in [0, 1).
    fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }
    /// Uniform in [-1, 1).
    fn next_signed(&mut self) -> f64 {
        2.0 * self.next_f64() - 1.0
    }
}

fn make_straight_row(
    row_id: u32,
    count: usize,
    spacing_m: f64,
    origin_x: f64,
    origin_y: f64,
    heading_rad: f64,
    prior_caliper_m: f32,
) -> Vec<PlantingSlot> {
    let tx = heading_rad.cos();
    let ty = heading_rad.sin();
    (0..count)
        .map(|k| PlantingSlot {
            slot_id: (row_id as u64) * 10_000 + (k as u64) + 1,
            row_id,
            slot_index: k as u32,
            x_m: origin_x + (k as f64) * spacing_m * tx,
            y_m: origin_y + (k as f64) * spacing_m * ty,
            prior_caliper_m,
            flags: 0,
        })
        .collect()
}

#[test]
fn orientation_asymmetric_landmarks_and_determinism() {
    // Diagonal row heading 35 deg CCW from +East in right-handed ENU.
    let heading = 35.0_f64.to_radians();
    let tx = heading.cos();
    let ty = heading.sin();
    // Left-of-forward unit normal: n_hat = (-ty, tx).
    let nx = -ty;
    let ny = tx;

    let slots = make_straight_row(1, 10, 1.0, 100.0, 200.0, heading, 0.09);
    let frame = RowFrame::from_slots(&slots).expect("valid row frame");

    // Verify >= 3 asymmetric landmarks:
    // 1. Start slot (index 0): on centerline, s = 0.0, n = 0.0.
    // 2. Off-center LEFT detection at slot 3 (+0.25 m left of forward travel).
    // 3. Off-center RIGHT detection at slot 7 (-0.30 m right of forward travel) adjacent to missing gap at slots 4..=6.
    let p0 = (slots[0].x_m, slots[0].y_m);
    let p_left = (slots[3].x_m + 0.25 * nx, slots[3].y_m + 0.25 * ny);
    let p_right = (slots[7].x_m - 0.30 * nx, slots[7].y_m - 0.30 * ny);

    let c0 = frame.project(p0.0, p0.1).unwrap();
    let c_left = frame.project(p_left.0, p_left.1).unwrap();
    let c_right = frame.project(p_right.0, p_right.1).unwrap();

    assert!(c0.along_track_m.abs() < 1e-9);
    assert!(c0.cross_track_m.abs() < 1e-9);
    assert!((c_left.along_track_m - 3.0).abs() < 1e-9);
    assert!((c_left.cross_track_m - 0.25).abs() < 1e-9);
    assert!((c_right.along_track_m - 7.0).abs() < 1e-9);
    assert!((c_right.cross_track_m - (-0.30)).abs() < 1e-9);

    let dets = vec![
        TrunkDetection {
            detection_id: 101,
            x_m: p0.0,
            y_m: p0.1,
            caliper_m: 0.09,
            confidence: 0.95,
        },
        TrunkDetection {
            detection_id: 102,
            x_m: p_left.0,
            y_m: p_left.1,
            caliper_m: 0.09,
            confidence: 0.95,
        },
        TrunkDetection {
            detection_id: 103,
            x_m: p_right.0,
            y_m: p_right.1,
            caliper_m: 0.09,
            confidence: 0.95,
        },
    ];

    let cfg = AlignConfig::default();
    let res_a = align_row(&slots, &dets, &cfg).expect("alignment succeeds");
    let res_b = align_row(&slots, &dets, &cfg).expect("deterministic repeat");

    // Bit-identical repeatability.
    assert_eq!(res_a, res_b);
    assert_eq!(res_a.assignments.len(), 3);
    assert!(res_a.unmatched_detection_ids.is_empty());

    // Exact slot assignments and signed cross_track_m / increasing along_track_m.
    assert_eq!(res_a.assignments[0].slot_id, slots[0].slot_id);
    assert!(res_a.assignments[0].along_track_m.abs() < 1e-4);
    assert!(res_a.assignments[0].cross_track_m.abs() < 1e-4);

    assert_eq!(res_a.assignments[1].slot_id, slots[3].slot_id);
    assert!((res_a.assignments[1].along_track_m - 3.0).abs() < 1e-4);
    assert!(
        (res_a.assignments[1].cross_track_m - 0.25).abs() < 1e-4,
        "left landmark must have positive cross_track_m"
    );

    assert_eq!(res_a.assignments[2].slot_id, slots[7].slot_id);
    assert!((res_a.assignments[2].along_track_m - 7.0).abs() < 1e-4);
    assert!(
        (res_a.assignments[2].cross_track_m - (-0.30)).abs() < 1e-4,
        "right landmark must have negative cross_track_m"
    );

    // Gap slots 4, 5, 6 must appear in missing_slot_ids.
    for gap_idx in [4usize, 5, 6] {
        assert!(res_a.missing_slot_ids.contains(&slots[gap_idx].slot_id));
    }

    // Reversing row direction must negate cross_track_m signs and invert along_track_m.
    let mut rev_slots = slots.clone();
    rev_slots.reverse();
    for (new_idx, slot) in rev_slots.iter_mut().enumerate() {
        slot.slot_index = new_idx as u32;
    }
    let rev_frame = RowFrame::from_slots(&rev_slots).expect("valid reversed frame");
    let rev_left = rev_frame.project(p_left.0, p_left.1).unwrap();
    let rev_right = rev_frame.project(p_right.0, p_right.1).unwrap();
    assert!((rev_left.along_track_m - 6.0).abs() < 1e-9);
    assert!((rev_left.cross_track_m - (-0.25)).abs() < 1e-9);
    assert!((rev_right.along_track_m - 2.0).abs() < 1e-9);
    assert!((rev_right.cross_track_m - 0.30).abs() < 1e-9);
}

#[test]
fn rejects_non_finite_and_invalid_inputs() {
    let valid_slots = make_straight_row(1, 5, 1.0, 0.0, 0.0, 0.0, 0.08);
    let cfg = AlignConfig::default();

    // Insufficient slots.
    assert_eq!(
        align_row(&valid_slots[..1], &[], &cfg),
        Err(AlignError::InsufficientSlots)
    );
    assert_eq!(align_row(&[], &[], &cfg), Err(AlignError::InsufficientSlots));

    // NaN / Inf in slot coordinates.
    let mut bad_slots = valid_slots.clone();
    bad_slots[2].x_m = f64::NAN;
    assert_eq!(
        align_row(&bad_slots, &[], &cfg),
        Err(AlignError::NonFiniteInput)
    );
    bad_slots[2].x_m = f64::INFINITY;
    assert_eq!(
        align_row(&bad_slots, &[], &cfg),
        Err(AlignError::NonFiniteInput)
    );

    // NaN / Inf in detection coordinates or confidence.
    let nan_det = TrunkDetection {
        detection_id: 1,
        x_m: f64::NAN,
        y_m: 0.0,
        caliper_m: 0.08,
        confidence: 0.9,
    };
    assert_eq!(
        align_row(&valid_slots, &[nan_det], &cfg),
        Err(AlignError::NonFiniteInput)
    );

    let inf_det = TrunkDetection {
        detection_id: 2,
        x_m: 1.0,
        y_m: f64::NEG_INFINITY,
        caliper_m: 0.08,
        confidence: 0.9,
    };
    assert_eq!(
        align_row(&valid_slots, &[inf_det], &cfg),
        Err(AlignError::NonFiniteInput)
    );

    // NaN caliper IS allowed (means unknown caliper), but Inf caliper is rejected.
    let unknown_caliper_det = TrunkDetection {
        detection_id: 3,
        x_m: 1.0,
        y_m: 0.0,
        caliper_m: f32::NAN,
        confidence: 0.9,
    };
    assert!(align_row(&valid_slots, &[unknown_caliper_det], &cfg).is_ok());

    let inf_caliper_det = TrunkDetection {
        detection_id: 4,
        x_m: 1.0,
        y_m: 0.0,
        caliper_m: f32::INFINITY,
        confidence: 0.9,
    };
    assert_eq!(
        align_row(&valid_slots, &[inf_caliper_det], &cfg),
        Err(AlignError::NonFiniteInput)
    );

    // RowFrame::project rejects NaN/Inf.
    let frame = RowFrame::from_slots(&valid_slots).unwrap();
    assert_eq!(frame.project(f64::NAN, 0.0), Err(AlignError::NonFiniteInput));
    assert_eq!(
        frame.project(0.0, f64::INFINITY),
        Err(AlignError::NonFiniteInput)
    );

    // Degenerate zero-length segment.
    let mut degen = valid_slots.clone();
    degen[2].x_m = degen[1].x_m;
    degen[2].y_m = degen[1].y_m;
    assert_eq!(
        align_row(&degen, &[], &cfg),
        Err(AlignError::DegenerateRowGeometry)
    );

    // Invalid config.
    let mut bad_cfg = cfg;
    bad_cfg.max_cross_track_m = -0.1;
    assert_eq!(
        align_row(&valid_slots, &[], &bad_cfg),
        Err(AlignError::InvalidConfig)
    );
}

#[test]
fn tight_spacing_0_9m_gap_stress_test() {
    // 200-tree rows at 0.9 m spacing, 15% random missing trees including explicit 3-tree
    // consecutive gaps, 10% spurious trellis-post detections, +/-1.8 m along-track GNSS bias,
    // +/-0.12 m per-trunk jitter, and +/-2.0 deg heading skew.
    // Gate: >= 98.5% precision, >= 98.0% recall, ZERO off-by-one cascade shifts after 3-tree gaps.
    // Scenarios cover both:
    // - realistic per-tree caliper variation (disambiguating periodic shifts even if row ends are missing),
    // - unknown/uniform calipers with row-end anchor trees present.
    let scenarios: [(u64, f64, f64, bool, bool); 4] = [
        (1001, 1.8, 2.0_f64.to_radians(), true, true),
        (2002, -1.8, -2.0_f64.to_radians(), true, true),
        (3003, 1.6, 2.0_f64.to_radians(), false, false),
        (4004, -1.5, -1.8_f64.to_radians(), false, false),
    ];

    let mut total_tp = 0usize;
    let mut total_fp = 0usize;
    let mut total_true_trees = 0usize;

    for (seed, gnss_bias_s, skew_rad, pivot_at_mid, varied_caliper) in scenarios {
        let mut rng = TestRng::new(seed);
        let n_slots = 200usize;
        let spacing = 0.9_f64;
        let row_heading = 12.0_f64.to_radians();
        let mut slots = make_straight_row(1, n_slots, spacing, 50.0, 120.0, row_heading, 0.085);
        if varied_caliper {
            for slot in &mut slots {
                slot.prior_caliper_m = 0.055 + 0.070 * (rng.next_f64() as f32);
            }
        } else {
            for slot in &mut slots {
                slot.prior_caliper_m = f32::NAN;
            }
        }

        // Explicit 3-tree consecutive gaps at indices 40..=42, 100..=102, 155..=157.
        let explicit_gaps: HashSet<usize> = [40, 41, 42, 100, 101, 102, 155, 156, 157]
            .into_iter()
            .collect();

        let mut missing_idx = explicit_gaps.clone();
        // Add random missing trees to reach ~15% (30 slots total).
        while missing_idx.len() < 30 {
            let idx = (rng.next_u64() as usize) % n_slots;
            // Keep flanking slots right after explicit 3-tree gaps present so we verify zero cascade shift.
            if matches!(idx, 39 | 43 | 44 | 99 | 103 | 104 | 154 | 158 | 159) {
                continue;
            }
            // When calipers are unknown and spacing is perfectly uniform, keep row-end anchors
            // present so global integer-slot shifts are mathematically identifiable.
            if !varied_caliper && (idx == 0 || idx == n_slots - 1) {
                continue;
            }
            missing_idx.insert(idx);
        }

        let pivot = if pivot_at_mid {
            (slots[n_slots / 2].x_m, slots[n_slots / 2].y_m)
        } else {
            (slots[0].x_m, slots[0].y_m)
        };
        let cos_s = skew_rad.cos();
        let sin_s = skew_rad.sin();
        let row_tx = row_heading.cos();
        let row_ty = row_heading.sin();
        let row_nx = -row_ty;
        let row_ny = row_tx;

        let apply_gnss_distortion = |x: f64, y: f64| -> (f64, f64) {
            let dx = x - pivot.0;
            let dy = y - pivot.1;
            let rx = pivot.0 + cos_s * dx - sin_s * dy;
            let ry = pivot.1 + sin_s * dx + cos_s * dy;
            (rx + gnss_bias_s * row_tx, ry + gnss_bias_s * row_ty)
        };

        let mut dets = Vec::new();
        let mut truth: HashMap<u64, u64> = HashMap::new(); // det_id -> slot_id
        let mut next_det_id = 1u64;

        for (idx, slot) in slots.iter().enumerate() {
            if missing_idx.contains(&idx) {
                continue;
            }
            let jitter_s = 0.12 * rng.next_signed();
            let jitter_n = 0.12 * rng.next_signed();
            let x_true = slot.x_m + jitter_s * row_tx + jitter_n * row_nx;
            let y_true = slot.y_m + jitter_s * row_ty + jitter_n * row_ny;
            let (x_obs, y_obs) = apply_gnss_distortion(x_true, y_true);

            let det_id = next_det_id;
            next_det_id += 1;
            let obs_cal = if varied_caliper {
                (slot.prior_caliper_m + 0.006 * (rng.next_signed() as f32)).max(0.02)
            } else {
                f32::NAN
            };
            dets.push(TrunkDetection {
                detection_id: det_id,
                x_m: x_obs,
                y_m: y_obs,
                caliper_m: obs_cal,
                confidence: 0.90,
            });
            truth.insert(det_id, slot.slot_id);
        }

        // Add 10% spurious trellis-post detections (20 posts, off-grid along row and/or laterally offset).
        let n_spurious = 20usize;
        for p in 0..n_spurious {
            let base_idx = ((p * 9 + 3) % (n_slots - 2)) as f64;
            // Trellis posts typically sit mid-bay (offset ~0.45 m from trunk) or laterally displaced.
            let s_pos = (base_idx + 0.45 + 0.06 * rng.next_signed()) * spacing;
            let n_pos = if p % 3 == 0 {
                0.35 * if p % 2 == 0 { 1.0 } else { -1.0 }
            } else {
                0.15 * rng.next_signed()
            };
            let x_true = slots[0].x_m + s_pos * row_tx + n_pos * row_nx;
            let y_true = slots[0].y_m + s_pos * row_ty + n_pos * row_ny;
            let (x_obs, y_obs) = apply_gnss_distortion(x_true, y_true);

            let det_id = next_det_id;
            next_det_id += 1;
            dets.push(TrunkDetection {
                detection_id: det_id,
                x_m: x_obs,
                y_m: y_obs,
                caliper_m: 0.055,
                confidence: 0.80,
            });
        }

        let cfg = AlignConfig::default();
        let res = align_row(&slots, &dets, &cfg).expect("stress alignment succeeds");

        // Verify heading skew was recovered accurately (within 0.15 deg).
        let expected_corr = -skew_rad;
        assert!(
            ((res.row_heading_residual_rad as f64) - expected_corr).abs() < 0.003,
            "seed {seed}: heading residual {} vs expected {}",
            res.row_heading_residual_rad,
            expected_corr
        );

        let mut tp = 0usize;
        let mut fp = 0usize;
        let mut assigned_by_slot: HashMap<u64, u64> = HashMap::new();
        for a in &res.assignments {
            assigned_by_slot.insert(a.slot_id, a.detection_id);
            match truth.get(&a.detection_id) {
                Some(&expected_slot) if expected_slot == a.slot_id => tp += 1,
                _ => fp += 1,
            }
        }

        let precision = tp as f64 / (tp + fp) as f64;
        let recall = tp as f64 / truth.len() as f64;
        assert!(
            precision >= 0.985,
            "seed {seed}: precision {:.4} < 0.985 (tp={tp}, fp={fp})",
            precision
        );
        assert!(
            recall >= 0.980,
            "seed {seed}: recall {:.4} < 0.980 (tp={tp}, truth={})",
            recall,
            truth.len()
        );

        // Verify ZERO off-by-one cascade shifts immediately after every 3-tree consecutive gap!
        for after_gap_idx in [43usize, 44, 103, 104, 158, 159] {
            let slot_id = slots[after_gap_idx].slot_id;
            let assigned_det = assigned_by_slot
                .get(&slot_id)
                .copied()
                .unwrap_or_else(|| panic!("seed {seed}: slot {after_gap_idx} after 3-tree gap was missed"));
            assert_eq!(
                truth.get(&assigned_det).copied(),
                Some(slot_id),
                "seed {seed}: off-by-one shift at slot {after_gap_idx} after 3-tree gap"
            );
        }

        // All 9 explicit 3-tree gap slots must be reported missing.
        for &gap_idx in &explicit_gaps {
            assert!(
                res.missing_slot_ids.contains(&slots[gap_idx].slot_id),
                "seed {seed}: gap slot {gap_idx} not in missing_slot_ids"
            );
        }

        total_tp += tp;
        total_fp += fp;
        total_true_trees += truth.len();
    }

    let agg_prec = total_tp as f64 / (total_tp + total_fp) as f64;
    let agg_rec = total_tp as f64 / total_true_trees as f64;
    assert!(agg_prec >= 0.985, "aggregate precision {agg_prec:.4} < 0.985");
    assert!(agg_rec >= 0.980, "aggregate recall {agg_rec:.4} < 0.980");
}

#[test]
fn replant_detection_50_percent_caliper_drop() {
    let mut rng = TestRng::new(777);
    let slots = make_straight_row(2, 40, 0.95, 10.0, 20.0, 0.1, 0.10);
    let replant_indices: [usize; 5] = [4, 11, 19, 27, 35];
    let replant_set: HashSet<usize> = replant_indices.iter().copied().collect();

    let shift_x = 1.2 * 0.1_f64.cos();
    let shift_y = 1.2 * 0.1_f64.sin();

    let mut dets = Vec::new();
    for (idx, slot) in slots.iter().enumerate() {
        let cal = if replant_set.contains(&idx) {
            0.05 // 50% caliper drop (> 35% default replant_drop_ratio)
        } else {
            0.10 + 0.004 * (rng.next_signed() as f32)
        };
        dets.push(TrunkDetection {
            detection_id: 500 + idx as u64,
            x_m: slot.x_m - shift_x + 0.04 * rng.next_signed(),
            y_m: slot.y_m - shift_y + 0.04 * rng.next_signed(),
            caliper_m: cal,
            confidence: 0.95,
        });
    }

    let res = align_row(&slots, &dets, &AlignConfig::default()).expect("replant align succeeds");
    assert_eq!(res.assignments.len(), 40);

    let mut flagged_replants = Vec::new();
    for a in &res.assignments {
        if a.status == MatchStatus::SuspectedReplant {
            flagged_replants.push(a.slot_id);
        } else {
            assert_eq!(a.status, MatchStatus::Matched);
        }
    }

    let expected_replant_ids: Vec<u64> = replant_indices
        .iter()
        .map(|&i| slots[i].slot_id)
        .collect();
    assert_eq!(
        flagged_replants, expected_replant_ids,
        "must detect 5/5 suspected replants with exact slot_ids"
    );
}

#[test]
fn expected_empty_flag_and_out_of_corridor_rejection() {
    let mut slots = make_straight_row(3, 12, 1.0, 0.0, 0.0, 0.0, 0.08);
    slots[5].flags = FLAG_EXPECTED_EMPTY;

    let mut dets: Vec<TrunkDetection> = slots
        .iter()
        .enumerate()
        .filter(|&(i, _)| i != 5)
        .map(|(i, s)| TrunkDetection {
            detection_id: i as u64 + 1,
            x_m: s.x_m,
            y_m: s.y_m,
            caliper_m: 0.08,
            confidence: 0.9,
        })
        .collect();

    // Adjacent-row bleed 2.5 m off centerline -> must be rejected into unmatched_detection_ids.
    dets.push(TrunkDetection {
        detection_id: 999,
        x_m: 5.0,
        y_m: 2.5,
        caliper_m: 0.08,
        confidence: 0.9,
    });

    let res = align_row(&slots, &dets, &AlignConfig::default()).unwrap();
    assert_eq!(res.assignments.len(), 11);
    assert_eq!(res.missing_slot_ids, vec![slots[5].slot_id]);
    assert_eq!(res.unmatched_detection_ids, vec![999]);
}

#[test]
fn curved_polyline_row_alignment() {
    // Gently curving row (quarter arc, radius 80 m, 40 trees at 0.9 m arc spacing).
    let radius = 80.0_f64;
    let spacing = 0.9_f64;
    let n = 40usize;
    let slots: Vec<PlantingSlot> = (0..n)
        .map(|k| {
            let ang = (k as f64) * spacing / radius;
            PlantingSlot {
                slot_id: 9000 + k as u64,
                row_id: 9,
                slot_index: k as u32,
                x_m: radius * ang.sin(),
                y_m: radius * (1.0 - ang.cos()),
                prior_caliper_m: 0.09,
                flags: 0,
            }
        })
        .collect();

    let dets: Vec<TrunkDetection> = slots
        .iter()
        .enumerate()
        .filter(|&(k, _)| k != 15 && k != 16)
        .map(|(k, s)| TrunkDetection {
            detection_id: 100 + k as u64,
            x_m: s.x_m,
            y_m: s.y_m,
            caliper_m: 0.09,
            confidence: 0.95,
        })
        .collect();

    let res = align_row(&slots, &dets, &AlignConfig::default()).unwrap();
    assert_eq!(res.assignments.len(), n - 2);
    assert_eq!(res.missing_slot_ids, vec![slots[15].slot_id, slots[16].slot_id]);
    for a in &res.assignments {
        assert_eq!(a.slot_id, 9000 + (a.detection_id - 100));
    }
}

#[test]
fn batch_performance_sanity() {
    // Verify fast execution; in release mode enforce the full 18,892-slot < 150 ms gate,
    // while in debug mode run a smaller 10-row sanity check so `cargo test` stays snappy.
    let (num_rows, trees_per_row) = if cfg!(debug_assertions) {
        (10usize, 190usize)
    } else {
        (100usize, 189usize) // 18,900 slots >= 18,892
    };

    let mut rows = Vec::with_capacity(num_rows);
    let mut rng = TestRng::new(4242);
    for r in 0..num_rows {
        let slots = make_straight_row(r as u32 + 1, trees_per_row, 0.9, 0.0, (r as f64) * 3.2, 0.0, 0.085);
        let mut dets = Vec::with_capacity(trees_per_row);
        for (k, s) in slots.iter().enumerate() {
            if rng.next_f64() < 0.12 {
                continue;
            }
            dets.push(TrunkDetection {
                detection_id: (r as u64) * 1000 + k as u64 + 1,
                x_m: s.x_m + 1.1 + 0.08 * rng.next_signed(),
                y_m: s.y_m + 0.08 * rng.next_signed(),
                caliper_m: 0.085,
                confidence: 0.9,
            });
        }
        rows.push((slots, dets));
    }

    let cfg = AlignConfig::default();
    let t0 = std::time::Instant::now();
    let mut total_assigned = 0usize;
    for (slots, dets) in &rows {
        let res = align_row(slots, dets, &cfg).unwrap();
        total_assigned += res.assignments.len();
    }
    let elapsed = t0.elapsed();
    assert!(total_assigned > (num_rows * trees_per_row * 7) / 10);

    #[cfg(not(debug_assertions))]
    assert!(
        elapsed.as_millis() < 150,
        "18,900-slot batch took {:?}, exceeds 150 ms gate",
        elapsed
    );
    let _ = elapsed;
}

#[test]
fn torture_curved_row_5gap_18pct_spurious_2_8m_drift_3deg_skew() {
    // Torture scenarios: curved polyline rows (radius 180 m, 200 trees at 0.9 m spacing),
    // 20% missing trees including explicit 5-tree consecutive gaps, 18% spurious trellis posts,
    // +/-2.8 m along-track GNSS drift, +/-0.14 m per-trunk jitter, and +/-3.0 deg heading skew.
    // Also verifies `align_row_with_scratch` is bit-identical to `align_row` across rows.
    let scenarios: [(u64, f64, f64, f64); 4] = [
        (9101, 2.8, 3.0_f64.to_radians(), 180.0),
        (9202, -2.8, -3.0_f64.to_radians(), 180.0),
        (9303, 2.6, -2.8_f64.to_radians(), 140.0),
        (9404, -2.5, 2.9_f64.to_radians(), 220.0),
    ];

    let mut ws = RowAlignWorkspace::with_capacity(200, 240);
    let mut total_tp = 0usize;
    let mut total_fp = 0usize;
    let mut total_true = 0usize;

    for (seed, gnss_bias_s, skew_rad, radius) in scenarios {
        let mut rng = TestRng::new(seed);
        let n_slots = 200usize;
        let spacing = 0.9_f64;

        let mut slots = Vec::with_capacity(n_slots);
        for k in 0..n_slots {
            let ang = (k as f64) * spacing / radius;
            let lat_jit = 0.02 * rng.next_signed();
            let nx = -ang.sin();
            let ny = ang.cos();
            slots.push(PlantingSlot {
                slot_id: 50_000 + (k as u64) + 1,
                row_id: 5,
                slot_index: k as u32,
                x_m: radius * ang.sin() + lat_jit * nx,
                y_m: radius * (1.0 - ang.cos()) + lat_jit * ny,
                prior_caliper_m: 0.055 + 0.085 * (rng.next_f64() as f32),
                flags: 0,
            });
        }

        // Explicit 5-tree consecutive gaps at 45..=49 and 125..=129.
        let explicit_gaps: HashSet<usize> = [45, 46, 47, 48, 49, 125, 126, 127, 128, 129]
            .into_iter()
            .collect();
        let mut missing_idx = explicit_gaps.clone();
        while missing_idx.len() < 40 {
            let idx = (rng.next_u64() as usize) % n_slots;
            if matches!(idx, 0 | 1 | 44 | 50 | 51 | 124 | 130 | 131 | 198 | 199) {
                continue;
            }
            missing_idx.insert(idx);
        }

        let mid = &slots[n_slots / 2];
        let mid_ang = ((n_slots / 2) as f64) * spacing / radius;
        let mid_tx = mid_ang.cos();
        let mid_ty = mid_ang.sin();
        let cos_s = skew_rad.cos();
        let sin_s = skew_rad.sin();

        let apply_distortion = |x: f64, y: f64| -> (f64, f64) {
            let dx = x - mid.x_m;
            let dy = y - mid.y_m;
            let rx = mid.x_m + cos_s * dx - sin_s * dy;
            let ry = mid.y_m + sin_s * dx + cos_s * dy;
            (rx + gnss_bias_s * mid_tx, ry + gnss_bias_s * mid_ty)
        };

        let mut dets = Vec::new();
        let mut truth: HashMap<u64, u64> = HashMap::new();
        let mut next_det_id = 1u64;

        for (idx, slot) in slots.iter().enumerate() {
            if missing_idx.contains(&idx) {
                continue;
            }
            let ang = (idx as f64) * spacing / radius;
            let tx = ang.cos();
            let ty = ang.sin();
            let nx = -ty;
            let ny = tx;
            let js = 0.14 * rng.next_signed();
            let jn = 0.14 * rng.next_signed();
            let (x_obs, y_obs) = apply_distortion(
                slot.x_m + js * tx + jn * nx,
                slot.y_m + js * ty + jn * ny,
            );
            let det_id = next_det_id;
            next_det_id += 1;
            dets.push(TrunkDetection {
                detection_id: det_id,
                x_m: x_obs,
                y_m: y_obs,
                caliper_m: (slot.prior_caliper_m + 0.008 * (rng.next_signed() as f32)).max(0.02),
                confidence: 0.90,
            });
            truth.insert(det_id, slot.slot_id);
        }

        // Add ~18% spurious trellis posts (36 posts off-grid along curve).
        let n_spurious = 36usize;
        for p in 0..n_spurious {
            let base_idx = ((p * 5 + 4) % (n_slots - 2)) as f64;
            let s_pos = (base_idx + 0.45 + 0.05 * rng.next_signed()) * spacing;
            let ang = s_pos / radius;
            let nx = -ang.sin();
            let ny = ang.cos();
            let n_pos = if p % 2 == 0 {
                0.32 * if p % 4 == 0 { 1.0 } else { -1.0 }
            } else {
                0.16 * rng.next_signed()
            };
            let (x_obs, y_obs) = apply_distortion(
                radius * ang.sin() + n_pos * nx,
                radius * (1.0 - ang.cos()) + n_pos * ny,
            );
            let det_id = next_det_id;
            next_det_id += 1;
            dets.push(TrunkDetection {
                detection_id: det_id,
                x_m: x_obs,
                y_m: y_obs,
                caliper_m: 0.055,
                confidence: 0.78,
            });
        }

        let cfg = AlignConfig::default();
        let res_ws = align_row_with_scratch(&slots, &dets, &cfg, &mut ws)
            .expect("torture workspace alignment succeeds");
        let res_direct = align_row(&slots, &dets, &cfg).expect("torture direct alignment succeeds");
        assert_eq!(
            res_ws, res_direct,
            "seed {seed}: align_row_with_scratch must be bit-identical to align_row"
        );

        let mut tp = 0usize;
        let mut fp = 0usize;
        let mut assigned_by_slot: HashMap<u64, u64> = HashMap::new();
        for a in &res_ws.assignments {
            assigned_by_slot.insert(a.slot_id, a.detection_id);
            match truth.get(&a.detection_id) {
                Some(&expected) if expected == a.slot_id => tp += 1,
                _ => fp += 1,
            }
        }

        let precision = tp as f64 / (tp + fp) as f64;
        let recall = tp as f64 / truth.len() as f64;
        assert!(
            precision >= 0.99,
            "seed {seed}: torture precision {:.4} < 0.99 (tp={tp}, fp={fp}, shift={:.3}, heading_deg={:.3}, inlier_ratio={:.3}, first={:?})",
            precision,
            res_ws.row_shift_m,
            (res_ws.row_heading_residual_rad as f64).to_degrees(),
            res_ws.inlier_ratio,
            res_ws.assignments.iter().take(3).map(|a| (a.detection_id, a.slot_id, truth.get(&a.detection_id))).collect::<Vec<_>>()
        );
        assert!(
            recall >= 0.99,
            "seed {seed}: torture recall {:.4} < 0.99 (tp={tp}, truth={})",
            recall,
            truth.len()
        );

        // Zero cascade shifts after every 5-tree consecutive gap.
        for after_gap_idx in [50usize, 51, 130, 131] {
            let slot_id = slots[after_gap_idx].slot_id;
            let assigned_det = assigned_by_slot
                .get(&slot_id)
                .copied()
                .unwrap_or_else(|| panic!("seed {seed}: slot {after_gap_idx} after 5-tree gap missed"));
            assert_eq!(
                truth.get(&assigned_det).copied(),
                Some(slot_id),
                "seed {seed}: cascade shift at slot {after_gap_idx} after 5-tree gap"
            );
        }

        for &gap_idx in &explicit_gaps {
            assert!(
                res_ws.missing_slot_ids.contains(&slots[gap_idx].slot_id),
                "seed {seed}: 5-gap slot {gap_idx} not in missing_slot_ids"
            );
        }

        total_tp += tp;
        total_fp += fp;
        total_true += truth.len();
    }

    let agg_prec = total_tp as f64 / (total_tp + total_fp) as f64;
    let agg_rec = total_tp as f64 / total_true as f64;
    assert!(agg_prec >= 0.99, "torture agg precision {agg_prec:.4} < 0.99");
    assert!(agg_rec >= 0.99, "torture agg recall {agg_rec:.4} < 0.99");
}

#[test]
fn bent_row_clamped_interior_vertex_rejects_corridor_bypass() {
    // Fix 1 regression: L-shaped bent row (0,0)-(10,0)-(10,10).
    let slots = [
        PlantingSlot {
            slot_id: 1,
            row_id: 1,
            slot_index: 0,
            x_m: 0.0,
            y_m: 0.0,
            prior_caliper_m: 0.09,
            flags: 0,
        },
        PlantingSlot {
            slot_id: 2,
            row_id: 1,
            slot_index: 1,
            x_m: 10.0,
            y_m: 0.0,
            prior_caliper_m: 0.09,
            flags: 0,
        },
        PlantingSlot {
            slot_id: 3,
            row_id: 1,
            slot_index: 2,
            x_m: 10.0,
            y_m: 10.0,
            prior_caliper_m: 0.09,
            flags: 0,
        },
    ];
    let frame = RowFrame::from_slots(&slots).unwrap();

    // Detection at (15.0, -0.2) is ~5.0 m from the bend vertex (10, 0), NOT 0.2 m!
    let proj = frame.project(15.0, -0.2).unwrap();
    let expected_dist = (5.0_f64.powi(2) + 0.2_f64.powi(2)).sqrt();
    assert!(
        (proj.cross_track_m.abs() - expected_dist).abs() < 1e-6,
        "clamped interior vertex must report Euclidean distance ~5.004 m, got {}",
        proj.cross_track_m
    );
    assert!(proj.cross_track_m < 0.0);

    // Outer-end extrapolation must remain preserved past both ends of the row.
    let before_start = frame.project(-1.5, 0.25).unwrap();
    assert!((before_start.along_track_m - (-1.5)).abs() < 1e-9);
    assert!((before_start.cross_track_m - 0.25).abs() < 1e-9);
    let after_end = frame.project(10.2, 12.5).unwrap();
    assert!((after_end.along_track_m - 22.5).abs() < 1e-9);
    assert!((after_end.cross_track_m - (-0.2)).abs() < 1e-9);

    // In align_row with max_cross_track_m = 0.75, (15.0, -0.2) MUST be rejected!
    let dets = [
        TrunkDetection {
            detection_id: 101,
            x_m: 0.0,
            y_m: 0.0,
            caliper_m: 0.09,
            confidence: 0.95,
        },
        TrunkDetection {
            detection_id: 102,
            x_m: 10.0,
            y_m: 0.0,
            caliper_m: 0.09,
            confidence: 0.95,
        },
        TrunkDetection {
            detection_id: 103,
            x_m: 10.0,
            y_m: 10.0,
            caliper_m: 0.09,
            confidence: 0.95,
        },
        TrunkDetection {
            detection_id: 999,
            x_m: 15.0,
            y_m: -0.2,
            caliper_m: 0.09,
            confidence: 0.95,
        },
    ];
    let cfg = AlignConfig {
        max_cross_track_m: 0.75,
        ..AlignConfig::default()
    };
    let res = align_row(&slots, &dets, &cfg).expect("L-row alignment succeeds");
    assert!(
        res.unmatched_detection_ids.contains(&999),
        "outlier (15.0, -0.2) must be rejected outside 0.75 m corridor, assignments={:?}",
        res.assignments
    );
    assert_eq!(res.assignments.len(), 3);
}

#[test]
fn large_spacing_50m_does_not_panic() {
    // Fix 4 regression: spacing_m > 40.0 m previously panicked in `.clamp(spacing_m, 40.0)`.
    let slots = make_straight_row(1, 10, 50.0, 0.0, 0.0, 0.0, 0.12);
    let skew = 1.5_f64.to_radians();
    let (s_sk, c_sk) = skew.sin_cos();
    let mid_x = slots[5].x_m;
    let dets: Vec<TrunkDetection> = slots
        .iter()
        .enumerate()
        .map(|(k, s)| {
            let dx = s.x_m - mid_x;
            TrunkDetection {
                detection_id: k as u64 + 1,
                x_m: mid_x + c_sk * dx,
                y_m: s_sk * dx,
                caliper_m: 0.12,
                confidence: 0.95,
            }
        })
        .collect();

    let cfg = AlignConfig {
        nominal_spacing_m: 50.0,
        max_shift_m: 10.0,
        ..AlignConfig::default()
    };
    let res = align_row(&slots, &dets, &cfg).expect("50 m spacing row succeeds without panic");
    assert_eq!(res.assignments.len(), 10);

    // Also test inferred spacing (nominal_spacing_m = 0.0).
    let cfg_auto = AlignConfig {
        nominal_spacing_m: 0.0,
        max_shift_m: 10.0,
        ..AlignConfig::default()
    };
    let res_auto = align_row(&slots, &dets, &cfg_auto).expect("auto 50 m spacing succeeds");
    assert_eq!(res_auto.assignments.len(), 10);
}

#[test]
fn uncapped_graph_knn_u32_max_completes_without_oom() {
    // Fix 5 regression: graph_knn = u32::MAX must cap effective k and never OOM.
    let slots = make_straight_row(1, 10, 1.0, 0.0, 0.0, 0.0, 0.09);
    let dets: Vec<TrunkDetection> = slots
        .iter()
        .enumerate()
        .map(|(k, s)| TrunkDetection {
            detection_id: k as u64 + 1,
            x_m: s.x_m + 0.02,
            y_m: s.y_m,
            caliper_m: 0.09,
            confidence: 0.95,
        })
        .collect();
    let cfg = AlignConfig {
        graph_knn: u32::MAX,
        ..AlignConfig::default()
    };
    let res = align_row(&slots, &dets, &cfg).expect("graph_knn = u32::MAX succeeds");
    assert_eq!(res.assignments.len(), 10);
}

#[test]
fn se2_never_exceeds_max_shift_m() {
    // Fix 6 regression: even when detections are shifted past `max_shift_m` with heading skew
    // (on both straight and curved rows), `align_row` must NEVER return `|row_shift_m| > max_shift_m`.
    let max_shift = 1.0_f64;
    let cfg = AlignConfig {
        max_shift_m: max_shift,
        max_heading_skew_rad: 0.12,
        enable_se2_ransac: true,
        ..AlignConfig::default()
    };

    // Case 1: Straight row, detections shifted by +4.0 m and skewed by 2.5 deg.
    let slots = make_straight_row(1, 30, 1.0, 0.0, 0.0, 0.0, 0.09);
    let skew = 2.5_f64.to_radians();
    let (sk_s, sk_c) = skew.sin_cos();
    let mid_x = slots[15].x_m;
    let dets: Vec<TrunkDetection> = slots[5..25]
        .iter()
        .enumerate()
        .map(|(k, s)| {
            let dx = s.x_m - mid_x - 4.0;
            TrunkDetection {
                detection_id: k as u64 + 1,
                x_m: mid_x + sk_c * dx,
                y_m: sk_s * dx,
                caliper_m: 0.09,
                confidence: 0.95,
            }
        })
        .collect();
    let res = align_row(&slots, &dets, &cfg).unwrap();
    assert!(
        (res.row_shift_m as f64).abs() <= max_shift + 1e-6,
        "straight row SE(2) violated max_shift_m={max_shift}: got {}",
        res.row_shift_m
    );

    // Case 2: Curved row (triggers curved arc alias disambiguation), shifted by -3.0 m.
    let radius = 60.0_f64;
    let curved_slots: Vec<PlantingSlot> = (0..40)
        .map(|k| {
            let ang = (k as f64) * 1.0 / radius;
            PlantingSlot {
                slot_id: 2000 + k as u64,
                row_id: 2,
                slot_index: k as u32,
                x_m: radius * ang.sin(),
                y_m: radius * (1.0 - ang.cos()),
                prior_caliper_m: 0.06 + 0.002 * (k as f32),
                flags: 0,
            }
        })
        .collect();
    let curved_dets: Vec<TrunkDetection> = (5..35)
        .map(|k| {
            let ang = ((k as f64) + 3.0) * 1.0 / radius;
            TrunkDetection {
                detection_id: 3000 + k as u64,
                x_m: radius * ang.sin(),
                y_m: radius * (1.0 - ang.cos()),
                caliper_m: curved_slots[k].prior_caliper_m,
                confidence: 0.95,
            }
        })
        .collect();
    let res_curved = align_row(&curved_slots, &curved_dets, &cfg).unwrap();
    assert!(
        (res_curved.row_shift_m as f64).abs() <= max_shift + 1e-6,
        "curved row SE(2) violated max_shift_m={max_shift}: got {}",
        res_curved.row_shift_m
    );
}

#[test]
fn skipped_1d_ransac_is_retried_when_se2_fails() {
    // Fix 7 regression: 3 in-corridor detections shifted by +2.45 m plus 5 far-away outliers.
    // `cand_1d_count = 3` out of 8 total (< 60%) skips Part A on the skewed fast path, while
    // `cand_se2.len() = 3 < 4` causes SE(2) to return `None`. The fallback MUST retry 1D RANSAC
    // and recover the +2.45 m shift instead of returning 0.0!
    let mut slots = make_straight_row(1, 20, 1.0, 0.0, 0.0, 0.0, 0.05);
    for idx in [5usize, 10, 15] {
        slots[idx].prior_caliper_m = 0.14;
    }
    let mut dets = vec![
        TrunkDetection {
            detection_id: 1,
            x_m: 2.55, // true slot 5 (x=5.0), so shift = +2.45 m (0.0 shift has 0 inliers)
            y_m: 0.02,
            caliper_m: 0.14,
            confidence: 0.95,
        },
        TrunkDetection {
            detection_id: 2,
            x_m: 7.55, // true slot 10 (x=10.0)
            y_m: -0.02,
            caliper_m: 0.14,
            confidence: 0.95,
        },
        TrunkDetection {
            detection_id: 3,
            x_m: 12.55, // true slot 15 (x=15.0)
            y_m: 0.01,
            caliper_m: 0.14,
            confidence: 0.95,
        },
    ];
    for k in 0..5u64 {
        dets.push(TrunkDetection {
            detection_id: 100 + k,
            x_m: 2.0 + k as f64 * 3.0,
            y_m: 80.0, // far outside max_raw_n so cand_se2 drops all 5
            caliper_m: 0.09,
            confidence: 0.5,
        });
    }

    let cfg = AlignConfig {
        max_shift_m: 3.5,
        enable_se2_ransac: true,
        ..AlignConfig::default()
    };
    let res = align_row(&slots, &dets, &cfg).expect("1D fallback succeeds");
    assert!(
        (res.row_shift_m - 2.45).abs() < 0.05,
        "expected 1D retry to recover +2.45 m shift, got {}",
        res.row_shift_m
    );
    assert_eq!(res.assignments.len(), 3);
    assert_eq!(res.assignments[0].slot_id, slots[5].slot_id);
    assert_eq!(res.assignments[1].slot_id, slots[10].slot_id);
    assert_eq!(res.assignments[2].slot_id, slots[15].slot_id);
}

#[test]
fn tiny_f64_tolerances_never_underflow_to_nan() {
    // Fix 11 regression: tiny positive f64 tolerances (1e-50) must be rejected cleanly by
    // `align_row`, and direct calls to `NeighborhoodGraph::topology_score` / `dtw::align_sequence`
    // must never produce `0 * inf = NaN` or drop exact matches.
    let slots = make_straight_row(1, 5, 1.0, 0.0, 0.0, 0.0, 0.09);
    let dets: Vec<TrunkDetection> = slots
        .iter()
        .enumerate()
        .map(|(k, s)| TrunkDetection {
            detection_id: k as u64 + 1,
            x_m: s.x_m,
            y_m: s.y_m,
            caliper_m: 0.09,
            confidence: 0.95,
        })
        .collect();

    let tiny_graph_tol = AlignConfig {
        graph_edge_tol_m: 1e-50,
        ..AlignConfig::default()
    };
    assert_eq!(
        align_row(&slots, &dets, &tiny_graph_tol),
        Err(AlignError::InvalidConfig)
    );

    let tiny_cal_sigma = AlignConfig {
        caliper_sigma_m: 1e-50,
        ..AlignConfig::default()
    };
    assert_eq!(
        align_row(&slots, &dets, &tiny_cal_sigma),
        Err(AlignError::InvalidConfig)
    );

    let tiny_cross = AlignConfig {
        max_cross_track_m: 1e-50,
        ..AlignConfig::default()
    };
    assert_eq!(
        align_row(&slots, &dets, &tiny_cross),
        Err(AlignError::InvalidConfig)
    );

    // Direct stage calls with graph_edge_tol_m = 1e-50 must stay NaN-free and keep exact matches.
    let frame = RowFrame::from_slots(&slots).unwrap();
    let aligned: Vec<sub_rowalign_core::graph::AlignedDetection> = dets
        .iter()
        .enumerate()
        .map(|(k, &det)| sub_rowalign_core::graph::AlignedDetection {
            det,
            s_m: k as f64,
            n_m: 0.0,
        })
        .collect();
    let graph = sub_rowalign_core::graph::NeighborhoodGraph::build(&aligned, &tiny_graph_tol);
    let score = graph.topology_score(2, 2, &frame, &tiny_graph_tol);
    assert!(score.is_finite() && (score - 1.0).abs() < 1e-9, "score={score}");
    let dtw_out =
        sub_rowalign_core::dtw::align_sequence(&frame, &aligned, &graph, &tiny_graph_tol, 1.0);
    assert_eq!(dtw_out.assignments.len(), 5);
    for a in &dtw_out.assignments {
        assert!(a.graph_score.is_finite() && a.margin_to_next_m.is_finite());
    }
}

#[test]
fn graph_exact_radius_boundary_matches_between_k4_and_k5() {
    // Fix 13 regression: exact-distance neighbor `d == graph_max_edge_m` must be included by
    // both the fixed `k <= 4` path and the dynamic `k > 4` path.
    let slots = make_straight_row(1, 3, 2.0, 0.0, 0.0, 0.0, 0.09);
    let frame = RowFrame::from_slots(&slots).unwrap();
    let aligned: Vec<sub_rowalign_core::graph::AlignedDetection> = slots
        .iter()
        .enumerate()
        .map(|(k, s)| sub_rowalign_core::graph::AlignedDetection {
            det: TrunkDetection {
                detection_id: k as u64 + 1,
                x_m: s.x_m,
                y_m: s.y_m,
                caliper_m: 0.09,
                confidence: 1.0,
            },
            s_m: k as f64 * 2.0,
            n_m: 0.0,
        })
        .collect();

    let cfg_k4 = AlignConfig {
        graph_knn: 4,
        graph_max_edge_m: 2.0,
        ..AlignConfig::default()
    };
    let cfg_k5 = AlignConfig {
        graph_knn: 5,
        graph_max_edge_m: 2.0,
        ..AlignConfig::default()
    };
    let g4 = sub_rowalign_core::graph::NeighborhoodGraph::build(&aligned, &cfg_k4);
    let g5 = sub_rowalign_core::graph::NeighborhoodGraph::build(&aligned, &cfg_k5);
    // Exact neighbor at d == 2.0 m yields topology_score == 1.0 (not 0.5 for empty edges).
    let s4 = g4.topology_score(1, 1, &frame, &cfg_k4);
    let s5 = g5.topology_score(1, 1, &frame, &cfg_k5);
    assert!((s4 - 1.0).abs() < 1e-9, "k=4 excluded exact boundary: s4={s4}");
    assert!((s5 - 1.0).abs() < 1e-9, "k=5 boundary mismatch: s5={s5}");
}
