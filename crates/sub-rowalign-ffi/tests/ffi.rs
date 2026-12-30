use std::ffi::CStr;
use std::mem::MaybeUninit;
use std::ptr;

use sub_rowalign::{
    sub_rowalign_align_row, sub_rowalign_default_config, sub_rowalign_last_error,
    sub_rowalign_result_free, sub_rowalign_version, sub_seetree_default_config,
    sub_seetree_estimate, sub_seetree_free, sub_seetree_new, sub_seetree_new_with_config,
    sub_seetree_particle_count, sub_seetree_predict, sub_seetree_update, SubLocalTrunkObs,
    SubOdomStep, SubPlantingSlot, SubPose2D, SubPoseEstimate, SubPoseStd, SubRowAlignResult,
    SubStatus, SubTrunkDetection,
};

fn sample_slots() -> Vec<SubPlantingSlot> {
    (0..10u32)
        .map(|i| SubPlantingSlot {
            slot_id: 100 + u64::from(i),
            row_id: 1,
            slot_index: i,
            x_m: f64::from(i) * 1.0,
            y_m: 0.0,
            prior_caliper_m: 0.08,
            flags: 0,
            _reserved: [MaybeUninit::new(0); 3],
        })
        .collect()
}

#[test]
fn ffi_align_row_roundtrip_and_null_guards() {
    let ver = unsafe { CStr::from_ptr(sub_rowalign_version()) }
        .to_str()
        .unwrap();
    assert_eq!(ver, env!("CARGO_PKG_VERSION"));

    let slots = sample_slots();
    let dets: Vec<SubTrunkDetection> = slots
        .iter()
        .filter(|s| s.slot_index != 4)
        .map(|s| SubTrunkDetection {
            detection_id: 500 + s.slot_id,
            x_m: s.x_m + 0.02,
            y_m: 0.01,
            caliper_m: 0.08,
            confidence: 0.95,
        })
        .collect();

    let cfg = sub_rowalign_default_config();
    let mut result = SubRowAlignResult {
        assignments: ptr::null_mut(),
        assignments_len: 0,
        missing_slot_ids: ptr::null_mut(),
        missing_slot_ids_len: 0,
        unmatched_detection_ids: ptr::null_mut(),
        unmatched_detection_ids_len: 0,
        row_shift_m: 0.0,
        row_heading_residual_rad: 0.0,
        inlier_ratio: 0.0,
        _reserved: MaybeUninit::new(0),
    };

    // Null guard checks
    assert_eq!(
        unsafe {
            sub_rowalign_align_row(
                ptr::null(),
                slots.len(),
                dets.as_ptr(),
                dets.len(),
                &cfg,
                &mut result,
            )
        },
        SubStatus::ErrNullPointer
    );
    let err_msg = unsafe { CStr::from_ptr(sub_rowalign_last_error()) }
        .to_str()
        .unwrap();
    assert!(!err_msg.is_empty());

    assert_eq!(
        unsafe {
            sub_rowalign_align_row(
                slots.as_ptr(),
                slots.len(),
                dets.as_ptr(),
                dets.len(),
                &cfg,
                ptr::null_mut(),
            )
        },
        SubStatus::ErrNullPointer
    );

    // Non-finite guard check
    let mut bad_dets = dets.clone();
    bad_dets[0].x_m = f64::NAN;
    assert_eq!(
        unsafe {
            sub_rowalign_align_row(
                slots.as_ptr(),
                slots.len(),
                bad_dets.as_ptr(),
                bad_dets.len(),
                &cfg,
                &mut result,
            )
        },
        SubStatus::ErrNonFiniteInput
    );

    // Valid call with NULL config (uses default)
    let status = unsafe {
        sub_rowalign_align_row(
            slots.as_ptr(),
            slots.len(),
            dets.as_ptr(),
            dets.len(),
            ptr::null(),
            &mut result,
        )
    };
    assert_eq!(status, SubStatus::Ok);
    assert_eq!(result.assignments_len, 9);
    assert_eq!(result.missing_slot_ids_len, 1);
    let missing = unsafe { std::slice::from_raw_parts(result.missing_slot_ids, result.missing_slot_ids_len) };
    assert_eq!(missing[0], 104);

    // Free twice (second call must be a safe no-op) and NULL free
    unsafe {
        sub_rowalign_result_free(&mut result);
        assert!(result.assignments.is_null());
        assert_eq!(result.assignments_len, 0);
        sub_rowalign_result_free(&mut result);
        sub_rowalign_result_free(ptr::null_mut());
    }
}

#[test]
fn ffi_seetree_lifecycle_and_errors() {
    let slots = sample_slots();
    let init_pose = SubPose2D {
        x_m: 1.0,
        y_m: -1.2,
        theta_rad: 0.0,
    };
    let init_std = SubPoseStd {
        x_m: 0.3,
        y_m: 0.2,
        theta_rad: 0.05,
    };

    // Invalid creation: null slots and zero particles
    let bad = unsafe { sub_seetree_new(ptr::null(), 4, init_pose, init_std, 64, 7) };
    assert!(bad.is_null());
    let bad_zero = unsafe { sub_seetree_new(slots.as_ptr(), slots.len(), init_pose, init_std, 0, 7) };
    assert!(bad_zero.is_null());

    let cfg = sub_seetree_default_config();
    let filter = unsafe {
        sub_seetree_new_with_config(
            slots.as_ptr(),
            slots.len(),
            init_pose,
            init_std,
            128,
            42,
            &cfg,
        )
    };
    assert!(!filter.is_null());
    assert_eq!(unsafe { sub_seetree_particle_count(filter) }, 128);
    assert_eq!(unsafe { sub_seetree_particle_count(ptr::null()) }, 0);

    // Non-finite odometry rejected cleanly
    let bad_odom = SubOdomStep {
        ds_m: f64::NAN,
        dtheta_rad: 0.0,
        dlat_m: 0.0,
        in_headland: 0,
        _reserved: [MaybeUninit::new(0); 7],
    };
    assert_eq!(
        unsafe { sub_seetree_predict(filter, bad_odom) },
        SubStatus::ErrNonFiniteInput
    );

    // Predict + update + estimate
    let odom = SubOdomStep {
        ds_m: 1.0,
        dtheta_rad: 0.0,
        dlat_m: 0.0,
        in_headland: 0,
        _reserved: [MaybeUninit::new(0); 7],
    };
    assert_eq!(unsafe { sub_seetree_predict(filter, odom) }, SubStatus::Ok);

    let obs = [
        SubLocalTrunkObs {
            x_m: 0.0,
            y_m: 1.2,
            caliper_m: 0.08,
            confidence: 0.95,
        },
        SubLocalTrunkObs {
            x_m: 1.0,
            y_m: 1.2,
            caliper_m: 0.08,
            confidence: 0.95,
        },
    ];
    let mut est = SubPoseEstimate::default();
    assert_eq!(
        unsafe { sub_seetree_update(filter, obs.as_ptr(), obs.len(), &mut est) },
        SubStatus::Ok
    );
    assert!(est.pose.x_m.is_finite());
    assert!(est.n_eff > 0.0);

    let mut est2 = SubPoseEstimate::default();
    assert_eq!(
        unsafe { sub_seetree_estimate(filter, &mut est2) },
        SubStatus::Ok
    );
    assert!(est2.pose.x_m.is_finite());
    assert!((est.pose.x_m - est2.pose.x_m).abs() < 0.1);
    assert!((est.pose.y_m - est2.pose.y_m).abs() < 0.1);
    assert_eq!(est2.has_matched_row_id, 1);
    assert_eq!(est2.matched_row_id, 1);

    unsafe {
        sub_seetree_free(filter);
        sub_seetree_free(ptr::null_mut());
    }
}
