//! Panic-safe C99 FFI bindings for `sub-rowalign-core`.

use std::cell::RefCell;
use std::ffi::{c_char, CString};
use std::mem::{size_of, MaybeUninit};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::ptr;
use std::slice;

use sub_rowalign_core::{
    align_row, AlignConfig, AlignError, Assignment, LocalTrunkObs, MatchStatus, OdomStep,
    PlantingSlot, Pose2D, PoseEstimate, PoseStd, RowAlignResult, SeeTreeConfig, SeeTreeFilter,
    TrunkDetection,
};

/// Status codes matching `SubStatus` in `include/sub_rowalign.h`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SubStatus {
    /// Operation succeeded.
    Ok = 0,
    /// A required pointer argument was NULL.
    ErrNullPointer = -1,
    /// An argument value (e.g. slice length overflow) was invalid.
    ErrInvalidArg = -2,
    /// Insufficient planting slots were provided.
    ErrInsufficientSlots = -3,
    /// Non-finite (`NaN` or infinite) floating-point input was rejected.
    ErrNonFiniteInput = -4,
    /// Row polyline geometry was degenerate.
    ErrDegenerateGeometry = -5,
    /// Configuration parameters were invalid.
    ErrInvalidConfig = -6,
    /// Slot ordering or indices were invalid.
    ErrInvalidSlotOrder = -7,
    /// An internal Rust panic was caught at the FFI boundary.
    ErrPanic = -8,
}

/// Flat C99 planting slot record matching `SubPlantingSlot`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct SubPlantingSlot {
    pub slot_id: u64,
    pub row_id: u32,
    pub slot_index: u32,
    pub x_m: f64,
    pub y_m: f64,
    pub prior_caliper_m: f32,
    pub flags: u8,
    pub _reserved: [MaybeUninit<u8>; 3],
}

impl Default for SubPlantingSlot {
    fn default() -> Self {
        Self {
            slot_id: 0,
            row_id: 0,
            slot_index: 0,
            x_m: 0.0,
            y_m: 0.0,
            prior_caliper_m: 0.0,
            flags: 0,
            _reserved: [MaybeUninit::new(0); 3],
        }
    }
}

impl PartialEq for SubPlantingSlot {
    fn eq(&self, other: &Self) -> bool {
        self.slot_id == other.slot_id
            && self.row_id == other.row_id
            && self.slot_index == other.slot_index
            && self.x_m == other.x_m
            && self.y_m == other.y_m
            && self.prior_caliper_m == other.prior_caliper_m
            && self.flags == other.flags
    }
}

/// Flat C99 trunk detection record matching `SubTrunkDetection`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SubTrunkDetection {
    pub detection_id: u64,
    pub x_m: f64,
    pub y_m: f64,
    pub caliper_m: f32,
    pub confidence: f32,
}

/// Flat C99 batch alignment configuration matching `SubAlignConfig`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct SubAlignConfig {
    pub nominal_spacing_m: f64,
    pub max_shift_m: f64,
    pub max_heading_skew_rad: f64,
    pub ransac_inlier_tol_m: f64,
    pub max_cross_track_m: f64,
    pub graph_max_edge_m: f64,
    pub graph_edge_tol_m: f64,
    pub max_match_m: f64,
    pub gap_slot_cost: f64,
    pub expected_empty_gap_cost: f64,
    pub spurious_det_cost: f64,
    pub weight_along: f64,
    pub weight_cross: f64,
    pub weight_graph: f64,
    pub weight_caliper: f64,
    pub caliper_sigma_m: f64,
    pub ambiguity_margin_m: f64,
    pub seed: u64,
    pub ransac_iterations: u32,
    pub graph_knn: u32,
    pub replant_drop_ratio: f32,
    pub enable_se2_ransac: u8,
    pub _reserved: [MaybeUninit<u8>; 3],
}

impl PartialEq for SubAlignConfig {
    fn eq(&self, other: &Self) -> bool {
        self.nominal_spacing_m == other.nominal_spacing_m
            && self.max_shift_m == other.max_shift_m
            && self.max_heading_skew_rad == other.max_heading_skew_rad
            && self.ransac_inlier_tol_m == other.ransac_inlier_tol_m
            && self.max_cross_track_m == other.max_cross_track_m
            && self.graph_max_edge_m == other.graph_max_edge_m
            && self.graph_edge_tol_m == other.graph_edge_tol_m
            && self.max_match_m == other.max_match_m
            && self.gap_slot_cost == other.gap_slot_cost
            && self.expected_empty_gap_cost == other.expected_empty_gap_cost
            && self.spurious_det_cost == other.spurious_det_cost
            && self.weight_along == other.weight_along
            && self.weight_cross == other.weight_cross
            && self.weight_graph == other.weight_graph
            && self.weight_caliper == other.weight_caliper
            && self.caliper_sigma_m == other.caliper_sigma_m
            && self.ambiguity_margin_m == other.ambiguity_margin_m
            && self.seed == other.seed
            && self.ransac_iterations == other.ransac_iterations
            && self.graph_knn == other.graph_knn
            && self.replant_drop_ratio == other.replant_drop_ratio
            && self.enable_se2_ransac == other.enable_se2_ransac
    }
}

/// Flat C99 assignment record matching `SubAssignment`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct SubAssignment {
    pub detection_id: u64,
    pub slot_id: u64,
    pub cross_track_m: f32,
    pub along_track_m: f32,
    pub margin_to_next_m: f32,
    pub row_shift_residual_m: f32,
    pub graph_score: f32,
    pub status: u8,
    pub _reserved: [MaybeUninit<u8>; 3],
}

impl Default for SubAssignment {
    fn default() -> Self {
        Self {
            detection_id: 0,
            slot_id: 0,
            cross_track_m: 0.0,
            along_track_m: 0.0,
            margin_to_next_m: 0.0,
            row_shift_residual_m: 0.0,
            graph_score: 0.0,
            status: 0,
            _reserved: [MaybeUninit::new(0); 3],
        }
    }
}

impl PartialEq for SubAssignment {
    fn eq(&self, other: &Self) -> bool {
        self.detection_id == other.detection_id
            && self.slot_id == other.slot_id
            && self.cross_track_m == other.cross_track_m
            && self.along_track_m == other.along_track_m
            && self.margin_to_next_m == other.margin_to_next_m
            && self.row_shift_residual_m == other.row_shift_residual_m
            && self.graph_score == other.graph_score
            && self.status == other.status
    }
}

/// Flat C99 batch alignment result matching `SubRowAlignResult`.
#[repr(C)]
#[derive(Debug)]
pub struct SubRowAlignResult {
    pub assignments: *mut SubAssignment,
    pub assignments_len: usize,
    pub missing_slot_ids: *mut u64,
    pub missing_slot_ids_len: usize,
    pub unmatched_detection_ids: *mut u64,
    pub unmatched_detection_ids_len: usize,
    pub row_shift_m: f32,
    pub row_heading_residual_rad: f32,
    pub inlier_ratio: f32,
    pub _reserved: MaybeUninit<u32>,
}

impl SubRowAlignResult {
    const fn empty() -> Self {
        Self {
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
        }
    }
}

/// Planar pose matching `SubPose2D`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SubPose2D {
    pub x_m: f64,
    pub y_m: f64,
    pub theta_rad: f64,
}

/// Planar pose standard deviations matching `SubPoseStd`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SubPoseStd {
    pub x_m: f64,
    pub y_m: f64,
    pub theta_rad: f64,
}

/// Incremental odometry step matching `SubOdomStep`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct SubOdomStep {
    pub ds_m: f64,
    pub dtheta_rad: f64,
    pub dlat_m: f64,
    pub in_headland: u8,
    pub _reserved: [MaybeUninit<u8>; 7],
}

impl Default for SubOdomStep {
    fn default() -> Self {
        Self {
            ds_m: 0.0,
            dtheta_rad: 0.0,
            dlat_m: 0.0,
            in_headland: 0,
            _reserved: [MaybeUninit::new(0); 7],
        }
    }
}

impl PartialEq for SubOdomStep {
    fn eq(&self, other: &Self) -> bool {
        self.ds_m == other.ds_m
            && self.dtheta_rad == other.dtheta_rad
            && self.dlat_m == other.dlat_m
            && self.in_headland == other.in_headland
    }
}

/// Local robot-frame trunk observation matching `SubLocalTrunkObs`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SubLocalTrunkObs {
    pub x_m: f64,
    pub y_m: f64,
    pub caliper_m: f32,
    pub confidence: f32,
}

/// Posterior pose estimate matching `SubPoseEstimate`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct SubPoseEstimate {
    pub pose: SubPose2D,
    pub std: SubPoseStd,
    pub n_eff: f64,
    pub matched_row_id: u32,
    pub has_matched_row_id: u8,
    pub in_headland: u8,
    pub _reserved: [MaybeUninit<u8>; 2],
}

impl Default for SubPoseEstimate {
    fn default() -> Self {
        Self {
            pose: SubPose2D::default(),
            std: SubPoseStd::default(),
            n_eff: 0.0,
            matched_row_id: 0,
            has_matched_row_id: 0,
            in_headland: 0,
            _reserved: [MaybeUninit::new(0); 2],
        }
    }
}

impl PartialEq for SubPoseEstimate {
    fn eq(&self, other: &Self) -> bool {
        self.pose == other.pose
            && self.std == other.std
            && self.n_eff == other.n_eff
            && self.matched_row_id == other.matched_row_id
            && self.has_matched_row_id == other.has_matched_row_id
            && self.in_headland == other.in_headland
    }
}

/// SeeTree configuration matching `SubSeeTreeConfig`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SubSeeTreeConfig {
    pub sigma_s_m: f64,
    pub sigma_lat_m: f64,
    pub sigma_theta_rad: f64,
    pub sigma_pos_m: f64,
    pub sigma_width_m: f64,
    pub max_obs_dist_m: f64,
    pub outlier_nll_floor: f64,
    pub resample_ratio: f64,
    pub grid_cell_m: f64,
    pub headland_noise_scale: f64,
}

/// Opaque SeeTree particle filter handle exposed to C callers.
pub struct SubSeeTreeFilter {
    inner: SeeTreeFilter,
}

const VERSION_CSTR: &[u8] = concat!(env!("CARGO_PKG_VERSION"), "\0").as_bytes();
const EMPTY_CSTR: &[u8] = b"\0";
const PANIC_FALLBACK_CSTR: &[u8] = b"internal panic\0";

enum LastError {
    None,
    Static(&'static [u8]),
    Owned(CString),
}

thread_local! {
    static LAST_ERROR: RefCell<LastError> = const { RefCell::new(LastError::None) };
}

fn clear_last_error() {
    let _ = LAST_ERROR.try_with(|slot| {
        if let Ok(mut guard) = slot.try_borrow_mut() {
            *guard = LastError::None;
        }
    });
}

fn set_static_error(msg: &'static [u8]) {
    let _ = LAST_ERROR.try_with(|slot| {
        if let Ok(mut guard) = slot.try_borrow_mut() {
            *guard = LastError::Static(msg);
        }
    });
}

fn set_last_error(msg: impl Into<String>) {
    let mut s = msg.into();
    if s.as_bytes().contains(&0) {
        s = s.replace('\0', " ");
    }
    let val = match CString::new(s) {
        Ok(cstr) => LastError::Owned(cstr),
        Err(_) => LastError::Static(b"SubRowAlign FFI error\0"),
    };
    let _ = LAST_ERROR.try_with(|slot| {
        if let Ok(mut guard) = slot.try_borrow_mut() {
            *guard = val;
        }
    });
}

fn record_panic(payload: Box<dyn std::any::Any + Send>) {
    set_static_error(PANIC_FALLBACK_CSTR);
    let _ = catch_unwind(AssertUnwindSafe(move || {
        let msg = if let Some(s) = payload.downcast_ref::<&str>() {
            format!("internal panic: {s}")
        } else if let Some(s) = payload.downcast_ref::<String>() {
            format!("internal panic: {s}")
        } else {
            "internal panic".to_string()
        };
        set_last_error(msg);
        drop(payload);
    }));
}

fn map_align_error(err: AlignError) -> SubStatus {
    set_last_error(err.to_string());
    match err {
        AlignError::InsufficientSlots => SubStatus::ErrInsufficientSlots,
        AlignError::NonFiniteInput => SubStatus::ErrNonFiniteInput,
        AlignError::DegenerateRowGeometry => SubStatus::ErrDegenerateGeometry,
        AlignError::InvalidConfig => SubStatus::ErrInvalidConfig,
        AlignError::InvalidSlotOrder => SubStatus::ErrInvalidSlotOrder,
    }
}

fn ranges_overlap(a_start: usize, a_len: usize, b_start: usize, b_len: usize) -> bool {
    if a_len == 0 || b_len == 0 {
        return false;
    }
    let Some(a_end) = a_start.checked_add(a_len) else {
        return true;
    };
    let Some(b_end) = b_start.checked_add(b_len) else {
        return true;
    };
    a_start < b_end && b_start < a_end
}

unsafe fn slice_from_ffi<'a, T>(
    ptr: *const T,
    len: usize,
    allow_null_when_empty: bool,
    name: &'static str,
) -> Result<&'a [T], SubStatus> {
    if !ptr.is_null() && !ptr.is_aligned() {
        set_last_error(format!("misaligned {name} pointer"));
        return Err(SubStatus::ErrInvalidArg);
    }
    if len == 0 {
        if !allow_null_when_empty && ptr.is_null() {
            set_last_error(format!("null {name} pointer"));
            return Err(SubStatus::ErrNullPointer);
        }
        return Ok(&[]);
    }
    if ptr.is_null() {
        set_last_error(format!("null {name} pointer with non-zero length"));
        return Err(SubStatus::ErrNullPointer);
    }
    let elem_size = size_of::<T>();
    if elem_size > 0 && len > (isize::MAX as usize) / elem_size {
        set_last_error(format!("{name} length exceeds addressable range"));
        return Err(SubStatus::ErrInvalidArg);
    }
    let byte_len = len * elem_size;
    if (ptr as usize).checked_add(byte_len).is_none() {
        set_last_error(format!("{name} range overflows address space"));
        return Err(SubStatus::ErrInvalidArg);
    }
    // SAFETY: Caller guarantees `ptr` is valid and readable for `len` elements; alignment and bounds checked above.
    Ok(unsafe { slice::from_raw_parts(ptr, len) })
}

fn leak_vec<T>(v: Vec<T>) -> (*mut T, usize) {
    if v.is_empty() {
        return (ptr::null_mut(), 0);
    }
    let mut boxed = v.into_boxed_slice();
    let len = boxed.len();
    let ptr = boxed.as_mut_ptr();
    std::mem::forget(boxed);
    (ptr, len)
}

unsafe fn free_leaked<T>(ptr: *mut T, len: usize) {
    if !ptr.is_null() && len > 0 {
        // SAFETY: `ptr` and `len` originated from `leak_vec`.
        unsafe {
            drop(Box::from_raw(ptr::slice_from_raw_parts_mut(ptr, len)));
        }
    }
}

impl From<SubPlantingSlot> for PlantingSlot {
    fn from(s: SubPlantingSlot) -> Self {
        Self {
            slot_id: s.slot_id,
            row_id: s.row_id,
            slot_index: s.slot_index,
            x_m: s.x_m,
            y_m: s.y_m,
            prior_caliper_m: s.prior_caliper_m,
            flags: s.flags,
        }
    }
}

impl From<SubTrunkDetection> for TrunkDetection {
    fn from(d: SubTrunkDetection) -> Self {
        Self {
            detection_id: d.detection_id,
            x_m: d.x_m,
            y_m: d.y_m,
            caliper_m: d.caliper_m,
            confidence: d.confidence,
        }
    }
}

impl From<AlignConfig> for SubAlignConfig {
    fn from(c: AlignConfig) -> Self {
        Self {
            nominal_spacing_m: c.nominal_spacing_m,
            max_shift_m: c.max_shift_m,
            max_heading_skew_rad: c.max_heading_skew_rad,
            ransac_inlier_tol_m: c.ransac_inlier_tol_m,
            max_cross_track_m: c.max_cross_track_m,
            graph_max_edge_m: c.graph_max_edge_m,
            graph_edge_tol_m: c.graph_edge_tol_m,
            max_match_m: c.max_match_m,
            gap_slot_cost: c.gap_slot_cost,
            expected_empty_gap_cost: c.expected_empty_gap_cost,
            spurious_det_cost: c.spurious_det_cost,
            weight_along: c.weight_along,
            weight_cross: c.weight_cross,
            weight_graph: c.weight_graph,
            weight_caliper: c.weight_caliper,
            caliper_sigma_m: c.caliper_sigma_m,
            ambiguity_margin_m: c.ambiguity_margin_m,
            seed: c.seed,
            ransac_iterations: c.ransac_iterations,
            graph_knn: c.graph_knn,
            replant_drop_ratio: c.replant_drop_ratio,
            enable_se2_ransac: u8::from(c.enable_se2_ransac),
            _reserved: [MaybeUninit::new(0); 3],
        }
    }
}

impl From<SubAlignConfig> for AlignConfig {
    fn from(c: SubAlignConfig) -> Self {
        Self {
            nominal_spacing_m: c.nominal_spacing_m,
            max_shift_m: c.max_shift_m,
            max_heading_skew_rad: c.max_heading_skew_rad,
            ransac_inlier_tol_m: c.ransac_inlier_tol_m,
            ransac_iterations: c.ransac_iterations,
            max_cross_track_m: c.max_cross_track_m,
            enable_se2_ransac: c.enable_se2_ransac != 0,
            graph_knn: c.graph_knn,
            graph_max_edge_m: c.graph_max_edge_m,
            graph_edge_tol_m: c.graph_edge_tol_m,
            max_match_m: c.max_match_m,
            gap_slot_cost: c.gap_slot_cost,
            expected_empty_gap_cost: c.expected_empty_gap_cost,
            spurious_det_cost: c.spurious_det_cost,
            weight_along: c.weight_along,
            weight_cross: c.weight_cross,
            weight_graph: c.weight_graph,
            weight_caliper: c.weight_caliper,
            caliper_sigma_m: c.caliper_sigma_m,
            ambiguity_margin_m: c.ambiguity_margin_m,
            replant_drop_ratio: c.replant_drop_ratio,
            seed: c.seed,
        }
    }
}

impl From<Assignment> for SubAssignment {
    fn from(a: Assignment) -> Self {
        let status = match a.status {
            MatchStatus::Matched => 0,
            MatchStatus::Ambiguous => 1,
            MatchStatus::SuspectedReplant => 2,
        };
        Self {
            detection_id: a.detection_id,
            slot_id: a.slot_id,
            cross_track_m: a.cross_track_m,
            along_track_m: a.along_track_m,
            margin_to_next_m: a.margin_to_next_m,
            row_shift_residual_m: a.row_shift_residual_m,
            graph_score: a.graph_score,
            status,
            _reserved: [MaybeUninit::new(0); 3],
        }
    }
}

impl From<RowAlignResult> for SubRowAlignResult {
    fn from(r: RowAlignResult) -> Self {
        let assignments_vec: Vec<SubAssignment> =
            r.assignments.into_iter().map(SubAssignment::from).collect();
        let (assignments, assignments_len) = leak_vec(assignments_vec);
        let (missing_slot_ids, missing_slot_ids_len) = leak_vec(r.missing_slot_ids);
        let (unmatched_detection_ids, unmatched_detection_ids_len) =
            leak_vec(r.unmatched_detection_ids);
        Self {
            assignments,
            assignments_len,
            missing_slot_ids,
            missing_slot_ids_len,
            unmatched_detection_ids,
            unmatched_detection_ids_len,
            row_shift_m: r.row_shift_m,
            row_heading_residual_rad: r.row_heading_residual_rad,
            inlier_ratio: r.inlier_ratio,
            _reserved: MaybeUninit::new(0),
        }
    }
}

impl From<SubPose2D> for Pose2D {
    fn from(p: SubPose2D) -> Self {
        Self {
            x_m: p.x_m,
            y_m: p.y_m,
            theta_rad: p.theta_rad,
        }
    }
}

impl From<Pose2D> for SubPose2D {
    fn from(p: Pose2D) -> Self {
        Self {
            x_m: p.x_m,
            y_m: p.y_m,
            theta_rad: p.theta_rad,
        }
    }
}

impl From<SubPoseStd> for PoseStd {
    fn from(s: SubPoseStd) -> Self {
        Self {
            x_m: s.x_m,
            y_m: s.y_m,
            theta_rad: s.theta_rad,
        }
    }
}

impl From<PoseStd> for SubPoseStd {
    fn from(s: PoseStd) -> Self {
        Self {
            x_m: s.x_m,
            y_m: s.y_m,
            theta_rad: s.theta_rad,
        }
    }
}

impl From<SubOdomStep> for OdomStep {
    fn from(o: SubOdomStep) -> Self {
        Self {
            ds_m: o.ds_m,
            dtheta_rad: o.dtheta_rad,
            dlat_m: o.dlat_m,
            in_headland: o.in_headland != 0,
        }
    }
}

impl From<SubLocalTrunkObs> for LocalTrunkObs {
    fn from(o: SubLocalTrunkObs) -> Self {
        Self {
            x_m: o.x_m,
            y_m: o.y_m,
            caliper_m: o.caliper_m,
            confidence: o.confidence,
        }
    }
}

impl From<PoseEstimate> for SubPoseEstimate {
    fn from(e: PoseEstimate) -> Self {
        Self {
            pose: SubPose2D::from(e.pose),
            std: SubPoseStd::from(e.std),
            n_eff: e.n_eff,
            matched_row_id: e.matched_row_id.unwrap_or(0),
            has_matched_row_id: u8::from(e.matched_row_id.is_some()),
            in_headland: u8::from(e.in_headland),
            _reserved: [MaybeUninit::new(0); 2],
        }
    }
}

impl From<SeeTreeConfig> for SubSeeTreeConfig {
    fn from(c: SeeTreeConfig) -> Self {
        Self {
            sigma_s_m: c.sigma_s_m,
            sigma_lat_m: c.sigma_lat_m,
            sigma_theta_rad: c.sigma_theta_rad,
            sigma_pos_m: c.sigma_pos_m,
            sigma_width_m: c.sigma_width_m,
            max_obs_dist_m: c.max_obs_dist_m,
            outlier_nll_floor: c.outlier_nll_floor,
            resample_ratio: c.resample_ratio,
            grid_cell_m: c.grid_cell_m,
            headland_noise_scale: c.headland_noise_scale,
        }
    }
}

impl From<SubSeeTreeConfig> for SeeTreeConfig {
    fn from(c: SubSeeTreeConfig) -> Self {
        Self {
            sigma_s_m: c.sigma_s_m,
            sigma_lat_m: c.sigma_lat_m,
            sigma_theta_rad: c.sigma_theta_rad,
            sigma_pos_m: c.sigma_pos_m,
            sigma_width_m: c.sigma_width_m,
            max_obs_dist_m: c.max_obs_dist_m,
            outlier_nll_floor: c.outlier_nll_floor,
            resample_ratio: c.resample_ratio,
            grid_cell_m: c.grid_cell_m,
            headland_noise_scale: c.headland_noise_scale,
        }
    }
}

/// Return the static NUL-terminated library version string (e.g. `"0.1.1"`).
#[no_mangle]
pub extern "C" fn sub_rowalign_version() -> *const c_char {
    VERSION_CSTR.as_ptr().cast::<c_char>()
}

/// Return the thread-local NUL-terminated error message from the last failed call on this thread,
/// or `""` if no error is recorded.
#[no_mangle]
pub extern "C" fn sub_rowalign_last_error() -> *const c_char {
    let res = catch_unwind(|| {
        LAST_ERROR
            .try_with(|slot| match slot.try_borrow() {
                Ok(guard) => match &*guard {
                    LastError::None => EMPTY_CSTR.as_ptr().cast::<c_char>(),
                    LastError::Static(bytes) => bytes.as_ptr().cast::<c_char>(),
                    LastError::Owned(cstr) => cstr.as_ptr(),
                },
                Err(_) => EMPTY_CSTR.as_ptr().cast::<c_char>(),
            })
            .unwrap_or_else(|_| EMPTY_CSTR.as_ptr().cast::<c_char>())
    });
    match res {
        Ok(p) => p,
        Err(payload) => {
            record_panic(payload);
            PANIC_FALLBACK_CSTR.as_ptr().cast::<c_char>()
        }
    }
}

/// Return the default batch row registration configuration.
#[no_mangle]
pub extern "C" fn sub_rowalign_default_config() -> SubAlignConfig {
    SubAlignConfig::from(AlignConfig::default())
}

/// Align detected trunk landmarks against surveyed planting slots along one row.
///
/// # Safety
/// - `slots` must be readable for `slots_len` elements (non-null).
/// - `detections` must be readable for `detections_len` elements (may be null only if `detections_len == 0`).
/// - `cfg`, if non-null, must point to a valid `SubAlignConfig`.
/// - `out_result` must be non-null and writable for `SubRowAlignResult`.
#[no_mangle]
pub unsafe extern "C" fn sub_rowalign_align_row(
    slots: *const SubPlantingSlot,
    slots_len: usize,
    detections: *const SubTrunkDetection,
    detections_len: usize,
    cfg: *const SubAlignConfig,
    out_result: *mut SubRowAlignResult,
) -> SubStatus {
    let res = catch_unwind(AssertUnwindSafe(|| {
        clear_last_error();
        if out_result.is_null() {
            set_last_error("null out_result pointer");
            return SubStatus::ErrNullPointer;
        }
        if !out_result.is_aligned() {
            set_last_error("misaligned out_result pointer");
            return SubStatus::ErrInvalidArg;
        }

        let raw_slots = match unsafe { slice_from_ffi(slots, slots_len, false, "slots") } {
            Ok(s) => s,
            Err(code) => return code,
        };
        let raw_dets = match unsafe { slice_from_ffi(detections, detections_len, true, "detections") }
        {
            Ok(s) => s,
            Err(code) => return code,
        };
        if !cfg.is_null() && !cfg.is_aligned() {
            set_last_error("misaligned cfg pointer");
            return SubStatus::ErrInvalidArg;
        }

        let out_addr = out_result as usize;
        let out_size = size_of::<SubRowAlignResult>();
        if ranges_overlap(
            out_addr,
            out_size,
            raw_slots.as_ptr() as usize,
            std::mem::size_of_val(raw_slots),
        ) || ranges_overlap(
            out_addr,
            out_size,
            raw_dets.as_ptr() as usize,
            std::mem::size_of_val(raw_dets),
        ) || (!cfg.is_null() && ranges_overlap(out_addr, out_size, cfg as usize, size_of::<SubAlignConfig>()))
        {
            set_last_error("out_result overlaps input buffer");
            return SubStatus::ErrInvalidArg;
        }

        // SAFETY: `out_result` is non-null, aligned, disjoint from inputs, and writable.
        unsafe {
            out_result.write(SubRowAlignResult::empty());
        }

        let core_cfg = if cfg.is_null() {
            AlignConfig::default()
        } else {
            // SAFETY: `cfg` is non-null and points to a valid `SubAlignConfig`.
            AlignConfig::from(unsafe { *cfg })
        };

        let core_slots: Vec<PlantingSlot> =
            raw_slots.iter().copied().map(PlantingSlot::from).collect();
        let core_dets: Vec<TrunkDetection> =
            raw_dets.iter().copied().map(TrunkDetection::from).collect();

        match align_row(&core_slots, &core_dets, &core_cfg) {
            Ok(result) => {
                // SAFETY: `out_result` is non-null and writable.
                unsafe {
                    out_result.write(SubRowAlignResult::from(result));
                }
                SubStatus::Ok
            }
            Err(err) => map_align_error(err),
        }
    }));

    match res {
        Ok(code) => code,
        Err(payload) => {
            record_panic(payload);
            SubStatus::ErrPanic
        }
    }
}

/// Release heap buffers owned by `*result` and zero its fields.
/// Passing NULL is a safe no-op. Preserves `sub_rowalign_last_error()`.
///
/// # Safety
/// If `result` is non-null, it must point to a `SubRowAlignResult` populated by
/// `sub_rowalign_align_row` (or already freed by `sub_rowalign_result_free`).
#[no_mangle]
pub unsafe extern "C" fn sub_rowalign_result_free(result: *mut SubRowAlignResult) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if result.is_null() || !result.is_aligned() {
            return;
        }
        // SAFETY: `result` is non-null and points to a caller-owned `SubRowAlignResult`.
        let r = unsafe { &mut *result };
        unsafe {
            free_leaked(r.assignments, r.assignments_len);
            free_leaked(r.missing_slot_ids, r.missing_slot_ids_len);
            free_leaked(r.unmatched_detection_ids, r.unmatched_detection_ids_len);
        }
        *r = SubRowAlignResult::empty();
    }));
}

/// Return the default SeeTree particle filter configuration.
#[no_mangle]
pub extern "C" fn sub_seetree_default_config() -> SubSeeTreeConfig {
    SubSeeTreeConfig::from(SeeTreeConfig::default())
}

/// Create a new SeeTree online particle filter with default configuration.
///
/// # Safety
/// `slots` must be non-null and readable for `slots_len` elements.
#[no_mangle]
pub unsafe extern "C" fn sub_seetree_new(
    slots: *const SubPlantingSlot,
    slots_len: usize,
    init_pose: SubPose2D,
    init_std: SubPoseStd,
    num_particles: usize,
    seed: u64,
) -> *mut SubSeeTreeFilter {
    unsafe {
        sub_seetree_new_with_config(
            slots,
            slots_len,
            init_pose,
            init_std,
            num_particles,
            seed,
            ptr::null(),
        )
    }
}

/// Create a new SeeTree online particle filter with custom configuration (`NULL` uses defaults).
///
/// # Safety
/// - `slots` must be non-null and readable for `slots_len` elements.
/// - `cfg`, if non-null, must point to a valid `SubSeeTreeConfig`.
#[no_mangle]
pub unsafe extern "C" fn sub_seetree_new_with_config(
    slots: *const SubPlantingSlot,
    slots_len: usize,
    init_pose: SubPose2D,
    init_std: SubPoseStd,
    num_particles: usize,
    seed: u64,
    cfg: *const SubSeeTreeConfig,
) -> *mut SubSeeTreeFilter {
    let res = catch_unwind(AssertUnwindSafe(|| {
        clear_last_error();
        let raw_slots = match unsafe { slice_from_ffi(slots, slots_len, false, "slots") } {
            Ok(s) => s,
            Err(_) => return ptr::null_mut(),
        };
        let core_slots: Vec<PlantingSlot> =
            raw_slots.iter().copied().map(PlantingSlot::from).collect();
        let core_cfg = if cfg.is_null() {
            SeeTreeConfig::default()
        } else {
            if !cfg.is_aligned() {
                set_last_error("misaligned cfg pointer");
                return ptr::null_mut();
            }
            // SAFETY: `cfg` is non-null, aligned, and points to a valid `SubSeeTreeConfig`.
            SeeTreeConfig::from(unsafe { *cfg })
        };

        match SeeTreeFilter::with_config(
            &core_slots,
            Pose2D::from(init_pose),
            PoseStd::from(init_std),
            num_particles,
            seed,
            core_cfg,
        ) {
            Ok(inner) => Box::into_raw(Box::new(SubSeeTreeFilter { inner })),
            Err(err) => {
                set_last_error(err.to_string());
                ptr::null_mut()
            }
        }
    }));

    match res {
        Ok(ptr) => ptr,
        Err(payload) => {
            record_panic(payload);
            ptr::null_mut()
        }
    }
}

/// Propagate particles forward by one odometry step.
///
/// # Safety
/// `filter` must be a valid live, exclusively accessed handle returned by `sub_seetree_new*()` (or NULL).
#[no_mangle]
pub unsafe extern "C" fn sub_seetree_predict(
    filter: *mut SubSeeTreeFilter,
    odom: SubOdomStep,
) -> SubStatus {
    let res = catch_unwind(AssertUnwindSafe(|| {
        clear_last_error();
        if filter.is_null() {
            set_last_error("null filter pointer");
            return SubStatus::ErrNullPointer;
        }
        if !filter.is_aligned() {
            set_last_error("misaligned filter pointer");
            return SubStatus::ErrInvalidArg;
        }
        if !odom.ds_m.is_finite() || !odom.dtheta_rad.is_finite() || !odom.dlat_m.is_finite() {
            set_last_error("non-finite odometry input");
            return SubStatus::ErrNonFiniteInput;
        }
        // SAFETY: `filter` is non-null and exclusively borrowed for this call.
        let f = unsafe { &mut *filter };
        f.inner.predict(OdomStep::from(odom));
        SubStatus::Ok
    }));

    match res {
        Ok(code) => code,
        Err(payload) => {
            record_panic(payload);
            SubStatus::ErrPanic
        }
    }
}

/// Update particle weights from robot-frame trunk observations and write `*out_estimate`.
///
/// # Safety
/// - `filter` must be a valid live, exclusively accessed handle returned by `sub_seetree_new*()` (or NULL).
/// - `obs` must be readable for `obs_len` elements (may be NULL only when `obs_len == 0`).
/// - `out_estimate` must be non-null and writable for `SubPoseEstimate`.
#[no_mangle]
pub unsafe extern "C" fn sub_seetree_update(
    filter: *mut SubSeeTreeFilter,
    obs: *const SubLocalTrunkObs,
    obs_len: usize,
    out_estimate: *mut SubPoseEstimate,
) -> SubStatus {
    let res = catch_unwind(AssertUnwindSafe(|| {
        clear_last_error();
        if filter.is_null() || out_estimate.is_null() {
            set_last_error("null pointer passed to sub_seetree_update");
            return SubStatus::ErrNullPointer;
        }
        if !filter.is_aligned() || !out_estimate.is_aligned() {
            set_last_error("misaligned pointer passed to sub_seetree_update");
            return SubStatus::ErrInvalidArg;
        }
        let raw_obs = match unsafe { slice_from_ffi(obs, obs_len, true, "obs") } {
            Ok(s) => s,
            Err(code) => return code,
        };
        if ranges_overlap(
            out_estimate as usize,
            size_of::<SubPoseEstimate>(),
            raw_obs.as_ptr() as usize,
            std::mem::size_of_val(raw_obs),
        ) {
            set_last_error("out_estimate overlaps obs buffer");
            return SubStatus::ErrInvalidArg;
        }
        for o in raw_obs {
            if !o.x_m.is_finite()
                || !o.y_m.is_finite()
                || !o.confidence.is_finite()
                || o.caliper_m.is_infinite()
            {
                set_last_error("non-finite trunk observation");
                return SubStatus::ErrNonFiniteInput;
            }
        }
        let core_obs: Vec<LocalTrunkObs> = raw_obs.iter().copied().map(LocalTrunkObs::from).collect();
        // SAFETY: `filter` is non-null and exclusively borrowed for this call.
        let f = unsafe { &mut *filter };
        let est = f.inner.update(&core_obs);
        // SAFETY: `out_estimate` is non-null and writable.
        unsafe {
            out_estimate.write(SubPoseEstimate::from(est));
        }
        SubStatus::Ok
    }));

    match res {
        Ok(code) => code,
        Err(payload) => {
            record_panic(payload);
            SubStatus::ErrPanic
        }
    }
}

/// Query the current posterior pose estimate without mutating the filter.
///
/// # Safety
/// - `filter` must be a valid live handle returned by `sub_seetree_new*()` (or NULL).
/// - `out_estimate` must be non-null and writable for `SubPoseEstimate`.
#[no_mangle]
pub unsafe extern "C" fn sub_seetree_estimate(
    filter: *const SubSeeTreeFilter,
    out_estimate: *mut SubPoseEstimate,
) -> SubStatus {
    let res = catch_unwind(AssertUnwindSafe(|| {
        clear_last_error();
        if filter.is_null() || out_estimate.is_null() {
            set_last_error("null pointer passed to sub_seetree_estimate");
            return SubStatus::ErrNullPointer;
        }
        if !filter.is_aligned() || !out_estimate.is_aligned() {
            set_last_error("misaligned pointer passed to sub_seetree_estimate");
            return SubStatus::ErrInvalidArg;
        }
        // SAFETY: `filter` is non-null and valid for this call.
        let f = unsafe { &*filter };
        let est = f.inner.estimate();
        // SAFETY: `out_estimate` is non-null and writable.
        unsafe {
            out_estimate.write(SubPoseEstimate::from(est));
        }
        SubStatus::Ok
    }));

    match res {
        Ok(code) => code,
        Err(payload) => {
            record_panic(payload);
            SubStatus::ErrPanic
        }
    }
}

/// Return the number of particles in `filter`, or `0` if `filter` is NULL.
///
/// # Safety
/// If `filter` is non-null, it must be a valid live handle returned by `sub_seetree_new*()`.
#[no_mangle]
pub unsafe extern "C" fn sub_seetree_particle_count(filter: *const SubSeeTreeFilter) -> usize {
    let res = catch_unwind(AssertUnwindSafe(|| {
        if filter.is_null() || !filter.is_aligned() {
            return 0;
        }
        // SAFETY: `filter` is non-null and valid for this call.
        let f = unsafe { &*filter };
        f.inner.particle_count()
    }));
    res.unwrap_or(0)
}

/// Free a SeeTree filter handle returned by `sub_seetree_new*()`.
/// Passing NULL is a safe no-op. Preserves `sub_rowalign_last_error()`.
///
/// # Safety
/// If `filter` is non-null, it must be a live handle returned by `sub_seetree_new*()`
/// that has not already been freed, and must not be used after this call.
#[no_mangle]
pub unsafe extern "C" fn sub_seetree_free(filter: *mut SubSeeTreeFilter) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if !filter.is_null() && filter.is_aligned() {
            // SAFETY: `filter` was allocated via `Box::into_raw` by `sub_seetree_new*()`.
            unsafe {
                drop(Box::from_raw(filter));
            }
        }
    }));
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::{align_of, size_of, MaybeUninit};

    #[test]
    fn ffi_repr_c_layout_parity() {
        assert_eq!(size_of::<SubPlantingSlot>(), 40);
        assert_eq!(align_of::<SubPlantingSlot>(), 8);
        assert_eq!(size_of::<SubTrunkDetection>(), 32);
        assert_eq!(align_of::<SubTrunkDetection>(), 8);
        assert_eq!(size_of::<SubAlignConfig>(), 160);
        assert_eq!(align_of::<SubAlignConfig>(), 8);
        assert_eq!(size_of::<SubAssignment>(), 40);
        assert_eq!(align_of::<SubAssignment>(), 8);
        assert_eq!(size_of::<SubRowAlignResult>(), 6 * size_of::<usize>() + 16);
        assert_eq!(align_of::<SubRowAlignResult>(), align_of::<usize>());
        assert_eq!(size_of::<SubPose2D>(), 24);
        assert_eq!(align_of::<SubPose2D>(), 8);
        assert_eq!(size_of::<SubPoseStd>(), 24);
        assert_eq!(align_of::<SubPoseStd>(), 8);
        assert_eq!(size_of::<SubOdomStep>(), 32);
        assert_eq!(align_of::<SubOdomStep>(), 8);
        assert_eq!(size_of::<SubLocalTrunkObs>(), 24);
        assert_eq!(align_of::<SubLocalTrunkObs>(), 8);
        assert_eq!(size_of::<SubPoseEstimate>(), 64);
        assert_eq!(align_of::<SubPoseEstimate>(), 8);
        assert_eq!(size_of::<SubSeeTreeConfig>(), 80);
        assert_eq!(align_of::<SubSeeTreeConfig>(), 8);
    }

    #[test]
    fn ffi_accepts_uninit_reserved_bytes_and_zeros_outputs() {
        let slots: Vec<SubPlantingSlot> = (0..8u32)
            .map(|i| SubPlantingSlot {
                slot_id: 100 + u64::from(i),
                row_id: 1,
                slot_index: i,
                x_m: f64::from(i),
                y_m: 0.0,
                prior_caliper_m: 0.08,
                flags: 0,
                _reserved: [MaybeUninit::uninit(); 3],
            })
            .collect();
        let dets: Vec<SubTrunkDetection> = slots
            .iter()
            .map(|s| SubTrunkDetection {
                detection_id: 500 + s.slot_id,
                x_m: s.x_m + 0.01,
                y_m: 0.0,
                caliper_m: 0.08,
                confidence: 0.95,
            })
            .collect();

        // Default config must zero-initialize _reserved.
        let mut cfg = sub_rowalign_default_config();
        for byte in cfg._reserved {
            assert_eq!(unsafe { byte.assume_init() }, 0);
        }
        // Calling FFI with uninitialized _reserved on input structs must be UB-free.
        cfg._reserved = [MaybeUninit::uninit(); 3];

        let mut result = SubRowAlignResult::empty();
        let status = unsafe {
            sub_rowalign_align_row(
                slots.as_ptr(),
                slots.len(),
                dets.as_ptr(),
                dets.len(),
                &cfg,
                &mut result,
            )
        };
        assert_eq!(status, SubStatus::Ok);
        assert_eq!(result.assignments_len, slots.len());
        assert_eq!(unsafe { result._reserved.assume_init() }, 0);
        let assignments =
            unsafe { slice::from_raw_parts(result.assignments, result.assignments_len) };
        for a in assignments {
            for byte in a._reserved {
                assert_eq!(unsafe { byte.assume_init() }, 0);
            }
        }
        unsafe { sub_rowalign_result_free(&mut result) };
        assert_eq!(unsafe { result._reserved.assume_init() }, 0);

        let filter = unsafe {
            sub_seetree_new(
                slots.as_ptr(),
                slots.len(),
                SubPose2D {
                    x_m: 1.0,
                    y_m: -1.2,
                    theta_rad: 0.0,
                },
                SubPoseStd {
                    x_m: 0.3,
                    y_m: 0.2,
                    theta_rad: 0.05,
                },
                64,
                42,
            )
        };
        assert!(!filter.is_null());

        let odom = SubOdomStep {
            ds_m: 0.5,
            dtheta_rad: 0.0,
            dlat_m: 0.0,
            in_headland: 0,
            _reserved: [MaybeUninit::uninit(); 7],
        };
        assert_eq!(unsafe { sub_seetree_predict(filter, odom) }, SubStatus::Ok);

        let obs = [SubLocalTrunkObs {
            x_m: 0.0,
            y_m: 1.2,
            caliper_m: 0.08,
            confidence: 0.95,
        }];
        let mut est = MaybeUninit::<SubPoseEstimate>::uninit();
        assert_eq!(
            unsafe { sub_seetree_update(filter, obs.as_ptr(), obs.len(), est.as_mut_ptr()) },
            SubStatus::Ok
        );
        let est = unsafe { est.assume_init() };
        for byte in est._reserved {
            assert_eq!(unsafe { byte.assume_init() }, 0);
        }
        unsafe { sub_seetree_free(filter) };
    }
}
