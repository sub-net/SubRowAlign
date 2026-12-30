//! Shared public data types, configuration, and errors for `sub-rowalign-core`.

use alloc::vec::Vec;
use core::fmt;

/// Slot flag bit 0: slot is expected to be empty (previously removed or unplanted).
pub const FLAG_EXPECTED_EMPTY: u8 = 1;

/// Slot flag bit 1: slot is known to contain a recently planted young tree / sapling.
pub const FLAG_KNOWN_REPLANT: u8 = 2;

/// A surveyed planting slot in a local right-handed metric ENU coordinate frame.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct PlantingSlot {
    /// Globally unique slot identifier.
    pub slot_id: u64,
    /// Planting row identifier.
    pub row_id: u32,
    /// Zero-based monotonic slot index along the row.
    pub slot_index: u32,
    /// Easting coordinate in metres (local metric ENU).
    pub x_m: f64,
    /// Northing coordinate in metres (local metric ENU).
    pub y_m: f64,
    /// Prior measured trunk diameter / caliper in metres (`NaN` or `<= 0.0` if unknown).
    pub prior_caliper_m: f32,
    /// Bitmask of slot attributes (`FLAG_EXPECTED_EMPTY`, `FLAG_KNOWN_REPLANT`).
    pub flags: u8,
}

impl PlantingSlot {
    /// Returns `true` if `FLAG_EXPECTED_EMPTY` is set.
    #[inline]
    pub const fn is_expected_empty(self) -> bool {
        (self.flags & FLAG_EXPECTED_EMPTY) != 0
    }

    /// Returns `true` if `FLAG_KNOWN_REPLANT` is set.
    #[inline]
    pub const fn is_known_replant(self) -> bool {
        (self.flags & FLAG_KNOWN_REPLANT) != 0
    }

    /// Returns `true` if `prior_caliper_m` is a valid positive finite measurement.
    #[inline]
    pub fn has_valid_caliper(self) -> bool {
        self.prior_caliper_m.is_finite() && self.prior_caliper_m > 0.0
    }
}

/// A detected stem / trunk landmark in the same local metric ENU frame.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct TrunkDetection {
    /// Unique identifier for this detection.
    pub detection_id: u64,
    /// Easting coordinate in metres (local metric ENU).
    pub x_m: f64,
    /// Northing coordinate in metres (local metric ENU).
    pub y_m: f64,
    /// Measured trunk diameter / caliper in metres (`NaN` or `<= 0.0` if unavailable).
    pub caliper_m: f32,
    /// Detector confidence in `[0.0, 1.0]`.
    pub confidence: f32,
}

impl TrunkDetection {
    /// Returns `true` if `caliper_m` is a valid positive finite measurement.
    #[inline]
    pub fn has_valid_caliper(self) -> bool {
        self.caliper_m.is_finite() && self.caliper_m > 0.0
    }
}

/// Classification status for an assigned `(detection, slot)` pair.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum MatchStatus {
    /// Confident 1-to-1 match with sufficient ambiguity margin and consistent caliper.
    Matched = 0,
    /// Assigned, but separation to the second-best candidate is below `ambiguity_margin_m`.
    Ambiguous = 1,
    /// Matched to an existing slot whose observed caliper dropped significantly vs prior.
    SuspectedReplant = 2,
}

/// One resolved detection-to-slot assignment with geometric residuals and confidence metrics.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Assignment {
    /// Detection identifier from the input `TrunkDetection`.
    pub detection_id: u64,
    /// Assigned slot identifier from the input `PlantingSlot`.
    pub slot_id: u64,
    /// Signed cross-track distance in metres (positive to the left of forward row travel).
    pub cross_track_m: f32,
    /// Along-track arc-length coordinate of the detection in metres along the row polyline.
    pub along_track_m: f32,
    /// Distance margin in metres to the next-best competing slot (incorporating DP path delta).
    pub margin_to_next_m: f32,
    /// Residual along-track error `(s_det + row_shift_m) - s_slot` in metres after global shift.
    pub row_shift_residual_m: f32,
    /// Cascade-graph neighborhood consistency score in `[0.0, 1.0]`.
    pub graph_score: f32,
    /// Classification status (`Matched`, `Ambiguous`, `SuspectedReplant`).
    pub status: MatchStatus,
}

/// Full registration result for a single planting row.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct RowAlignResult {
    /// Assigned `(detection -> slot)` matches in monotonic along-track order.
    pub assignments: Vec<Assignment>,
    /// Slot IDs that were skipped (unoccupied / missing tree).
    pub missing_slot_ids: Vec<u64>,
    /// Detection IDs that were rejected as spurious (e.g. trellis posts, adjacent-row bleed).
    pub unmatched_detection_ids: Vec<u64>,
    /// Global along-track shift `delta_s` (metres) estimated by Stage 1 RANSAC.
    pub row_shift_m: f32,
    /// Estimated heading skew residual (radians) from Stage 1 SE(2) refinement.
    pub row_heading_residual_rad: f32,
    /// Fraction of valid detections supporting the Stage 1 consensus model in `[0.0, 1.0]`.
    pub inlier_ratio: f32,
}

/// Configuration parameters for `align_row`.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct AlignConfig {
    /// Nominal in-row tree spacing in metres. If `<= 0.0`, inferred from median consecutive slot spacing.
    pub nominal_spacing_m: f64,
    /// Maximum absolute along-track GNSS shift (metres) searched in Stage 1 RANSAC.
    pub max_shift_m: f64,
    /// Maximum absolute heading skew (radians) accepted in Stage 1 SE(2) refinement.
    pub max_heading_skew_rad: f64,
    /// Stage 1 RANSAC inlier tolerance in metres. If `<= 0.0`, defaults to `0.25 * spacing_m`.
    pub ransac_inlier_tol_m: f64,
    /// Number of deterministic RANSAC sampling iterations.
    pub ransac_iterations: u32,
    /// Maximum allowed absolute cross-track offset (metres) from the row centerline.
    pub max_cross_track_m: f64,
    /// Whether to run 2D SE(2) Kabsch + trimmed least-squares refinement in Stage 1.
    pub enable_se2_ransac: bool,
    /// Number of spatial nearest neighbors `k` in the Stage 2 cascade neighborhood graph.
    pub graph_knn: u32,
    /// Maximum edge length (metres) in the Stage 2 neighborhood graph.
    pub graph_max_edge_m: f64,
    /// Edge vector tolerance (metres) for Stage 2 neighborhood consistency matching.
    pub graph_edge_tol_m: f64,
    /// Maximum along-track residual (metres) for a Stage 3 match. If `<= 0.0`, defaults to `0.45 * spacing_m`.
    pub max_match_m: f64,
    /// Penalty for skipping an expected-occupied catalog slot (missing tree).
    pub gap_slot_cost: f64,
    /// Reduced penalty for skipping a slot flagged `FLAG_EXPECTED_EMPTY` or `FLAG_KNOWN_REPLANT`.
    pub expected_empty_gap_cost: f64,
    /// Penalty for skipping an unassigned detection (trellis post / false positive).
    pub spurious_det_cost: f64,
    /// Quadratic weight on along-track residual in Stage 3 DP match cost.
    pub weight_along: f64,
    /// Quadratic weight on cross-track residual in Stage 3 DP match cost.
    pub weight_cross: f64,
    /// Linear weight on `(1.0 - graph_score)` in Stage 3 DP match cost.
    pub weight_graph: f64,
    /// Weight on normalized caliper mismatch in Stage 3 DP match cost.
    pub weight_caliper: f64,
    /// Expected trunk caliper measurement standard deviation (metres).
    pub caliper_sigma_m: f64,
    /// Minimum `margin_to_next_m` (metres) required to avoid `MatchStatus::Ambiguous`.
    pub ambiguity_margin_m: f64,
    /// Fractional caliper drop `(prior - obs) / prior` threshold for `MatchStatus::SuspectedReplant`.
    pub replant_drop_ratio: f32,
    /// Deterministic PRNG seed for RANSAC sampling.
    pub seed: u64,
}

impl Default for AlignConfig {
    fn default() -> Self {
        Self {
            nominal_spacing_m: 0.0,
            max_shift_m: 3.5,
            max_heading_skew_rad: 0.0873, // ~5 deg
            ransac_inlier_tol_m: 0.0,
            ransac_iterations: 256,
            max_cross_track_m: 0.75,
            enable_se2_ransac: true,
            graph_knn: 4,
            graph_max_edge_m: 4.0,
            graph_edge_tol_m: 0.25,
            max_match_m: 0.0,
            gap_slot_cost: 1.0,
            expected_empty_gap_cost: 0.35,
            spurious_det_cost: 1.0,
            weight_along: 12.0,
            weight_cross: 6.0,
            weight_graph: 1.4,
            weight_caliper: 0.25,
            caliper_sigma_m: 0.025,
            ambiguity_margin_m: 0.25,
            replant_drop_ratio: 0.35,
            seed: 0x5355_4252_4F57_414C,
        }
    }
}

/// Error conditions returned by row registration and particle-filter entry points.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum AlignError {
    /// Insufficient planting slots provided (e.g. empty slice, or `< 2` slots for a row polyline).
    InsufficientSlots,
    /// Non-finite (`NaN` or infinite) floating-point value found in input geometry or parameters.
    NonFiniteInput,
    /// Row polyline geometry is degenerate (zero total length or coincident consecutive vertices).
    DegenerateRowGeometry,
    /// Invalid configuration value (e.g. negative tolerance, zero particles, out-of-range ratio).
    InvalidConfig,
    /// Invalid slot ordering or duplicate slot indices.
    InvalidSlotOrder,
}

impl fmt::Display for AlignError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InsufficientSlots => write!(f, "insufficient planting slots"),
            Self::NonFiniteInput => write!(f, "non-finite floating-point value in input"),
            Self::DegenerateRowGeometry => write!(f, "degenerate row polyline geometry"),
            Self::InvalidConfig => write!(f, "invalid configuration parameter"),
            Self::InvalidSlotOrder => write!(f, "invalid or duplicate slot ordering"),
        }
    }
}

impl core::error::Error for AlignError {}

/// Planar robot pose in the local right-handed metric ENU frame.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Pose2D {
    /// Easting position in metres.
    pub x_m: f64,
    /// Northing position in metres.
    pub y_m: f64,
    /// Heading angle in radians (counter-clockwise from +East).
    pub theta_rad: f64,
}

/// Standard deviations for a planar pose in the local ENU frame.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct PoseStd {
    /// Easting standard deviation in metres.
    pub x_m: f64,
    /// Northing standard deviation in metres.
    pub y_m: f64,
    /// Heading standard deviation in radians.
    pub theta_rad: f64,
}

impl Default for PoseStd {
    fn default() -> Self {
        Self {
            x_m: 1.0,
            y_m: 0.5,
            theta_rad: 0.15,
        }
    }
}

/// Incremental odometry step for the SeeTree particle filter motion model.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct OdomStep {
    /// Forward displacement along robot heading in metres.
    pub ds_m: f64,
    /// Heading change in radians (counter-clockwise positive).
    pub dtheta_rad: f64,
    /// Lateral displacement in metres (positive to the left of robot heading).
    pub dlat_m: f64,
    /// True while the vehicle is executing an out-of-row headland maneuver.
    pub in_headland: bool,
}

/// Trunk observation in the robot's local frame (`+x` forward, `+y` left).
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct LocalTrunkObs {
    /// Forward position in metres (`+x` ahead of sensor origin).
    pub x_m: f64,
    /// Lateral position in metres (`+y` to the left of sensor origin).
    pub y_m: f64,
    /// Observed trunk diameter / caliper in metres (`NaN` or `<= 0.0` if unavailable).
    pub caliper_m: f32,
    /// Detection confidence in `[0.0, 1.0]`.
    pub confidence: f32,
}

impl LocalTrunkObs {
    /// Returns `true` if `caliper_m` is a valid positive finite measurement.
    #[inline]
    pub fn has_valid_caliper(self) -> bool {
        self.caliper_m.is_finite() && self.caliper_m > 0.0
    }
}

/// Single particle hypothesis inside `SeeTreeFilter`.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Particle {
    /// Easting hypothesis in metres.
    pub x_m: f64,
    /// Northing hypothesis in metres.
    pub y_m: f64,
    /// Heading hypothesis in radians.
    pub theta_rad: f64,
    /// Normalized particle weight (sums to `1.0` across the filter).
    pub weight: f64,
}

/// Posterior pose estimate produced by `SeeTreeFilter`.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct PoseEstimate {
    /// Weighted mean pose (with circular mean for `theta_rad`).
    pub pose: Pose2D,
    /// Weighted standard deviation of the particle cloud.
    pub std: PoseStd,
    /// Effective sample size `N_eff = 1 / sum(w_i^2)`.
    pub n_eff: f64,
    /// Matched planting row identifier, if locked onto a row.
    pub matched_row_id: Option<u32>,
    /// Whether the filter is currently in an out-of-row headland maneuver.
    pub in_headland: bool,
}

/// Configuration parameters for `SeeTreeFilter`.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SeeTreeConfig {
    /// Forward motion process noise std (metres).
    pub sigma_s_m: f64,
    /// Lateral motion process noise std (metres).
    pub sigma_lat_m: f64,
    /// Heading motion process noise std (radians).
    pub sigma_theta_rad: f64,
    /// Trunk position observation noise std (metres).
    pub sigma_pos_m: f64,
    /// Trunk caliper / width observation noise std (metres).
    pub sigma_width_m: f64,
    /// Maximum Euclidean gating radius (metres) for matching a trunk observation to a catalog slot.
    pub max_obs_dist_m: f64,
    /// Outlier negative log-likelihood floor per observation (Huber-like cap against unmapped posts).
    pub outlier_nll_floor: f64,
    /// Systematic resampling threshold as a fraction of `num_particles` (default `0.5`).
    pub resample_ratio: f64,
    /// Spatial grid cell size in metres for O(1) nearest-slot lookup.
    pub grid_cell_m: f64,
    /// Process noise scale multiplier while `in_headland` is true.
    pub headland_noise_scale: f64,
}

impl Default for SeeTreeConfig {
    fn default() -> Self {
        Self {
            sigma_s_m: 0.08,
            sigma_lat_m: 0.04,
            sigma_theta_rad: 0.025,
            sigma_pos_m: 0.18,
            sigma_width_m: 0.025,
            max_obs_dist_m: 0.75,
            outlier_nll_floor: 6.0,
            resample_ratio: 0.5,
            grid_cell_m: 1.5,
            headland_noise_scale: 1.5,
        }
    }
}
