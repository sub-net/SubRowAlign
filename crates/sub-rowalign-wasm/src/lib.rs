//! WebAssembly (`wasm-bindgen`) bindings for `sub-rowalign-core`.
//!
//! Exposes JSON-based batch row registration (`align_row_json`), a stateful
//! online particle filter (`WasmSeeTreeFilter`), and a stateless convenience
//! runner (`step_particle_filter`) for browser visualization and debugging.

#![forbid(unsafe_code)]

use serde::{Deserialize, Serialize};
use sub_rowalign_core::{
    align_row, AlignConfig, Assignment, LocalTrunkObs, MatchStatus, OdomStep, Particle,
    PlantingSlot, Pose2D, PoseEstimate, PoseStd, RowAlignResult, SeeTreeConfig, SeeTreeFilter,
    TrunkDetection,
};
use wasm_bindgen::prelude::*;

fn default_confidence() -> f32 {
    1.0
}

fn default_num_particles() -> usize {
    512
}

fn default_seed() -> u64 {
    0x5355_4252_4F57_414C
}

#[derive(Debug, Clone, Deserialize)]
struct JsPlantingSlot {
    slot_id: u64,
    #[serde(default)]
    row_id: u32,
    slot_index: u32,
    x_m: f64,
    y_m: f64,
    #[serde(default)]
    prior_caliper_m: Option<f32>,
    #[serde(default)]
    flags: u8,
}

impl From<JsPlantingSlot> for PlantingSlot {
    fn from(s: JsPlantingSlot) -> Self {
        Self {
            slot_id: s.slot_id,
            row_id: s.row_id,
            slot_index: s.slot_index,
            x_m: s.x_m,
            y_m: s.y_m,
            prior_caliper_m: s.prior_caliper_m.unwrap_or(f32::NAN),
            flags: s.flags,
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
struct JsTrunkDetection {
    detection_id: u64,
    x_m: f64,
    y_m: f64,
    #[serde(default)]
    caliper_m: Option<f32>,
    #[serde(default = "default_confidence")]
    confidence: f32,
}

impl From<JsTrunkDetection> for TrunkDetection {
    fn from(d: JsTrunkDetection) -> Self {
        Self {
            detection_id: d.detection_id,
            x_m: d.x_m,
            y_m: d.y_m,
            caliper_m: d.caliper_m.unwrap_or(f32::NAN),
            confidence: d.confidence,
        }
    }
}

#[derive(Debug, Clone, Default, Deserialize)]
struct JsAlignConfig {
    nominal_spacing_m: Option<f64>,
    max_shift_m: Option<f64>,
    max_heading_skew_rad: Option<f64>,
    ransac_inlier_tol_m: Option<f64>,
    ransac_iterations: Option<u32>,
    max_cross_track_m: Option<f64>,
    enable_se2_ransac: Option<bool>,
    graph_knn: Option<u32>,
    graph_max_edge_m: Option<f64>,
    graph_edge_tol_m: Option<f64>,
    max_match_m: Option<f64>,
    gap_slot_cost: Option<f64>,
    expected_empty_gap_cost: Option<f64>,
    spurious_det_cost: Option<f64>,
    weight_along: Option<f64>,
    weight_cross: Option<f64>,
    weight_graph: Option<f64>,
    weight_caliper: Option<f64>,
    caliper_sigma_m: Option<f64>,
    ambiguity_margin_m: Option<f64>,
    replant_drop_ratio: Option<f32>,
    seed: Option<u64>,
}

impl From<JsAlignConfig> for AlignConfig {
    fn from(c: JsAlignConfig) -> Self {
        let mut out = AlignConfig::default();
        if let Some(v) = c.nominal_spacing_m {
            out.nominal_spacing_m = v;
        }
        if let Some(v) = c.max_shift_m {
            out.max_shift_m = v;
        }
        if let Some(v) = c.max_heading_skew_rad {
            out.max_heading_skew_rad = v;
        }
        if let Some(v) = c.ransac_inlier_tol_m {
            out.ransac_inlier_tol_m = v;
        }
        if let Some(v) = c.ransac_iterations {
            out.ransac_iterations = v;
        }
        if let Some(v) = c.max_cross_track_m {
            out.max_cross_track_m = v;
        }
        if let Some(v) = c.enable_se2_ransac {
            out.enable_se2_ransac = v;
        }
        if let Some(v) = c.graph_knn {
            out.graph_knn = v;
        }
        if let Some(v) = c.graph_max_edge_m {
            out.graph_max_edge_m = v;
        }
        if let Some(v) = c.graph_edge_tol_m {
            out.graph_edge_tol_m = v;
        }
        if let Some(v) = c.max_match_m {
            out.max_match_m = v;
        }
        if let Some(v) = c.gap_slot_cost {
            out.gap_slot_cost = v;
        }
        if let Some(v) = c.expected_empty_gap_cost {
            out.expected_empty_gap_cost = v;
        }
        if let Some(v) = c.spurious_det_cost {
            out.spurious_det_cost = v;
        }
        if let Some(v) = c.weight_along {
            out.weight_along = v;
        }
        if let Some(v) = c.weight_cross {
            out.weight_cross = v;
        }
        if let Some(v) = c.weight_graph {
            out.weight_graph = v;
        }
        if let Some(v) = c.weight_caliper {
            out.weight_caliper = v;
        }
        if let Some(v) = c.caliper_sigma_m {
            out.caliper_sigma_m = v;
        }
        if let Some(v) = c.ambiguity_margin_m {
            out.ambiguity_margin_m = v;
        }
        if let Some(v) = c.replant_drop_ratio {
            out.replant_drop_ratio = v;
        }
        if let Some(v) = c.seed {
            out.seed = v;
        }
        out
    }
}

#[derive(Debug, Deserialize)]
struct AlignRowInput {
    slots: Vec<JsPlantingSlot>,
    #[serde(default)]
    detections: Vec<JsTrunkDetection>,
    #[serde(default)]
    config: Option<JsAlignConfig>,
}

#[derive(Debug, Serialize, Deserialize)]
struct JsAssignment {
    detection_id: u64,
    slot_id: u64,
    cross_track_m: f32,
    along_track_m: f32,
    margin_to_next_m: f32,
    row_shift_residual_m: f32,
    graph_score: f32,
    status: &'static str,
}

impl From<Assignment> for JsAssignment {
    fn from(a: Assignment) -> Self {
        let status = match a.status {
            MatchStatus::Matched => "Matched",
            MatchStatus::Ambiguous => "Ambiguous",
            MatchStatus::SuspectedReplant => "SuspectedReplant",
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
        }
    }
}

#[derive(Debug, Serialize)]
struct JsRowAlignResult {
    assignments: Vec<JsAssignment>,
    missing_slot_ids: Vec<u64>,
    unmatched_detection_ids: Vec<u64>,
    row_shift_m: f32,
    row_heading_residual_rad: f32,
    inlier_ratio: f32,
}

impl From<RowAlignResult> for JsRowAlignResult {
    fn from(r: RowAlignResult) -> Self {
        Self {
            assignments: r.assignments.into_iter().map(JsAssignment::from).collect(),
            missing_slot_ids: r.missing_slot_ids,
            unmatched_detection_ids: r.unmatched_detection_ids,
            row_shift_m: r.row_shift_m,
            row_heading_residual_rad: r.row_heading_residual_rad,
            inlier_ratio: r.inlier_ratio,
        }
    }
}

#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
struct JsPose2D {
    x_m: f64,
    y_m: f64,
    theta_rad: f64,
}

impl From<JsPose2D> for Pose2D {
    fn from(p: JsPose2D) -> Self {
        Self {
            x_m: p.x_m,
            y_m: p.y_m,
            theta_rad: p.theta_rad,
        }
    }
}

impl From<Pose2D> for JsPose2D {
    fn from(p: Pose2D) -> Self {
        Self {
            x_m: p.x_m,
            y_m: p.y_m,
            theta_rad: p.theta_rad,
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
struct JsPoseStd {
    x_m: f64,
    y_m: f64,
    theta_rad: f64,
}

impl Default for JsPoseStd {
    fn default() -> Self {
        let d = PoseStd::default();
        Self {
            x_m: d.x_m,
            y_m: d.y_m,
            theta_rad: d.theta_rad,
        }
    }
}

impl From<JsPoseStd> for PoseStd {
    fn from(s: JsPoseStd) -> Self {
        Self {
            x_m: s.x_m,
            y_m: s.y_m,
            theta_rad: s.theta_rad,
        }
    }
}

impl From<PoseStd> for JsPoseStd {
    fn from(s: PoseStd) -> Self {
        Self {
            x_m: s.x_m,
            y_m: s.y_m,
            theta_rad: s.theta_rad,
        }
    }
}

#[derive(Debug, Clone, Copy, Default, Deserialize)]
struct JsOdomStep {
    #[serde(default)]
    ds_m: f64,
    #[serde(default)]
    dtheta_rad: f64,
    #[serde(default)]
    dlat_m: f64,
    #[serde(default)]
    in_headland: bool,
}

impl From<JsOdomStep> for OdomStep {
    fn from(o: JsOdomStep) -> Self {
        Self {
            ds_m: o.ds_m,
            dtheta_rad: o.dtheta_rad,
            dlat_m: o.dlat_m,
            in_headland: o.in_headland,
        }
    }
}

#[derive(Debug, Clone, Copy, Deserialize)]
struct JsLocalTrunkObs {
    x_m: f64,
    y_m: f64,
    #[serde(default)]
    caliper_m: Option<f32>,
    #[serde(default = "default_confidence")]
    confidence: f32,
}

impl From<JsLocalTrunkObs> for LocalTrunkObs {
    fn from(o: JsLocalTrunkObs) -> Self {
        Self {
            x_m: o.x_m,
            y_m: o.y_m,
            caliper_m: o.caliper_m.unwrap_or(f32::NAN),
            confidence: o.confidence,
        }
    }
}

#[derive(Debug, Clone, Default, Deserialize)]
struct JsSeeTreeConfig {
    sigma_s_m: Option<f64>,
    sigma_lat_m: Option<f64>,
    sigma_theta_rad: Option<f64>,
    sigma_pos_m: Option<f64>,
    sigma_width_m: Option<f64>,
    max_obs_dist_m: Option<f64>,
    outlier_nll_floor: Option<f64>,
    resample_ratio: Option<f64>,
    grid_cell_m: Option<f64>,
    headland_noise_scale: Option<f64>,
}

impl From<JsSeeTreeConfig> for SeeTreeConfig {
    fn from(c: JsSeeTreeConfig) -> Self {
        let mut out = SeeTreeConfig::default();
        if let Some(v) = c.sigma_s_m {
            out.sigma_s_m = v;
        }
        if let Some(v) = c.sigma_lat_m {
            out.sigma_lat_m = v;
        }
        if let Some(v) = c.sigma_theta_rad {
            out.sigma_theta_rad = v;
        }
        if let Some(v) = c.sigma_pos_m {
            out.sigma_pos_m = v;
        }
        if let Some(v) = c.sigma_width_m {
            out.sigma_width_m = v;
        }
        if let Some(v) = c.max_obs_dist_m {
            out.max_obs_dist_m = v;
        }
        if let Some(v) = c.outlier_nll_floor {
            out.outlier_nll_floor = v;
        }
        if let Some(v) = c.resample_ratio {
            out.resample_ratio = v;
        }
        if let Some(v) = c.grid_cell_m {
            out.grid_cell_m = v;
        }
        if let Some(v) = c.headland_noise_scale {
            out.headland_noise_scale = v;
        }
        out
    }
}

#[derive(Debug, Clone, Copy, Serialize)]
struct JsParticle {
    x_m: f64,
    y_m: f64,
    theta_rad: f64,
    weight: f64,
}

impl From<Particle> for JsParticle {
    fn from(p: Particle) -> Self {
        Self {
            x_m: p.x_m,
            y_m: p.y_m,
            theta_rad: p.theta_rad,
            weight: p.weight,
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize)]
struct JsPoseEstimate {
    pose: JsPose2D,
    std: JsPoseStd,
    n_eff: f64,
    matched_row_id: Option<u32>,
    in_headland: bool,
}

impl From<PoseEstimate> for JsPoseEstimate {
    fn from(e: PoseEstimate) -> Self {
        Self {
            pose: JsPose2D::from(e.pose),
            std: JsPoseStd::from(e.std),
            n_eff: e.n_eff,
            matched_row_id: e.matched_row_id,
            in_headland: e.in_headland,
        }
    }
}

#[derive(Debug, Deserialize)]
struct SeeTreeInitInput {
    slots: Vec<JsPlantingSlot>,
    #[serde(default)]
    init_pose: JsPose2D,
    #[serde(default)]
    init_std: JsPoseStd,
    #[serde(default = "default_num_particles")]
    num_particles: usize,
    #[serde(default = "default_seed")]
    seed: u64,
    #[serde(default)]
    config: Option<JsSeeTreeConfig>,
}

#[derive(Debug, Deserialize)]
struct SeeTreeStepPayload {
    #[serde(default)]
    odom: Option<JsOdomStep>,
    #[serde(default)]
    observations: Vec<JsLocalTrunkObs>,
}

#[derive(Debug, Deserialize)]
struct StepParticleFilterInput {
    slots: Vec<JsPlantingSlot>,
    #[serde(default)]
    init_pose: JsPose2D,
    #[serde(default)]
    init_std: JsPoseStd,
    #[serde(default = "default_num_particles")]
    num_particles: usize,
    #[serde(default = "default_seed")]
    seed: u64,
    #[serde(default)]
    config: Option<JsSeeTreeConfig>,
    #[serde(default)]
    odom: Option<JsOdomStep>,
    #[serde(default)]
    observations: Option<Vec<JsLocalTrunkObs>>,
    #[serde(default)]
    steps: Vec<SeeTreeStepPayload>,
}

#[derive(Debug, Serialize)]
struct FilterStepOutput {
    estimate: JsPoseEstimate,
    particles: Vec<JsParticle>,
}

#[derive(Debug, Serialize)]
struct StepParticleFilterOutput {
    estimate: JsPoseEstimate,
    trajectory: Vec<JsPoseEstimate>,
    particles: Vec<JsParticle>,
}

fn validate_odom(o: &OdomStep) -> Result<(), String> {
    if !o.ds_m.is_finite() || !o.dtheta_rad.is_finite() || !o.dlat_m.is_finite() {
        return Err("non-finite odometry input".to_string());
    }
    Ok(())
}

fn validate_obs(obs: &[LocalTrunkObs]) -> Result<(), String> {
    for o in obs {
        if !o.x_m.is_finite()
            || !o.y_m.is_finite()
            || !(o.x_m as f32).is_finite()
            || !(o.y_m as f32).is_finite()
            || !o.confidence.is_finite()
            || o.caliper_m.is_infinite()
        {
            return Err("non-finite trunk observation".to_string());
        }
    }
    Ok(())
}

fn align_row_json_inner(input_json: &str) -> Result<String, String> {
    let input: AlignRowInput =
        serde_json::from_str(input_json).map_err(|e| format!("invalid input JSON: {e}"))?;
    let slots: Vec<PlantingSlot> = input.slots.into_iter().map(PlantingSlot::from).collect();
    let detections: Vec<TrunkDetection> = input
        .detections
        .into_iter()
        .map(TrunkDetection::from)
        .collect();
    let cfg = input.config.map(AlignConfig::from).unwrap_or_default();

    let res = align_row(&slots, &detections, &cfg).map_err(|e| e.to_string())?;
    let out = JsRowAlignResult::from(res);
    serde_json::to_string(&out).map_err(|e| format!("serialization error: {e}"))
}

fn step_particle_filter_inner(input_json: &str) -> Result<String, String> {
    let input: StepParticleFilterInput =
        serde_json::from_str(input_json).map_err(|e| format!("invalid input JSON: {e}"))?;
    let slots: Vec<PlantingSlot> = input.slots.into_iter().map(PlantingSlot::from).collect();
    let cfg = input.config.map(SeeTreeConfig::from).unwrap_or_default();

    let mut filter = SeeTreeFilter::with_config(
        &slots,
        Pose2D::from(input.init_pose),
        PoseStd::from(input.init_std),
        input.num_particles,
        input.seed,
        cfg,
    )
    .map_err(|e| e.to_string())?;

    let mut validated_steps: Vec<(Option<OdomStep>, Vec<LocalTrunkObs>)> = Vec::new();
    if !input.steps.is_empty() {
        for step in input.steps {
            let odom = step.odom.map(OdomStep::from);
            if let Some(ref o) = odom {
                validate_odom(o)?;
            }
            let obs: Vec<LocalTrunkObs> = step
                .observations
                .into_iter()
                .map(LocalTrunkObs::from)
                .collect();
            validate_obs(&obs)?;
            validated_steps.push((odom, obs));
        }
    } else if input.odom.is_some() || input.observations.is_some() {
        let odom = input.odom.map(OdomStep::from);
        if let Some(ref o) = odom {
            validate_odom(o)?;
        }
        let obs: Vec<LocalTrunkObs> = input
            .observations
            .unwrap_or_default()
            .into_iter()
            .map(LocalTrunkObs::from)
            .collect();
        validate_obs(&obs)?;
        validated_steps.push((odom, obs));
    }

    let mut trajectory = Vec::with_capacity(validated_steps.len());
    for (odom, obs) in validated_steps {
        if let Some(o) = odom {
            filter.predict(o);
        }
        let est = filter.update(&obs);
        trajectory.push(JsPoseEstimate::from(est));
    }

    let estimate = trajectory
        .last()
        .copied()
        .unwrap_or_else(|| JsPoseEstimate::from(filter.estimate()));
    let particles: Vec<JsParticle> = filter
        .particles()
        .iter()
        .copied()
        .map(JsParticle::from)
        .collect();

    let out = StepParticleFilterOutput {
        estimate,
        trajectory,
        particles,
    };
    serde_json::to_string(&out).map_err(|e| format!("serialization error: {e}"))
}

/// Return the `sub-rowalign-wasm` crate version string.
#[wasm_bindgen]
pub fn version() -> String {
    env!("CARGO_PKG_VERSION").to_string()
}

/// Run batch 4-stage row alignment from a JSON payload and return assignments,
/// missing slot IDs, unmatched detection IDs, and alignment residuals as JSON.
#[wasm_bindgen]
pub fn align_row_json(input_json: &str) -> Result<String, JsValue> {
    align_row_json_inner(input_json).map_err(|e| JsValue::from_str(&e))
}

/// Stateless convenience wrapper that initializes a `SeeTreeFilter` from JSON,
/// runs one or more `(odom, observations)` steps, and returns the posterior
/// pose estimate, trajectory, and particle cloud as JSON.
#[wasm_bindgen]
pub fn step_particle_filter(input_json: &str) -> Result<String, JsValue> {
    step_particle_filter_inner(input_json).map_err(|e| JsValue::from_str(&e))
}

/// Stateful online SeeTree trunk-width particle filter for interactive browser visualization.
#[wasm_bindgen]
pub struct WasmSeeTreeFilter {
    inner: SeeTreeFilter,
}

impl WasmSeeTreeFilter {
    fn from_json_inner(init_json: &str) -> Result<Self, String> {
        let input: SeeTreeInitInput =
            serde_json::from_str(init_json).map_err(|e| format!("invalid init JSON: {e}"))?;
        let slots: Vec<PlantingSlot> = input.slots.into_iter().map(PlantingSlot::from).collect();
        let cfg = input.config.map(SeeTreeConfig::from).unwrap_or_default();
        let inner = SeeTreeFilter::with_config(
            &slots,
            Pose2D::from(input.init_pose),
            PoseStd::from(input.init_std),
            input.num_particles,
            input.seed,
            cfg,
        )
        .map_err(|e| e.to_string())?;
        Ok(Self { inner })
    }

    fn predict_inner(&mut self, odom_json: &str) -> Result<(), String> {
        let odom_js: JsOdomStep =
            serde_json::from_str(odom_json).map_err(|e| format!("invalid odom JSON: {e}"))?;
        let odom = OdomStep::from(odom_js);
        validate_odom(&odom)?;
        self.inner.predict(odom);
        Ok(())
    }

    fn update_inner(&mut self, obs_json: &str) -> Result<String, String> {
        let obs_js: Vec<JsLocalTrunkObs> = serde_json::from_str(obs_json)
            .map_err(|e| format!("invalid observations JSON: {e}"))?;
        let obs: Vec<LocalTrunkObs> = obs_js.into_iter().map(LocalTrunkObs::from).collect();
        validate_obs(&obs)?;
        let est = self.inner.update(&obs);
        let out = FilterStepOutput {
            estimate: JsPoseEstimate::from(est),
            particles: self
                .inner
                .particles()
                .iter()
                .copied()
                .map(JsParticle::from)
                .collect(),
        };
        serde_json::to_string(&out).map_err(|e| format!("serialization error: {e}"))
    }

    fn step_inner(&mut self, step_json: &str) -> Result<String, String> {
        let step: SeeTreeStepPayload =
            serde_json::from_str(step_json).map_err(|e| format!("invalid step JSON: {e}"))?;
        let odom = step.odom.map(OdomStep::from);
        if let Some(ref o) = odom {
            validate_odom(o)?;
        }
        let obs: Vec<LocalTrunkObs> = step
            .observations
            .into_iter()
            .map(LocalTrunkObs::from)
            .collect();
        validate_obs(&obs)?;
        if let Some(o) = odom {
            self.inner.predict(o);
        }
        let est = self.inner.update(&obs);
        let out = FilterStepOutput {
            estimate: JsPoseEstimate::from(est),
            particles: self
                .inner
                .particles()
                .iter()
                .copied()
                .map(JsParticle::from)
                .collect(),
        };
        serde_json::to_string(&out).map_err(|e| format!("serialization error: {e}"))
    }

    fn estimate_json_inner(&self) -> Result<String, String> {
        let est = JsPoseEstimate::from(self.inner.estimate());
        serde_json::to_string(&est).map_err(|e| format!("serialization error: {e}"))
    }

    fn particles_json_inner(&self) -> Result<String, String> {
        let particles: Vec<JsParticle> = self
            .inner
            .particles()
            .iter()
            .copied()
            .map(JsParticle::from)
            .collect();
        serde_json::to_string(&particles).map_err(|e| format!("serialization error: {e}"))
    }
}

#[wasm_bindgen]
impl WasmSeeTreeFilter {
    /// Construct a new stateful SeeTree particle filter from a JSON initialization object.
    #[wasm_bindgen(constructor)]
    pub fn new(init_json: &str) -> Result<WasmSeeTreeFilter, JsValue> {
        Self::from_json_inner(init_json).map_err(|e| JsValue::from_str(&e))
    }

    /// Propagate particles forward by one odometry step (`JsOdomStep` JSON).
    #[wasm_bindgen]
    pub fn predict(&mut self, odom_json: &str) -> Result<(), JsValue> {
        self.predict_inner(odom_json)
            .map_err(|e| JsValue::from_str(&e))
    }

    /// Update particle weights from a JSON array of robot-frame trunk observations.
    /// Returns JSON containing `{ "estimate": ..., "particles": [...] }`.
    #[wasm_bindgen]
    pub fn update(&mut self, obs_json: &str) -> Result<String, JsValue> {
        self.update_inner(obs_json)
            .map_err(|e| JsValue::from_str(&e))
    }

    /// Perform optional prediction + observation update from `{ "odom": ..., "observations": [...] }`.
    /// Returns JSON containing `{ "estimate": ..., "particles": [...] }`.
    #[wasm_bindgen]
    pub fn step(&mut self, step_json: &str) -> Result<String, JsValue> {
        self.step_inner(step_json)
            .map_err(|e| JsValue::from_str(&e))
    }

    /// Return the current posterior pose estimate as JSON.
    #[wasm_bindgen]
    pub fn estimate_json(&self) -> Result<String, JsValue> {
        self.estimate_json_inner()
            .map_err(|e| JsValue::from_str(&e))
    }

    /// Return the current particle cloud as a JSON array.
    #[wasm_bindgen]
    pub fn particles_json(&self) -> Result<String, JsValue> {
        self.particles_json_inner()
            .map_err(|e| JsValue::from_str(&e))
    }

    /// Return the particle count.
    #[wasm_bindgen]
    pub fn particle_count(&self) -> usize {
        self.inner.particle_count()
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::*;

    fn sample_slots_json() -> serde_json::Value {
        let slots: Vec<serde_json::Value> = (0..10u32)
            .map(|i| {
                serde_json::json!({
                    "slot_id": 100 + u64::from(i),
                    "row_id": 1,
                    "slot_index": i,
                    "x_m": f64::from(i) * 1.0,
                    "y_m": 0.0,
                    "prior_caliper_m": 0.08,
                    "flags": 0
                })
            })
            .collect();
        serde_json::Value::Array(slots)
    }

    #[test]
    fn wasm_align_row_json_roundtrip_and_error() {
        assert_eq!(version(), env!("CARGO_PKG_VERSION"));
        let dets: Vec<serde_json::Value> = (0..10u32)
            .filter(|&i| i != 5)
            .map(|i| {
                serde_json::json!({
                    "detection_id": 1000 + u64::from(i),
                    "x_m": f64::from(i) * 1.0 + 0.03,
                    "y_m": -0.02,
                    "caliper_m": if i == 2 { serde_json::Value::Null } else { serde_json::json!(0.08) },
                    "confidence": 0.95
                })
            })
            .collect();
        let req = serde_json::json!({
            "slots": sample_slots_json(),
            "detections": dets
        });
        let out_str = align_row_json_inner(&req.to_string()).unwrap();
        let out: serde_json::Value = serde_json::from_str(&out_str).unwrap();
        assert_eq!(out["assignments"].as_array().unwrap().len(), 9);
        assert_eq!(out["missing_slot_ids"], serde_json::json!([105]));
        assert!(out["row_shift_m"].as_f64().unwrap().is_finite());

        // Invalid JSON rejected
        assert!(align_row_json_inner("{bad").is_err());
    }

    #[test]
    fn wasm_seetree_stateful_and_step_wrapper() {
        let init = serde_json::json!({
            "slots": sample_slots_json(),
            "init_pose": { "x_m": 1.0, "y_m": -1.2, "theta_rad": 0.0 },
            "init_std": { "x_m": 0.3, "y_m": 0.2, "theta_rad": 0.05 },
            "num_particles": 128,
            "seed": 42
        });
        let mut filter = WasmSeeTreeFilter::from_json_inner(&init.to_string()).unwrap();
        assert_eq!(filter.particle_count(), 128);

        let odom = serde_json::json!({ "ds_m": 1.0, "dtheta_rad": 0.0, "dlat_m": 0.0, "in_headland": false });
        filter.predict_inner(&odom.to_string()).unwrap();

        let obs = serde_json::json!([
            { "x_m": 0.0, "y_m": 1.2, "caliper_m": 0.08, "confidence": 0.95 },
            { "x_m": 1.0, "y_m": 1.2, "caliper_m": 0.08, "confidence": 0.95 }
        ]);
        let upd_str = filter.update_inner(&obs.to_string()).unwrap();
        let upd: serde_json::Value = serde_json::from_str(&upd_str).unwrap();
        assert_eq!(upd["particles"].as_array().unwrap().len(), 128);
        assert!(upd["estimate"]["pose"]["x_m"].as_f64().unwrap().is_finite());

        let est_str = filter.estimate_json_inner().unwrap();
        let est: serde_json::Value = serde_json::from_str(&est_str).unwrap();
        let x1 = upd["estimate"]["pose"]["x_m"].as_f64().unwrap();
        let x2 = est["pose"]["x_m"].as_f64().unwrap();
        assert!((x1 - x2).abs() < 0.1);
        assert_eq!(est["matched_row_id"], serde_json::json!(1));

        let step_req = serde_json::json!({
            "slots": sample_slots_json(),
            "init_pose": { "x_m": 1.0, "y_m": -1.2, "theta_rad": 0.0 },
            "init_std": { "x_m": 0.3, "y_m": 0.2, "theta_rad": 0.05 },
            "num_particles": 64,
            "seed": 7,
            "steps": [
                {
                    "odom": { "ds_m": 1.0, "dtheta_rad": 0.0, "dlat_m": 0.0, "in_headland": false },
                    "observations": [
                        { "x_m": 0.0, "y_m": 1.2, "caliper_m": 0.08, "confidence": 0.95 }
                    ]
                }
            ]
        });
        let step_str = step_particle_filter_inner(&step_req.to_string()).unwrap();
        let step_out: serde_json::Value = serde_json::from_str(&step_str).unwrap();
        assert_eq!(step_out["trajectory"].as_array().unwrap().len(), 1);
        assert_eq!(step_out["particles"].as_array().unwrap().len(), 64);
    }

    #[test]
    fn wasm_seetree_invalid_obs_does_not_mutate_state() {
        let init = serde_json::json!({
            "slots": sample_slots_json(),
            "init_pose": { "x_m": 1.0, "y_m": -1.2, "theta_rad": 0.0 },
            "init_std": { "x_m": 0.3, "y_m": 0.2, "theta_rad": 0.05 },
            "num_particles": 64,
            "seed": 99
        });
        let mut filter = WasmSeeTreeFilter::from_json_inner(&init.to_string()).unwrap();
        let before_est = filter.estimate_json_inner().unwrap();
        let before_particles = filter.particles_json_inner().unwrap();

        // Overflowing f32 confidence (1e39 -> f32::INFINITY) must fail before predict mutates state.
        let bad_conf_step = serde_json::json!({
            "odom": { "ds_m": 2.5, "dtheta_rad": 0.1, "dlat_m": 0.0, "in_headland": false },
            "observations": [
                { "x_m": 0.0, "y_m": 1.2, "caliper_m": 0.08, "confidence": 1e39 }
            ]
        });
        assert!(filter.step_inner(&bad_conf_step.to_string()).is_err());
        assert_eq!(filter.estimate_json_inner().unwrap(), before_est);
        assert_eq!(filter.particles_json_inner().unwrap(), before_particles);

        // Overflowing f32 coordinate (1e39 -> f32::INFINITY) must also fail without mutating state.
        let bad_xy_step = serde_json::json!({
            "odom": { "ds_m": 2.5, "dtheta_rad": 0.1, "dlat_m": 0.0, "in_headland": false },
            "observations": [
                { "x_m": 1e39, "y_m": 1.2, "caliper_m": 0.08, "confidence": 0.9 }
            ]
        });
        assert!(filter.step_inner(&bad_xy_step.to_string()).is_err());
        assert_eq!(filter.estimate_json_inner().unwrap(), before_est);
        assert_eq!(filter.particles_json_inner().unwrap(), before_particles);

        // NaN confidence rejected cleanly by validate_obs.
        assert!(validate_obs(&[LocalTrunkObs {
            x_m: 0.0,
            y_m: 1.2,
            caliper_m: 0.08,
            confidence: f32::NAN,
        }])
        .is_err());

        // Stateless step_particle_filter rejects overflowing confidence cleanly.
        let bad_stateless = serde_json::json!({
            "slots": sample_slots_json(),
            "init_pose": { "x_m": 1.0, "y_m": -1.2, "theta_rad": 0.0 },
            "init_std": { "x_m": 0.3, "y_m": 0.2, "theta_rad": 0.05 },
            "num_particles": 64,
            "seed": 99,
            "steps": [bad_conf_step]
        });
        assert!(step_particle_filter_inner(&bad_stateless.to_string()).is_err());
    }
}
