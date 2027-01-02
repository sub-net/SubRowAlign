//! `sub-rowalign` CLI: simulate, align, localize, verify, bench.

mod bench;
mod sim;
mod verify;

use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::io::{self, Write};
use std::process;

use serde::{Deserialize, Serialize};
use sub_rowalign_core::{
    align_row_with_scratch, AlignConfig, Assignment, PlantingSlot, Pose2D, PoseEstimate, PoseStd,
    RowAlignWorkspace, SeeTreeConfig, SeeTreeFilter, TrunkDetection,
};

use crate::sim::{generate_dataset, LocalizeSequence, LocalizeStep, SimParams};

fn main() {
    let mut args = env::args().skip(1);
    let Some(cmd) = args.next() else {
        print_usage();
        process::exit(2);
    };
    let rest: Vec<String> = args.collect();
    let result = match cmd.as_str() {
        "simulate" => cmd_simulate(&rest),
        "align" => cmd_align(&rest),
        "localize" => cmd_localize(&rest),
        "verify" => cmd_verify(&rest),
        "bench" => cmd_bench(&rest),
        "-h" | "--help" | "help" => {
            print_usage();
            Ok(())
        }
        "-V" | "--version" => {
            println!("sub-rowalign {}", env!("CARGO_PKG_VERSION"));
            Ok(())
        }
        other => Err(format!("unknown subcommand '{other}'")),
    };
    if let Err(err) = result {
        let _ = writeln!(io::stderr(), "sub-rowalign: {err}");
        process::exit(1);
    }
}

fn print_usage() {
    println!(
        "sub-rowalign {} — orchard and row-crop trunk registration CLI

USAGE:
  sub-rowalign simulate [--out PATH] [--rows N] [--slots-per-row N] [--spacing M]
                        [--row-spacing M] [--missing-rate F] [--spurious-rate F]
                        [--gnss-bias M] [--jitter M] [--heading-skew DEG]
                        [--replants N] [--replant-drop F] [--seed N]
  sub-rowalign align --input PATH [--out PATH] [--row ID] [--spacing M]
  sub-rowalign localize --input PATH [--out PATH] [--particles N] [--seed N]
  sub-rowalign verify [--json]
  sub-rowalign bench [--rounds N] [--check-gates] [--json]",
        env!("CARGO_PKG_VERSION")
    );
}

fn write_atomic(path: &str, bytes: &[u8]) -> Result<(), String> {
    let target = std::path::Path::new(path);
    let parent = match target.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => std::path::Path::new("."),
    };
    let pid = std::process::id();
    let nonce = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let mut created = None;
    for attempt in 0..8u32 {
        let tmp_path = parent.join(format!(".tmp.{pid}.{nonce}.{attempt}"));
        match fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp_path)
        {
            Ok(f) => {
                created = Some((tmp_path, f));
                break;
            }
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(format!("create temp file {}: {e}", tmp_path.display())),
        }
    }
    let (tmp_path, mut file) = created.ok_or_else(|| format!("create temp file for {path}: too many collisions"))?;
    let write_res = file
        .write_all(bytes)
        .and_then(|()| file.sync_all())
        .map_err(|e| format!("write temp file {}: {e}", tmp_path.display()));
    drop(file);
    if let Err(err) = write_res {
        let _ = fs::remove_file(&tmp_path);
        return Err(err);
    }
    if let Err(e) = fs::rename(&tmp_path, target) {
        let _ = fs::remove_file(&tmp_path);
        return Err(format!("rename {} -> {path}: {e}", tmp_path.display()));
    }
    Ok(())
}

fn write_json<T: Serialize>(path: Option<&str>, value: &T) -> Result<(), String> {
    let mut json = serde_json::to_string_pretty(value).map_err(|e| format!("JSON encode error: {e}"))?;
    if let Some(p) = path {
        json.push('\n');
        write_atomic(p, json.as_bytes())?;
    } else {
        println!("{json}");
    }
    Ok(())
}

fn next_arg<'a>(args: &'a [String], idx: &mut usize, flag: &str) -> Result<&'a str, String> {
    *idx += 1;
    args.get(*idx)
        .map(String::as_str)
        .ok_or_else(|| format!("missing value for {flag}"))
}

fn parse_f64(val: &str, flag: &str) -> Result<f64, String> {
    let v = val
        .parse::<f64>()
        .map_err(|_| format!("invalid float for {flag}: {val}"))?;
    if !v.is_finite() {
        return Err(format!("non-finite float for {flag}: {val}"));
    }
    Ok(v)
}

fn parse_f32(val: &str, flag: &str) -> Result<f32, String> {
    let v = val
        .parse::<f32>()
        .map_err(|_| format!("invalid float for {flag}: {val}"))?;
    if !v.is_finite() {
        return Err(format!("non-finite float for {flag}: {val}"));
    }
    Ok(v)
}

fn parse_u32(val: &str, flag: &str) -> Result<u32, String> {
    val.parse::<u32>()
        .map_err(|_| format!("invalid u32 for {flag}: {val}"))
}

fn parse_u64(val: &str, flag: &str) -> Result<u64, String> {
    val.parse::<u64>()
        .map_err(|_| format!("invalid u64 for {flag}: {val}"))
}

fn parse_usize(val: &str, flag: &str) -> Result<usize, String> {
    val.parse::<usize>()
        .map_err(|_| format!("invalid usize for {flag}: {val}"))
}

fn cmd_simulate(args: &[String]) -> Result<(), String> {
    let mut params = SimParams::default();
    let mut out_path: Option<String> = None;
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--out" | "-o" => out_path = Some(next_arg(args, &mut i, "--out")?.to_string()),
            "--rows" => params.rows = parse_u32(next_arg(args, &mut i, "--rows")?, "--rows")?,
            "--slots-per-row" => {
                params.slots_per_row =
                    parse_u32(next_arg(args, &mut i, "--slots-per-row")?, "--slots-per-row")?;
            }
            "--spacing" => {
                params.spacing_m = parse_f64(next_arg(args, &mut i, "--spacing")?, "--spacing")?;
            }
            "--row-spacing" => {
                params.row_spacing_m =
                    parse_f64(next_arg(args, &mut i, "--row-spacing")?, "--row-spacing")?;
            }
            "--missing-rate" => {
                params.missing_rate =
                    parse_f64(next_arg(args, &mut i, "--missing-rate")?, "--missing-rate")?;
            }
            "--spurious-rate" => {
                params.spurious_rate =
                    parse_f64(next_arg(args, &mut i, "--spurious-rate")?, "--spurious-rate")?;
            }
            "--gnss-bias" => {
                params.gnss_bias_m =
                    parse_f64(next_arg(args, &mut i, "--gnss-bias")?, "--gnss-bias")?;
            }
            "--jitter" => {
                params.jitter_m = parse_f64(next_arg(args, &mut i, "--jitter")?, "--jitter")?;
            }
            "--heading-skew" => {
                params.heading_skew_deg =
                    parse_f64(next_arg(args, &mut i, "--heading-skew")?, "--heading-skew")?;
            }
            "--replants" => {
                params.replant_count =
                    parse_usize(next_arg(args, &mut i, "--replants")?, "--replants")?;
            }
            "--replant-drop" => {
                params.replant_drop_ratio =
                    parse_f32(next_arg(args, &mut i, "--replant-drop")?, "--replant-drop")?;
            }
            "--seed" => params.seed = parse_u64(next_arg(args, &mut i, "--seed")?, "--seed")?,
            "--no-three-gaps" => params.force_three_tree_gaps = false,
            other => return Err(format!("unknown simulate argument '{other}'")),
        }
        i += 1;
    }

    params.validate()?;
    let dataset = generate_dataset(&params);
    write_json(out_path.as_deref(), &dataset)
}

#[derive(Debug, Deserialize)]
struct AlignInput {
    slots: Vec<PlantingSlot>,
    detections: Vec<TrunkDetection>,
    #[serde(default)]
    config: Option<AlignConfig>,
}

#[derive(Debug, Serialize)]
struct PerRowAlignSummary {
    row_id: u32,
    assignments_count: usize,
    missing_count: usize,
    unmatched_count: usize,
    row_shift_m: f32,
    row_heading_residual_rad: f32,
    inlier_ratio: f32,
}

#[derive(Debug, Serialize)]
struct AlignOutput {
    assignments: Vec<Assignment>,
    missing_slot_ids: Vec<u64>,
    unmatched_detection_ids: Vec<u64>,
    row_shift_m: f32,
    row_heading_residual_rad: f32,
    inlier_ratio: f32,
    rows: Vec<PerRowAlignSummary>,
}

fn cmd_align(args: &[String]) -> Result<(), String> {
    let mut input_path: Option<String> = None;
    let mut out_path: Option<String> = None;
    let mut filter_row: Option<u32> = None;
    let mut spacing_override: Option<f64> = None;

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--input" | "-i" => input_path = Some(next_arg(args, &mut i, "--input")?.to_string()),
            "--out" | "-o" => out_path = Some(next_arg(args, &mut i, "--out")?.to_string()),
            "--row" => filter_row = Some(parse_u32(next_arg(args, &mut i, "--row")?, "--row")?),
            "--spacing" => {
                spacing_override = Some(parse_f64(next_arg(args, &mut i, "--spacing")?, "--spacing")?);
            }
            pos if !pos.starts_with('-') && input_path.is_none() => {
                input_path = Some(pos.to_string());
            }
            other => return Err(format!("unknown align argument '{other}'")),
        }
        i += 1;
    }

    let in_path = input_path.ok_or_else(|| "align requires --input <path>".to_string())?;
    let raw = fs::read_to_string(&in_path).map_err(|e| format!("read {in_path}: {e}"))?;
    let input: AlignInput =
        serde_json::from_str(&raw).map_err(|e| format!("parse {in_path}: {e}"))?;

    let output = align_input(input, filter_row, spacing_override)?;
    write_json(out_path.as_deref(), &output)
}

fn align_input(
    input: AlignInput,
    filter_row: Option<u32>,
    spacing_override: Option<f64>,
) -> Result<AlignOutput, String> {
    let mut cfg = input.config.unwrap_or_default();
    if let Some(sp) = spacing_override {
        cfg.nominal_spacing_m = sp;
    }

    // Group ALL catalog slots by row_id first so multi-row detection partitioning
    // uses the full catalog before filtering output to `--row ID`.
    let mut by_row: BTreeMap<u32, Vec<PlantingSlot>> = BTreeMap::new();
    for slot in input.slots {
        by_row.entry(slot.row_id).or_default().push(slot);
    }
    if by_row.is_empty()
        || filter_row.is_some_and(|target| !by_row.contains_key(&target))
    {
        return Err("no matching planting slots found in input".into());
    }

    // Partition detections to nearest catalog row if multiple rows exist.
    let row_list: Vec<(u32, Vec<PlantingSlot>)> = by_row.into_iter().collect();
    let mut dets_per_row: Vec<Vec<TrunkDetection>> = vec![Vec::new(); row_list.len()];
    if row_list.len() == 1 {
        dets_per_row[0] = input.detections;
    } else {
        for det in input.detections {
            let mut best_idx = 0usize;
            let mut best_d2 = f64::INFINITY;
            for (r_idx, (_, r_slots)) in row_list.iter().enumerate() {
                // Distance to closest slot in this row (fast approximate row partition).
                for s in r_slots {
                    let dx = det.x_m - s.x_m;
                    let dy = det.y_m - s.y_m;
                    let d2 = dx * dx + dy * dy;
                    if d2 < best_d2 {
                        best_d2 = d2;
                        best_idx = r_idx;
                    }
                }
            }
            dets_per_row[best_idx].push(det);
        }
    }

    let mut all_assignments = Vec::new();
    let mut all_missing = Vec::new();
    let mut all_unmatched = Vec::new();
    let mut row_summaries = Vec::new();

    let mut ws = RowAlignWorkspace::new();
    for ((row_id, mut r_slots), r_dets) in row_list.into_iter().zip(dets_per_row) {
        if let Some(target) = filter_row {
            if row_id != target {
                continue;
            }
        }
        r_slots.sort_by_key(|s| s.slot_index);
        let res = align_row_with_scratch(&r_slots, &r_dets, &cfg, &mut ws)
            .map_err(|e| format!("align_row failed for row {row_id}: {e}"))?;
        row_summaries.push(PerRowAlignSummary {
            row_id,
            assignments_count: res.assignments.len(),
            missing_count: res.missing_slot_ids.len(),
            unmatched_count: res.unmatched_detection_ids.len(),
            row_shift_m: res.row_shift_m,
            row_heading_residual_rad: res.row_heading_residual_rad,
            inlier_ratio: res.inlier_ratio,
        });
        all_assignments.extend(res.assignments);
        all_missing.extend(res.missing_slot_ids);
        all_unmatched.extend(res.unmatched_detection_ids);
    }

    let n_rows = row_summaries.len() as f32;
    let mean_shift = row_summaries.iter().map(|r| r.row_shift_m).sum::<f32>() / n_rows;
    let mean_heading = row_summaries
        .iter()
        .map(|r| r.row_heading_residual_rad)
        .sum::<f32>()
        / n_rows;
    let mean_inlier = row_summaries.iter().map(|r| r.inlier_ratio).sum::<f32>() / n_rows;

    Ok(AlignOutput {
        assignments: all_assignments,
        missing_slot_ids: all_missing,
        unmatched_detection_ids: all_unmatched,
        row_shift_m: mean_shift,
        row_heading_residual_rad: mean_heading,
        inlier_ratio: mean_inlier,
        rows: row_summaries,
    })
}

#[derive(Debug, Deserialize)]
struct LocalizeInput {
    slots: Vec<PlantingSlot>,
    #[serde(default)]
    localize: Option<LocalizeSequence>,
    #[serde(default)]
    init_pose: Option<Pose2D>,
    #[serde(default)]
    init_std: Option<PoseStd>,
    #[serde(default)]
    num_particles: Option<usize>,
    #[serde(default)]
    seed: Option<u64>,
    #[serde(default)]
    config: Option<SeeTreeConfig>,
    #[serde(default)]
    steps: Option<Vec<LocalizeStep>>,
}

#[derive(Debug, Serialize)]
struct TrajectoryPoint {
    step: usize,
    estimate: PoseEstimate,
    #[serde(skip_serializing_if = "Option::is_none")]
    true_pose: Option<Pose2D>,
    #[serde(skip_serializing_if = "Option::is_none")]
    position_error_m: Option<f64>,
}

#[derive(Debug, Serialize)]
struct LocalizeSummary {
    num_steps: usize,
    headland_steps: usize,
    final_pose: Pose2D,
    final_matched_row_id: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    mean_position_error_m: Option<f64>,
}

#[derive(Debug, Serialize)]
struct LocalizeOutput {
    summary: LocalizeSummary,
    trajectory: Vec<TrajectoryPoint>,
}

fn cmd_localize(args: &[String]) -> Result<(), String> {
    let mut input_path: Option<String> = None;
    let mut out_path: Option<String> = None;
    let mut particles_override: Option<usize> = None;
    let mut seed_override: Option<u64> = None;

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--input" | "-i" => input_path = Some(next_arg(args, &mut i, "--input")?.to_string()),
            "--out" | "-o" => out_path = Some(next_arg(args, &mut i, "--out")?.to_string()),
            "--particles" => {
                particles_override = Some(parse_usize(
                    next_arg(args, &mut i, "--particles")?,
                    "--particles",
                )?);
            }
            "--seed" => {
                seed_override = Some(parse_u64(next_arg(args, &mut i, "--seed")?, "--seed")?);
            }
            pos if !pos.starts_with('-') && input_path.is_none() => {
                input_path = Some(pos.to_string());
            }
            other => return Err(format!("unknown localize argument '{other}'")),
        }
        i += 1;
    }

    let in_path = input_path.ok_or_else(|| "localize requires --input <path>".to_string())?;
    let raw = fs::read_to_string(&in_path).map_err(|e| format!("read {in_path}: {e}"))?;
    let input: LocalizeInput =
        serde_json::from_str(&raw).map_err(|e| format!("parse {in_path}: {e}"))?;

    let seq = if let Some(loc) = input.localize {
        loc
    } else {
        LocalizeSequence {
            init_pose: input
                .init_pose
                .ok_or_else(|| "localize input missing init_pose".to_string())?,
            init_std: input.init_std.unwrap_or_default(),
            num_particles: input.num_particles.unwrap_or(512),
            seed: input.seed.unwrap_or(42),
            config: input.config,
            steps: input
                .steps
                .ok_or_else(|| "localize input missing steps".to_string())?,
        }
    };

    let num_particles = particles_override.unwrap_or(seq.num_particles);
    let seed = seed_override.unwrap_or(seq.seed);
    let cfg = seq.config.unwrap_or_default();

    let mut pf = SeeTreeFilter::with_config(
        &input.slots,
        seq.init_pose,
        seq.init_std,
        num_particles,
        seed,
        cfg,
    )
    .map_err(|e| format!("SeeTreeFilter init failed: {e}"))?;

    let mut trajectory = Vec::with_capacity(seq.steps.len());
    let mut headland_steps = 0usize;
    let mut err_sum = 0.0f64;
    let mut err_count = 0usize;

    for (idx, step) in seq.steps.iter().enumerate() {
        if step.odom.in_headland {
            headland_steps += 1;
        }
        pf.predict(step.odom);
        let estimate = pf.update(&step.observations);
        let position_error_m = step.true_pose.map(|tp| {
            let err = ((estimate.pose.x_m - tp.x_m).powi(2)
                + (estimate.pose.y_m - tp.y_m).powi(2))
            .sqrt();
            err_sum += err;
            err_count += 1;
            err
        });
        trajectory.push(TrajectoryPoint {
            step: idx,
            estimate,
            true_pose: step.true_pose,
            position_error_m,
        });
    }

    let final_est = pf.estimate();
    let output = LocalizeOutput {
        summary: LocalizeSummary {
            num_steps: trajectory.len(),
            headland_steps,
            final_pose: final_est.pose,
            final_matched_row_id: final_est.matched_row_id,
            mean_position_error_m: if err_count > 0 {
                Some(err_sum / (err_count as f64))
            } else {
                None
            },
        },
        trajectory,
    };
    write_json(out_path.as_deref(), &output)
}

fn cmd_verify(args: &[String]) -> Result<(), String> {
    let mut as_json = false;
    for arg in args {
        match arg.as_str() {
            "--json" => as_json = true,
            other => return Err(format!("unknown verify argument '{other}'")),
        }
    }

    let report = verify::run_verify()?;
    if as_json {
        write_json(None, &report)?;
    } else {
        println!(
            "orientation_and_determinism: {}",
            if report.orientation_and_determinism_ok {
                "PASS"
            } else {
                "FAIL"
            }
        );
        println!(
            "gap_stress_0.9m: precision={:.2}% recall={:.2}% cascade_shifts={} [{}]",
            report.gap_stress_precision * 100.0,
            report.gap_stress_recall * 100.0,
            report.gap_stress_cascade_shifts,
            if report.gap_stress_ok { "PASS" } else { "FAIL" }
        );
        println!(
            "replant_detection: {}/{} [{}]",
            report.replant_detected,
            report.replant_expected,
            if report.replant_ok { "PASS" } else { "FAIL" }
        );
        println!(
            "seetree_convergence: {}/{} ({:.1}%) uturn_retention={}/{} ({:.1}%) [{}]",
            report.seetree_converged,
            report.seetree_trials,
            report.seetree_convergence_rate * 100.0,
            report.seetree_uturn_retained,
            report.seetree_uturn_trials,
            report.seetree_uturn_retention_rate * 100.0,
            if report.seetree_ok { "PASS" } else { "FAIL" }
        );
    }

    if !report.all_passed {
        return Err("one or more verification gates failed".into());
    }
    Ok(())
}

fn cmd_bench(args: &[String]) -> Result<(), String> {
    let mut rounds = 9usize;
    let mut check_gates = false;
    let mut as_json = false;

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--rounds" => rounds = parse_usize(next_arg(args, &mut i, "--rounds")?, "--rounds")?,
            "--check-gates" => check_gates = true,
            "--json" => as_json = true,
            other => return Err(format!("unknown bench argument '{other}'")),
        }
        i += 1;
    }

    let report = bench::run_bench(rounds)?;
    if as_json {
        write_json(None, &report)?;
    } else {
        println!("simd_backend={}", report.simd_backend);
        println!(
            "batch_registration: slots={} rows={} p50={:.2} ms p95={:.2} ms min={:.2} ms max={:.2} ms ({:.0} slots/s, gate < {:.1} ms) [{}]",
            report.batch_total_slots,
            report.batch_rows,
            report.batch_stats.p50_ms,
            report.batch_stats.p95_ms,
            report.batch_stats.min_ms,
            report.batch_stats.max_ms,
            report.batch_slots_per_sec,
            report.batch_gate_ms,
            if report.batch_passed { "PASS" } else { "FAIL" }
        );
        println!(
            "batch_registration_workspace: slots={} rows={} p50={:.2} ms p95={:.2} ms min={:.2} ms max={:.2} ms ({:.0} slots/s)",
            report.batch_total_slots,
            report.batch_rows,
            report.batch_workspace_stats.p50_ms,
            report.batch_workspace_stats.p95_ms,
            report.batch_workspace_stats.min_ms,
            report.batch_workspace_stats.max_ms,
            report.batch_workspace_slots_per_sec,
        );
        println!(
            "batch_profile_ms: frame={:.2} project={:.2} ransac={:.2} transform={:.2} graph={:.2} dtw={:.2}",
            report.batch_profile_ms.frame_ms,
            report.batch_profile_ms.project_ms,
            report.batch_profile_ms.ransac_ms,
            report.batch_profile_ms.transform_ms,
            report.batch_profile_ms.graph_ms,
            report.batch_profile_ms.dtw_ms,
        );
        println!(
            "batch_parallel: slots={} rows={} threads={} p50={:.2} ms p95={:.2} ms min={:.2} ms max={:.2} ms ({:.0} slots/s)",
            report.batch_total_slots,
            report.batch_rows,
            report.batch_parallel_threads,
            report.batch_parallel_stats.p50_ms,
            report.batch_parallel_stats.p95_ms,
            report.batch_parallel_stats.min_ms,
            report.batch_parallel_stats.max_ms,
            report.batch_parallel_slots_per_sec,
        );
        println!(
            "seetree_filter: particles={} trunks={} steps={} mean={:.4} ms/step p50={:.4} ms p95={:.4} ms min={:.4} ms max={:.4} ms ({:.0} steps/s, gate < {:.2} ms/step) [{}]",
            report.seetree_particles,
            report.seetree_visible_trunks,
            report.seetree_steps,
            report.seetree_mean_step_ms,
            report.seetree_step_stats.p50_ms,
            report.seetree_step_stats.p95_ms,
            report.seetree_step_stats.min_ms,
            report.seetree_step_stats.max_ms,
            report.seetree_steps_per_sec,
            report.seetree_gate_ms,
            if report.seetree_passed { "PASS" } else { "FAIL" }
        );
        println!(
            "seetree_filter_4096: particles={} trunks={} steps={} mean={:.4} ms/step p50={:.4} ms p95={:.4} ms min={:.4} ms max={:.4} ms ({:.0} steps/s)",
            report.seetree_4096_particles,
            report.seetree_visible_trunks,
            report.seetree_4096_steps,
            report.seetree_4096_mean_step_ms,
            report.seetree_4096_step_stats.p50_ms,
            report.seetree_4096_step_stats.p95_ms,
            report.seetree_4096_step_stats.min_ms,
            report.seetree_4096_step_stats.max_ms,
            report.seetree_4096_steps_per_sec,
        );
    }

    if check_gates && !report.all_passed {
        return Err("benchmark exceeded CI latency gates".into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn align_row_filter_partitions_all_rows_before_filtering() {
        let params = SimParams {
            seed: 123,
            rows: 3,
            slots_per_row: 30,
            spacing_m: 1.0,
            row_spacing_m: 3.5,
            missing_rate: 0.0,
            force_three_tree_gaps: false,
            spurious_rate: 0.0,
            gnss_bias_m: 0.4,
            jitter_m: 0.04,
            heading_skew_deg: 0.0,
            replant_count: 0,
            replant_drop_ratio: 0.0,
        };
        let ds = generate_dataset(&params);
        let input = AlignInput {
            slots: ds.slots.clone(),
            detections: ds.detections.clone(),
            config: Some(AlignConfig {
                nominal_spacing_m: 1.0,
                ..AlignConfig::default()
            }),
        };

        let out = align_input(input, Some(1), None).expect("align --row 1");
        assert_eq!(out.rows.len(), 1);
        assert_eq!(out.rows[0].row_id, 1);
        assert_eq!(out.assignments.len(), 30);
        // Other rows' detections must NOT be forwarded into row 1 as unmatched detections.
        assert_eq!(out.unmatched_detection_ids.len(), 0);
        assert_eq!(out.missing_slot_ids.len(), 0);

        // Non-existent row returns a clean error.
        let missing_row_input = AlignInput {
            slots: ds.slots,
            detections: ds.detections,
            config: None,
        };
        assert!(align_input(missing_row_input, Some(99), None).is_err());
    }

    #[test]
    fn simulate_rejects_negative_and_non_finite_parameters() {
        let s = |v: &[&str]| v.iter().map(|x| (*x).to_string()).collect::<Vec<_>>();
        assert!(cmd_simulate(&s(&["--jitter", "-0.1"])).is_err());
        assert!(cmd_simulate(&s(&["--spacing", "-1.0"])).is_err());
        assert!(cmd_simulate(&s(&["--spacing", "0"])).is_err());
        assert!(cmd_simulate(&s(&["--row-spacing", "-3.0"])).is_err());
        assert!(cmd_simulate(&s(&["--gnss-bias", "-0.5"])).is_err());
        assert!(cmd_simulate(&s(&["--jitter", "NaN"])).is_err());
        assert!(cmd_simulate(&s(&["--spacing", "inf"])).is_err());
        assert!(cmd_simulate(&s(&["--replant-drop", "NaN"])).is_err());
        assert!(cmd_simulate(&s(&["--missing-rate", "1.5"])).is_err());
        assert!(cmd_simulate(&s(&["--spurious-rate", "-0.1"])).is_err());

        // Zero jitter is valid and must not panic.
        let ok_params = SimParams {
            jitter_m: 0.0,
            gnss_bias_m: 0.0,
            rows: 1,
            slots_per_row: 10,
            ..SimParams::default()
        };
        ok_params.validate().expect("zero jitter valid");
        let ds = generate_dataset(&ok_params);
        assert_eq!(ds.slots.len(), 10);
    }
}
