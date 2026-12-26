//! Sequential Batch Solve Queue: solves a list of flops (or a built-in 47/95/184
//! canonical subset), saving each tree to disk as `.cfr` or `.gto` and freeing
//! solver memory between flops.

use std::{
    path::PathBuf,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, Mutex,
    },
    time::Instant,
};

use axum::{extract::State, http::StatusCode, Json};
use serde::{Deserialize, Serialize};
use solver::{cfr::Solver, game::Spot, range::Range};

use crate::{
    bad_request, clean_positions, convert_sizing, lock_unpoisoned, mem_cap_mb, node_budget,
    report_solve_watch_with_timeout, sanitize_name,
    save_dispatch::{save_with_progress, DispatchSaveMode},
    saves_dir, storage_from_env, ApiError, AppState, SpotRequest,
};

/// State held on `AppState` for the single active batch solve queue.
pub struct BatchState {
    status: Arc<Mutex<BatchStatus>>,
    started_at: Arc<Mutex<Option<Instant>>>,
    stop: Arc<AtomicBool>,
}

impl Default for BatchState {
    fn default() -> Self {
        Self {
            status: Arc::new(Mutex::new(BatchStatus::default())),
            started_at: Arc::new(Mutex::new(None)),
            stop: Arc::new(AtomicBool::new(false)),
        }
    }
}

impl BatchState {
    pub fn running(&self) -> bool {
        lock_unpoisoned(&self.status).running
    }
}

#[derive(Clone, Serialize, Default)]
pub struct BatchFlopItem {
    pub flop: String,
    /// "pending" | "building" | "solving" | "saving" | "done" | "skipped" | "failed" | "stopped"
    pub status: String,
    pub iterations: u32,
    pub exploit_pct: f64,
    pub bytes: u64,
    pub seconds: f64,
    pub engine: String,
    pub error: String,
}

#[derive(Clone, Serialize, Default)]
pub struct BatchStatus {
    pub running: bool,
    pub stopping: bool,
    pub name: String,
    pub output_dir: String,
    pub save_mode: String,
    /// 1-based index of the flop currently being worked on (0 when idle).
    pub current_index: usize,
    pub total: usize,
    pub done: usize,
    pub skipped: usize,
    pub failed: usize,
    pub current_flop: String,
    /// "idle" | "building" | "solving" | "saving" | "done" | "stopped" | "error"
    pub current_phase: String,
    pub current_iter: u32,
    pub current_exploit_pct: f64,
    pub current_engine: String,
    pub elapsed_secs: f64,
    pub error: String,
    pub items: Vec<BatchFlopItem>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub simplify_stage: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub simplify_target: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub simplify_candidate_index: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub simplify_candidate_total: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub simplify_selected_menu: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub simplify_timing: Option<crate::simplify_job::SimplifyTiming>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub simplify_temp_dir: Option<String>,
}

#[derive(Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BatchStartRequest {
    #[serde(default = "default_batch_name")]
    pub name: String,
    pub spot: SpotRequest,
    /// Explicit flop list (may include Pio weights like "AsKd7c:1.0").
    #[serde(default)]
    pub flops: Option<Vec<String>>,
    /// Built-in canonical flop subset size: 47, 95, or 184.
    #[serde(default)]
    pub subset: Option<usize>,
    /// Output directory (defaults to `saves/<name>/`; also accepts absolute paths).
    #[serde(default)]
    pub output_dir: Option<String>,
    /// "small_cfr" (default), "full_cfr", "small_gto", "full_gto", "compact_gto"
    #[serde(default)]
    pub save_mode: Option<String>,
    #[serde(default = "default_target")]
    pub target_exploit_pct: f64,
    #[serde(default)]
    pub max_iterations: Option<u32>,
    /// Per-flop timeout in seconds: if a flop has not reached `target_exploit_pct`
    /// within this time, abandon it and move on to the next flop.
    #[serde(default)]
    pub max_seconds: Option<f64>,
    #[serde(default = "default_true")]
    pub skip_existing: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub simplify: Option<crate::simplify_job::SimplifyRequest>,
}

fn default_batch_name() -> String {
    "batch".to_string()
}
fn default_target() -> f64 {
    0.3
}
fn default_max_iters() -> u32 {
    500
}
fn default_true() -> bool {
    true
}

/// Parse a single flop token with optional `:weight` suffix (e.g. `"AsKd7c:1.0"` or `"AsKd7c"`).
pub fn parse_flop_with_weight(raw: &str) -> Result<(String, f64), String> {
    let mut parts = raw.splitn(2, ':');
    let base = parts.next().unwrap_or("").trim();
    let weight = match parts.next().map(str::trim).filter(|s| !s.is_empty()) {
        Some(w_str) => {
            let w: f64 = w_str
                .parse()
                .map_err(|_| format!("invalid weight in flop {raw:?}"))?;
            if !w.is_finite() || w < 0.0 {
                return Err(format!("invalid weight in flop {raw:?}"));
            }
            w
        }
        None => 1.0,
    };
    let compact: String = base.chars().filter(|c| !c.is_whitespace() && *c != '-').collect();
    if compact.len() != 6 {
        return Err(format!("invalid flop {raw:?}: expected 3 cards like AsKd7c"));
    }
    let bytes = compact.as_bytes();
    let mut cards = Vec::with_capacity(3);
    let mut out = String::with_capacity(6);
    for i in (0..6).step_by(2) {
        let r = (bytes[i] as char).to_ascii_uppercase();
        let s = (bytes[i + 1] as char).to_ascii_lowercase();
        if !"23456789TJQKA".contains(r) || !"shdc".contains(s) {
            return Err(format!("invalid card in flop {raw:?}"));
        }
        let card = format!("{r}{s}");
        if cards.contains(&card) {
            return Err(format!("duplicate card {card} in flop {raw:?}"));
        }
        cards.push(card);
        out.push(r);
        out.push(s);
    }
    Ok((out, weight))
}

/// Normalize a single flop token (strips optional `:weight` suffix and validates 3 distinct cards).
pub fn normalize_flop(raw: &str) -> Result<String, String> {
    parse_flop_with_weight(raw).map(|(flop, _)| flop)
}

fn resolve_flops(req: &BatchStartRequest) -> Result<Vec<(String, f64)>, String> {
    if let Some(list) = &req.flops {
        if list.is_empty() {
            return Err("flop list is empty".to_string());
        }
        let mut out = Vec::with_capacity(list.len());
        let mut seen = std::collections::HashSet::new();
        for raw in list {
            let (norm, weight) = parse_flop_with_weight(raw)?;
            if seen.insert(norm.clone()) {
                out.push((norm, weight));
            }
        }
        return Ok(out);
    }
    if let Some(n) = req.subset {
        if !matches!(n, 47 | 95 | 184) {
            return Err(format!("unsupported flop subset {n} (expected 47, 95, or 184)"));
        }
        let sub = solver::cards::canonical_flops_subset(n);
        return Ok(sub.into_iter().map(|(board, weight)| (board, weight as f64)).collect());
    }
    Err("provide either `flops` or `subset` (47, 95, or 184)".to_string())
}

fn write_weights_file(out_dir: &std::path::Path, flops: &[(String, f64)]) -> Result<(), String> {
    let mut text = String::with_capacity(flops.len() * 14);
    for (flop, weight) in flops {
        text.push_str(flop);
        text.push(':');
        text.push_str(&format!("{weight}"));
        text.push('\n');
    }
    let path = out_dir.join("weight.txt");
    std::fs::write(&path, text)
        .map_err(|e| format!("cannot write {}: {e}", path.display()))
}

#[derive(Clone, Serialize, Deserialize)]
pub struct SavedBatchTask {
    pub name: String,
    pub spot: SpotRequest,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub flops: Option<Vec<String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub subset: Option<usize>,
    pub output_dir: String,
    pub save_mode: String,
    pub target_exploit_pct: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_seconds: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_iterations: Option<u32>,
    pub skip_existing: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub simplify: Option<crate::simplify_job::SimplifyRequest>,
    pub saved_at: u64,
}

#[derive(Clone, Serialize)]
pub struct SavedBatchTaskSummary {
    pub name: String,
    pub output_dir: String,
    pub save_mode: String,
    pub total: usize,
    pub existing: usize,
    pub target_exploit_pct: f64,
    pub max_seconds: Option<f64>,
    pub saved_at: u64,
}

fn batch_tasks_dir() -> PathBuf {
    saves_dir().join("_batch_tasks")
}

fn unix_now() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn count_existing_outputs(
    out_dir: &std::path::Path,
    flops: &[(String, f64)],
    mode: DispatchSaveMode,
) -> usize {
    let ext = mode.extension();
    flops
        .iter()
        .filter(|(f, _)| out_dir.join(format!("{f}.{ext}")).exists())
        .count()
}

fn task_from_request(
    req: &BatchStartRequest,
    out_dir: &std::path::Path,
    mode: DispatchSaveMode,
    weighted_flops: &[(String, f64)],
) -> SavedBatchTask {
    let flops = if req.subset.is_some() {
        None
    } else {
        Some(
            weighted_flops
                .iter()
                .map(|(f, w)| format!("{f}:{w}"))
                .collect(),
        )
    };
    SavedBatchTask {
        name: req.name.trim().to_string(),
        spot: req.spot.clone(),
        flops,
        subset: req.subset,
        output_dir: out_dir.to_string_lossy().to_string(),
        save_mode: mode.as_str().to_string(),
        target_exploit_pct: req.target_exploit_pct,
        max_seconds: req.max_seconds,
        max_iterations: req.max_iterations,
        skip_existing: req.skip_existing,
        simplify: req.simplify.clone(),
        saved_at: unix_now(),
    }
}

fn persist_batch_task(task: &SavedBatchTask, out_dir: &std::path::Path) -> Result<(), ApiError> {
    let clean = sanitize_name(&task.name)?;
    let text = serde_json::to_string_pretty(task)
        .map_err(|e| bad_request(format!("cannot serialize batch task: {e}")))?;
    let dir = batch_tasks_dir();
    std::fs::create_dir_all(&dir)
        .map_err(|e| bad_request(format!("cannot create {}: {e}", dir.display())))?;
    let central = dir.join(format!("{clean}.json"));
    std::fs::write(&central, &text)
        .map_err(|e| bad_request(format!("cannot write {}: {e}", central.display())))?;
    // Also mirror inside output_dir so the output folder is self-contained.
    if std::fs::create_dir_all(out_dir).is_ok() {
        let _ = std::fs::write(out_dir.join("batch_task.json"), &text);
    }
    Ok(())
}

fn has_existing_solve_outputs(out_dir: &std::path::Path) -> bool {
    let Ok(entries) = std::fs::read_dir(out_dir) else {
        return false;
    };
    entries.flatten().any(|entry| {
        let path = entry.path();
        path.is_file()
            && path
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|ext| {
                    ext.eq_ignore_ascii_case("gto") || ext.eq_ignore_ascii_case("cfr")
                })
    })
}

fn round6(x: f64) -> i64 {
    (x * 1e6).round() as i64
}

fn canonical_step_key(step: &solver::tree::LineStep) -> String {
    use solver::tree::LineStep;
    match step {
        LineStep::Fold => "F".to_string(),
        LineStep::Check => "X".to_string(),
        LineStep::Call => "C".to_string(),
        LineStep::Bet(x) => format!("B:{}", round6(*x)),
        LineStep::Raise(x) => format!("R:{}", round6(*x)),
    }
}

fn canonical_lines_key(lines: &[solver::tree::LineOp]) -> Vec<String> {
    use solver::tree::LineOp;
    let mut keys: Vec<String> = lines
        .iter()
        .map(|op| match op {
            LineOp::Add(v) => format!("ADD:{v:?}"),
            LineOp::Remove(v) => format!("REM:{v:?}"),
            LineOp::RemovePath(steps) => {
                let s = steps
                    .iter()
                    .map(canonical_step_key)
                    .collect::<Vec<_>>()
                    .join("/");
                format!("RP:{s}")
            }
            LineOp::RemoveChecked { steps, meta } => {
                let s = steps
                    .iter()
                    .map(canonical_step_key)
                    .collect::<Vec<_>>()
                    .join("/");
                let pct = meta
                    .pot_pct
                    .map(|p| round6(p).to_string())
                    .unwrap_or_else(|| "none".to_string());
                format!(
                    "RC:{s}|rs={}|ts={}|p={}|k={}|pct={pct}|ai={}|d={}",
                    meta.root_street,
                    meta.target_street,
                    meta.player,
                    meta.action_kind,
                    meta.all_in,
                    meta.is_donk
                )
            }
        })
        .collect();
    keys.sort();
    keys
}

fn ranges_equal(a: &str, b: &str) -> bool {
    match (Range::parse(a), Range::parse(b)) {
        (Ok(ra), Ok(rb)) => ra
            .weights
            .iter()
            .zip(rb.weights.iter())
            .all(|(x, y)| (x - y).abs() <= 1e-5),
        _ => a.trim() == b.trim(),
    }
}

fn bet_sizes_equal(a: &[solver::tree::BetSize], b: &[solver::tree::BetSize]) -> bool {
    use solver::tree::BetSize;
    if a.len() != b.len() {
        return false;
    }
    a.iter().zip(b.iter()).all(|(x, y)| match (x, y) {
        (BetSize::PotPct(p), BetSize::PotPct(q)) => (p - q).abs() <= 1e-6,
        (BetSize::PrevMult(p), BetSize::PrevMult(q)) => (p - q).abs() <= 1e-6,
        (BetSize::AllIn, BetSize::AllIn) => true,
        _ => false,
    })
}

fn diff_spot_tree_configs(existing: &SpotRequest, incoming: &SpotRequest) -> Vec<String> {
    let mut diffs = Vec::new();
    if (existing.starting_pot - incoming.starting_pot).abs() > 1e-6 {
        diffs.push(format!(
            "Starting Pot ({} -> {})",
            existing.starting_pot, incoming.starting_pot
        ));
    }
    if (existing.effective_stack - incoming.effective_stack).abs() > 1e-6 {
        diffs.push(format!(
            "Effective Stack ({} -> {})",
            existing.effective_stack, incoming.effective_stack
        ));
    }
    if !ranges_equal(&existing.range_oop, &incoming.range_oop) {
        diffs.push("OOP Range".to_string());
    }
    if !ranges_equal(&existing.range_ip, &incoming.range_ip) {
        diffs.push("IP Range".to_string());
    }

    let street_names = ["Flop", "Turn", "River"];
    for (player, a_req, b_req) in [
        ("OOP", &existing.oop, &incoming.oop),
        ("IP", &existing.ip, &incoming.ip),
    ] {
        match (convert_sizing(a_req), convert_sizing(b_req)) {
            (Ok(a), Ok(b)) => {
                for s in 0..3 {
                    if !bet_sizes_equal(&a[s].bet, &b[s].bet) {
                        diffs.push(format!("{player} {} Bet Sizing", street_names[s]));
                    }
                    if !bet_sizes_equal(&a[s].raise, &b[s].raise) {
                        diffs.push(format!("{player} {} Raise Sizing", street_names[s]));
                    }
                    if !bet_sizes_equal(&a[s].donk, &b[s].donk) {
                        diffs.push(format!("{player} {} Donk Sizing", street_names[s]));
                    }
                }
            }
            _ => {
                if serde_json::to_string(a_req).ok() != serde_json::to_string(b_req).ok() {
                    diffs.push(format!("{player} Global Sizing"));
                }
            }
        }
    }

    if (existing.rake_pct - incoming.rake_pct).abs() > 1e-6
        || (existing.rake_cap - incoming.rake_cap).abs() > 1e-6
    {
        diffs.push(format!(
            "Rake ({}%/{} -> {}%/{})",
            existing.rake_pct, existing.rake_cap, incoming.rake_pct, incoming.rake_cap
        ));
    }
    if (existing.allin_threshold - incoming.allin_threshold).abs() > 1e-6 {
        diffs.push(format!(
            "All-in Threshold ({}% -> {}%)",
            existing.allin_threshold, incoming.allin_threshold
        ));
    }
    if existing.add_allin != incoming.add_allin {
        diffs.push(format!(
            "Add All-in ({} -> {})",
            existing.add_allin, incoming.add_allin
        ));
    }
    if existing.max_raises != incoming.max_raises {
        diffs.push(format!(
            "Max Raises ({} -> {})",
            existing.max_raises, incoming.max_raises
        ));
    }
    if existing.icm != incoming.icm {
        diffs.push("ICM".to_string());
    }
    if canonical_lines_key(&existing.lines) != canonical_lines_key(&incoming.lines) {
        diffs.push(format!(
            "Edit Lines ({} rule(s) -> {} rule(s))",
            existing.lines.len(),
            incoming.lines.len()
        ));
    }
    diffs
}

/// Verify that `out_dir` does not already contain `.gto`/`.cfr` results from a
/// different or unverifiable game-tree configuration before touching any files
/// on disk (`batch_task.json`, `weight.txt`, or solved outputs).
fn check_batch_dir_consistency(
    out_dir: &std::path::Path,
    incoming_spot: &SpotRequest,
) -> Result<(), ApiError> {
    if !has_existing_solve_outputs(out_dir) {
        return Ok(());
    }
    let meta_path = out_dir.join("batch_task.json");
    if !meta_path.exists() {
        return Err((
            StatusCode::CONFLICT,
            format!(
                "Output directory '{}' already contains solved files, but batch_task.json is missing so game-tree consistency cannot be verified. Refusing to mix unverified results — choose a new output directory.",
                out_dir.display()
            ),
        ));
    }
    let text = std::fs::read_to_string(&meta_path).map_err(|e| {
        (
            StatusCode::CONFLICT,
            format!(
                "Output directory '{}' already contains solved files, and batch_task.json could not be read to verify game-tree consistency ({e}). Choose a new output directory.",
                out_dir.display()
            ),
        )
    })?;
    let saved: SavedBatchTask = serde_json::from_str(&text).map_err(|e| {
        (
            StatusCode::CONFLICT,
            format!(
                "Output directory '{}' already contains solved files, and batch_task.json could not be parsed to verify game-tree consistency ({e}). Choose a new output directory.",
                out_dir.display()
            ),
        )
    })?;
    let diffs = diff_spot_tree_configs(&saved.spot, incoming_spot);
    if !diffs.is_empty() {
        return Err((
            StatusCode::CONFLICT,
            format!(
                "Output directory '{}' already contains solved files from a different game tree configuration. Differences: {}. Refusing to mix incompatible results or overwrite existing files — choose a new output directory.",
                out_dir.display(),
                diffs.join(", ")
            ),
        ));
    }
    Ok(())
}

/// POST `/api/batch/task/save`
pub async fn save_task(
    Json(req): Json<BatchStartRequest>,
) -> Result<Json<serde_json::Value>, ApiError> {
    let mode = DispatchSaveMode::parse(req.save_mode.as_deref().or(Some("small_cfr")))
        .map_err(bad_request)?;
    if !(req.target_exploit_pct.is_finite() && req.target_exploit_pct > 0.0) {
        return Err(bad_request("target_exploit_pct must be positive"));
    }
    if let Some(s) = req.max_seconds {
        if !s.is_finite() || s <= 0.0 {
            return Err(bad_request("max_seconds must be positive"));
        }
    }
    validate_spot(&req.spot)?;
    let weighted_flops = resolve_flops(&req).map_err(bad_request)?;
    let out_dir = resolve_output_dir(&req)?;
    check_batch_dir_consistency(&out_dir, &req.spot)?;
    std::fs::create_dir_all(&out_dir)
        .map_err(|e| bad_request(format!("cannot create output directory {}: {e}", out_dir.display())))?;
    write_weights_file(&out_dir, &weighted_flops).map_err(bad_request)?;

    let task = task_from_request(&req, &out_dir, mode, &weighted_flops);
    persist_batch_task(&task, &out_dir)?;
    let existing = count_existing_outputs(&out_dir, &weighted_flops, mode);
    Ok(Json(serde_json::json!({
        "ok": true,
        "name": task.name,
        "output_dir": task.output_dir,
        "total": weighted_flops.len(),
        "existing": existing,
    })))
}

/// GET `/api/batch/tasks`
pub async fn list_tasks() -> Json<Vec<SavedBatchTaskSummary>> {
    let dir = batch_tasks_dir();
    let Ok(entries) = std::fs::read_dir(&dir) else {
        return Json(Vec::new());
    };
    let mut out = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        if path.extension().and_then(|e| e.to_str()) != Some("json") {
            continue;
        }
        let Ok(text) = std::fs::read_to_string(&path) else {
            continue;
        };
        let Ok(task) = serde_json::from_str::<SavedBatchTask>(&text) else {
            continue;
        };
        let mode = DispatchSaveMode::parse(Some(&task.save_mode))
            .unwrap_or(DispatchSaveMode::SmallCfr);
        let probe_req = BatchStartRequest {
            name: task.name.clone(),
            spot: task.spot.clone(),
            flops: task.flops.clone(),
            subset: task.subset,
            output_dir: Some(task.output_dir.clone()),
            save_mode: Some(task.save_mode.clone()),
            target_exploit_pct: task.target_exploit_pct,
            max_iterations: task.max_iterations,
            max_seconds: task.max_seconds,
            skip_existing: task.skip_existing,
            simplify: task.simplify.clone(),
        };
        let weighted = resolve_flops(&probe_req).unwrap_or_default();
        let existing = count_existing_outputs(std::path::Path::new(&task.output_dir), &weighted, mode);
        out.push(SavedBatchTaskSummary {
            name: task.name,
            output_dir: task.output_dir,
            save_mode: task.save_mode,
            total: weighted.len(),
            existing,
            target_exploit_pct: task.target_exploit_pct,
            max_seconds: task.max_seconds,
            saved_at: task.saved_at,
        });
    }
    out.sort_by(|a, b| b.saved_at.cmp(&a.saved_at).then_with(|| a.name.cmp(&b.name)));
    Json(out)
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TaskNameRequest {
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub path: Option<String>,
}

/// POST `/api/batch/task/load`
pub async fn load_task(
    Json(req): Json<TaskNameRequest>,
) -> Result<Json<serde_json::Value>, ApiError> {
    let file_path = if let Some(p) = req.path.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        let pb = PathBuf::from(p);
        if pb.is_dir() { pb.join("batch_task.json") } else { pb }
    } else if let Some(name) = req.name.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        let clean = sanitize_name(name)?;
        batch_tasks_dir().join(format!("{clean}.json"))
    } else {
        return Err(bad_request("provide `name` or `path`"));
    };
    let text = std::fs::read_to_string(&file_path)
        .map_err(|e| bad_request(format!("cannot read {}: {e}", file_path.display())))?;
    let task: SavedBatchTask = serde_json::from_str(&text)
        .map_err(|e| bad_request(format!("invalid batch task file: {e}")))?;
    let mode = DispatchSaveMode::parse(Some(&task.save_mode)).unwrap_or(DispatchSaveMode::SmallCfr);
    let probe_req = BatchStartRequest {
        name: task.name.clone(),
        spot: task.spot.clone(),
        flops: task.flops.clone(),
        subset: task.subset,
        output_dir: Some(task.output_dir.clone()),
        save_mode: Some(task.save_mode.clone()),
        target_exploit_pct: task.target_exploit_pct,
        max_iterations: task.max_iterations,
        max_seconds: task.max_seconds,
        skip_existing: task.skip_existing,
        simplify: task.simplify.clone(),
    };
    let weighted = resolve_flops(&probe_req).unwrap_or_default();
    let existing = count_existing_outputs(std::path::Path::new(&task.output_dir), &weighted, mode);
    Ok(Json(serde_json::json!({
        "task": task,
        "total": weighted.len(),
        "existing": existing,
    })))
}

/// POST `/api/batch/task/delete`
pub async fn delete_task(
    Json(req): Json<TaskNameRequest>,
) -> Result<Json<serde_json::Value>, ApiError> {
    let name = req
        .name
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| bad_request("provide `name`"))?;
    let clean = sanitize_name(name)?;
    let path = batch_tasks_dir().join(format!("{clean}.json"));
    if path.exists() {
        std::fs::remove_file(&path)
            .map_err(|e| bad_request(format!("cannot delete {}: {e}", path.display())))?;
    }
    Ok(Json(serde_json::json!({ "ok": true })))
}

fn resolve_output_dir(req: &BatchStartRequest) -> Result<PathBuf, ApiError> {
    if let Some(dir) = req.output_dir.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        return Ok(PathBuf::from(dir));
    }
    let clean = sanitize_name(&req.name)?;
    Ok(saves_dir().join(clean))
}

fn validate_spot(spot: &SpotRequest) -> Result<(), ApiError> {
    let mut probe = spot.clone();
    probe.board = "AhKs2d".to_string();
    let cfg = probe.to_spot_config().map_err(bad_request)?;
    if !spot.lines.is_empty() {
        let preview = solver::tree::preview_line_tree(&cfg.tree, 0, &[], &spot.lines)
            .map_err(bad_request)?;
        if preview.invalid_count > 0 {
            let detail = preview
                .modifications
                .iter()
                .find(|m| !m.valid)
                .and_then(|m| m.error.as_deref())
                .unwrap_or("invalid custom line modification");
            return Err(bad_request(format!(
                "invalid custom line modification(s) ({}): {detail}",
                preview.invalid_count
            )));
        }
    }
    for (who, text) in [("OOP", &spot.range_oop), ("IP", &spot.range_ip)] {
        let r = Range::parse(text).map_err(|e| bad_request(format!("{who} range: {e}")))?;
        if r.weights.iter().all(|w| *w <= 0.0) {
            return Err(bad_request(format!("{who} range is empty")));
        }
    }
    if !(spot.starting_pot.is_finite()
        && spot.starting_pot > 0.0
        && spot.effective_stack.is_finite()
        && spot.effective_stack > 0.0)
    {
        return Err(bad_request("pot and effective stack must be positive finite numbers"));
    }
    Ok(())
}

/// POST `/api/batch/start`
pub async fn start(
    State(state): State<Arc<AppState>>,
    Json(req): Json<BatchStartRequest>,
) -> Result<Json<serde_json::Value>, ApiError> {
    let mode = DispatchSaveMode::parse(req.save_mode.as_deref().or(Some("small_cfr")))
        .map_err(bad_request)?;
    if !(req.target_exploit_pct.is_finite() && req.target_exploit_pct > 0.0) {
        return Err(bad_request("target_exploit_pct must be positive"));
    }
    if let Some(s) = req.max_seconds {
        if !s.is_finite() || s <= 0.0 {
            return Err(bad_request("max_seconds must be positive"));
        }
    }
    let max_iters = match (req.max_iterations, req.max_seconds) {
        (Some(0), _) => return Err(bad_request("max_iterations must be at least 1")),
        (Some(n), _) => n,
        (None, Some(_)) => u32::MAX,
        (None, None) => default_max_iters(),
    };
    validate_spot(&req.spot)?;
    let weighted_flops = resolve_flops(&req).map_err(bad_request)?;
    let out_dir = resolve_output_dir(&req)?;

    // Ensure no conflicting background job is running.
    if lock_unpoisoned(&state.report).running {
        return Err((
            StatusCode::CONFLICT,
            "a flop report is currently running; wait for it to finish or stop it".into(),
        ));
    }
    if state.hands.running() {
        return Err((
            StatusCode::CONFLICT,
            "My Hands is currently checking hands; wait for it to finish".into(),
        ));
    }
    if lock_unpoisoned(&state.status).state == "running" {
        return Err((
            StatusCode::CONFLICT,
            "a postflop solve is currently running; stop it before starting a batch".into(),
        ));
    }
    if state.simplify.running() {
        return Err((
            StatusCode::CONFLICT,
            "a simplification solve is currently running; stop it before starting a batch".into(),
        ));
    }

    if let Some(ref sreq) = req.simplify {
        let fp = crate::batch_simplify::compute_fingerprint(
            &req.spot,
            sreq,
            &weighted_flops,
            req.target_exploit_pct,
            mode,
        );
        crate::batch_simplify::check_dir_conflict(&out_dir, &fp, sreq.target)
            .map_err(|e| (StatusCode::CONFLICT, e))?;
    } else {
        check_batch_dir_consistency(&out_dir, &req.spot)?;
    }
    std::fs::create_dir_all(&out_dir)
        .map_err(|e| bad_request(format!("cannot create output directory {}: {e}", out_dir.display())))?;
    write_weights_file(&out_dir, &weighted_flops).map_err(bad_request)?;
    let saved_task = task_from_request(&req, &out_dir, mode, &weighted_flops);
    let _ = persist_batch_task(&saved_task, &out_dir);

    let flops: Vec<String> = weighted_flops.iter().map(|(f, _)| f.clone()).collect();
    let out_dir_str = out_dir.to_string_lossy().to_string();
    let total = flops.len();

    {
        let mut st = lock_unpoisoned(&state.batch.status);
        if st.running {
            return Err((StatusCode::CONFLICT, "a batch solve is already running".into()));
        }
        state.batch.stop.store(false, Ordering::Relaxed);
        *lock_unpoisoned(&state.batch.started_at) = Some(Instant::now());
        *st = BatchStatus {
            running: true,
            stopping: false,
            name: req.name.clone(),
            output_dir: out_dir_str.clone(),
            save_mode: mode.as_str().to_string(),
            current_index: 0,
            total,
            done: 0,
            skipped: 0,
            failed: 0,
            current_flop: String::new(),
            current_phase: "starting".to_string(),
            current_iter: 0,
            current_exploit_pct: 0.0,
            current_engine: String::new(),
            elapsed_secs: 0.0,
            error: String::new(),
            items: flops
                .iter()
                .map(|f| BatchFlopItem {
                    flop: f.clone(),
                    status: "pending".to_string(),
                    ..Default::default()
                })
                .collect(),
            ..Default::default()
        };
    }

    state.share.stand_down();

    let batch_status = state.batch.status.clone();
    let started_at = state.batch.started_at.clone();
    let stop = state.batch.stop.clone();
    let spot = req.spot.clone();
    let target = req.target_exploit_pct;
    let max_seconds = req.max_seconds;
    let skip_existing = req.skip_existing;

    if let Some(sreq) = req.simplify.clone() {
        let fp = crate::batch_simplify::compute_fingerprint(
            &spot,
            &sreq,
            &weighted_flops,
            target,
            mode,
        );
        std::thread::spawn(move || {
            crate::batch_simplify::run_batch_simplify_worker(
                batch_status,
                started_at,
                stop,
                spot,
                sreq,
                weighted_flops,
                out_dir,
                mode,
                target,
                max_iters,
                max_seconds,
                skip_existing,
                fp,
            );
        });
    } else {
        std::thread::spawn(move || {
            run_batch_worker(
                batch_status,
                started_at,
                stop,
                spot,
                flops,
                out_dir,
                mode,
                target,
                max_iters,
                max_seconds,
                skip_existing,
            );
        });
    }

    Ok(Json(serde_json::json!({
        "ok": true,
        "total": total,
        "output_dir": out_dir_str,
        "save_mode": mode.as_str(),
    })))
}

/// GET `/api/batch/status`
pub async fn status(State(state): State<Arc<AppState>>) -> Json<BatchStatus> {
    let mut st = lock_unpoisoned(&state.batch.status).clone();
    if st.running {
        if let Some(t0) = *lock_unpoisoned(&state.batch.started_at) {
            st.elapsed_secs = t0.elapsed().as_secs_f64();
        }
        st.stopping = state.batch.stop.load(Ordering::Relaxed);
    }
    Json(st)
}

/// POST `/api/batch/stop`
pub async fn stop(State(state): State<Arc<AppState>>) -> Json<serde_json::Value> {
    state.batch.stop.store(true, Ordering::Relaxed);
    let mut st = lock_unpoisoned(&state.batch.status);
    if st.running {
        st.stopping = true;
    }
    Json(serde_json::json!({ "ok": true }))
}

pub(crate) struct RunningGuard {
    pub(crate) status: Arc<Mutex<BatchStatus>>,
    pub(crate) started_at: Arc<Mutex<Option<Instant>>>,
}

impl Drop for RunningGuard {
    fn drop(&mut self) {
        let mut st = lock_unpoisoned(&self.status);
        if st.running {
            st.running = false;
            st.stopping = false;
            if let Some(t0) = *lock_unpoisoned(&self.started_at) {
                st.elapsed_secs = t0.elapsed().as_secs_f64();
            }
            if st.current_phase != "stopped" && st.current_phase != "done" {
                st.current_phase = "error".to_string();
                if st.error.is_empty() {
                    st.error = "batch worker terminated unexpectedly".to_string();
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn run_batch_worker(
    status: Arc<Mutex<BatchStatus>>,
    started_at: Arc<Mutex<Option<Instant>>>,
    stop: Arc<AtomicBool>,
    spot: SpotRequest,
    flops: Vec<String>,
    out_dir: PathBuf,
    mode: DispatchSaveMode,
    target_exploit_pct: f64,
    max_iterations: u32,
    max_seconds: Option<f64>,
    skip_existing: bool,
) {
    let _guard = RunningGuard {
        status: status.clone(),
        started_at: started_at.clone(),
    };
    let storage = storage_from_env();
    let cap_mb = mem_cap_mb();
    let positions = clean_positions(spot.positions.clone());
    let ext = mode.extension();

    let mut was_stopped = false;

    for (idx, flop) in flops.iter().enumerate() {
        if stop.load(Ordering::Relaxed) {
            was_stopped = true;
            break;
        }

        let out_path = out_dir.join(format!("{flop}.{ext}"));
        if skip_existing && out_path.exists() {
            let bytes = std::fs::metadata(&out_path).map(|m| m.len()).unwrap_or(0);
            let mut st = lock_unpoisoned(&status);
            st.current_index = idx + 1;
            st.current_flop = flop.clone();
            st.done += 1;
            st.skipped += 1;
            if let Some(item) = st.items.get_mut(idx) {
                item.status = "skipped".to_string();
                item.bytes = bytes;
            }
            continue;
        }

        let flop_t0 = Instant::now();
        {
            let mut st = lock_unpoisoned(&status);
            st.current_index = idx + 1;
            st.current_flop = flop.clone();
            st.current_phase = "building".to_string();
            st.current_iter = 0;
            st.current_exploit_pct = 0.0;
            st.current_engine.clear();
            if let Some(item) = st.items.get_mut(idx) {
                item.status = "building".to_string();
            }
        }

        let mut sr = spot.clone();
        sr.board = flop.clone();
        let cfg = match sr.to_spot_config() {
            Ok(c) => c,
            Err(e) => {
                mark_failed(&status, idx, e);
                continue;
            }
        };
        let node_cap = node_budget(cap_mb, &cfg, storage);
        let built = match if sr.lines.is_empty() {
            Spot::new_with_limit(cfg, Some(node_cap))
        } else {
            Spot::new_with_lines(cfg, &sr.lines, Some(node_cap))
        } {
            Ok(s) => s,
            Err(e) => {
                mark_failed(&status, idx, format!("{flop}: {e}"));
                continue;
            }
        };
        let arena_mb = built.arena_bytes_for(storage) as f64 / 1e6;
        if arena_mb > cap_mb {
            mark_failed(
                &status,
                idx,
                format!("{flop}: tree too large ({arena_mb:.0} MB > cap {cap_mb:.0} MB)"),
            );
            continue;
        }

        let mut solver = Solver::with_storage(Arc::new(built), storage);
        solver.positions = positions.clone();

        {
            let mut st = lock_unpoisoned(&status);
            st.current_phase = "solving".to_string();
            if let Some(item) = st.items.get_mut(idx) {
                item.status = "solving".to_string();
            }
        }

        let status_engine = status.clone();
        let status_watch = status.clone();
        let (iters, pct, engine, timed_out) = report_solve_watch_with_timeout(
            &mut solver,
            max_iterations,
            target_exploit_pct,
            max_seconds,
            &stop,
            &move |eng| {
                let mut st = lock_unpoisoned(&status_engine);
                st.current_engine = eng.to_string();
                if let Some(item) = st.items.get_mut(idx) {
                    item.engine = eng.to_string();
                }
            },
            &move |it, exploit| {
                let mut st = lock_unpoisoned(&status_watch);
                st.current_iter = it;
                st.current_exploit_pct = exploit;
                if let Some(item) = st.items.get_mut(idx) {
                    item.iterations = it;
                    item.exploit_pct = exploit;
                }
            },
        );

        if pct < 0.0 || stop.load(Ordering::Relaxed) {
            drop(solver);
            let mut st = lock_unpoisoned(&status);
            st.current_engine = engine.to_string();
            if let Some(item) = st.items.get_mut(idx) {
                item.status = "stopped".to_string();
                item.engine = engine.to_string();
                item.seconds = flop_t0.elapsed().as_secs_f64();
            }
            was_stopped = true;
            break;
        }

        if timed_out {
            drop(solver);
            let secs = flop_t0.elapsed().as_secs_f64();
            let mut st = lock_unpoisoned(&status);
            st.done += 1;
            st.failed += 1;
            st.current_iter = iters;
            st.current_exploit_pct = pct;
            st.current_engine = engine.to_string();
            if let Some(item) = st.items.get_mut(idx) {
                item.status = "failed".to_string();
                item.iterations = iters;
                item.exploit_pct = pct;
                item.engine = engine.to_string();
                item.seconds = secs;
                item.error = format!("timeout after {secs:.0}s (it {iters}, {pct:.2}%)");
            }
            continue;
        }

        {
            let mut st = lock_unpoisoned(&status);
            st.current_phase = "saving".to_string();
            st.current_iter = iters;
            st.current_exploit_pct = pct;
            st.current_engine = engine.to_string();
            if let Some(item) = st.items.get_mut(idx) {
                item.status = "saving".to_string();
                item.iterations = iters;
                item.exploit_pct = pct;
                item.engine = engine.to_string();
            }
        }

        let out_str = out_path.to_string_lossy().to_string();
        let save_res = save_with_progress(&mut solver, &out_str, mode, |_| {});
        // Explicitly release solver arenas before proceeding to the next flop.
        drop(solver);

        let secs = flop_t0.elapsed().as_secs_f64();
        match save_res {
            Ok(bytes) => {
                let mut st = lock_unpoisoned(&status);
                st.done += 1;
                if let Some(item) = st.items.get_mut(idx) {
                    item.status = "done".to_string();
                    item.bytes = bytes;
                    item.seconds = secs;
                }
            }
            Err(e) => {
                mark_failed(&status, idx, format!("save failed: {e}"));
            }
        }
    }

    let mut st = lock_unpoisoned(&status);
    st.running = false;
    st.stopping = false;
    st.current_phase = if was_stopped { "stopped" } else { "done" }.to_string();
    if let Some(t0) = *lock_unpoisoned(&started_at) {
        st.elapsed_secs = t0.elapsed().as_secs_f64();
    }
}

fn mark_failed(status: &Arc<Mutex<BatchStatus>>, idx: usize, err: String) {
    let mut st = lock_unpoisoned(status);
    st.done += 1;
    st.failed += 1;
    if let Some(item) = st.items.get_mut(idx) {
        item.status = "failed".to_string();
        item.error = err;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::{
        body::{to_bytes, Body},
        http::Request,
        routing::{get, post},
        Router,
    };
    use tower::ServiceExt;

    #[test]
    fn normalize_flop_strips_pio_weights_and_validates() {
        assert_eq!(normalize_flop("AsKd7c:1.0").unwrap(), "AsKd7c");
        assert_eq!(normalize_flop("askd7c:0.5").unwrap(), "AsKd7c");
        assert_eq!(normalize_flop("Qs 9d 4c").unwrap(), "Qs9d4c");
        assert!(normalize_flop("AsAs7c").is_err());
        assert!(normalize_flop("bad").is_err());
    }

    async fn post_json(app: Router, uri: &str, body: serde_json::Value) -> (StatusCode, String) {
        let req = Request::post(uri)
            .header("content-type", "application/json")
            .body(Body::from(body.to_string()))
            .unwrap();
        let res = app.oneshot(req).await.unwrap();
        let status = res.status();
        let bytes = to_bytes(res.into_body(), usize::MAX).await.unwrap();
        (status, String::from_utf8_lossy(&bytes).to_string())
    }

    async fn get_json(app: Router, uri: &str) -> (StatusCode, serde_json::Value) {
        let res = app
            .oneshot(Request::get(uri).body(Body::empty()).unwrap())
            .await
            .unwrap();
        let status = res.status();
        let bytes = to_bytes(res.into_body(), usize::MAX).await.unwrap();
        (status, serde_json::from_slice(&bytes).unwrap())
    }

    #[tokio::test]
    async fn async_save_progress_and_custom_path_load_work() {
        let state = Arc::new(AppState::default());
        let app = Router::new()
            .route("/api/spot", post(crate::build_spot))
            .route("/api/status", get(crate::get_status))
            .route("/api/save", post(crate::save_solve))
            .route("/api/save/status", get(crate::get_save_status))
            .route("/api/load", post(crate::load_solve))
            .route("/api/load/status", get(crate::get_load_status))
            .with_state(state.clone());

        let spot = serde_json::json!({
            "board": "Ks7h2d3c4s",
            "range_oop": "AA,KK",
            "range_ip": "QQ,JJ",
            "starting_pot": 100.0,
            "effective_stack": 100.0,
            "oop": [{"bet":"","raise":"","donk":""},{"bet":"","raise":"","donk":""},{"bet":"50","raise":"","donk":""}],
            "ip": [{"bet":"","raise":"","donk":""},{"bet":"","raise":"","donk":""},{"bet":"50","raise":"","donk":""}]
        });
        let (st, resp) = post_json(app.clone(), "/api/spot", spot).await;
        assert_eq!(st, StatusCode::OK, "{resp}");

        let tmp = std::env::temp_dir().join(format!(
            "gtopen-async-save-test-{}.gto",
            std::process::id()
        ));
        let tmp_str = tmp.to_string_lossy().to_string();

        let (st, resp) = post_json(
            app.clone(),
            "/api/save",
            serde_json::json!({
                "path": tmp_str,
                "mode": "full_gto",
                "async": true
            }),
        )
        .await;
        assert_eq!(st, StatusCode::OK, "{resp}");

        // Poll until done
        let mut final_st = serde_json::Value::Null;
        for _ in 0..100 {
            let (s, v) = get_json(app.clone(), "/api/save/status").await;
            assert_eq!(s, StatusCode::OK);
            if v["state"] == "done" || v["state"] == "error" {
                final_st = v;
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(20)).await;
        }
        assert_eq!(final_st["state"], "done", "save status: {final_st}");
        assert!(final_st["bytes_written"].as_u64().unwrap_or(0) > 0);
        assert!(tmp.exists());

        // Load back via custom path
        let (st, resp) = post_json(
            app.clone(),
            "/api/load",
            serde_json::json!({ "path": tmp_str }),
        )
        .await;
        assert_eq!(st, StatusCode::OK, "{resp}");

        let (st, resp) = post_json(
            app.clone(),
            "/api/load",
            serde_json::json!({ "path": tmp_str, "async": true }),
        )
        .await;
        assert_eq!(st, StatusCode::OK, "{resp}");
        let start_json: serde_json::Value = serde_json::from_str(&resp).unwrap();
        assert_eq!(start_json["started"], true);

        let mut load_st = serde_json::Value::Null;
        for _ in 0..300 {
            let (s, v) = get_json(app.clone(), "/api/load/status").await;
            assert_eq!(s, StatusCode::OK);
            if v["state"] != "loading" {
                load_st = v;
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(20)).await;
        }
        assert_eq!(load_st["state"], "done", "load status: {load_st}");
        assert_eq!(load_st["percent"], 100.0);
        let (s, spot_st) = get_json(app.clone(), "/api/status").await;
        assert_eq!(s, StatusCode::OK);
        assert_eq!(spot_st["spot_request"]["board"], "Ks7h2d3c4s");
        let _ = std::fs::remove_file(&tmp);
    }

    #[tokio::test]
    async fn batch_solve_runs_and_skips_existing_on_resume() {
        let state = Arc::new(AppState::default());
        let app = Router::new()
            .route("/api/batch/start", post(start))
            .route("/api/batch/status", get(status))
            .route("/api/batch/stop", post(stop))
            .with_state(state.clone());

        let out_dir = std::env::temp_dir().join(format!(
            "gtopen-batch-test-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&out_dir);
        let out_str = out_dir.to_string_lossy().to_string();

        let req = serde_json::json!({
            "name": "test_batch",
            "spot": {
                "board": "AhKs2d",
                "range_oop": "AA,KK",
                "range_ip": "QQ,JJ",
                "starting_pot": 100.0,
                "effective_stack": 100.0,
                "oop": [{"bet":"50","raise":"","donk":""},{"bet":"","raise":"","donk":""},{"bet":"","raise":"","donk":""}],
                "ip": [{"bet":"50","raise":"","donk":""},{"bet":"","raise":"","donk":""},{"bet":"","raise":"","donk":""}]
            },
            "flops": ["Qs9d4c:1.0"],
            "output_dir": out_str,
            "save_mode": "small_gto",
            "target_exploit_pct": 5.0,
            "max_iterations": 10,
            "skip_existing": true
        });
        let (st, resp) = post_json(app.clone(), "/api/batch/start", req.clone()).await;
        assert_eq!(st, StatusCode::OK, "{resp}");

        let mut final_st = serde_json::Value::Null;
        for _ in 0..300 {
            let (s, v) = get_json(app.clone(), "/api/batch/status").await;
            assert_eq!(s, StatusCode::OK);
            if !v["running"].as_bool().unwrap_or(true) {
                final_st = v;
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(50)).await;
        }
        assert_eq!(final_st["current_phase"], "done", "batch status: {final_st}");
        assert_eq!(final_st["done"], 1);
        assert_eq!(final_st["failed"], 0);
        assert!(out_dir.join("Qs9d4c.gto").exists());
        let weights_txt = std::fs::read_to_string(out_dir.join("weight.txt")).unwrap();
        assert_eq!(weights_txt, "Qs9d4c:1\n");

        // Second run with skip_existing=true skips Qs9d4c immediately
        let (st, resp) = post_json(app.clone(), "/api/batch/start", req).await;
        assert_eq!(st, StatusCode::OK, "{resp}");
        let mut final_st2 = serde_json::Value::Null;
        for _ in 0..100 {
            let (s, v) = get_json(app.clone(), "/api/batch/status").await;
            assert_eq!(s, StatusCode::OK);
            if !v["running"].as_bool().unwrap_or(true) {
                final_st2 = v;
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(20)).await;
        }
        assert_eq!(final_st2["skipped"], 1, "expected skip on resume: {final_st2}");
        let _ = std::fs::remove_dir_all(&out_dir);
        let _ = std::fs::remove_file(batch_tasks_dir().join("test_batch.json"));
    }

    #[tokio::test]
    async fn compact_gto_save_load_and_batch_work() {
        let state = Arc::new(AppState::default());
        let app = Router::new()
            .route("/api/spot", post(crate::build_spot))
            .route("/api/status", get(crate::get_status))
            .route("/api/save", post(crate::save_solve))
            .route("/api/load", post(crate::load_solve))
            .route("/api/load/status", get(crate::get_load_status))
            .route("/api/batch/start", post(start))
            .route("/api/batch/status", get(status))
            .with_state(state.clone());

        let spot = serde_json::json!({
            "board": "Ks7h2d3c4s",
            "range_oop": "AA,KK",
            "range_ip": "QQ,JJ",
            "starting_pot": 100.0,
            "effective_stack": 100.0,
            "oop": [{"bet":"","raise":"","donk":""},{"bet":"","raise":"","donk":""},{"bet":"50","raise":"","donk":""}],
            "ip": [{"bet":"","raise":"","donk":""},{"bet":"","raise":"","donk":""},{"bet":"50","raise":"","donk":""}]
        });
        let (st, resp) = post_json(app.clone(), "/api/spot", spot).await;
        assert_eq!(st, StatusCode::OK, "{resp}");

        let tmp = std::env::temp_dir().join(format!(
            "gtopen-compact-save-test-{}.gto",
            std::process::id()
        ));
        let tmp_str = tmp.to_string_lossy().to_string();

        let (st, resp) = post_json(
            app.clone(),
            "/api/save",
            serde_json::json!({
                "path": tmp_str,
                "mode": "compact_gto",
                "async": false
            }),
        )
        .await;
        assert_eq!(st, StatusCode::OK, "{resp}");
        let resp_json: serde_json::Value = serde_json::from_str(&resp).unwrap();
        assert_eq!(resp_json["mode"], "compact_gto");
        assert!(resp_json["bytes"].as_u64().unwrap_or(0) > 0);
        assert!(tmp.exists());

        let (st, resp) = post_json(
            app.clone(),
            "/api/load",
            serde_json::json!({ "path": tmp_str }),
        )
        .await;
        assert_eq!(st, StatusCode::OK, "{resp}");

        let (st, resp) = post_json(
            app.clone(),
            "/api/load",
            serde_json::json!({ "path": tmp_str, "async": true }),
        )
        .await;
        assert_eq!(st, StatusCode::OK, "{resp}");
        let start_json: serde_json::Value = serde_json::from_str(&resp).unwrap();
        assert_eq!(start_json["started"], true);

        let mut load_st = serde_json::Value::Null;
        for _ in 0..300 {
            let (s, v) = get_json(app.clone(), "/api/load/status").await;
            assert_eq!(s, StatusCode::OK);
            if v["state"] != "loading" {
                load_st = v;
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(20)).await;
        }
        assert_eq!(load_st["state"], "done", "load status: {load_st}");
        assert_eq!(load_st["percent"], 100.0);
        let (s, spot_st) = get_json(app.clone(), "/api/status").await;
        assert_eq!(s, StatusCode::OK);
        assert_eq!(spot_st["spot_request"]["board"], "Ks7h2d3c4s");
        let _ = std::fs::remove_file(&tmp);

        let out_dir = std::env::temp_dir().join(format!(
            "gtopen-compact-batch-test-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&out_dir);
        let req = serde_json::json!({
            "name": "compact_batch",
            "spot": {
                "board": "AhKs2d",
                "range_oop": "AA,KK",
                "range_ip": "QQ,JJ",
                "starting_pot": 100.0,
                "effective_stack": 100.0,
                "oop": [{"bet":"50","raise":"","donk":""},{"bet":"","raise":"","donk":""},{"bet":"","raise":"","donk":""}],
                "ip": [{"bet":"50","raise":"","donk":""},{"bet":"","raise":"","donk":""},{"bet":"","raise":"","donk":""}]
            },
            "flops": ["Qs9d4c"],
            "output_dir": out_dir.to_string_lossy().to_string(),
            "save_mode": "compact_gto",
            "target_exploit_pct": 5.0,
            "max_iterations": 10,
            "skip_existing": false
        });
        let (st, resp) = post_json(app.clone(), "/api/batch/start", req).await;
        assert_eq!(st, StatusCode::OK, "{resp}");
        let mut final_st = serde_json::Value::Null;
        for _ in 0..300 {
            let (s, v) = get_json(app.clone(), "/api/batch/status").await;
            assert_eq!(s, StatusCode::OK);
            if !v["running"].as_bool().unwrap_or(true) {
                final_st = v;
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(50)).await;
        }
        assert_eq!(final_st["current_phase"], "done", "batch status: {final_st}");
        assert_eq!(final_st["save_mode"], "compact_gto");
        assert_eq!(final_st["done"], 1);
        assert!(out_dir.join("Qs9d4c.gto").exists());
        assert_eq!(
            std::fs::read_to_string(out_dir.join("weight.txt")).unwrap(),
            "Qs9d4c:1\n"
        );
        assert!(out_dir.join("batch_task.json").exists());
        let _ = std::fs::remove_dir_all(&out_dir);
        let _ = std::fs::remove_file(batch_tasks_dir().join("compact_batch.json"));
    }

    #[tokio::test]
    async fn batch_task_save_list_load_delete_works() {
        let app = Router::new()
            .route("/api/batch/tasks", get(list_tasks))
            .route("/api/batch/task/save", post(save_task))
            .route("/api/batch/task/load", post(load_task))
            .route("/api/batch/task/delete", post(delete_task));

        let task_name = format!("unit_task_{}", std::process::id());
        let out_dir = std::env::temp_dir().join(&task_name);
        let _ = std::fs::remove_dir_all(&out_dir);

        let req = serde_json::json!({
            "name": task_name,
            "spot": {
                "board": "AhKs2d",
                "range_oop": "AA,KK",
                "range_ip": "QQ,JJ",
                "starting_pot": 100.0,
                "effective_stack": 100.0,
                "oop": [{"bet":"50","raise":"","donk":""},{"bet":"","raise":"","donk":""},{"bet":"","raise":"","donk":""}],
                "ip": [{"bet":"50","raise":"","donk":""},{"bet":"","raise":"","donk":""},{"bet":"","raise":"","donk":""}]
            },
            "flops": ["AsKd7c:1.0", "Qs9d4c:0.8"],
            "output_dir": out_dir.to_string_lossy().to_string(),
            "save_mode": "compact_gto",
            "target_exploit_pct": 0.3,
            "max_seconds": 300.0,
            "skip_existing": true
        });
        let (st, resp) = post_json(app.clone(), "/api/batch/task/save", req).await;
        assert_eq!(st, StatusCode::OK, "{resp}");
        assert!(out_dir.join("batch_task.json").exists());
        assert_eq!(
            std::fs::read_to_string(out_dir.join("weight.txt")).unwrap(),
            "AsKd7c:1\nQs9d4c:0.8\n"
        );

        let (st, list) = get_json(app.clone(), "/api/batch/tasks").await;
        assert_eq!(st, StatusCode::OK);
        assert!(list.as_array().unwrap().iter().any(|x| x["name"] == task_name));

        let (st, resp) = post_json(
            app.clone(),
            "/api/batch/task/load",
            serde_json::json!({ "name": task_name }),
        )
        .await;
        assert_eq!(st, StatusCode::OK, "{resp}");
        let loaded: serde_json::Value = serde_json::from_str(&resp).unwrap();
        assert_eq!(loaded["total"], 2);
        assert_eq!(loaded["existing"], 0);
        assert_eq!(loaded["task"]["max_seconds"], 300.0);

        let (st, resp) = post_json(
            app.clone(),
            "/api/batch/task/delete",
            serde_json::json!({ "name": task_name }),
        )
        .await;
        assert_eq!(st, StatusCode::OK, "{resp}");
        let _ = std::fs::remove_dir_all(&out_dir);
    }

    #[tokio::test]
    async fn batch_task_persists_custom_lines_and_rejects_invalid() {
        let app = Router::new()
            .route("/api/batch/task/save", post(save_task))
            .route("/api/batch/task/load", post(load_task))
            .route("/api/batch/task/delete", post(delete_task));

        let task_name = format!("unit_lines_task_{}", std::process::id());
        let out_dir = std::env::temp_dir().join(&task_name);
        let _ = std::fs::remove_dir_all(&out_dir);

        let lines = serde_json::json!([
            {"RemovePath": [
                {"kind": "Check"}, {"kind": "Check"},
                {"kind": "Check"}, {"kind": "Check"},
                {"kind": "Bet", "amount": 30.0}
            ]}
        ]);
        let req = serde_json::json!({
            "name": task_name,
            "spot": {
                "board": "AhKs2d",
                "range_oop": "AA,KK",
                "range_ip": "QQ,JJ",
                "starting_pot": 100.0,
                "effective_stack": 300.0,
                "oop": [
                    {"bet":"33 75","raise":"","donk":""},
                    {"bet":"50 100","raise":"","donk":""},
                    {"bet":"30 50 100","raise":"","donk":""}
                ],
                "ip": [
                    {"bet":"33 75","raise":"","donk":""},
                    {"bet":"50 100","raise":"","donk":""},
                    {"bet":"30 50 100","raise":"","donk":""}
                ],
                "lines": lines
            },
            "flops": ["AsKd7c:1.0"],
            "output_dir": out_dir.to_string_lossy().to_string(),
            "save_mode": "compact_gto",
            "target_exploit_pct": 0.5,
            "max_seconds": 60.0,
            "skip_existing": true
        });
        let (st, resp) = post_json(app.clone(), "/api/batch/task/save", req.clone()).await;
        assert_eq!(st, StatusCode::OK, "{resp}");

        let (st, resp) = post_json(
            app.clone(),
            "/api/batch/task/load",
            serde_json::json!({ "name": task_name }),
        )
        .await;
        assert_eq!(st, StatusCode::OK, "{resp}");
        let loaded: serde_json::Value = serde_json::from_str(&resp).unwrap();
        assert_eq!(loaded["task"]["spot"]["lines"], lines);

        // validate_spot rejects invalid custom lines
        let mut bad_req = req.clone();
        bad_req["spot"]["starting_pot"] = serde_json::json!(120.0);
        let (st, err) = post_json(app.clone(), "/api/batch/task/save", bad_req).await;
        assert_eq!(st, StatusCode::BAD_REQUEST, "{err}");

        let _ = post_json(
            app.clone(),
            "/api/batch/task/delete",
            serde_json::json!({ "name": task_name }),
        )
        .await;
        let _ = std::fs::remove_dir_all(&out_dir);
    }

    fn walk_tree_actions<'a>(
        tree: &'a solver::tree::Tree,
        steps: &[solver::tree::LineStep],
    ) -> &'a [solver::tree::Action] {
        use solver::tree::{step_matches_action, KIND_ACTION, KIND_CHANCE};
        let mut cur = 0u32;
        for step in steps {
            while tree.nodes[cur as usize].kind == KIND_CHANCE {
                let n = &tree.nodes[cur as usize];
                cur = (0..52)
                    .map(|c| tree.children[n.children_start as usize + c])
                    .find(|&ch| ch != u32::MAX)
                    .unwrap();
            }
            let n = &tree.nodes[cur as usize];
            assert_eq!(n.kind, KIND_ACTION);
            let s = n.actions_start as usize;
            let acts = &tree.actions[s..s + n.num_children as usize];
            let idx = acts
                .iter()
                .position(|&a| step_matches_action(step, a))
                .unwrap_or_else(|| panic!("step {step:?} not in {acts:?}"));
            cur = tree.children[n.children_start as usize + idx];
        }
        while tree.nodes[cur as usize].kind == KIND_CHANCE {
            let n = &tree.nodes[cur as usize];
            cur = (0..52)
                .map(|c| tree.children[n.children_start as usize + c])
                .find(|&ch| ch != u32::MAX)
                .unwrap();
        }
        let n = &tree.nodes[cur as usize];
        assert_eq!(n.kind, KIND_ACTION);
        let s = n.actions_start as usize;
        &tree.actions[s..s + n.num_children as usize]
    }

    #[tokio::test]
    async fn batch_solve_two_flops_with_edit_lines_and_resume_conflict() {
        let state = Arc::new(AppState::default());
        let app = Router::new()
            .route("/api/batch/start", post(start))
            .route("/api/batch/status", get(status))
            .route("/api/batch/task/save", post(save_task))
            .route("/api/batch/task/delete", post(delete_task))
            .with_state(state);

        let task_name = format!("unit_real_batch_lines_{}", std::process::id());
        let out_dir = std::env::temp_dir().join(&task_name);
        let _ = std::fs::remove_dir_all(&out_dir);

        let xx_xx = serde_json::json!([
            {"kind": "Check"}, {"kind": "Check"},
            {"kind": "Check"}, {"kind": "Check"}
        ]);
        let lines = serde_json::json!([
            {
                "RemoveChecked": {
                    "steps": [
                        {"kind": "Check"}, {"kind": "Check"},
                        {"kind": "Check"}, {"kind": "Check"},
                        {"kind": "Bet", "amount": 30.0}
                    ],
                    "meta": {
                        "root_street": 0,
                        "target_street": 2,
                        "player": 0,
                        "action_kind": "bet",
                        "pot_pct": 30.0,
                        "all_in": false,
                        "is_donk": false
                    }
                }
            },
            {
                "RemoveChecked": {
                    "steps": [
                        {"kind": "Check"}, {"kind": "Check"},
                        {"kind": "Check"}, {"kind": "Check"},
                        {"kind": "Bet", "amount": 100.0}
                    ],
                    "meta": {
                        "root_street": 0,
                        "target_street": 2,
                        "player": 0,
                        "action_kind": "bet",
                        "pot_pct": 100.0,
                        "all_in": false,
                        "is_donk": false
                    }
                }
            }
        ]);
        let sizing = serde_json::json!([
            {"bet": "33 75", "raise": "", "donk": ""},
            {"bet": "50 100", "raise": "", "donk": ""},
            {"bet": "30 50 100", "raise": "", "donk": ""}
        ]);
        let base_req = serde_json::json!({
            "name": task_name,
            "spot": {
                "board": "AsKd7c",
                "range_oop": "AA",
                "range_ip": "KK",
                "starting_pot": 100.0,
                "effective_stack": 300.0,
                "allin_threshold": 85,
                "oop": sizing,
                "ip": sizing,
                "lines": lines
            },
            "flops": ["AsKd7c", "Qs9d4c"],
            "output_dir": out_dir.to_string_lossy().to_string(),
            "save_mode": "compact_gto",
            "target_exploit_pct": 10.0,
            "max_iterations": 2,
            "skip_existing": true
        });
        let _ = xx_xx;

        // 1. Actually run Batch Solve on 2 flops
        let (st, resp) = post_json(app.clone(), "/api/batch/start", base_req.clone()).await;
        assert_eq!(st, StatusCode::OK, "{resp}");
        let mut final_st = serde_json::Value::Null;
        for _ in 0..1200 {
            let (s, v) = get_json(app.clone(), "/api/batch/status").await;
            assert_eq!(s, StatusCode::OK);
            if !v["running"].as_bool().unwrap_or(true) {
                final_st = v;
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(50)).await;
        }
        assert_eq!(final_st["current_phase"], "done", "batch status: {final_st}");
        assert_eq!(final_st["done"], 2);
        assert_eq!(final_st["failed"], 0);

        // 2. Reload BOTH .gto files and verify pruned & untouched nodes
        use solver::tree::{Action, LineStep};
        let target_path = vec![
            LineStep::Check, LineStep::Check,
            LineStep::Check, LineStep::Check,
        ];
        let ip_path = vec![
            LineStep::Check, LineStep::Check,
            LineStep::Check, LineStep::Check,
            LineStep::Check,
        ];
        let other_path = vec![
            LineStep::Bet(33.0), LineStep::Call,
            LineStep::Check, LineStep::Check,
        ];
        for flop in ["AsKd7c", "Qs9d4c"] {
            let file_path = out_dir.join(format!("{flop}.gto"));
            assert!(file_path.exists(), "missing {}", file_path.display());
            let loaded = Solver::load_compact(file_path.to_str().unwrap()).unwrap();
            assert_eq!(loaded.spot.lines.len(), 2, "{flop}: lines lost");
            assert_eq!(
                walk_tree_actions(&loaded.spot.tree, &target_path),
                &[Action::Check, Action::Bet(50.0)],
                "{flop}: target river OOP should only have Check + Bet(50)"
            );
            assert_eq!(
                walk_tree_actions(&loaded.spot.tree, &ip_path),
                &[Action::Check, Action::Bet(30.0), Action::Bet(50.0), Action::Bet(100.0)],
                "{flop}: river IP after check should remain intact"
            );
            assert_eq!(
                walk_tree_actions(&loaded.spot.tree, &other_path).len(),
                4,
                "{flop}: other river line (B33-C-X-X) should keep all 4 actions"
            );
        }

        // Snapshot skipped solve file before legitimate resume
        let pre_resume_f1_bytes = std::fs::read(out_dir.join("AsKd7c.gto")).unwrap();

        // 3. Same config resume succeeds and skips both existing flops
        let (st, resp) = post_json(app.clone(), "/api/batch/start", base_req.clone()).await;
        assert_eq!(st, StatusCode::OK, "{resp}");
        let mut resume_st = serde_json::Value::Null;
        for _ in 0..200 {
            let (s, v) = get_json(app.clone(), "/api/batch/status").await;
            assert_eq!(s, StatusCode::OK);
            if !v["running"].as_bool().unwrap_or(true) {
                resume_st = v;
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(20)).await;
        }
        assert_eq!(resume_st["skipped"], 2, "resume status: {resume_st}");
        // Verify the resume-skipped solve file was not rewritten
        assert_eq!(
            std::fs::read(out_dir.join("AsKd7c.gto")).unwrap(),
            pre_resume_f1_bytes
        );

        // Snapshot files after legitimate resume and before conflict checks
        let task_bytes = std::fs::read(out_dir.join("batch_task.json")).unwrap();
        let weight_bytes = std::fs::read(out_dir.join("weight.txt")).unwrap();
        let f1_bytes = std::fs::read(out_dir.join("AsKd7c.gto")).unwrap();

        // 4. Modified Edit Lines -> 409 Conflict, files untouched
        let mut diff_lines = base_req.clone();
        diff_lines["spot"]["lines"] = serde_json::json!([lines[0].clone()]);
        let (st, err) = post_json(app.clone(), "/api/batch/start", diff_lines.clone()).await;
        assert_eq!(st, StatusCode::CONFLICT, "{err}");
        assert!(err.contains("Edit Lines"), "{err}");
        let (st, err) = post_json(app.clone(), "/api/batch/task/save", diff_lines).await;
        assert_eq!(st, StatusCode::CONFLICT, "{err}");
        assert!(err.contains("Edit Lines"), "{err}");
        assert_eq!(std::fs::read(out_dir.join("batch_task.json")).unwrap(), task_bytes);
        assert_eq!(std::fs::read(out_dir.join("weight.txt")).unwrap(), weight_bytes);
        assert_eq!(std::fs::read(out_dir.join("AsKd7c.gto")).unwrap(), f1_bytes);

        // 5. Modified Starting Pot -> 409 Conflict naming Starting Pot
        let mut diff_pot = base_req.clone();
        diff_pot["spot"]["starting_pot"] = serde_json::json!(120.0);
        diff_pot["spot"]["lines"] = serde_json::json!([]);
        let (st, err) = post_json(app.clone(), "/api/batch/start", diff_pot).await;
        assert_eq!(st, StatusCode::CONFLICT, "{err}");
        assert!(err.contains("Starting Pot"), "{err}");
        assert!(err.contains("Edit Lines"), "{err}");

        // 6. Missing batch_task.json with existing .gto files -> 409 Conflict (unverifiable)
        std::fs::remove_file(out_dir.join("batch_task.json")).unwrap();
        let (st, err) = post_json(app.clone(), "/api/batch/start", base_req).await;
        assert_eq!(st, StatusCode::CONFLICT, "{err}");
        assert!(err.contains("cannot be verified"), "{err}");

        let _ = post_json(
            app.clone(),
            "/api/batch/task/delete",
            serde_json::json!({ "name": task_name }),
        )
        .await;
        let _ = std::fs::remove_dir_all(&out_dir);
    }
}
