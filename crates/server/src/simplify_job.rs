//! Single-sided automatic bet sizing simplification endpoints and shared helpers.
//!
//! Provides:
//! - `POST /api/simplify/preflight`
//! - `POST /api/simplify/start`
//! - `GET  /api/simplify/status`
//! - `POST /api/simplify/stop`
//!
//! And shared GPU/CPU solving, menu formatting, and `SpotRequest` pruning helpers
//! reused by `batch_solve.rs`.

use std::{
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, Mutex,
    },
    time::Instant,
};

use axum::{extract::State, http::StatusCode, Json};
use serde::{Deserialize, Serialize};
use solver::{
    cfr::{Algorithm, Solver},
    game::{Spot, SpotConfig},
    gpu_plan::{analyze_hu_gpu_memory, query_gpu_device_snapshot, GpuAnalysisInput, GpuMemoryAnalysis},
    simplify::{
        active_bet_streets, audit_pruned_tree, build_menu_masks, build_pruned_spot,
        default_keep, derive_effective_config, enumerate_menus, extract_candidate_bets,
        format_pct_short, pick_top_k_indices, pick_winner_index, preflight_simplify,
        CandidateMenu, PrecisionSchedule, PreflightReport, SimplifyConfig, SimplifyTarget,
    },
    tree::{BetSize, LineOp},
};

#[cfg(feature = "gpu")]
use crate::gpu_enabled;
use crate::{
    bad_request, clean_positions, install_session, lock_unpoisoned, mem_cap_mb,
    node_budget, old_arena_credit_mb, storage_from_env, tree_info, ApiError, AppState,
    HistoryPoint, Session, SizesRequest, SpotRequest, StatusInfo, TreeInfo,
};

/// Wire format for simplification settings in `/api/simplify/*` and `/api/batch/*`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SimplifyRequest {
    pub target: SimplifyTarget,
    #[serde(default = "default_keep")]
    pub keep: [usize; 3],
    #[serde(default)]
    pub allow_temp_add_allin: bool,
    #[serde(default)]
    pub allow_temp_no_donk: bool,
}

impl SimplifyRequest {
    pub fn to_config(&self) -> SimplifyConfig {
        SimplifyConfig {
            target: self.target,
            keep: self.keep,
            allow_temp_add_allin: self.allow_temp_add_allin,
            allow_temp_no_donk: self.allow_temp_no_donk,
        }
    }
}

/// Phase timing breakdown (wall-clock seconds).
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct SimplifyTiming {
    pub full_secs: f64,
    pub rbr_secs: f64,
    pub compare_secs: f64,
    pub refine_secs: f64,
    pub transfer_secs: f64,
    pub save_secs: f64,
    pub total_secs: f64,
}

/// Concise summary of the selected menu for UI display and batch manifests.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SimplifyMenuSummary {
    pub target: SimplifyTarget,
    pub position: String,
    pub menu_id: String,
    pub display: String,
    pub original_sizes: [Vec<f64>; 3],
    pub selected_sizes: [Vec<f64>; 3],
    pub allin_kept: bool,
    pub direct_compare: bool,
}

impl SimplifyMenuSummary {
    pub fn build(
        target: SimplifyTarget,
        positions: Option<&[String; 2]>,
        original_cfg: &SpotConfig,
        menu: &CandidateMenu,
        allin_kept: bool,
        direct_compare: bool,
    ) -> Self {
        let pos = positions
            .map(|p| p[target.index()].clone())
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| target.label().to_string());
        Self {
            target,
            position: pos,
            menu_id: menu.id.clone(),
            display: menu.display.clone(),
            original_sizes: extract_candidate_bets(original_cfg, target),
            selected_sizes: menu.street_sizes_pct(),
            allin_kept,
            direct_compare,
        }
    }
}

/// Live state held on `AppState` for the active single-spot simplification job.
pub struct SimplifyState {
    status: Arc<Mutex<SimplifyStatus>>,
    started_at: Arc<Mutex<Option<Instant>>>,
    stop: Arc<AtomicBool>,
}

impl Default for SimplifyState {
    fn default() -> Self {
        Self {
            status: Arc::new(Mutex::new(SimplifyStatus {
                stage: "idle".to_string(),
                ..Default::default()
            })),
            started_at: Arc::new(Mutex::new(None)),
            stop: Arc::new(AtomicBool::new(false)),
        }
    }
}

impl SimplifyState {
    pub fn running(&self) -> bool {
        lock_unpoisoned(&self.status).running
    }
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct SimplifyCandidateScore {
    pub menu_id: String,
    pub display: String,
    pub rbr_ev: Option<f64>,
    pub compare_ev: Option<f64>,
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct SimplifyStatus {
    pub running: bool,
    pub stopping: bool,
    /// "idle" | "building" | "full" | "scoring" | "comparing" | "refining" | "done" | "stopped" | "error"
    pub stage: String,
    pub target: Option<SimplifyTarget>,
    pub position: String,
    pub board: String,
    pub board_done: usize,
    pub board_total: usize,
    pub candidate_index: usize,
    pub candidate_total: usize,
    pub current_iter: u32,
    pub current_exploit_pct: f64,
    pub engine: String,
    pub gpu_note: String,
    pub elapsed_secs: f64,
    pub eta_secs: Option<f64>,
    pub final_exploit_pct: Option<f64>,
    pub selected: Option<SimplifyMenuSummary>,
    pub shortlisted: Vec<SimplifyCandidateScore>,
    pub timing: SimplifyTiming,
    pub error: String,
    pub note: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SimplifyPreflightRequest {
    pub spot: SpotRequest,
    pub simplify: SimplifyRequest,
    #[serde(default)]
    pub target_exploit_pct: Option<f64>,
}

#[derive(Serialize)]
pub struct SimplifyPreflightResponse {
    pub report: PreflightReport,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub gpu_analysis: Option<GpuMemoryAnalysis>,
    pub positions: [String; 2],
    pub tree_nodes: Option<usize>,
    pub arena_mb: Option<f64>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SimplifyStartRequest {
    pub spot: SpotRequest,
    pub simplify: SimplifyRequest,
    #[serde(default)]
    pub target_exploit_pct: Option<f64>,
    #[serde(default)]
    pub max_iterations: Option<u32>,
    #[serde(default)]
    pub max_seconds: Option<f64>,
}

pub(crate) fn format_bet_sizes_field(bets: &[BetSize]) -> String {
    bets.iter()
        .map(|b| match b {
            BetSize::PotPct(p) => format_pct_short(*p),
            BetSize::PrevMult(m) => format!("{}x", format_pct_short(*m)),
            BetSize::AllIn => "a".to_string(),
        })
        .collect::<Vec<_>>()
        .join(" ")
}

/// Build a `SpotRequest` reflecting the physically pruned config and projected lines.
/// Never modifies the caller's original `SpotRequest`.
pub(crate) fn spot_request_from_pruned(
    original_req: &SpotRequest,
    pruned_cfg: &SpotConfig,
    projected_lines: &[LineOp],
    target: SimplifyTarget,
) -> SpotRequest {
    let mut out = original_req.clone();
    out.board = pruned_cfg.board.clone();
    out.add_allin = pruned_cfg.tree.add_allin;
    out.lines = projected_lines.to_vec();
    let rs = pruned_cfg
        .board
        .len()
        .saturating_div(2)
        .saturating_sub(3)
        .min(2);
    for s in rs..3 {
        out.oop[s].donk = String::new();
    }
    let target_req: &mut Vec<SizesRequest> = match target {
        SimplifyTarget::Oop => &mut out.oop,
        SimplifyTarget::Ip => &mut out.ip,
    };
    let target_tree = match target {
        SimplifyTarget::Oop => &pruned_cfg.tree.oop,
        SimplifyTarget::Ip => &pruned_cfg.tree.ip,
    };
    for s in rs..3 {
        if let Some(slot) = target_req.get_mut(s) {
            slot.bet = format_bet_sizes_field(&target_tree[s].bet);
        }
    }
    out
}

/// Result of one solve phase used by single-spot and batch simplification.
pub(crate) struct SimplifySolveOutcome {
    pub iterations: u32,
    pub exploit_pct: f64,
    pub engine: &'static str,
    pub gpu_note: String,
    pub stopped: bool,
    pub timed_out: bool,
    pub transfer_secs: f64,
}

/// Solve `solver` until `target_pct`, `max_iterations`, `max_seconds`, or `stop`.
///
/// Uses `GpuSolver::new_auto` when GPU is enabled and available, falling back
/// cleanly to CPU if oversized or unavailable. Explicitly drops `GpuSolver`
/// before returning so VRAM holds at most one solve at a time.
#[allow(clippy::too_many_arguments)]
pub(crate) fn solve_for_simplify(
    solver: &mut Solver,
    max_iterations: u32,
    target_pct: f64,
    max_seconds: Option<f64>,
    stop: &AtomicBool,
    #[cfg_attr(not(feature = "gpu"), allow(unused_variables))]
    need_regrets: bool,
    on_engine: &dyn Fn(&'static str, &str),
    seen: &dyn Fn(u32, f64),
) -> SimplifySolveOutcome {
    let pot = solver.spot.tree.config.starting_pot;
    let base = solver.iteration;

    // Check if current state already meets target (skip re-running if already better).
    if base > 0 {
        let cur_pct = solver.exploitability() / pot * 100.0;
        if cur_pct.is_finite() && cur_pct <= target_pct {
            seen(base, cur_pct);
            return SimplifySolveOutcome {
                iterations: base,
                exploit_pct: cur_pct,
                engine: "cached",
                gpu_note: String::new(),
                stopped: false,
                timed_out: false,
                transfer_secs: 0.0,
            };
        }
    }

    #[cfg(feature = "gpu")]
    let mut gpu_note = String::new();
    #[cfg(not(feature = "gpu"))]
    let gpu_note = "GPU feature not compiled".to_string();

    #[cfg(feature = "gpu")]
    if gpu_enabled() && solver.algo != Algorithm::PcfrPlus {
        let cap_mb = crate::gpu_budget().0;
        match solver::gpu::GpuSolver::new_auto(solver, cap_mb * 1_000_000) {
            Ok(mut gpu) => {
                let groups_note = if !gpu.groups().is_empty() {
                    format!("{} groups", gpu.groups().len())
                } else if gpu.terminal_scratch() {
                    "terminal scratch".to_string()
                } else {
                    "full resident".to_string()
                };
                on_engine("gpu", &groups_note);
                let t0 = Instant::now();
                let mut last_pct = f64::NAN;
                let mut failed_err: Option<String> = None;
                let mut stopped = false;
                let mut timed_out = false;
                loop {
                    if stop.load(Ordering::Relaxed) {
                        stopped = true;
                        break;
                    }
                    if let Err(err) = gpu.iterate() {
                        failed_err = Some(err);
                        break;
                    }
                    let it = gpu.iteration - base;
                    let is_timeout = max_seconds
                        .is_some_and(|lim| lim.is_finite() && lim > 0.0 && t0.elapsed().as_secs_f64() >= lim);
                    if it % 20 == 0 || it >= max_iterations || is_timeout {
                        match gpu.exploitability(solver) {
                            Ok(e) => {
                                let pct = e / pot * 100.0;
                                last_pct = pct;
                                seen(gpu.iteration, pct);
                                if pct <= target_pct || it >= max_iterations {
                                    break;
                                }
                                if is_timeout {
                                    timed_out = true;
                                    break;
                                }
                            }
                            Err(err) => {
                                failed_err = Some(err);
                                break;
                            }
                        }
                    }
                }
                if let Some(err) = failed_err {
                    gpu_note = format!("GPU failed, fell back to CPU: {err}");
                    drop(gpu);
                } else {
                    let tx0 = Instant::now();
                    let sync_res = if need_regrets || stopped || timed_out {
                        gpu.sync_to_cpu(solver)
                    } else {
                        gpu.sync_strategy(solver)
                    };
                    let transfer_secs = tx0.elapsed().as_secs_f64();
                    let final_iter = gpu.iteration;
                    drop(gpu);
                    if let Err(err) = sync_res {
                        return SimplifySolveOutcome {
                            iterations: final_iter,
                            exploit_pct: last_pct,
                            engine: "gpu",
                            gpu_note: format!("GPU sync error: {err}"),
                            stopped: true,
                            timed_out: false,
                            transfer_secs,
                        };
                    }
                    return SimplifySolveOutcome {
                        iterations: final_iter,
                        exploit_pct: last_pct,
                        engine: "gpu",
                        gpu_note: groups_note,
                        stopped,
                        timed_out,
                        transfer_secs,
                    };
                }
            }
            Err(err) => {
                gpu_note = format!("CPU fallback ({err})");
            }
        }
    } else if !gpu_enabled() {
        gpu_note = "GPU disabled (SOLVER_GPU=0)".to_string();
    }

    on_engine("cpu", &gpu_note);
    let t0 = Instant::now();
    let mut last_pct = f64::NAN;
    let mut stopped = false;
    let mut timed_out = false;
    loop {
        if stop.load(Ordering::Relaxed) {
            stopped = true;
            break;
        }
        solver.iterate();
        let it = solver.iteration - base;
        let is_timeout = max_seconds
            .is_some_and(|lim| lim.is_finite() && lim > 0.0 && t0.elapsed().as_secs_f64() >= lim);
        if it % 20 == 0 || it >= max_iterations || is_timeout {
            let pct = solver.exploitability() / pot * 100.0;
            last_pct = pct;
            seen(solver.iteration, pct);
            if pct <= target_pct || it >= max_iterations {
                break;
            }
            if is_timeout {
                timed_out = true;
                break;
            }
        }
    }
    SimplifySolveOutcome {
        iterations: solver.iteration,
        exploit_pct: last_pct,
        engine: "cpu",
        gpu_note,
        stopped,
        timed_out,
        transfer_secs: 0.0,
    }
}

fn check_no_active_jobs(state: &AppState) -> Result<(), ApiError> {
    if state.simplify.running() {
        return Err((
            StatusCode::CONFLICT,
            "a simplification solve is already running".into(),
        ));
    }
    if state.batch.running() {
        return Err((
            StatusCode::CONFLICT,
            "a batch solve is currently running; wait for it to finish or stop it".into(),
        ));
    }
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
            "a postflop solve is currently running; stop it first".into(),
        ));
    }
    Ok(())
}

/// POST `/api/simplify/preflight`
///
/// Validates the spot and simplification config, previews candidate menus,
/// checks Edit Lines compatibility, and returns Full-tree GPU Memory Analysis
/// without modifying the active session or starting a solve.
pub async fn preflight(
    State(state): State<Arc<AppState>>,
    Json(req): Json<SimplifyPreflightRequest>,
) -> Result<Json<SimplifyPreflightResponse>, ApiError> {
    let mut spot_req = req.spot;
    spot_req.positions = clean_positions(spot_req.positions.take());
    let positions = spot_req
        .positions
        .clone()
        .unwrap_or_else(|| ["OOP".to_string(), "IP".to_string()]);
    let original_cfg = spot_req.to_spot_config().map_err(bad_request)?;
    let s_cfg = req.simplify.to_config();
    let lines = spot_req.lines.clone();
    let user_pct = req.target_exploit_pct.unwrap_or(0.5);

    let storage = storage_from_env();
    let cap_mb = mem_cap_mb() + old_arena_credit_mb(&state) + crate::multiway_api::arena_credit_mb();
    let node_cap = node_budget(cap_mb, &original_cfg, storage);

    let resp = tokio::task::spawn_blocking(move || {
        let board_len = solver::cards::parse_cards(&original_cfg.board)
            .map(|b| b.len())
            .unwrap_or(3);
        let root_street = board_len.saturating_sub(3).min(2) as u8;
        let eff_cfg = derive_effective_config(&original_cfg, &s_cfg, root_street);

        let full_spot = if lines.is_empty() {
            Spot::new_with_limit(eff_cfg, Some(node_cap)).ok()
        } else {
            Spot::new_with_lines(eff_cfg, &lines, Some(node_cap)).ok()
        };

        let report = preflight_simplify(
            &original_cfg,
            &lines,
            &s_cfg,
            Algorithm::Dcfr,
            false,
            false,
            false,
            user_pct,
            full_spot.as_ref(),
        );

        let (gpu_analysis, tree_nodes, arena_mb) = if let Some(ref spot) = full_spot {
            let input = GpuAnalysisInput::for_spot(storage, Algorithm::Dcfr, true);
            let gpu_snap = query_gpu_device_snapshot(None);
            let analysis = analyze_hu_gpu_memory(spot, &input, gpu_snap);
            let arena = spot.arena_bytes_for(storage) as f64 / 1e6;
            (Some(analysis), Some(spot.tree.nodes.len()), Some(arena))
        } else {
            (None, None, None)
        };

        SimplifyPreflightResponse {
            report,
            gpu_analysis,
            positions,
            tree_nodes,
            arena_mb,
        }
    })
    .await
    .map_err(|e| bad_request(e.to_string()))?;

    Ok(Json(resp))
}

/// POST `/api/simplify/start`
pub async fn start(
    State(state): State<Arc<AppState>>,
    Json(req): Json<SimplifyStartRequest>,
) -> Result<Json<serde_json::Value>, ApiError> {
    check_no_active_jobs(&state)?;
    let mut spot_req = req.spot;
    spot_req.positions = clean_positions(spot_req.positions.take());
    let original_cfg = spot_req.to_spot_config().map_err(bad_request)?;
    let s_cfg = req.simplify.to_config();
    let lines = spot_req.lines.clone();
    let board = original_cfg.board.clone();
    let root_street = solver::cards::parse_cards(&board)
        .map_err(bad_request)?
        .len()
        .saturating_sub(3)
        .min(2) as u8;
    let user_final_pct = req
        .target_exploit_pct
        .unwrap_or_else(|| PrecisionSchedule::default_final_pct(root_street));
    if !user_final_pct.is_finite() || user_final_pct <= 0.0 {
        return Err(bad_request("target_exploit_pct must be positive"));
    }

    // Preliminary validation before spawning worker.
    let pre = preflight_simplify(
        &original_cfg,
        &lines,
        &s_cfg,
        Algorithm::Dcfr,
        false,
        false,
        false,
        user_final_pct,
        None,
    );
    if !pre.ok {
        let msg = pre
            .issues
            .iter()
            .map(|i| i.message.clone())
            .collect::<Vec<_>>()
            .join(" | ");
        return Err(bad_request(msg));
    }

    let pos_label = spot_req
        .positions
        .as_ref()
        .map(|p| p[s_cfg.target.index()].clone())
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| s_cfg.target.label().to_string());

    {
        let mut st = lock_unpoisoned(&state.simplify.status);
        if st.running {
            return Err((StatusCode::CONFLICT, "already running".into()));
        }
        state.simplify.stop.store(false, Ordering::Relaxed);
        *lock_unpoisoned(&state.simplify.started_at) = Some(Instant::now());
        *st = SimplifyStatus {
            running: true,
            stopping: false,
            stage: "building".to_string(),
            target: Some(s_cfg.target),
            position: pos_label.clone(),
            board: board.clone(),
            board_done: 0,
            board_total: 1,
            candidate_index: 0,
            candidate_total: pre.candidate_count,
            ..Default::default()
        };
    }

    let target_resp = s_cfg.target;
    let max_iters = req.max_iterations.unwrap_or(2000).max(1);
    let max_seconds = req.max_seconds;
    let app_state = state.clone();
    std::thread::spawn(move || {
        run_single_simplify_worker(
            app_state,
            spot_req,
            original_cfg,
            lines,
            s_cfg,
            user_final_pct,
            max_iters,
            max_seconds,
        );
    });

    Ok(Json(serde_json::json!({
        "ok": true,
        "target": target_resp,
        "position": pos_label,
        "board": board,
        "candidate_count": pre.candidate_count,
    })))
}

/// GET `/api/simplify/status`
pub async fn status(State(state): State<Arc<AppState>>) -> Json<SimplifyStatus> {
    let mut st = lock_unpoisoned(&state.simplify.status).clone();
    if st.running {
        if let Some(t0) = *lock_unpoisoned(&state.simplify.started_at) {
            st.elapsed_secs = t0.elapsed().as_secs_f64();
        }
        st.stopping = state.simplify.stop.load(Ordering::Relaxed);
    }
    Json(st)
}

/// POST `/api/simplify/stop`
pub async fn stop(State(state): State<Arc<AppState>>) -> Json<serde_json::Value> {
    state.simplify.stop.store(true, Ordering::Relaxed);
    let mut st = lock_unpoisoned(&state.simplify.status);
    if st.running {
        st.stopping = true;
    }
    Json(serde_json::json!({ "ok": true }))
}

struct SingleRunningGuard {
    status: Arc<Mutex<SimplifyStatus>>,
    started_at: Arc<Mutex<Option<Instant>>>,
}

impl Drop for SingleRunningGuard {
    fn drop(&mut self) {
        let mut st = lock_unpoisoned(&self.status);
        if st.running {
            st.running = false;
            st.stopping = false;
            if let Some(t0) = *lock_unpoisoned(&self.started_at) {
                st.elapsed_secs = t0.elapsed().as_secs_f64();
            }
            if !matches!(st.stage.as_str(), "done" | "stopped" | "error") {
                st.stage = "error".to_string();
                if st.error.is_empty() {
                    st.error = "simplification worker terminated unexpectedly".to_string();
                }
            }
        }
    }
}

fn fail_single(status: &Arc<Mutex<SimplifyStatus>>, err: String) {
    let mut st = lock_unpoisoned(status);
    st.running = false;
    st.stopping = false;
    st.stage = "error".to_string();
    st.error = err;
}

#[allow(clippy::too_many_arguments)]
fn run_single_simplify_worker(
    state: Arc<AppState>,
    original_req: SpotRequest,
    original_cfg: SpotConfig,
    lines: Vec<LineOp>,
    s_cfg: SimplifyConfig,
    user_final_pct: f64,
    max_iters: u32,
    max_seconds: Option<f64>,
) {
    let status = state.simplify.status.clone();
    let started_at = state.simplify.started_at.clone();
    let stop = state.simplify.stop.clone();
    let _guard = SingleRunningGuard {
        status: status.clone(),
        started_at: started_at.clone(),
    };

    let t_total = Instant::now();
    let mut timing = SimplifyTiming::default();
    let storage = storage_from_env();
    let cap_mb = mem_cap_mb();
    let positions = original_req.positions.clone();
    let target = s_cfg.target;
    let target_idx = target.index();

    let root_street = match solver::cards::parse_cards(&original_cfg.board) {
        Ok(b) => b.len().saturating_sub(3).min(2) as u8,
        Err(e) => {
            fail_single(&status, e);
            return;
        }
    };
    let eff_cfg = derive_effective_config(&original_cfg, &s_cfg, root_street);
    let schedule = PrecisionSchedule::for_root_street(root_street, user_final_pct);

    // Build Full spot once (needed for active-street check, semantic masks, and tree audit).
    let node_cap = node_budget(cap_mb, &eff_cfg, storage);
    let full_spot = match if lines.is_empty() {
        Spot::new_with_limit(eff_cfg.clone(), Some(node_cap))
    } else {
        Spot::new_with_lines(eff_cfg.clone(), &lines, Some(node_cap))
    } {
        Ok(s) => Arc::new(s),
        Err(e) => {
            fail_single(&status, format!("failed to build full tree: {e}"));
            return;
        }
    };

    let pre = preflight_simplify(
        &original_cfg,
        &lines,
        &s_cfg,
        Algorithm::Dcfr,
        false,
        false,
        false,
        user_final_pct,
        Some(&full_spot),
    );
    if !pre.ok {
        let msg = pre
            .issues
            .iter()
            .map(|i| i.message.clone())
            .collect::<Vec<_>>()
            .join(" | ");
        fail_single(&status, msg);
        return;
    }

    let active = active_bet_streets(&full_spot, target);
    let (menus, _) = enumerate_menus(&original_cfg, &s_cfg, root_street, active);
    if menus.is_empty() {
        fail_single(&status, "no legal candidate menus found".to_string());
        return;
    }

    {
        let mut st = lock_unpoisoned(&status);
        st.candidate_total = menus.len();
    }

    // Track winning solver in memory (no temp disk needed for single-spot).
    let mut final_solver: Option<(Solver, CandidateMenu, Vec<LineOp>, f64, String, String)> = None;
    let mut shortlisted: Vec<SimplifyCandidateScore> = Vec::new();
    let mut full_masks_by_menu: Vec<Vec<u64>> = Vec::with_capacity(menus.len());
    for m in &menus {
        match build_menu_masks(&full_spot, target, m) {
            Ok(mask) => full_masks_by_menu.push(mask),
            Err(e) => {
                fail_single(&status, e);
                return;
            }
        }
    }

    let chosen_indices: Vec<usize> = if menus.len() == 1 {
        // Single legal menu shortcut: skip Full screening and RBR completely!
        vec![0]
    } else if schedule.direct_compare {
        // River direct comparison: compare all menus directly to user target.
        (0..menus.len()).collect()
    } else {
        // Stage 1: Solve Full once to screening target, sync strategy only, run CPU RBR.
        let full_target = schedule.full_pct.unwrap_or(1.5).max(user_final_pct);
        {
            let mut st = lock_unpoisoned(&status);
            st.stage = "full".to_string();
            st.current_iter = 0;
            st.current_exploit_pct = 0.0;
        }
        let mut full_solver = Solver::with_storage(full_spot.clone(), storage);
        let t_full = Instant::now();
        let status_eng = status.clone();
        let status_seen = status.clone();
        let out = solve_for_simplify(
            &mut full_solver,
            max_iters,
            full_target,
            max_seconds,
            &stop,
            false, // only strategy needed for RBR!
            &move |eng, note| {
                let mut st = lock_unpoisoned(&status_eng);
                st.engine = eng.to_string();
                st.gpu_note = note.to_string();
            },
            &move |it, pct| {
                let mut st = lock_unpoisoned(&status_seen);
                st.current_iter = it;
                st.current_exploit_pct = pct;
            },
        );
        timing.full_secs += t_full.elapsed().as_secs_f64();
        timing.transfer_secs += out.transfer_secs;
        if out.stopped {
            let mut st = lock_unpoisoned(&status);
            st.stage = "stopped".to_string();
            st.timing = timing;
            return;
        }
        if out.timed_out {
            fail_single(
                &status,
                format!(
                    "Full screening timed out at {:.2}% pot (it {})",
                    out.exploit_pct, out.iterations
                ),
            );
            return;
        }

        // Stage 2: CPU RBR across all candidate menus.
        {
            let mut st = lock_unpoisoned(&status);
            st.stage = "scoring".to_string();
            st.candidate_index = 0;
            st.candidate_total = menus.len();
            st.timing = timing.clone();
        }
        let t_rbr = Instant::now();
        let mut rbr_scores = Vec::with_capacity(menus.len());
        for (idx, masks) in full_masks_by_menu.iter().enumerate() {
            if stop.load(Ordering::Relaxed) {
                let mut st = lock_unpoisoned(&status);
                st.stage = "stopped".to_string();
                timing.rbr_secs += t_rbr.elapsed().as_secs_f64();
                st.timing = timing;
                return;
            }
            let ev = full_solver.rbr_ev(target_idx, masks);
            rbr_scores.push(ev);
            let mut st = lock_unpoisoned(&status);
            st.candidate_index = idx + 1;
            let elapsed_rbr = t_rbr.elapsed().as_secs_f64();
            st.eta_secs = if idx + 1 < menus.len() {
                Some(elapsed_rbr / (idx + 1) as f64 * (menus.len() - idx - 1) as f64)
            } else {
                None
            };
        }
        timing.rbr_secs += t_rbr.elapsed().as_secs_f64();
        drop(full_solver);

        let top = pick_top_k_indices(&rbr_scores, &menus, 2);
        for &ti in &top {
            shortlisted.push(SimplifyCandidateScore {
                menu_id: menus[ti].id.clone(),
                display: menus[ti].display.clone(),
                rbr_ev: Some(rbr_scores[ti]),
                compare_ev: None,
            });
        }
        {
            let mut st = lock_unpoisoned(&status);
            st.shortlisted = shortlisted.clone();
            st.timing = timing.clone();
        }
        top
    };

    // Stage 3: Candidate comparison (keep in memory for single-spot, only 1 winner continues).
    if chosen_indices.len() == 1 {
        let mi = chosen_indices[0];
        let menu = menus[mi].clone();
        let (pruned_spot, projected_lines) =
            match build_pruned_spot(&eff_cfg, target, &menu, &lines, Some(node_cap)) {
                Ok(x) => x,
                Err(e) => {
                    fail_single(&status, e);
                    return;
                }
            };
        if let Err(e) = audit_pruned_tree(&full_spot, &pruned_spot, target, &full_masks_by_menu[mi]) {
            fail_single(&status, e);
            return;
        }
        let mut solver = Solver::with_storage(Arc::new(pruned_spot), storage);
        solver.positions = positions.clone();
        final_solver = Some((solver, menu, projected_lines, f64::NAN, String::new(), String::new()));
    } else {
        let cmp_target = schedule.compare_pct.min(schedule.final_pct.max(schedule.compare_pct));
        let mut cmp_evs = Vec::with_capacity(chosen_indices.len());
        let mut cmp_menus = Vec::with_capacity(chosen_indices.len());
        let mut best: Option<(f64, usize, Solver, CandidateMenu, Vec<LineOp>, f64, String, String)> = None;
        let t_cmp = Instant::now();

        for (ci, &mi) in chosen_indices.iter().enumerate() {
            if stop.load(Ordering::Relaxed) {
                let mut st = lock_unpoisoned(&status);
                st.stage = "stopped".to_string();
                timing.compare_secs += t_cmp.elapsed().as_secs_f64();
                st.timing = timing;
                return;
            }
            let menu = menus[mi].clone();
            {
                let mut st = lock_unpoisoned(&status);
                st.stage = "comparing".to_string();
                st.candidate_index = ci + 1;
                st.candidate_total = chosen_indices.len();
                st.current_iter = 0;
                st.current_exploit_pct = 0.0;
                st.eta_secs = None;
            }
            let (pruned_spot, projected_lines) =
                match build_pruned_spot(&eff_cfg, target, &menu, &lines, Some(node_cap)) {
                    Ok(x) => x,
                    Err(e) => {
                        fail_single(&status, e);
                        return;
                    }
                };
            if let Err(e) = audit_pruned_tree(&full_spot, &pruned_spot, target, &full_masks_by_menu[mi]) {
                fail_single(&status, e);
                return;
            }
            let mut cand_solver = Solver::with_storage(Arc::new(pruned_spot), storage);
            cand_solver.positions = positions.clone();
            let status_eng = status.clone();
            let status_seen = status.clone();
            let out = solve_for_simplify(
                &mut cand_solver,
                max_iters,
                cmp_target,
                max_seconds,
                &stop,
                true, // winner may resume from this exact state!
                &move |eng, note| {
                    let mut st = lock_unpoisoned(&status_eng);
                    st.engine = eng.to_string();
                    st.gpu_note = note.to_string();
                },
                &move |it, pct| {
                    let mut st = lock_unpoisoned(&status_seen);
                    st.current_iter = it;
                    st.current_exploit_pct = pct;
                },
            );
            timing.transfer_secs += out.transfer_secs;
            if out.stopped {
                let mut st = lock_unpoisoned(&status);
                st.stage = "stopped".to_string();
                timing.compare_secs += t_cmp.elapsed().as_secs_f64();
                st.timing = timing;
                return;
            }
            if out.timed_out {
                fail_single(
                    &status,
                    format!(
                        "candidate {} timed out at {:.2}% pot (it {})",
                        menu.display, out.exploit_pct, out.iterations
                    ),
                );
                return;
            }
            let ev = cand_solver.avg_root_ev(target_idx);
            cmp_evs.push(ev);
            cmp_menus.push(menu.clone());
            if let Some(s) = shortlisted.iter_mut().find(|s| s.menu_id == menu.id) {
                s.compare_ev = Some(ev);
            } else {
                shortlisted.push(SimplifyCandidateScore {
                    menu_id: menu.id.clone(),
                    display: menu.display.clone(),
                    rbr_ev: None,
                    compare_ev: Some(ev),
                });
            }

            let replace = match &best {
                None => true,
                Some((best_ev, best_ci, ..)) => {
                    let ord = ev.total_cmp(best_ev);
                    ord == std::cmp::Ordering::Greater
                        || (ord == std::cmp::Ordering::Equal
                            && (&menu.sort_key, &menu.id)
                                < (&cmp_menus[*best_ci].sort_key, &cmp_menus[*best_ci].id))
                }
            };
            if replace {
                best = Some((
                    ev,
                    ci,
                    cand_solver,
                    menu,
                    projected_lines,
                    out.exploit_pct,
                    out.engine.to_string(),
                    out.gpu_note,
                ));
            } else {
                drop(cand_solver);
            }
            {
                let mut st = lock_unpoisoned(&status);
                st.shortlisted = shortlisted.clone();
                let elapsed_cmp = t_cmp.elapsed().as_secs_f64();
                st.eta_secs = if ci + 1 < chosen_indices.len() {
                    Some(elapsed_cmp / (ci + 1) as f64 * (chosen_indices.len() - ci - 1) as f64)
                } else {
                    None
                };
            }
        }
        timing.compare_secs += t_cmp.elapsed().as_secs_f64();
        let _ = pick_winner_index(&cmp_evs, &cmp_menus);
        if let Some((_, _, s, m, pl, pct, eng, note)) = best {
            final_solver = Some((s, m, pl, pct, eng, note));
        }
    }

    drop(full_spot);

    let Some((mut winner_solver, winner_menu, projected_lines, mut last_pct, mut last_eng, mut last_note)) =
        final_solver
    else {
        fail_single(&status, "no winning candidate produced".to_string());
        return;
    };

    // Stage 4: Resume winner to user's final target accuracy (if not already met).
    {
        let mut st = lock_unpoisoned(&status);
        st.stage = "refining".to_string();
        st.eta_secs = None;
        st.current_iter = winner_solver.iteration;
        if last_pct.is_finite() {
            st.current_exploit_pct = last_pct;
        }
        st.timing = timing.clone();
    }
    let t_ref = Instant::now();
    let status_eng = status.clone();
    let status_seen = status.clone();
    let out = solve_for_simplify(
        &mut winner_solver,
        max_iters,
        user_final_pct,
        max_seconds,
        &stop,
        true,
        &move |eng, note| {
            let mut st = lock_unpoisoned(&status_eng);
            st.engine = eng.to_string();
            st.gpu_note = note.to_string();
        },
        &move |it, pct| {
            let mut st = lock_unpoisoned(&status_seen);
            st.current_iter = it;
            st.current_exploit_pct = pct;
        },
    );
    timing.refine_secs += t_ref.elapsed().as_secs_f64();
    timing.transfer_secs += out.transfer_secs;
    if out.engine != "cached" {
        last_eng = out.engine.to_string();
        last_note = out.gpu_note;
    }
    if out.exploit_pct.is_finite() {
        last_pct = out.exploit_pct;
    }
    if out.stopped {
        let mut st = lock_unpoisoned(&status);
        st.stage = "stopped".to_string();
        st.final_exploit_pct = last_pct.is_finite().then_some(last_pct);
        st.timing = timing;
        return;
    }
    if out.timed_out {
        fail_single(
            &status,
            format!(
                "winner {} timed out at {:.2}% pot (it {})",
                winner_menu.display, last_pct, out.iterations
            ),
        );
        return;
    }

    // Build final TreeInfo and pruned SpotRequest, then atomically install session!
    let arena_mb = winner_solver.arena_bytes() as f64 / 1e6;
    let input = GpuAnalysisInput::from_solver(&winner_solver);
    let info: TreeInfo = tree_info(&winner_solver.spot, arena_mb, &input);
    let pruned_req =
        spot_request_from_pruned(&original_req, &winner_solver.spot.config, &projected_lines, target);
    let pot = winner_solver.spot.tree.config.starting_pot;
    let exploit_chips = last_pct * pot / 100.0;
    let final_iter = winner_solver.iteration;
    let used_gpu = last_eng == "gpu";

    let summary = SimplifyMenuSummary::build(
        target,
        positions.as_ref(),
        &original_cfg,
        &winner_menu,
        eff_cfg.tree.add_allin,
        schedule.direct_compare,
    );

    timing.total_secs = t_total.elapsed().as_secs_f64();

    let session = Session {
        solver: Arc::new(Mutex::new(winner_solver)),
        stop: Arc::new(AtomicBool::new(false)),
        worker: None,
        lock_gen: Arc::new(std::sync::atomic::AtomicU64::new(0)),
    };
    let app_status = StatusInfo {
        state: "done".to_string(),
        gpu: used_gpu,
        gpu_note: last_note.clone(),
        iteration: final_iter,
        exploit_chips,
        exploit_pct: last_pct,
        elapsed_secs: timing.total_secs,
        history: vec![HistoryPoint {
            iteration: final_iter,
            exploit_pct: last_pct,
        }],
        tree: Some(info),
        spot_request: Some(pruned_req),
        ..Default::default()
    };
    install_session(&state, session, app_status);

    let mut st = lock_unpoisoned(&status);
    st.running = false;
    st.stopping = false;
    st.stage = "done".to_string();
    st.board_done = 1;
    st.elapsed_secs = timing.total_secs;
    st.final_exploit_pct = Some(last_pct);
    st.engine = last_eng;
    st.gpu_note = last_note;
    st.selected = Some(summary);
    st.shortlisted = shortlisted;
    st.timing = timing;
}
