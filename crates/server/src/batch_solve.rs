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
    bad_request, clean_positions, lock_unpoisoned, mem_cap_mb, node_budget, report_solve_watch,
    sanitize_name, save_dispatch::{save_with_progress, DispatchSaveMode},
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
    #[serde(default = "default_max_iters")]
    pub max_iterations: u32,
    #[serde(default = "default_true")]
    pub skip_existing: bool,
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

/// Normalize a single flop token (strips optional `:weight` suffix and validates 3 distinct cards).
pub fn normalize_flop(raw: &str) -> Result<String, String> {
    let base = raw.split(':').next().unwrap_or("").trim();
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
    Ok(out)
}

fn resolve_flops(req: &BatchStartRequest) -> Result<Vec<String>, String> {
    if let Some(list) = &req.flops {
        if list.is_empty() {
            return Err("flop list is empty".to_string());
        }
        let mut out = Vec::with_capacity(list.len());
        let mut seen = std::collections::HashSet::new();
        for raw in list {
            let norm = normalize_flop(raw)?;
            if seen.insert(norm.clone()) {
                out.push(norm);
            }
        }
        return Ok(out);
    }
    if let Some(n) = req.subset {
        if !matches!(n, 47 | 95 | 184) {
            return Err(format!("unsupported flop subset {n} (expected 47, 95, or 184)"));
        }
        let sub = solver::cards::canonical_flops_subset(n);
        return Ok(sub.into_iter().map(|(board, _weight)| board).collect());
    }
    Err("provide either `flops` or `subset` (47, 95, or 184)".to_string())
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
    probe.to_spot_config().map_err(bad_request)?;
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
    if req.max_iterations == 0 {
        return Err(bad_request("max_iterations must be at least 1"));
    }
    validate_spot(&req.spot)?;
    let flops = resolve_flops(&req).map_err(bad_request)?;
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

    std::fs::create_dir_all(&out_dir)
        .map_err(|e| bad_request(format!("cannot create output directory {}: {e}", out_dir.display())))?;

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
        };
    }

    state.share.stand_down();

    let batch_status = state.batch.status.clone();
    let started_at = state.batch.started_at.clone();
    let stop = state.batch.stop.clone();
    let spot = req.spot.clone();
    let target = req.target_exploit_pct;
    let max_iters = req.max_iterations;
    let skip_existing = req.skip_existing;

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
            skip_existing,
        );
    });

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

struct RunningGuard {
    status: Arc<Mutex<BatchStatus>>,
    started_at: Arc<Mutex<Option<Instant>>>,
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
        let built = match Spot::new_with_limit(cfg, Some(node_cap)) {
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

        let status_watch = status.clone();
        let (iters, pct, engine) = report_solve_watch(
            &mut solver,
            max_iterations,
            target_exploit_pct,
            &stop,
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
            if let Some(item) = st.items.get_mut(idx) {
                item.status = "stopped".to_string();
                item.seconds = flop_t0.elapsed().as_secs_f64();
            }
            was_stopped = true;
            break;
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
            .route("/api/save", post(crate::save_solve))
            .route("/api/save/status", get(crate::get_save_status))
            .route("/api/load", post(crate::load_solve))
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
    }

    #[tokio::test]
    async fn compact_gto_save_load_and_batch_work() {
        let state = Arc::new(AppState::default());
        let app = Router::new()
            .route("/api/spot", post(crate::build_spot))
            .route("/api/save", post(crate::save_solve))
            .route("/api/load", post(crate::load_solve))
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
        let _ = std::fs::remove_dir_all(&out_dir);
    }
}
