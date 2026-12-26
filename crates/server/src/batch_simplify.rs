//! Multi-board / weighted Flop Subset single-sided simplification runner.
//!
//! Executes strictly sequential stages so VRAM holds at most one solve at a time:
//! 1. Build Full spot for each board, compute OR of active streets, run Full screening
//!    + CPU RBR across all candidate menus (skipped on River-root spots).
//! 2. Aggregate global weighted scores `RBR_global[m] = sum_b p[b] * RBR[b, m]` over
//!    all boards, pick global Top-2 distinct menus (never per-board voting).
//! 3. For each shortlisted candidate and each board, build pruned spot, solve to
//!    compare target, record `EV_target[b, c]`, and save a lossless `GTOSOLVE2`
//!    checkpoint in `<output_dir>/.simplify_tmp/<fingerprint>/`.
//! 4. Aggregate `EV_global[c] = sum_b p[b] * EV_target[b, c]`, pick unique winner
//!    (unrounded f64, stable menu ID tie-break), and freeze it in `manifest.json`.
//! 5. Resume winner checkpoint on each board to `target_exploit_pct`, save atomically
//!    in the user's chosen `save_mode`, verify final file header/readability, and
//!    delete the task-specific temp dir only after all N boards complete cleanly.

use std::{
    collections::hash_map::DefaultHasher,
    hash::{Hash, Hasher},
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, Mutex,
    },
    time::Instant,
};

use serde::{Deserialize, Serialize};
use solver::{
    cfr::{Algorithm, Solver},
    game::Spot,
    simplify::{
        active_bet_streets, aggregate_weighted_scores, audit_pruned_tree, build_menu_masks,
        build_pruned_spot, derive_effective_config, enumerate_menus, normalize_weights,
        pick_top_k_indices, pick_winner_index, preflight_simplify, CandidateMenu,
        PrecisionSchedule, SimplifyConfig, SimplifyTarget,
    },
};

use crate::{
    batch_solve::{BatchStatus, RunningGuard},
    clean_positions, lock_unpoisoned, mem_cap_mb, node_budget,
    save_dispatch::{save_with_progress, DispatchSaveMode},
    simplify_job::{solve_for_simplify, SimplifyMenuSummary, SimplifyRequest, SimplifyTiming},
    storage_from_env, SpotRequest,
};

const SIMPLIFY_META_FILE: &str = ".simplify_meta.json";
const SIMPLIFY_TMP_DIR: &str = ".simplify_tmp";
pub const SIMPLIFY_MANIFEST_SCHEMA_VERSION: u32 = 3;

/// Records the target position, fingerprint, and verified output filenames owning
/// a batch output directory, preventing opposite-position, incompatible, or unowned
/// runs from mixing or overwriting existing outputs.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SimplifyDirMeta {
    pub fingerprint: String,
    pub target: SimplifyTarget,
    pub position: String,
    #[serde(default)]
    pub rake_pct: f64,
    #[serde(default)]
    pub rake_cap: f64,
    #[serde(default)]
    pub is_raked: bool,
    pub selected_menu: Option<SimplifyMenuSummary>,
    /// Verified final output filenames mapped to their byte size.
    #[serde(default)]
    pub completed_outputs: std::collections::BTreeMap<String, u64>,
}

/// Persistent resume manifest stored inside `<output_dir>/.simplify_tmp/<fingerprint>/manifest.json`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BatchSimplifyManifest {
    #[serde(default)]
    pub schema_version: u32,
    pub fingerprint: String,
    pub app_version: String,
    pub target: SimplifyTarget,
    pub position: String,
    #[serde(default)]
    pub rake_pct: f64,
    #[serde(default)]
    pub rake_cap: f64,
    #[serde(default)]
    pub is_raked: bool,
    pub keep: [usize; 3],
    pub allow_temp_add_allin: bool,
    pub allow_temp_no_donk: bool,
    pub root_street: u8,
    pub flops: Vec<String>,
    pub raw_weights: Vec<f64>,
    pub norm_weights: Vec<f64>,
    pub target_exploit_pct: f64,
    pub save_mode: String,
    /// "scoring" | "comparing" | "refining" | "done" | "stopped" | "error"
    pub stage: String,
    pub active_streets: Option<[bool; 3]>,
    pub menus: Vec<CandidateMenu>,
    /// Per-board RBR EVs: `rbr_scores[b]` is `Some(vec_len_menus)` once board `b` finished scoring.
    pub rbr_scores: Vec<Option<Vec<f64>>>,
    /// Indices into `menus` selected as global Top-2 (or all menus on River / single-menu shortcut).
    pub shortlisted: Vec<usize>,
    /// Per-board compare EVs: stored as `[shortlist_idx][board_idx]`.
    pub compare_evs: Vec<Vec<Option<f64>>>,
    /// Per-board compare BR bounds `(lower, upper)`: stored as `[shortlist_idx][board_idx]`.
    #[serde(default)]
    pub compare_bounds: Vec<Vec<Option<(f64, f64)>>>,
    /// Winning index into `shortlisted` (frozen before Stage 3 begins).
    pub winner_shortlist_idx: Option<usize>,
    /// Boards whose final output file has been written and verified.
    pub completed_boards: Vec<bool>,
    pub timing: SimplifyTiming,
    pub error: String,
}

pub fn app_version_tag() -> String {
    let info = crate::version::version_info(Path::new("."));
    info["version"]
        .as_str()
        .unwrap_or("unknown")
        .to_string()
}

/// Deterministic input fingerprint for resume validation and temp directory isolation.
pub fn compute_fingerprint(
    spot: &SpotRequest,
    simplify: &SimplifyRequest,
    weighted_flops: &[(String, f64)],
    target_exploit_pct: f64,
    save_mode: DispatchSaveMode,
) -> String {
    let mut h = DefaultHasher::new();
    SIMPLIFY_MANIFEST_SCHEMA_VERSION.hash(&mut h);
    app_version_tag().hash(&mut h);
    simplify.target.label().hash(&mut h);
    simplify.keep.hash(&mut h);
    simplify.allow_temp_add_allin.hash(&mut h);
    simplify.allow_temp_no_donk.hash(&mut h);
    save_mode.as_str().hash(&mut h);
    target_exploit_pct.to_bits().hash(&mut h);
    spot.rake_pct.to_bits().hash(&mut h);
    spot.rake_cap.to_bits().hash(&mut h);
    if let Ok(js) = serde_json::to_string(spot) {
        js.hash(&mut h);
    }
    for (f, w) in weighted_flops {
        f.hash(&mut h);
        w.to_bits().hash(&mut h);
    }
    format!("{:016x}", h.finish())
}

/// Protect against mixing incompatible simplification runs (especially opposite positions)
/// inside the same output directory.
pub fn check_dir_conflict(
    out_dir: &Path,
    fingerprint: &str,
    target: SimplifyTarget,
) -> Result<(), String> {
    let meta_path = out_dir.join(SIMPLIFY_META_FILE);
    if meta_path.exists() {
        let text = std::fs::read_to_string(&meta_path)
            .map_err(|e| format!("cannot read {}: {e}", meta_path.display()))?;
        let meta: SimplifyDirMeta = serde_json::from_str(&text)
            .map_err(|e| format!("cannot parse {}: {e}", meta_path.display()))?;
        if meta.target != target {
            return Err(format!(
                "Output directory '{}' already belongs to a {} simplification run. Choose a separate output directory for {} to avoid overwriting.",
                out_dir.display(),
                meta.target.label(),
                target.label()
            ));
        }
        if meta.fingerprint != fingerprint {
            return Err(format!(
                "Output directory '{}' already contains a simplification run with different settings (fingerprint {} != {}). Choose a new output directory.",
                out_dir.display(),
                meta.fingerprint,
                fingerprint
            ));
        }
    }
    Ok(())
}

fn write_json_atomic<T: Serialize>(path: &Path, value: &T) -> Result<(), String> {
    let text = serde_json::to_string_pretty(value).map_err(|e| e.to_string())?;
    let tmp = path.with_extension("json.tmp");
    std::fs::write(&tmp, text).map_err(|e| format!("cannot write {}: {e}", tmp.display()))?;
    std::fs::rename(&tmp, path).map_err(|e| format!("cannot rename {}: {e}", path.display()))
}

/// Load and strictly validate an existing resume manifest's schema version and fingerprint.
pub fn load_manifest_checked(
    tmp_dir: &Path,
    fingerprint: &str,
) -> Result<Option<BatchSimplifyManifest>, String> {
    let manifest_path = tmp_dir.join("manifest.json");
    if !manifest_path.exists() {
        return Ok(None);
    }
    let text = std::fs::read_to_string(&manifest_path)
        .map_err(|e| format!("cannot read manifest: {e}"))?;
    let m: BatchSimplifyManifest =
        serde_json::from_str(&text).map_err(|e| format!("invalid manifest: {e}"))?;
    if m.schema_version != SIMPLIFY_MANIFEST_SCHEMA_VERSION {
        return Err(format!(
            "resume manifest schema mismatch (found v{}, expected v{SIMPLIFY_MANIFEST_SCHEMA_VERSION}); refusing to mix old menu IDs",
            m.schema_version
        ));
    }
    if m.fingerprint != fingerprint {
        return Err(format!(
            "resume manifest fingerprint mismatch ({} != {fingerprint})",
            m.fingerprint
        ));
    }
    Ok(Some(m))
}

fn load_or_create_manifest(
    tmp_dir: &Path,
    fingerprint: &str,
    simplify: &SimplifyConfig,
    position: &str,
    rake_pct: f64,
    rake_cap: f64,
    root_street: u8,
    weighted_flops: &[(String, f64)],
    norm_weights: &[f64],
    target_exploit_pct: f64,
    mode: DispatchSaveMode,
) -> Result<BatchSimplifyManifest, String> {
    if let Some(m) = load_manifest_checked(tmp_dir, fingerprint)? {
        return Ok(m);
    }
    let n = weighted_flops.len();
    Ok(BatchSimplifyManifest {
        schema_version: SIMPLIFY_MANIFEST_SCHEMA_VERSION,
        fingerprint: fingerprint.to_string(),
        app_version: app_version_tag(),
        target: simplify.target,
        position: position.to_string(),
        rake_pct,
        rake_cap,
        is_raked: rake_pct > 0.0,
        keep: simplify.keep,
        allow_temp_add_allin: simplify.allow_temp_add_allin,
        allow_temp_no_donk: simplify.allow_temp_no_donk,
        root_street,
        flops: weighted_flops.iter().map(|(f, _)| f.clone()).collect(),
        raw_weights: weighted_flops.iter().map(|(_, w)| *w).collect(),
        norm_weights: norm_weights.to_vec(),
        target_exploit_pct,
        save_mode: mode.as_str().to_string(),
        stage: "scoring".to_string(),
        active_streets: None,
        menus: Vec::new(),
        rbr_scores: vec![None; n],
        shortlisted: Vec::new(),
        compare_evs: Vec::new(),
        compare_bounds: Vec::new(),
        winner_shortlist_idx: None,
        completed_boards: vec![false; n],
        timing: SimplifyTiming::default(),
        error: String::new(),
    })
}

fn save_manifest(tmp_dir: &Path, manifest: &BatchSimplifyManifest) -> Result<(), String> {
    write_json_atomic(&tmp_dir.join("manifest.json"), manifest)
}

fn checkpoint_path(tmp_dir: &Path, board_idx: usize, shortlist_idx: usize) -> PathBuf {
    tmp_dir.join(format!("ckpt_b{board_idx}_c{shortlist_idx}.gto"))
}

fn verify_saved_output(path: &Path) -> Result<u64, String> {
    let meta = std::fs::metadata(path).map_err(|e| format!("output missing: {e}"))?;
    if meta.len() < 16 {
        return Err(format!("output file too small ({} bytes)", meta.len()));
    }
    let path_str = path.to_string_lossy().to_string();
    // Lightweight magic/header check via read_file prefix (full load is expensive for huge trees).
    let mut f = std::fs::File::open(&path_str).map_err(|e| format!("cannot open output: {e}"))?;
    use std::io::Read;
    let mut head = [0u8; 16];
    let n = f.read(&mut head).map_err(|e| format!("cannot read output header: {e}"))?;
    if n < 4 {
        return Err("truncated output header".to_string());
    }
    let is_gto = head.starts_with(b"GTOSOLVE2\n")
        || head.starts_with(b"GTOSOLVE3\n")
        || head.starts_with(b"GTOSOLVE4\n");
    let is_cfr = head[..4] == 0x4813_4ADEu32.to_le_bytes();
    if !is_gto && !is_cfr {
        return Err("unrecognized saved file header".to_string());
    }
    Ok(meta.len())
}

fn save_checkpoint_atomic(solver: &mut Solver, ckpt: &Path) -> Result<(), String> {
    let tmp = ckpt.with_extension("gto.tmp");
    solver.save(&tmp.to_string_lossy())?;
    verify_saved_output(&tmp).map_err(|e| {
        let _ = std::fs::remove_file(&tmp);
        format!("checkpoint verify failed: {e}")
    })?;
    std::fs::rename(&tmp, ckpt).map_err(|e| {
        let _ = std::fs::remove_file(&tmp);
        format!("checkpoint rename failed: {e}")
    })
}

fn load_and_verify_checkpoint(
    ckpt: &Path,
    expected_flop: &str,
    eff_cfg: &solver::game::SpotConfig,
    target: SimplifyTarget,
    winner_menu: &CandidateMenu,
    lines: &[solver::tree::LineOp],
    storage: solver::Storage,
) -> Result<Solver, String> {
    let solver = Solver::load_with_storage(&ckpt.to_string_lossy(), storage)
        .map_err(|e| format!("{expected_flop}: failed to load checkpoint: {e}"))?;
    let (expected_spot, _) = build_pruned_spot(eff_cfg, target, winner_menu, lines, None)
        .map_err(|e| format!("{expected_flop}: failed to build expected pruned spot: {e}"))?;
    if !solver.spot.config.board.eq_ignore_ascii_case(expected_flop) {
        return Err(format!(
            "{expected_flop}: checkpoint board mismatch (found {})",
            solver.spot.config.board
        ));
    }
    if solver.spot.config.range_oop != expected_spot.config.range_oop
        || solver.spot.config.range_ip != expected_spot.config.range_ip
    {
        return Err(format!(
            "{expected_flop}: checkpoint ranges do not match expected spot"
        ));
    }
    if (solver.spot.config.tree.rake_pct - expected_spot.config.tree.rake_pct).abs() > 1e-12
        || (solver.spot.config.tree.rake_cap - expected_spot.config.tree.rake_cap).abs() > 1e-12
    {
        return Err(format!(
            "{expected_flop}: checkpoint rake config mismatch (found {}%/{}, expected {}%/{})",
            solver.spot.config.tree.rake_pct * 100.0,
            solver.spot.config.tree.rake_cap,
            expected_spot.config.tree.rake_pct * 100.0,
            expected_spot.config.tree.rake_cap
        ));
    }
    if solver.spot.config.tree.oop.iter().map(|s| &s.bet).collect::<Vec<_>>()
        != expected_spot.config.tree.oop.iter().map(|s| &s.bet).collect::<Vec<_>>()
        || solver.spot.config.tree.ip.iter().map(|s| &s.bet).collect::<Vec<_>>()
            != expected_spot.config.tree.ip.iter().map(|s| &s.bet).collect::<Vec<_>>()
    {
        return Err(format!(
            "{expected_flop}: checkpoint bet menu does not match winning menu {}",
            winner_menu.display
        ));
    }
    if solver.spot.tree.nodes.len() != expected_spot.tree.nodes.len() {
        return Err(format!(
            "{expected_flop}: checkpoint tree node count mismatch (found {}, expected {})",
            solver.spot.tree.nodes.len(),
            expected_spot.tree.nodes.len()
        ));
    }
    Ok(solver)
}

fn load_dir_meta(out_dir: &Path) -> Option<SimplifyDirMeta> {
    let meta_path = out_dir.join(SIMPLIFY_META_FILE);
    let text = std::fs::read_to_string(&meta_path).ok()?;
    serde_json::from_str(&text).ok()
}

/// Validate directory ownership and existing output files before writing anything.
/// Refuses unowned same-name files, corrupted outputs, or in-place overwrites when `skip_existing == false`.
pub fn check_existing_outputs(
    out_dir: &Path,
    fingerprint: &str,
    target: SimplifyTarget,
    flops: &[(String, f64)],
    ext: &str,
    skip_existing: bool,
) -> Result<Vec<bool>, String> {
    check_dir_conflict(out_dir, fingerprint, target)?;
    let meta_opt = load_dir_meta(out_dir);
    let mut verified_skip = vec![false; flops.len()];

    for (b, (flop, _)) in flops.iter().enumerate() {
        let fname = format!("{flop}.{ext}");
        let out_path = out_dir.join(&fname);
        if !out_path.exists() {
            continue;
        }
        let Some(ref meta) = meta_opt else {
            return Err(format!(
                "Output file '{}' already exists without simplification metadata; refusing to overwrite an unowned file. Choose a new output directory.",
                out_path.display()
            ));
        };
        let actual_len = verify_saved_output(&out_path).map_err(|e| {
            format!(
                "Existing output '{}' failed integrity check ({e}); refusing to overwrite or skip it.",
                out_path.display()
            )
        })?;
        if let Some(&recorded_len) = meta.completed_outputs.get(&fname) {
            if recorded_len != actual_len {
                return Err(format!(
                    "Existing output '{}' size mismatch (found {actual_len} bytes, recorded {recorded_len} bytes); refusing to overwrite or reuse it.",
                    out_path.display()
                ));
            }
        } else {
            return Err(format!(
                "Existing output '{}' is not recorded as a completed output for this run; refusing to overwrite an unverified file.",
                out_path.display()
            ));
        }
        if !skip_existing {
            return Err(format!(
                "Output '{}' already exists and skip_existing is disabled; refusing to overwrite existing results. Choose a new output directory or enable skip_existing.",
                out_path.display()
            ));
        }
        verified_skip[b] = true;
    }
    Ok(verified_skip)
}

fn fail_batch(
    status: &Arc<Mutex<BatchStatus>>,
    tmp_dir: &Path,
    manifest: &mut BatchSimplifyManifest,
    err: String,
) {
    manifest.stage = "error".to_string();
    manifest.error = err.clone();
    let _ = save_manifest(tmp_dir, manifest);
    let mut st = lock_unpoisoned(status);
    st.running = false;
    st.stopping = false;
    st.current_phase = "error".to_string();
    st.error = err;
    st.simplify_stage = Some("error".to_string());
    st.simplify_temp_dir = Some(tmp_dir.to_string_lossy().to_string());
}

#[allow(clippy::too_many_arguments)]
pub fn run_batch_simplify_worker(
    status: Arc<Mutex<BatchStatus>>,
    started_at: Arc<Mutex<Option<Instant>>>,
    stop: Arc<AtomicBool>,
    spot_req: SpotRequest,
    simplify_req: SimplifyRequest,
    weighted_flops: Vec<(String, f64)>,
    out_dir: PathBuf,
    mode: DispatchSaveMode,
    target_exploit_pct: f64,
    max_iterations: u32,
    max_seconds: Option<f64>,
    skip_existing: bool,
    fingerprint: String,
) {
    let _guard = RunningGuard {
        status: status.clone(),
        started_at: started_at.clone(),
    };

    let t_total = Instant::now();
    let storage = storage_from_env();
    let cap_mb = mem_cap_mb();
    let positions = clean_positions(spot_req.positions.clone());
    let s_cfg = simplify_req.to_config();
    let target = s_cfg.target;
    let target_idx = target.index();
    let pos_label = positions
        .as_ref()
        .map(|p| p[target_idx].clone())
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| target.label().to_string());
    let ext = mode.extension();

    let raw_weights: Vec<f64> = weighted_flops.iter().map(|(_, w)| *w).collect();
    let norm_weights = match normalize_weights(&raw_weights) {
        Ok(w) => w,
        Err(e) => {
            let mut st = lock_unpoisoned(&status);
            st.current_phase = "error".to_string();
            st.error = e;
            return;
        }
    };

    let verified_skip = match check_existing_outputs(
        &out_dir,
        &fingerprint,
        target,
        &weighted_flops,
        ext,
        skip_existing,
    ) {
        Ok(v) => v,
        Err(e) => {
            let mut st = lock_unpoisoned(&status);
            st.current_phase = "error".to_string();
            st.error = e;
            return;
        }
    };
    if verified_skip.iter().all(|&s| s) {
        let meta_opt = load_dir_meta(&out_dir);
        let mut st = lock_unpoisoned(&status);
        st.running = false;
        st.stopping = false;
        st.done = weighted_flops.len();
        st.skipped = weighted_flops.len();
        st.current_phase = "done".to_string();
        st.simplify_stage = Some("done".to_string());
        st.simplify_selected_menu = meta_opt
            .and_then(|m| m.selected_menu)
            .map(|s| s.display);
        for (b, (flop, _)) in weighted_flops.iter().enumerate() {
            let p = out_dir.join(format!("{flop}.{ext}"));
            let bytes = std::fs::metadata(&p).map(|m| m.len()).unwrap_or(0);
            if let Some(item) = st.items.get_mut(b) {
                item.status = "skipped".to_string();
                item.bytes = bytes;
            }
        }
        return;
    }

    let tmp_dir = out_dir.join(SIMPLIFY_TMP_DIR).join(&fingerprint);
    if let Err(e) = std::fs::create_dir_all(&tmp_dir) {
        let mut st = lock_unpoisoned(&status);
        st.current_phase = "error".to_string();
        st.error = format!("cannot create temp directory {}: {e}", tmp_dir.display());
        return;
    }

    let root_street = weighted_flops
        .first()
        .and_then(|(f, _)| solver::cards::parse_cards(f).ok())
        .map(|b| b.len().saturating_sub(3).min(2) as u8)
        .unwrap_or(0);
    let schedule = PrecisionSchedule::for_root_street(root_street, target_exploit_pct);

    let mut manifest = match load_or_create_manifest(
        &tmp_dir,
        &fingerprint,
        &s_cfg,
        &pos_label,
        spot_req.rake_pct,
        spot_req.rake_cap,
        root_street,
        &weighted_flops,
        &norm_weights,
        target_exploit_pct,
        mode,
    ) {
        Ok(m) => m,
        Err(e) => {
            let mut st = lock_unpoisoned(&status);
            st.current_phase = "error".to_string();
            st.error = e;
            return;
        }
    };

    // Preserve existing completed_outputs records when claiming directory ownership meta.
    let mut dir_meta = load_dir_meta(&out_dir).unwrap_or(SimplifyDirMeta {
        fingerprint: fingerprint.clone(),
        target,
        position: pos_label.clone(),
        rake_pct: spot_req.rake_pct,
        rake_cap: spot_req.rake_cap,
        is_raked: spot_req.rake_pct > 0.0,
        selected_menu: None,
        completed_outputs: std::collections::BTreeMap::new(),
    });
    dir_meta.fingerprint = fingerprint.clone();
    dir_meta.target = target;
    dir_meta.position = pos_label.clone();
    dir_meta.rake_pct = spot_req.rake_pct;
    dir_meta.rake_cap = spot_req.rake_cap;
    dir_meta.is_raked = spot_req.rake_pct > 0.0;
    let _ = write_json_atomic(&out_dir.join(SIMPLIFY_META_FILE), &dir_meta);

    let lines = spot_req.lines.clone();
    let n_boards = weighted_flops.len();

    {
        let mut st = lock_unpoisoned(&status);
        st.simplify_target = Some(pos_label.clone());
        st.simplify_temp_dir = Some(tmp_dir.to_string_lossy().to_string());
    }

    // Build effective base config from first flop to validate scope and enumerate menus.
    let mut first_sr = spot_req.clone();
    first_sr.board = weighted_flops[0].0.clone();
    let first_orig_cfg = match first_sr.to_spot_config() {
        Ok(c) => c,
        Err(e) => {
            fail_batch(&status, &tmp_dir, &mut manifest, e);
            return;
        }
    };
    let pre = preflight_simplify(
        &first_orig_cfg,
        &lines,
        &s_cfg,
        Algorithm::Dcfr,
        false,
        false,
        false,
        target_exploit_pct,
        None,
    );
    if !pre.ok {
        let msg = pre
            .issues
            .iter()
            .map(|i| i.message.clone())
            .collect::<Vec<_>>()
            .join(" | ");
        fail_batch(&status, &tmp_dir, &mut manifest, msg);
        return;
    }

    // Determine active streets (OR across ALL boards) and menus once.
    if manifest.menus.is_empty() {
        let mut active_or = [false; 3];
        for (flop, _) in &weighted_flops {
            let mut sr = spot_req.clone();
            sr.board = flop.clone();
            let orig_cfg = match sr.to_spot_config() {
                Ok(c) => c,
                Err(e) => {
                    fail_batch(&status, &tmp_dir, &mut manifest, e);
                    return;
                }
            };
            let eff_cfg = derive_effective_config(&orig_cfg, &s_cfg, root_street);
            let node_cap = node_budget(cap_mb, &eff_cfg, storage);
            let spot = match if lines.is_empty() {
                Spot::new_with_limit(eff_cfg, Some(node_cap))
            } else {
                Spot::new_with_lines(eff_cfg, &lines, Some(node_cap))
            } {
                Ok(s) => s,
                Err(e) => {
                    fail_batch(&status, &tmp_dir, &mut manifest, format!("{flop}: {e}"));
                    return;
                }
            };
            let a = active_bet_streets(&spot, target);
            for s in 0..3 {
                active_or[s] |= a[s];
            }
            if !lines.is_empty() {
                let board_pre = preflight_simplify(
                    &orig_cfg,
                    &lines,
                    &s_cfg,
                    Algorithm::Dcfr,
                    false,
                    false,
                    false,
                    target_exploit_pct,
                    Some(&spot),
                );
                if !board_pre.ok {
                    let msg = board_pre
                        .issues
                        .iter()
                        .map(|i| i.message.clone())
                        .collect::<Vec<_>>()
                        .join(" | ");
                    fail_batch(&status, &tmp_dir, &mut manifest, msg);
                    return;
                }
            }
            drop(spot);
        }
        let (menus, _) = enumerate_menus(&first_orig_cfg, &s_cfg, root_street, active_or);
        if menus.is_empty() {
            fail_batch(
                &status,
                &tmp_dir,
                &mut manifest,
                "no legal candidate menus found".to_string(),
            );
            return;
        }
        manifest.active_streets = Some(active_or);
        manifest.menus = menus;
        if let Err(e) = save_manifest(&tmp_dir, &manifest) {
            fail_batch(&status, &tmp_dir, &mut manifest, e);
            return;
        }
    }

    let menus = manifest.menus.clone();

    // Stage 1: Global RBR Screening (skipped for single menu or River direct comparison).
    if manifest.shortlisted.is_empty() {
        if menus.len() == 1 {
            manifest.shortlisted = vec![0];
            manifest.winner_shortlist_idx = Some(0);
            manifest.stage = "refining".to_string();
        } else if schedule.direct_compare {
            manifest.shortlisted = (0..menus.len()).collect();
            manifest.stage = "comparing".to_string();
        } else {
            let full_target = schedule.full_pct.unwrap_or(1.5).max(target_exploit_pct);
            for (b, (flop, _)) in weighted_flops.iter().enumerate() {
                if manifest.rbr_scores[b].is_some() {
                    continue;
                }
                if stop.load(Ordering::Relaxed) {
                    manifest.stage = "stopped".to_string();
                    let _ = save_manifest(&tmp_dir, &manifest);
                    let mut st = lock_unpoisoned(&status);
                    st.current_phase = "stopped".to_string();
                    st.simplify_stage = Some("stopped".to_string());
                    return;
                }
                {
                    let mut st = lock_unpoisoned(&status);
                    st.current_index = b + 1;
                    st.current_flop = flop.clone();
                    st.current_phase = "solving".to_string();
                    st.simplify_stage = Some("full".to_string());
                    st.simplify_candidate_index = Some(0);
                    st.simplify_candidate_total = Some(menus.len());
                }
                let mut sr = spot_req.clone();
                sr.board = flop.clone();
                let orig_cfg = match sr.to_spot_config() {
                    Ok(c) => c,
                    Err(e) => {
                        fail_batch(&status, &tmp_dir, &mut manifest, e);
                        return;
                    }
                };
                let eff_cfg = derive_effective_config(&orig_cfg, &s_cfg, root_street);
                let node_cap = node_budget(cap_mb, &eff_cfg, storage);
                let full_spot = match if lines.is_empty() {
                    Spot::new_with_limit(eff_cfg, Some(node_cap))
                } else {
                    Spot::new_with_lines(eff_cfg, &lines, Some(node_cap))
                } {
                    Ok(s) => Arc::new(s),
                    Err(e) => {
                        fail_batch(&status, &tmp_dir, &mut manifest, format!("{flop}: {e}"));
                        return;
                    }
                };

                let mut masks_by_menu = Vec::with_capacity(menus.len());
                for m in &menus {
                    match build_menu_masks(&full_spot, target, m) {
                        Ok(msk) => masks_by_menu.push(msk),
                        Err(e) => {
                            fail_batch(&status, &tmp_dir, &mut manifest, format!("{flop}: {e}"));
                            return;
                        }
                    }
                }

                let mut full_solver = Solver::with_storage(full_spot.clone(), storage);
                let t_full = Instant::now();
                let status_eng = status.clone();
                let status_seen = status.clone();
                let out = solve_for_simplify(
                    &mut full_solver,
                    max_iterations,
                    full_target,
                    max_seconds,
                    &stop,
                    false, // only strategy needed for RBR!
                    &move |eng, _| {
                        let mut st = lock_unpoisoned(&status_eng);
                        st.current_engine = eng.to_string();
                    },
                    &move |it, pct| {
                        let mut st = lock_unpoisoned(&status_seen);
                        st.current_iter = it;
                        st.current_exploit_pct = pct;
                    },
                );
                manifest.timing.full_secs += t_full.elapsed().as_secs_f64();
                manifest.timing.transfer_secs += out.transfer_secs;

                if let Some(err) = out.sync_error {
                    fail_batch(
                        &status,
                        &tmp_dir,
                        &mut manifest,
                        format!("{flop}: Full screening GPU sync failed: {err}"),
                    );
                    return;
                }
                if out.stopped {
                    fail_batch(
                        &status,
                        &tmp_dir,
                        &mut manifest,
                        format!("{flop}: Full screening timed out at {:.2}% pot", out.exploit_pct),
                    );
                    return;
                }
                if !out.reached_target {
                    fail_batch(
                        &status,
                        &tmp_dir,
                        &mut manifest,
                        format!(
                            "{flop}: Full screening did not reach {:.2}% pot target (reached {:.2}% pot)",
                            full_target, out.exploit_pct
                        ),
                    );
                    return;
                }

                {
                    let mut st = lock_unpoisoned(&status);
                    st.simplify_stage = Some("scoring".to_string());
                }
                let t_rbr = Instant::now();
                let mut scores = Vec::with_capacity(menus.len());
                for (mi, masks) in masks_by_menu.iter().enumerate() {
                    if stop.load(Ordering::Relaxed) {
                        manifest.stage = "stopped".to_string();
                        manifest.timing.rbr_secs += t_rbr.elapsed().as_secs_f64();
                        let _ = save_manifest(&tmp_dir, &manifest);
                        let mut st = lock_unpoisoned(&status);
                        st.current_phase = "stopped".to_string();
                        st.simplify_stage = Some("stopped".to_string());
                        return;
                    }
                    let rbr = full_solver.rbr_ev(target_idx, masks);
                    if !rbr.is_finite() {
                        fail_batch(
                            &status,
                            &tmp_dir,
                            &mut manifest,
                            format!("{flop}: RBR produced non-finite value for menu {}", menus[mi].display),
                        );
                        return;
                    }
                    scores.push(rbr);
                    let mut st = lock_unpoisoned(&status);
                    st.simplify_candidate_index = Some(mi + 1);
                }
                manifest.timing.rbr_secs += t_rbr.elapsed().as_secs_f64();
                drop(full_solver);
                drop(full_spot);

                manifest.rbr_scores[b] = Some(scores);
                if let Err(e) = save_manifest(&tmp_dir, &manifest) {
                    fail_batch(&status, &tmp_dir, &mut manifest, e);
                    return;
                }
            }

            // Global weighted RBR aggregation over ALL N boards (no silent renormalization!).
            let all_scores: Vec<Vec<f64>> = match manifest
                .rbr_scores
                .iter()
                .map(|opt| opt.clone())
                .collect::<Option<Vec<_>>>()
            {
                Some(v) => v,
                None => {
                    fail_batch(
                        &status,
                        &tmp_dir,
                        &mut manifest,
                        "missing RBR scores for one or more boards; refusing to renormalize".to_string(),
                    );
                    return;
                }
            };
            let global_rbr = match aggregate_weighted_scores(&norm_weights, &all_scores, menus.len()) {
                Ok(v) => v,
                Err(e) => {
                    fail_batch(&status, &tmp_dir, &mut manifest, e);
                    return;
                }
            };
            manifest.shortlisted = pick_top_k_indices(&global_rbr, &menus, 2);
            manifest.compare_evs = vec![vec![None; n_boards]; manifest.shortlisted.len()];
            manifest.compare_bounds = vec![vec![None; n_boards]; manifest.shortlisted.len()];
            manifest.stage = "comparing".to_string();
        }
        if manifest.compare_evs.len() != manifest.shortlisted.len() {
            manifest.compare_evs = vec![vec![None; n_boards]; manifest.shortlisted.len()];
        }
        if manifest.compare_bounds.len() != manifest.shortlisted.len() {
            manifest.compare_bounds = vec![vec![None; n_boards]; manifest.shortlisted.len()];
        }
        if let Err(e) = save_manifest(&tmp_dir, &manifest) {
            fail_batch(&status, &tmp_dir, &mut manifest, e);
            return;
        }
    }

    // Stage 2: Top-2 (or all on River) comparison across ALL N boards with lossless checkpoints.
    if manifest.winner_shortlist_idx.is_none() {
        let cmp_target = schedule.compare_pct;
        let n_short = manifest.shortlisted.len();
        let t_cmp = Instant::now();
        for ci in 0..n_short {
            let mi = manifest.shortlisted[ci];
            let menu = menus[mi].clone();
            for (b, (flop, _)) in weighted_flops.iter().enumerate() {
                if manifest.compare_evs[ci][b].is_some()
                    && checkpoint_path(&tmp_dir, b, ci).exists()
                {
                    continue;
                }
                if stop.load(Ordering::Relaxed) {
                    manifest.stage = "stopped".to_string();
                    manifest.timing.compare_secs += t_cmp.elapsed().as_secs_f64();
                    let _ = save_manifest(&tmp_dir, &manifest);
                    let mut st = lock_unpoisoned(&status);
                    st.current_phase = "stopped".to_string();
                    st.simplify_stage = Some("stopped".to_string());
                    return;
                }
                {
                    let mut st = lock_unpoisoned(&status);
                    st.current_index = b + 1;
                    st.current_flop = flop.clone();
                    st.current_phase = "solving".to_string();
                    st.simplify_stage = Some("comparing".to_string());
                    st.simplify_candidate_index = Some(ci + 1);
                    st.simplify_candidate_total = Some(n_short);
                    st.simplify_selected_menu = Some(menu.display.clone());
                }
                let mut sr = spot_req.clone();
                sr.board = flop.clone();
                let orig_cfg = match sr.to_spot_config() {
                    Ok(c) => c,
                    Err(e) => {
                        fail_batch(&status, &tmp_dir, &mut manifest, e);
                        return;
                    }
                };
                let eff_cfg = derive_effective_config(&orig_cfg, &s_cfg, root_street);
                let node_cap = node_budget(cap_mb, &eff_cfg, storage);
                let full_spot = match if lines.is_empty() {
                    Spot::new_with_limit(eff_cfg.clone(), Some(node_cap))
                } else {
                    Spot::new_with_lines(eff_cfg.clone(), &lines, Some(node_cap))
                } {
                    Ok(s) => s,
                    Err(e) => {
                        fail_batch(&status, &tmp_dir, &mut manifest, format!("{flop}: {e}"));
                        return;
                    }
                };
                let masks = match build_menu_masks(&full_spot, target, &menu) {
                    Ok(msk) => msk,
                    Err(e) => {
                        fail_batch(&status, &tmp_dir, &mut manifest, format!("{flop}: {e}"));
                        return;
                    }
                };
                let (pruned_spot, _) =
                    match build_pruned_spot(&eff_cfg, target, &menu, &lines, Some(node_cap)) {
                        Ok(x) => x,
                        Err(e) => {
                            fail_batch(&status, &tmp_dir, &mut manifest, format!("{flop}: {e}"));
                            return;
                        }
                    };
                if let Err(e) = audit_pruned_tree(&full_spot, &pruned_spot, target, &masks) {
                    fail_batch(&status, &tmp_dir, &mut manifest, format!("{flop}: {e}"));
                    return;
                }
                drop(full_spot);

                let mut cand_solver = Solver::with_storage(Arc::new(pruned_spot), storage);
                cand_solver.positions = positions.clone();
                let status_eng = status.clone();
                let status_seen = status.clone();
                let out = solve_for_simplify(
                    &mut cand_solver,
                    max_iterations,
                    cmp_target,
                    max_seconds,
                    &stop,
                    true, // full regrets + strat needed for lossless checkpoint resume
                    &move |eng, _| {
                        let mut st = lock_unpoisoned(&status_eng);
                        st.current_engine = eng.to_string();
                    },
                    &move |it, pct| {
                        let mut st = lock_unpoisoned(&status_seen);
                        st.current_iter = it;
                        st.current_exploit_pct = pct;
                    },
                );
                manifest.timing.transfer_secs += out.transfer_secs;

                if let Some(err) = out.sync_error {
                    fail_batch(
                        &status,
                        &tmp_dir,
                        &mut manifest,
                        format!("{flop}: candidate {} GPU sync failed: {err}", menu.display),
                    );
                    return;
                }
                if out.stopped {
                    manifest.stage = "stopped".to_string();
                    manifest.timing.compare_secs += t_cmp.elapsed().as_secs_f64();
                    let _ = save_manifest(&tmp_dir, &manifest);
                    let mut st = lock_unpoisoned(&status);
                    st.current_phase = "stopped".to_string();
                    st.simplify_stage = Some("stopped".to_string());
                    return;
                }
                if out.timed_out {
                    fail_batch(
                        &status,
                        &tmp_dir,
                        &mut manifest,
                        format!(
                            "{flop}: candidate {} timed out at {:.2}% pot",
                            menu.display, out.exploit_pct
                        ),
                    );
                    return;
                }
                if !out.reached_target {
                    fail_batch(
                        &status,
                        &tmp_dir,
                        &mut manifest,
                        format!(
                            "{flop}: candidate {} did not reach {:.2}% pot target (reached {:.2}% pot)",
                            menu.display, cmp_target, out.exploit_pct
                        ),
                    );
                    return;
                }

                let diag = cand_solver.root_eval_diagnostics(target_idx);
                let ev = diag.avg_ev_self;
                if !ev.is_finite() || !diag.br_ev_self.is_finite() || !diag.br_ev_opp.is_finite() {
                    fail_batch(
                        &status,
                        &tmp_dir,
                        &mut manifest,
                        format!("{flop}: candidate {} produced non-finite EV/BR diagnostics", menu.display),
                    );
                    return;
                }
                let ckpt = checkpoint_path(&tmp_dir, b, ci);
                let t_sv = Instant::now();
                let save_res = save_checkpoint_atomic(&mut cand_solver, &ckpt);
                manifest.timing.save_secs += t_sv.elapsed().as_secs_f64();
                drop(cand_solver);
                if let Err(e) = save_res {
                    fail_batch(
                        &status,
                        &tmp_dir,
                        &mut manifest,
                        format!("{flop}: checkpoint save failed: {e}"),
                    );
                    return;
                }

                manifest.compare_evs[ci][b] = Some(ev);
                if !manifest.is_raked {
                    if let Some((lo, hi)) = diag.zero_sum_bounds {
                        if let Some(row) = manifest.compare_bounds.get_mut(ci) {
                            if let Some(slot) = row.get_mut(b) {
                                *slot = Some((lo, hi));
                            }
                        }
                    }
                }
                if let Err(e) = save_manifest(&tmp_dir, &manifest) {
                    fail_batch(&status, &tmp_dir, &mut manifest, e);
                    return;
                }
            }
        }
        manifest.timing.compare_secs += t_cmp.elapsed().as_secs_f64();

        // Global weighted EV aggregation across ALL N boards.
        let mut per_board_evs = Vec::with_capacity(n_boards);
        for b in 0..n_boards {
            let mut row = Vec::with_capacity(n_short);
            for ci in 0..n_short {
                match manifest.compare_evs[ci][b] {
                    Some(v) => row.push(v),
                    None => {
                        fail_batch(
                            &status,
                            &tmp_dir,
                            &mut manifest,
                            format!("missing compare EV for board {b} candidate {ci}"),
                        );
                        return;
                    }
                }
            }
            per_board_evs.push(row);
        }
        let global_evs = match aggregate_weighted_scores(&norm_weights, &per_board_evs, n_short) {
            Ok(v) => v,
            Err(e) => {
                fail_batch(&status, &tmp_dir, &mut manifest, e);
                return;
            }
        };
        let shortlist_menus: Vec<CandidateMenu> = manifest
            .shortlisted
            .iter()
            .map(|&mi| menus[mi].clone())
            .collect();
        let winner_ci = pick_winner_index(&global_evs, &shortlist_menus).unwrap_or(0);
        manifest.winner_shortlist_idx = Some(winner_ci);
        manifest.stage = "refining".to_string();
        if let Err(e) = save_manifest(&tmp_dir, &manifest) {
            fail_batch(&status, &tmp_dir, &mut manifest, e);
            return;
        }
    }

    let winner_ci = manifest.winner_shortlist_idx.unwrap_or(0);
    let winner_menu = menus[manifest.shortlisted[winner_ci]].clone();
    let winner_summary = SimplifyMenuSummary::build(
        target,
        positions.as_ref(),
        &first_orig_cfg,
        &winner_menu,
        derive_effective_config(&first_orig_cfg, &s_cfg, root_street)
            .tree
            .add_allin,
        schedule.direct_compare,
    );
    dir_meta.selected_menu = Some(winner_summary.clone());
    let _ = write_json_atomic(&out_dir.join(SIMPLIFY_META_FILE), &dir_meta);

    {
        let mut st = lock_unpoisoned(&status);
        st.simplify_stage = Some("refining".to_string());
        st.simplify_selected_menu = Some(winner_menu.display.clone());
    }

    // Stage 3: Resume winning checkpoint on each board to target_exploit_pct & save atomically.
    let mut was_stopped = false;
    for (b, (flop, _)) in weighted_flops.iter().enumerate() {
        let fname = format!("{flop}.{ext}");
        let out_path = out_dir.join(&fname);
        if verified_skip[b] || (skip_existing && manifest.completed_boards[b] && out_path.exists()) {
            let bytes = std::fs::metadata(&out_path).map(|m| m.len()).unwrap_or(0);
            let mut st = lock_unpoisoned(&status);
            st.done += 1;
            st.skipped += 1;
            if let Some(item) = st.items.get_mut(b) {
                item.status = "skipped".to_string();
                item.bytes = bytes;
            }
            continue;
        }
        if stop.load(Ordering::Relaxed) {
            was_stopped = true;
            break;
        }

        let flop_t0 = Instant::now();
        {
            let mut st = lock_unpoisoned(&status);
            st.current_index = b + 1;
            st.current_flop = flop.clone();
            st.current_phase = "solving".to_string();
            if let Some(item) = st.items.get_mut(b) {
                item.status = "solving".to_string();
            }
        }

        let mut sr = spot_req.clone();
        sr.board = flop.clone();
        let orig_cfg = match sr.to_spot_config() {
            Ok(c) => c,
            Err(e) => {
                fail_batch(&status, &tmp_dir, &mut manifest, e);
                return;
            }
        };
        let eff_cfg = derive_effective_config(&orig_cfg, &s_cfg, root_street);
        let ckpt = checkpoint_path(&tmp_dir, b, winner_ci);
        let mut solver = if ckpt.exists() {
            match load_and_verify_checkpoint(
                &ckpt,
                flop,
                &eff_cfg,
                target,
                &winner_menu,
                &lines,
                storage,
            ) {
                Ok(s) => s,
                Err(e) => {
                    fail_batch(&status, &tmp_dir, &mut manifest, e);
                    return;
                }
            }
        } else if menus.len() == 1 {
            // Single-menu shortcut: no Stage 2 checkpoint was ever written.
            let node_cap = node_budget(cap_mb, &eff_cfg, storage);
            let (pruned_spot, _) =
                match build_pruned_spot(&eff_cfg, target, &winner_menu, &lines, Some(node_cap)) {
                    Ok(x) => x,
                    Err(e) => {
                        fail_batch(&status, &tmp_dir, &mut manifest, format!("{flop}: {e}"));
                        return;
                    }
                };
            let mut s = Solver::with_storage(Arc::new(pruned_spot), storage);
            s.positions = positions.clone();
            s
        } else {
            fail_batch(
                &status,
                &tmp_dir,
                &mut manifest,
                format!(
                    "{flop}: expected resume checkpoint '{}' is missing; refusing to silently rebuild from scratch",
                    ckpt.display()
                ),
            );
            return;
        };

        let t_ref = Instant::now();
        let status_eng = status.clone();
        let status_seen = status.clone();
        let out = solve_for_simplify(
            &mut solver,
            max_iterations,
            target_exploit_pct,
            max_seconds,
            &stop,
            true,
            &move |eng, _| {
                let mut st = lock_unpoisoned(&status_eng);
                st.current_engine = eng.to_string();
                if let Some(item) = st.items.get_mut(b) {
                    item.engine = eng.to_string();
                }
            },
            &move |it, pct| {
                let mut st = lock_unpoisoned(&status_seen);
                st.current_iter = it;
                st.current_exploit_pct = pct;
                if let Some(item) = st.items.get_mut(b) {
                    item.iterations = it;
                    item.exploit_pct = pct;
                }
            },
        );
        manifest.timing.refine_secs += t_ref.elapsed().as_secs_f64();
        manifest.timing.transfer_secs += out.transfer_secs;

        if let Some(err) = out.sync_error {
            // Do NOT overwrite the last valid checkpoint when GPU sync failed.
            drop(solver);
            fail_batch(
                &status,
                &tmp_dir,
                &mut manifest,
                format!("{flop}: GPU sync failed (previous checkpoint preserved): {err}"),
            );
            return;
        }
        if out.stopped {
            if let Err(e) = save_checkpoint_atomic(&mut solver, &ckpt) {
                drop(solver);
                fail_batch(
                    &status,
                    &tmp_dir,
                    &mut manifest,
                    format!("{flop}: failed to save checkpoint on stop: {e}"),
                );
                return;
            }
            drop(solver);
            was_stopped = true;
            break;
        }
        if out.timed_out {
            let ckpt_note = match save_checkpoint_atomic(&mut solver, &ckpt) {
                Ok(()) => "progress saved".to_string(),
                Err(e) => format!("checkpoint save failed: {e}"),
            };
            drop(solver);
            fail_batch(
                &status,
                &tmp_dir,
                &mut manifest,
                format!("{flop}: winner timed out at {:.4}% pot ({ckpt_note})", out.exploit_pct),
            );
            return;
        }
        if !out.reached_target {
            let ckpt_note = match save_checkpoint_atomic(&mut solver, &ckpt) {
                Ok(()) => "progress saved".to_string(),
                Err(e) => format!("checkpoint save failed: {e}"),
            };
            drop(solver);
            fail_batch(
                &status,
                &tmp_dir,
                &mut manifest,
                format!(
                    "{flop}: winner did not reach final target {:.4}% pot (reached {:.4}% pot; {ckpt_note})",
                    target_exploit_pct, out.exploit_pct
                ),
            );
            return;
        }
        let final_diag = solver.root_eval_diagnostics(target_idx);
        let pot = solver.spot.tree.config.starting_pot;
        let actual_pct = if final_diag.exploit_chips.is_finite() && pot > 0.0 {
            final_diag.exploit_chips / pot * 100.0
        } else {
            f64::NAN
        };
        if !actual_pct.is_finite() || actual_pct > target_exploit_pct + 1e-9 {
            drop(solver);
            fail_batch(
                &status,
                &tmp_dir,
                &mut manifest,
                format!(
                    "{flop}: exported accuracy {actual_pct:.4}% pot exceeds final target {target_exploit_pct:.4}% pot"
                ),
            );
            return;
        }

        {
            let mut st = lock_unpoisoned(&status);
            st.current_phase = "saving".to_string();
            if let Some(item) = st.items.get_mut(b) {
                item.status = "saving".to_string();
            }
        }
        let t_sv = Instant::now();
        let save_res = save_with_progress(&mut solver, &out_path.to_string_lossy(), mode, |_| {});
        manifest.timing.save_secs += t_sv.elapsed().as_secs_f64();
        drop(solver);

        match save_res.and_then(|_| verify_saved_output(&out_path)) {
            Ok(bytes) => {
                manifest.completed_boards[b] = true;
                dir_meta.completed_outputs.insert(fname, bytes);
                let _ = write_json_atomic(&out_dir.join(SIMPLIFY_META_FILE), &dir_meta);
                let _ = save_manifest(&tmp_dir, &manifest);
                let mut st = lock_unpoisoned(&status);
                st.done += 1;
                if let Some(item) = st.items.get_mut(b) {
                    item.status = "done".to_string();
                    item.bytes = bytes;
                    item.iterations = out.iterations;
                    item.exploit_pct = actual_pct;
                    item.engine = out.engine.to_string();
                    item.seconds = flop_t0.elapsed().as_secs_f64();
                }
            }
            Err(e) => {
                fail_batch(
                    &status,
                    &tmp_dir,
                    &mut manifest,
                    format!("{flop}: save/verify failed: {e}"),
                );
                return;
            }
        }
    }

    manifest.timing.total_secs += t_total.elapsed().as_secs_f64();
    if was_stopped {
        manifest.stage = "stopped".to_string();
        let _ = save_manifest(&tmp_dir, &manifest);
        let mut st = lock_unpoisoned(&status);
        st.running = false;
        st.stopping = false;
        st.current_phase = "stopped".to_string();
        st.simplify_stage = Some("stopped".to_string());
        st.simplify_timing = Some(manifest.timing.clone());
        return;
    }

    // All N boards completed and verified: clean up task-specific temp dir.
    manifest.stage = "done".to_string();
    let _ = std::fs::remove_dir_all(&tmp_dir);
    if let Some(parent) = tmp_dir.parent() {
        let _ = std::fs::remove_dir(parent); // removes .simplify_tmp only if empty
    }

    let mut st = lock_unpoisoned(&status);
    st.running = false;
    st.stopping = false;
    st.current_phase = "done".to_string();
    st.simplify_stage = Some("done".to_string());
    st.simplify_selected_menu = Some(winner_menu.display.clone());
    st.simplify_timing = Some(manifest.timing.clone());
    st.simplify_temp_dir = None;
    if let Some(t0) = *lock_unpoisoned(&started_at) {
        st.elapsed_secs = t0.elapsed().as_secs_f64();
    }
}
