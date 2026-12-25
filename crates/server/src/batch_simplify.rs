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

/// Records the target position and fingerprint owning a batch output directory,
/// preventing opposite-position or incompatible runs from mixing/overwriting.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SimplifyDirMeta {
    pub fingerprint: String,
    pub target: SimplifyTarget,
    pub position: String,
    pub selected_menu: Option<SimplifyMenuSummary>,
}

/// Persistent resume manifest stored inside `<output_dir>/.simplify_tmp/<fingerprint>/manifest.json`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BatchSimplifyManifest {
    pub fingerprint: String,
    pub app_version: String,
    pub target: SimplifyTarget,
    pub position: String,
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
    /// Per-board compare EVs: `compare_evs[b]` is `Some(vec_len_shortlisted)`? Stored as `[shortlist_idx][board_idx]`.
    pub compare_evs: Vec<Vec<Option<f64>>>,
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
    app_version_tag().hash(&mut h);
    simplify.target.label().hash(&mut h);
    simplify.keep.hash(&mut h);
    simplify.allow_temp_add_allin.hash(&mut h);
    simplify.allow_temp_no_donk.hash(&mut h);
    save_mode.as_str().hash(&mut h);
    target_exploit_pct.to_bits().hash(&mut h);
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

fn load_or_create_manifest(
    tmp_dir: &Path,
    fingerprint: &str,
    simplify: &SimplifyConfig,
    position: &str,
    root_street: u8,
    weighted_flops: &[(String, f64)],
    norm_weights: &[f64],
    target_exploit_pct: f64,
    mode: DispatchSaveMode,
) -> Result<BatchSimplifyManifest, String> {
    let manifest_path = tmp_dir.join("manifest.json");
    if manifest_path.exists() {
        let text = std::fs::read_to_string(&manifest_path)
            .map_err(|e| format!("cannot read manifest: {e}"))?;
        let m: BatchSimplifyManifest =
            serde_json::from_str(&text).map_err(|e| format!("invalid manifest: {e}"))?;
        if m.fingerprint != fingerprint {
            return Err(format!(
                "resume manifest fingerprint mismatch ({} != {fingerprint})",
                m.fingerprint
            ));
        }
        return Ok(m);
    }
    let n = weighted_flops.len();
    Ok(BatchSimplifyManifest {
        fingerprint: fingerprint.to_string(),
        app_version: app_version_tag(),
        target: simplify.target,
        position: position.to_string(),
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

    // Claim directory ownership meta before writing any final outputs.
    let dir_meta = SimplifyDirMeta {
        fingerprint: fingerprint.clone(),
        target,
        position: pos_label.clone(),
        selected_menu: None,
    };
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

                if out.stopped {
                    manifest.stage = "stopped".to_string();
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
                        format!("{flop}: Full screening timed out at {:.2}% pot", out.exploit_pct),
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
                    scores.push(full_solver.rbr_ev(target_idx, masks));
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
            manifest.stage = "comparing".to_string();
        }
        if manifest.compare_evs.len() != manifest.shortlisted.len() {
            manifest.compare_evs = vec![vec![None; n_boards]; manifest.shortlisted.len()];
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

                let ev = cand_solver.avg_root_ev(target_idx);
                let ckpt = checkpoint_path(&tmp_dir, b, ci);
                let t_sv = Instant::now();
                let save_res = cand_solver.save(&ckpt.to_string_lossy());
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
    let _ = write_json_atomic(
        &out_dir.join(SIMPLIFY_META_FILE),
        &SimplifyDirMeta {
            fingerprint: fingerprint.clone(),
            target,
            position: pos_label.clone(),
            selected_menu: Some(winner_summary.clone()),
        },
    );

    {
        let mut st = lock_unpoisoned(&status);
        st.simplify_stage = Some("refining".to_string());
        st.simplify_selected_menu = Some(winner_menu.display.clone());
    }

    // Stage 3: Resume winning checkpoint on each board to target_exploit_pct & save atomically.
    let mut was_stopped = false;
    for (b, (flop, _)) in weighted_flops.iter().enumerate() {
        let out_path = out_dir.join(format!("{flop}.{ext}"));
        if manifest.completed_boards[b] && out_path.exists() {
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
        if skip_existing && out_path.exists() && manifest.completed_boards[b] {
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

        let ckpt = checkpoint_path(&tmp_dir, b, winner_ci);
        let mut solver = if ckpt.exists() {
            match Solver::load_with_storage(&ckpt.to_string_lossy(), storage) {
                Ok(s) => s,
                Err(e) => {
                    fail_batch(
                        &status,
                        &tmp_dir,
                        &mut manifest,
                        format!("{flop}: failed to load checkpoint: {e}"),
                    );
                    return;
                }
            }
        } else {
            // Single-menu shortcut: build pruned spot directly.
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

        if out.stopped {
            // Save partial progress back into checkpoint so resume continues cleanly!
            let _ = solver.save(&ckpt.to_string_lossy());
            drop(solver);
            was_stopped = true;
            break;
        }
        if out.timed_out {
            let _ = solver.save(&ckpt.to_string_lossy());
            drop(solver);
            fail_batch(
                &status,
                &tmp_dir,
                &mut manifest,
                format!("{flop}: winner timed out at {:.2}% pot", out.exploit_pct),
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
                let _ = save_manifest(&tmp_dir, &manifest);
                let mut st = lock_unpoisoned(&status);
                st.done += 1;
                if let Some(item) = st.items.get_mut(b) {
                    item.status = "done".to_string();
                    item.bytes = bytes;
                    item.iterations = out.iterations;
                    item.exploit_pct = out.exploit_pct;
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
