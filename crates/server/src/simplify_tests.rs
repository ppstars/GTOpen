//! Integration tests for single-sided automatic bet sizing simplification
//! (single-spot HTTP handlers + weighted multi-board batch simplification).

use std::sync::Arc;

use axum::{extract::State, http::StatusCode, Json};
use solver::{cfr::Solver, simplify::SimplifyTarget};

use crate::{
    batch_simplify::{check_dir_conflict, compute_fingerprint},
    batch_solve::{self, BatchStartRequest},
    save_dispatch::DispatchSaveMode,
    simplify_job::{self, SimplifyPreflightRequest, SimplifyRequest, SimplifyStartRequest},
    AppState, SizesRequest, SpotRequest,
};

fn test_spot(board: &str) -> SpotRequest {
    SpotRequest {
            seven_deuce: Default::default(),
            side_gains: Default::default(),
        board: board.to_string(),
        range_oop: "AA,KK,QQ,AKs,AQs,KQs".to_string(),
        range_ip: "AA,KK,QQ,JJ,AQs,AJs,KQs".to_string(),
        starting_pot: 20.0,
        effective_stack: 60.0,
        rake_pct: 0.0,
        rake_cap: 0.0,
        allin_threshold: 85.0,
        add_allin: true,
        max_raises: 1,
        oop: vec![
            SizesRequest { bet: "33 75".into(), raise: "60".into(), donk: "".into() },
            SizesRequest { bet: "50 75".into(), raise: "60".into(), donk: "".into() },
            SizesRequest { bet: "50 75 100".into(), raise: "60".into(), donk: "".into() },
        ],
        ip: vec![
            SizesRequest { bet: "33 75".into(), raise: "60".into(), donk: "".into() },
            SizesRequest { bet: "50 75".into(), raise: "60".into(), donk: "".into() },
            SizesRequest { bet: "50 75 100".into(), raise: "60".into(), donk: "".into() },
        ],
        icm: None,
        positions: Some(["UTG".into(), "BTN".into()]),
        lines: vec![],
    }
}

async fn wait_simplify_done(state: &Arc<AppState>) -> simplify_job::SimplifyStatus {
    for _ in 0..600 {
        let st = simplify_job::status(State(state.clone())).await.0;
        if !st.running {
            return st;
        }
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;
    }
    panic!("simplify job timed out");
}

async fn wait_batch_done(state: &Arc<AppState>) -> batch_solve::BatchStatus {
    for _ in 0..1200 {
        let st = batch_solve::status(State(state.clone())).await.0;
        if !st.running {
            return st;
        }
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;
    }
    panic!("batch simplify job timed out");
}

#[tokio::test]
async fn single_spot_simplify_river_preflight_start_save_reload_resolve() {
    let state = Arc::new(AppState::default());
    let spot = test_spot("AcKd7s5h2c");
    let simp = SimplifyRequest {
        target: SimplifyTarget::Ip,
        keep: [1, 1, 2],
        allow_temp_add_allin: false,
        allow_temp_no_donk: false,
    };

    let pre = simplify_job::preflight(
        State(state.clone()),
        Json(SimplifyPreflightRequest {
            spot: spot.clone(),
            simplify: simp.clone(),
            target_exploit_pct: Some(1.0),
        }),
    )
    .await
    .unwrap()
    .0;
    assert!(pre.report.ok, "preflight issues: {:?}", pre.report.issues);
    assert_eq!(pre.report.candidate_count, 3); // C(3, 2) = 3
    assert!(pre.report.direct_compare);

    let _ = simplify_job::start(
        State(state.clone()),
        Json(SimplifyStartRequest {
            spot: spot.clone(),
            simplify: simp,
            target_exploit_pct: Some(1.0),
            max_iterations: Some(40),
            max_seconds: Some(30.0),
        }),
    )
    .await
    .unwrap();

    let done = wait_simplify_done(&state).await;
    assert_eq!(done.stage, "done", "unexpected stage: {} ({})", done.stage, done.error);
    let sel = done.selected.expect("selected menu missing");
    assert_eq!(sel.target, SimplifyTarget::Ip);
    assert_eq!(sel.position, "BTN");
    assert!(sel.allin_kept);
    assert_eq!(sel.selected_sizes[2].len(), 2);

    // Installed session has pruned IP and unchanged OOP!
    let status = state.status.lock().unwrap().clone();
    let sr = status.spot_request.expect("spot_request missing");
    assert_eq!(sr.oop[2].bet, "50 75 100");
    assert_ne!(sr.ip[2].bet, "50 75 100");
    assert_eq!(sr.positions, Some(["UTG".into(), "BTN".into()]));

    // Save -> reload in fresh Solver -> RE-SOLVE continues iteration
    let tmp = std::env::temp_dir().join(format!("gtopen-simp-srv-{}.gto", std::process::id()));
    let it_before = {
        let sess = state.session.lock().unwrap();
        let mut solver = sess.as_ref().unwrap().solver.lock().unwrap();
        solver.save(tmp.to_str().unwrap()).unwrap();
        solver.iteration
    };
    let mut reloaded = Solver::load(tmp.to_str().unwrap()).unwrap();
    let _ = std::fs::remove_file(&tmp);
    assert_eq!(reloaded.iteration, it_before);
    assert_eq!(reloaded.positions, Some(["UTG".into(), "BTN".into()]));
    reloaded.iterate();
    assert_eq!(reloaded.iteration, it_before + 1);
}

#[tokio::test]
async fn batch_simplify_two_flop_boards_shared_menu_and_conflict_protection() {
    let dir = std::env::temp_dir().join(format!("gtopen-bsimp-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let state = Arc::new(AppState::default());
    let mut spot = test_spot("AcKd7s");
    spot.range_oop = "AA,KK".into();
    spot.range_ip = "QQ,JJ".into();
    spot.oop = vec![
        SizesRequest { bet: "50 100".into(), raise: "60".into(), donk: "".into() },
        SizesRequest { bet: "50".into(), raise: "60".into(), donk: "".into() },
        SizesRequest { bet: "50".into(), raise: "60".into(), donk: "".into() },
    ];
    spot.ip = vec![
        SizesRequest { bet: "50 100".into(), raise: "60".into(), donk: "".into() },
        SizesRequest { bet: "50".into(), raise: "60".into(), donk: "".into() },
        SizesRequest { bet: "50".into(), raise: "60".into(), donk: "".into() },
    ];
    let simp_ip = SimplifyRequest {
        target: SimplifyTarget::Ip,
        keep: [1, 1, 1],
        allow_temp_add_allin: false,
        allow_temp_no_donk: false,
    };

    let req = BatchStartRequest {
        name: "test_bsimp".into(),
        spot: spot.clone(),
        flops: Some(vec!["AcKd7s:1.0".into(), "QsJh9d:3.0".into()]),
        subset: None,
        output_dir: Some(dir.to_string_lossy().to_string()),
        save_mode: Some("full_gto".into()),
        target_exploit_pct: 2.0,
        max_iterations: Some(120),
        max_seconds: Some(60.0),
        skip_existing: true,
        simplify: Some(simp_ip.clone()),
    };

    let _ = batch_solve::start(State(state.clone()), Json(req)).await.unwrap();
    let done = wait_batch_done(&state).await;
    assert_eq!(done.current_phase, "done", "batch error: {}", done.error);
    assert_eq!(done.done, 2);
    assert!(done.simplify_selected_menu.is_some());
    assert!(done.simplify_temp_dir.is_none());

    // Verify N=2 final files and temp dir cleaned up.
    let f1 = dir.join("AcKd7s.gto");
    let f2 = dir.join("QsJh9d.gto");
    assert!(f1.exists() && f2.exists());
    assert!(!dir.join(".simplify_tmp").exists());

    // Both saved files share the exact same target (IP) pruned bet sizes & full OOP sizes.
    let s1 = Solver::load(f1.to_str().unwrap()).unwrap();
    let s2 = Solver::load(f2.to_str().unwrap()).unwrap();
    assert_eq!(s1.spot.config.tree.ip[0].bet, s2.spot.config.tree.ip[0].bet);
    assert_eq!(s1.spot.config.tree.ip[0].bet.len(), 1);
    assert_eq!(s1.spot.config.tree.oop[0].bet.len(), 2);
    assert_eq!(s2.spot.config.tree.oop[0].bet.len(), 2);

    // Opposite position into same output directory must be refused with 409 CONFLICT.
    let simp_oop = SimplifyRequest {
        target: SimplifyTarget::Oop,
        keep: [1, 1, 1],
        allow_temp_add_allin: false,
        allow_temp_no_donk: false,
    };
    let conflict_req = BatchStartRequest {
        name: "test_bsimp_oop".into(),
        spot: spot.clone(),
        flops: Some(vec!["AcKd7s:1.0".into(), "QsJh9d:3.0".into()]),
        subset: None,
        output_dir: Some(dir.to_string_lossy().to_string()),
        save_mode: Some("full_gto".into()),
        target_exploit_pct: 2.0,
        max_iterations: Some(120),
        max_seconds: Some(60.0),
        skip_existing: true,
        simplify: Some(simp_oop.clone()),
    };
    let err = batch_solve::start(State(state.clone()), Json(conflict_req))
        .await
        .unwrap_err();
    assert_eq!(err.0, StatusCode::CONFLICT);

    let fp_oop = compute_fingerprint(
        &spot,
        &simp_oop,
        &[("AcKd7s".into(), 1.0), ("QsJh9d".into(), 3.0)],
        2.0,
        DispatchSaveMode::FullGto,
    );
    assert!(check_dir_conflict(&dir, &fp_oop, SimplifyTarget::Oop).is_err());

    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn simplify_preserves_33_331_vs_33_332_in_winner_spot_request() {
    let state = Arc::new(AppState::default());
    let mut spot = test_spot("AcKd7s5h2c");
    spot.ip[2].bet = "33.331 33.332".into();
    let simp = SimplifyRequest {
        target: SimplifyTarget::Ip,
        keep: [1, 1, 1],
        allow_temp_add_allin: false,
        allow_temp_no_donk: false,
    };

    let pre = simplify_job::preflight(
        State(state.clone()),
        Json(SimplifyPreflightRequest {
            spot: spot.clone(),
            simplify: simp.clone(),
            target_exploit_pct: Some(1.0),
        }),
    )
    .await
    .unwrap()
    .0;
    assert!(pre.report.ok, "preflight issues: {:?}", pre.report.issues);
    assert_eq!(pre.report.candidate_count, 2);

    let _ = simplify_job::start(
        State(state.clone()),
        Json(SimplifyStartRequest {
            spot: spot.clone(),
            simplify: simp,
            target_exploit_pct: Some(1.0),
            max_iterations: Some(40),
            max_seconds: Some(30.0),
        }),
    )
    .await
    .unwrap();

    let done = wait_simplify_done(&state).await;
    assert_eq!(done.stage, "done", "unexpected stage: {} ({})", done.stage, done.error);
    let status = state.status.lock().unwrap().clone();
    let sr = status.spot_request.expect("spot_request missing");
    assert!(
        sr.ip[2].bet == "33.331" || sr.ip[2].bet == "33.332",
        "expected exact 33.331 or 33.332 in spot_request, got {:?}",
        sr.ip[2].bet
    );
}

#[test]
fn batch_manifest_rejects_old_schema_or_mismatched_fingerprint() {
    use crate::batch_simplify::{load_manifest_checked, BatchSimplifyManifest};
    let dir = std::env::temp_dir().join(format!("gtopen-bsimp-schema-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let manifest_path = dir.join("manifest.json");

    let old_manifest = serde_json::json!({
        "fingerprint": "0123456789abcdef",
        "app_version": "1.73.0",
        "target": "ip",
        "position": "BTN",
        "keep": [1, 1, 1],
        "allow_temp_add_allin": false,
        "allow_temp_no_donk": false,
        "root_street": 0,
        "flops": ["AcKd7s"],
        "raw_weights": [1.0],
        "norm_weights": [1.0],
        "target_exploit_pct": 1.0,
        "save_mode": "full_gto",
        "stage": "scoring",
        "active_streets": [true, false, false],
        "menus": [],
        "rbr_scores": [null],
        "shortlisted": [],
        "compare_evs": [],
        "winner_shortlist_idx": null,
        "completed_boards": [false],
        "timing": {
            "full_secs": 0.0,
            "rbr_secs": 0.0,
            "compare_secs": 0.0,
            "refine_secs": 0.0,
            "transfer_secs": 0.0,
            "save_secs": 0.0,
            "total_secs": 0.0
        },
        "error": ""
    });
    std::fs::write(&manifest_path, serde_json::to_string_pretty(&old_manifest).unwrap()).unwrap();
    assert!(
        load_manifest_checked(&dir, "0123456789abcdef").is_err(),
        "old schema manifest without schema_version must be rejected"
    );

    let _: Option<BatchSimplifyManifest> = None;
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn single_spot_simplify_raked_river_end_to_end_and_no_zero_sum_bounds() {
    let state = Arc::new(AppState::default());
    let mut spot = test_spot("AcKd7s5h2c");
    spot.rake_pct = 5.0;
    spot.rake_cap = 50.0;
    let simp = SimplifyRequest {
        target: SimplifyTarget::Ip,
        keep: [1, 1, 2],
        allow_temp_add_allin: false,
        allow_temp_no_donk: false,
    };

    let pre = simplify_job::preflight(
        State(state.clone()),
        Json(SimplifyPreflightRequest {
            spot: spot.clone(),
            simplify: simp.clone(),
            target_exploit_pct: Some(1.0),
        }),
    )
    .await
    .unwrap()
    .0;
    assert!(pre.report.ok, "raked preflight rejected: {:?}", pre.report.issues);
    assert_eq!(pre.report.rake_pct, 0.05);
    assert_eq!(pre.report.rake_cap, 50.0);

    let _ = simplify_job::start(
        State(state.clone()),
        Json(SimplifyStartRequest {
            spot: spot.clone(),
            simplify: simp,
            target_exploit_pct: Some(1.0),
            max_iterations: Some(60),
            max_seconds: Some(30.0),
        }),
    )
    .await
    .unwrap();

    let done = wait_simplify_done(&state).await;
    assert_eq!(done.stage, "done", "unexpected stage: {} ({})", done.stage, done.error);
    assert!(done.is_raked, "expected is_raked = true");
    assert_eq!(done.rake_pct, 5.0);
    assert_eq!(done.rake_cap, 50.0);
    assert!(done.compare_indistinguishable.is_none(), "raked game must NOT emit compare_indistinguishable");
    assert!(done.final_lower_ev.is_none(), "raked game must NOT emit final_lower_ev");
    assert!(done.final_upper_ev.is_none(), "raked game must NOT emit final_upper_ev");
    assert!(done.final_br_self.is_some() && done.final_br_opp.is_some());
    assert!(done.final_gain_self.is_some() && done.final_gain_opp.is_some());
    for c in &done.shortlisted {
        assert!(c.compare_lower_ev.is_none(), "raked shortlisted must NOT emit lower bound");
        assert!(c.compare_upper_ev.is_none(), "raked shortlisted must NOT emit upper bound");
    }

    // Save -> reload -> RE-SOLVE preserves exact rake_pct and rake_cap.
    let tmp = std::env::temp_dir().join(format!("gtopen-simp-raked-{}.gto", std::process::id()));
    let it_before = {
        let sess = state.session.lock().unwrap();
        let mut solver = sess.as_ref().unwrap().solver.lock().unwrap();
        assert_eq!(solver.spot.config.tree.rake_pct, 0.05);
        assert_eq!(solver.spot.config.tree.rake_cap, 50.0);
        solver.save(tmp.to_str().unwrap()).unwrap();
        solver.iteration
    };
    let mut reloaded = Solver::load(tmp.to_str().unwrap()).unwrap();
    let _ = std::fs::remove_file(&tmp);
    assert_eq!(reloaded.spot.config.tree.rake_pct, 0.05);
    assert_eq!(reloaded.spot.config.tree.rake_cap, 50.0);
    reloaded.iterate();
    assert_eq!(reloaded.iteration, it_before + 1);
}

#[test]
fn batch_simplify_raked_fingerprint_distinguishes_rake_and_cap() {
    let base = test_spot("AcKd7s");
    let simp = SimplifyRequest {
        target: SimplifyTarget::Ip,
        keep: [1, 1, 1],
        allow_temp_add_allin: false,
        allow_temp_no_donk: false,
    };
    let flops = vec![("AcKd7s".to_string(), 1.0)];
    let fp_zero = compute_fingerprint(&base, &simp, &flops, 1.0, DispatchSaveMode::FullGto);

    let mut raked_50 = base.clone();
    raked_50.rake_pct = 5.0;
    raked_50.rake_cap = 50.0;
    let fp_5_50 = compute_fingerprint(&raked_50, &simp, &flops, 1.0, DispatchSaveMode::FullGto);

    let mut raked_uncap = base.clone();
    raked_uncap.rake_pct = 5.0;
    raked_uncap.rake_cap = 0.0;
    let fp_5_0 = compute_fingerprint(&raked_uncap, &simp, &flops, 1.0, DispatchSaveMode::FullGto);

    let mut zero_cap = base.clone();
    zero_cap.rake_pct = 0.0;
    zero_cap.rake_cap = 50.0;
    let fp_0_50 = compute_fingerprint(&zero_cap, &simp, &flops, 1.0, DispatchSaveMode::FullGto);

    assert_ne!(fp_zero, fp_5_50);
    assert_ne!(fp_5_50, fp_5_0);
    assert_ne!(fp_zero, fp_0_50);
}

#[tokio::test]
async fn p0_1_batch_rerun_overwrite_and_unowned_file_protection() {
    use crate::batch_simplify::check_existing_outputs;
    let dir = std::env::temp_dir().join(format!("gtopen-bsimp-p01-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let mut spot = test_spot("AcKd7s");
    spot.range_oop = "AA,KK".into();
    spot.range_ip = "QQ,JJ".into();
    spot.oop = vec![
        SizesRequest { bet: "50".into(), raise: "60".into(), donk: "".into() },
        SizesRequest { bet: "50".into(), raise: "60".into(), donk: "".into() },
        SizesRequest { bet: "50".into(), raise: "60".into(), donk: "".into() },
    ];
    spot.ip = spot.oop.clone();
    let simp = SimplifyRequest {
        target: SimplifyTarget::Ip,
        keep: [1, 1, 1],
        allow_temp_add_allin: false,
        allow_temp_no_donk: false,
    };
    let flops = vec![("AcKd7s".to_string(), 1.0)];
    let fp = compute_fingerprint(&spot, &simp, &flops, 2.0, DispatchSaveMode::FullGto);

    // 1. Unowned same-name file without metadata MUST be refused.
    let unowned = dir.join("AcKd7s.gto");
    std::fs::write(&unowned, b"GTOSOLVE4\n0123456789abcdef").unwrap();
    let orig_bytes = std::fs::read(&unowned).unwrap();
    assert!(check_existing_outputs(&dir, &fp, SimplifyTarget::Ip, &flops, "gto", true).is_err());
    assert!(check_existing_outputs(&dir, &fp, SimplifyTarget::Ip, &flops, "gto", false).is_err());
    assert_eq!(std::fs::read(&unowned).unwrap(), orig_bytes);
    let _ = std::fs::remove_file(&unowned);

    // 2. Run real batch once (single menu).
    let state = Arc::new(AppState::default());
    let req = BatchStartRequest {
        name: "p01".into(),
        spot: spot.clone(),
        flops: Some(vec!["AcKd7s:1.0".into()]),
        subset: None,
        output_dir: Some(dir.to_string_lossy().to_string()),
        save_mode: Some("full_gto".into()),
        target_exploit_pct: 2.0,
        max_iterations: Some(120),
        max_seconds: Some(60.0),
        skip_existing: true,
        simplify: Some(simp.clone()),
    };
    let _ = batch_solve::start(State(state.clone()), Json(req)).await.unwrap();
    let done = wait_batch_done(&state).await;
    assert_eq!(done.current_phase, "done", "batch error: {}", done.error);
    let saved_mtime = std::fs::metadata(&unowned).unwrap().modified().unwrap();
    let saved_bytes = std::fs::read(&unowned).unwrap();

    // 3. Re-run with skip_existing=true skips without touching bytes/mtime.
    let skipped = check_existing_outputs(&dir, &fp, SimplifyTarget::Ip, &flops, "gto", true).unwrap();
    assert_eq!(skipped, vec![true]);
    assert_eq!(std::fs::metadata(&unowned).unwrap().modified().unwrap(), saved_mtime);
    assert_eq!(std::fs::read(&unowned).unwrap(), saved_bytes);

    // 4. Re-run with skip_existing=false refuses overwrite without touching bytes/mtime.
    assert!(check_existing_outputs(&dir, &fp, SimplifyTarget::Ip, &flops, "gto", false).is_err());
    assert_eq!(std::fs::metadata(&unowned).unwrap().modified().unwrap(), saved_mtime);
    assert_eq!(std::fs::read(&unowned).unwrap(), saved_bytes);

    // 5. Corrupted file with matching metadata MUST be refused.
    std::fs::write(&unowned, b"corrupt").unwrap();
    assert!(check_existing_outputs(&dir, &fp, SimplifyTarget::Ip, &flops, "gto", true).is_err());

    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn p0_3_session_gen_prevents_stale_overwrite_and_p1_4_rejects_unmet_final_target() {
    let state = Arc::new(AppState::default());
    let mut spot = test_spot("AcKd7s5h2c");
    spot.ip[2].bet = "50".into(); // single menu shortcut
    let simp = SimplifyRequest {
        target: SimplifyTarget::Ip,
        keep: [1, 1, 1],
        allow_temp_add_allin: false,
        allow_temp_no_donk: false,
    };

    // P1-4: single-menu + ultra-strict target (0.001%) + max_iterations=1 MUST fail cleanly!
    let _ = simplify_job::start(
        State(state.clone()),
        Json(SimplifyStartRequest {
            spot: spot.clone(),
            simplify: simp.clone(),
            target_exploit_pct: Some(0.001),
            max_iterations: Some(1),
            max_seconds: Some(30.0),
        }),
    )
    .await
    .unwrap();
    let done = wait_simplify_done(&state).await;
    assert_eq!(done.stage, "error", "unmet final target must NOT succeed (got {})", done.stage);
    assert!(done.error.contains("did not reach"), "unexpected error: {}", done.error);
    assert!(state.session.lock().unwrap().is_none(), "unmet simplify must NOT install session");

    // P0-3: install_session_if_gen rejects stale generation and preserves newer session.
    let g0 = state.session_gen.load(std::sync::atomic::Ordering::SeqCst);
    let dummy_spot = Arc::new(solver::game::Spot::new(spot.to_spot_config().unwrap()).unwrap());
    let s1 = crate::Session {
        solver: Arc::new(std::sync::Mutex::new(Solver::new(dummy_spot.clone()))),
        stop: Arc::new(std::sync::atomic::AtomicBool::new(false)),
        worker: None,
        lock_gen: Arc::new(std::sync::atomic::AtomicU64::new(0)),
    };
    crate::install_session(
        &state,
        s1,
        crate::StatusInfo { state: "done".into(), iteration: 99, ..Default::default() },
    );
    let s_stale = crate::Session {
        solver: Arc::new(std::sync::Mutex::new(Solver::new(dummy_spot))),
        stop: Arc::new(std::sync::atomic::AtomicBool::new(false)),
        worker: None,
        lock_gen: Arc::new(std::sync::atomic::AtomicU64::new(0)),
    };
    assert!(crate::install_session_if_gen(
        &state,
        g0,
        s_stale,
        crate::StatusInfo { state: "done".into(), iteration: 1, ..Default::default() },
    )
    .is_err());
    assert_eq!(state.status.lock().unwrap().iteration, 99, "newer session must remain intact");
}

#[tokio::test]
async fn p1_4_batch_unmet_final_target_fails_without_publishing() {
    let dir = std::env::temp_dir().join(format!("gtopen-bsimp-p14-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let state = Arc::new(AppState::default());
    let mut spot = test_spot("AcKd7s");
    spot.range_oop = "AA,KK".into();
    spot.range_ip = "QQ,JJ".into();
    spot.ip[0].bet = "50".into(); // single menu
    spot.ip[1].bet = "50".into();
    spot.ip[2].bet = "50".into();
    let req = BatchStartRequest {
        name: "p14".into(),
        spot,
        flops: Some(vec!["AcKd7s:1.0".into()]),
        subset: None,
        output_dir: Some(dir.to_string_lossy().to_string()),
        save_mode: Some("full_gto".into()),
        target_exploit_pct: 0.001,
        max_iterations: Some(1),
        max_seconds: Some(30.0),
        skip_existing: true,
        simplify: Some(SimplifyRequest {
            target: SimplifyTarget::Ip,
            keep: [1, 1, 1],
            allow_temp_add_allin: false,
            allow_temp_no_donk: false,
        }),
    };
    let _ = batch_solve::start(State(state.clone()), Json(req)).await.unwrap();
    let done = wait_batch_done(&state).await;
    assert_eq!(done.current_phase, "error", "unmet batch target must fail");
    assert!(done.error.contains("did not reach"), "unexpected error: {}", done.error);
    assert!(!dir.join("AcKd7s.gto").exists(), "must NOT publish unmet final output");
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn p0_2_checkpoint_swap_truncation_and_deletion_rejected() {
    let dir = std::env::temp_dir().join(format!("gtopen-bsimp-p02-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let mut spot = test_spot("AcKd7s");
    spot.range_oop = "AA,KK".into();
    spot.range_ip = "QQ,JJ".into();
    spot.oop = vec![
        SizesRequest { bet: "50 100".into(), raise: "60".into(), donk: "".into() },
        SizesRequest { bet: "50".into(), raise: "60".into(), donk: "".into() },
        SizesRequest { bet: "50".into(), raise: "60".into(), donk: "".into() },
    ];
    spot.ip = spot.oop.clone();
    let simp = SimplifyRequest {
        target: SimplifyTarget::Ip,
        keep: [1, 1, 1],
        allow_temp_add_allin: false,
        allow_temp_no_donk: false,
    };

    // Run once with strict final target so Stage 2 writes checkpoints for both boards, then Stage 3 fails cleanly.
    // Note: use a flop with slightly wider range so 120 iterations cannot reach 0.00001%.
    let state = Arc::new(AppState::default());
    let mut req = BatchStartRequest {
        name: "p02".into(),
        spot: spot.clone(),
        flops: Some(vec!["AcKd7s:1.0".into(), "QsJh9d:1.0".into()]),
        subset: None,
        output_dir: Some(dir.to_string_lossy().to_string()),
        save_mode: Some("full_gto".into()),
        target_exploit_pct: 0.00001,
        max_iterations: Some(120),
        max_seconds: Some(60.0),
        skip_existing: true,
        simplify: Some(simp.clone()),
    };
    req.spot.range_oop = "AA,KK,QQ,JJ".into();
    req.spot.range_ip = "AA,KK,QQ,JJ,TT".into();
    let _ = batch_solve::start(State(state.clone()), Json(req.clone())).await.unwrap();
    let done = wait_batch_done(&state).await;
    assert_eq!(done.current_phase, "error");
    let tmp_str = done.simplify_temp_dir.expect("temp dir kept for resume");
    let tmp_dir = std::path::PathBuf::from(tmp_str);
    let manifest_text = std::fs::read_to_string(tmp_dir.join("manifest.json")).unwrap();
    let m: crate::batch_simplify::BatchSimplifyManifest = serde_json::from_str(&manifest_text).unwrap();
    let wci = m.winner_shortlist_idx.expect("winner frozen before stage 3");
    let c0 = tmp_dir.join(format!("ckpt_b0_c{wci}.gto"));
    let c1 = tmp_dir.join(format!("ckpt_b1_c{wci}.gto"));
    assert!(c0.exists() && c1.exists());
    let b0 = std::fs::read(&c0).unwrap();
    let b1 = std::fs::read(&c1).unwrap();

    // 1. Swapping the two valid checkpoints in the same batch MUST be rejected!
    std::fs::write(&c0, &b1).unwrap();
    std::fs::write(&c1, &b0).unwrap();
    let _ = batch_solve::start(State(state.clone()), Json(req.clone())).await.unwrap();
    let d_swap = wait_batch_done(&state).await;
    assert_eq!(d_swap.current_phase, "error");
    assert!(
        d_swap.error.contains("board mismatch"),
        "expected board mismatch on swapped checkpoints, got: {}",
        d_swap.error
    );

    // 2. Truncated checkpoint MUST be rejected!
    std::fs::write(&c0, &b0[..32]).unwrap();
    std::fs::write(&c1, &b1).unwrap();
    let _ = batch_solve::start(State(state.clone()), Json(req.clone())).await.unwrap();
    let d_trunc = wait_batch_done(&state).await;
    assert_eq!(d_trunc.current_phase, "error");
    assert!(
        d_trunc.error.contains("failed to load checkpoint"),
        "expected load failure on truncated checkpoint, got: {}",
        d_trunc.error
    );

    // 3. Deleted expected checkpoint MUST be rejected (no silent rebuild)!
    let _ = std::fs::remove_file(&c0);
    let _ = batch_solve::start(State(state.clone()), Json(req)).await.unwrap();
    let d_del = wait_batch_done(&state).await;
    assert_eq!(d_del.current_phase, "error");
    assert!(
        d_del.error.contains("missing") || d_del.error.contains("refusing"),
        "expected missing checkpoint error, got: {}",
        d_del.error
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn p1_6_dual_board_reload_and_continue_zero_and_raked() {
    for (label, rake_pct, rake_cap) in [("zero", 0.0, 0.0), ("raked", 5.0, 50.0)] {
        let dir = std::env::temp_dir().join(format!("gtopen-bsimp-rl-{label}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let mut spot = test_spot("AcKd7s");
        spot.range_oop = "AA,KK".into();
        spot.range_ip = "QQ,JJ".into();
        spot.rake_pct = rake_pct;
        spot.rake_cap = rake_cap;
        spot.oop = vec![
            SizesRequest { bet: "50 100".into(), raise: "60".into(), donk: "".into() },
            SizesRequest { bet: "50".into(), raise: "60".into(), donk: "".into() },
            SizesRequest { bet: "50".into(), raise: "60".into(), donk: "".into() },
        ];
        spot.ip = spot.oop.clone();
        let state = Arc::new(AppState::default());
        let req = BatchStartRequest {
            name: format!("rl_{label}"),
            spot: spot.clone(),
            flops: Some(vec!["AcKd7s:90.0".into(), "QsJh9d:10.0".into()]),
            subset: None,
            output_dir: Some(dir.to_string_lossy().to_string()),
            save_mode: Some("full_gto".into()),
            target_exploit_pct: 2.0,
            max_iterations: Some(160),
            max_seconds: Some(60.0),
            skip_existing: true,
            simplify: Some(SimplifyRequest {
                target: SimplifyTarget::Ip,
                keep: [1, 1, 1],
                allow_temp_add_allin: false,
                allow_temp_no_donk: false,
            }),
        };
        let _ = batch_solve::start(State(state.clone()), Json(req)).await.unwrap();
        let done = wait_batch_done(&state).await;
        assert_eq!(done.current_phase, "done", "{label} batch error: {}", done.error);

        let mut saved_ip_bet = None;
        for board in ["AcKd7s", "QsJh9d"] {
            let p = dir.join(format!("{board}.gto"));
            let mut s = Solver::load(p.to_str().unwrap()).unwrap();
            assert_eq!(s.spot.config.tree.rake_pct, rake_pct / 100.0);
            assert_eq!(s.spot.config.tree.rake_cap, rake_cap);
            assert_eq!(s.spot.config.tree.oop[0].bet.len(), 2);
            assert_eq!(s.spot.config.tree.ip[0].bet.len(), 1);
            if let Some(ref prev) = saved_ip_bet {
                assert_eq!(&s.spot.config.tree.ip[0].bet, prev);
            } else {
                saved_ip_bet = Some(s.spot.config.tree.ip[0].bet.clone());
            }
            let before = s.iteration;
            s.iterate();
            s.iterate();
            assert_eq!(s.iteration, before + 2);
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}
