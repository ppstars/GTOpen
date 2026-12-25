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

    simplify_job::start(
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
        max_iterations: Some(25),
        max_seconds: Some(60.0),
        skip_existing: true,
        simplify: Some(simp_ip.clone()),
    };

    batch_solve::start(State(state.clone()), Json(req)).await.unwrap();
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
        max_iterations: Some(25),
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
