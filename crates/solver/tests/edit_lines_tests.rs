//! Acceptance tests for Edit Lines (`LineOp::RemovePath` + `preview_line_tree`).

use std::sync::Arc;

use solver::game::{Spot, SpotConfig};
use solver::store::Storage;
use solver::save::SaveMode;
use solver::tree::{
    preview_line_tree, Action, BetSize, LineOp, LineRemovalMeta, LineStep, StreetSizing, Tree,
    TreeBuilder, TreeConfig, KIND_ACTION, KIND_CHANCE,
};
use solver::Solver;

fn actions_at_node<'a>(tree: &'a Tree, node_idx: u32) -> &'a [Action] {
    let n = &tree.nodes[node_idx as usize];
    assert_eq!(n.kind, KIND_ACTION, "expected action node at {node_idx}");
    let s = n.actions_start as usize;
    &tree.actions[s..s + n.num_children as usize]
}

fn count_action_nodes(tree: &Tree) -> usize {
    tree.nodes.iter().filter(|n| n.kind == KIND_ACTION).count()
}

fn walk_to_node(tree: &Tree, steps: &[LineStep]) -> u32 {
    let mut cur = 0u32;
    for step in steps {
        while tree.nodes[cur as usize].kind == KIND_CHANCE {
            let n = &tree.nodes[cur as usize];
            let next = (0..52)
                .map(|c| tree.children[n.children_start as usize + c])
                .find(|&ch| ch != u32::MAX)
                .expect("chance node must have at least one valid child");
            cur = next;
        }
        let n = &tree.nodes[cur as usize];
        assert_eq!(n.kind, KIND_ACTION, "expected action node before {step:?}");
        let acts = actions_at_node(tree, cur);
        let idx = acts
            .iter()
            .position(|&a| solver::tree::step_matches_action(step, a))
            .unwrap_or_else(|| panic!("step {step:?} not found in {acts:?}"));
        cur = tree.children[n.children_start as usize + idx];
    }
    while tree.nodes[cur as usize].kind == KIND_CHANCE {
        let n = &tree.nodes[cur as usize];
        let next = (0..52)
            .map(|c| tree.children[n.children_start as usize + c])
            .find(|&ch| ch != u32::MAX)
            .expect("chance node must have at least one valid child");
        cur = next;
    }
    cur
}

fn scenario_config() -> TreeConfig {
    let flop = StreetSizing {
        bet: vec![BetSize::PotPct(33.0), BetSize::PotPct(75.0)],
        raise: vec![BetSize::PotPct(75.0)],
        donk: vec![],
    };
    let turn = StreetSizing {
        bet: vec![BetSize::PotPct(50.0), BetSize::PotPct(100.0)],
        raise: vec![BetSize::PotPct(75.0)],
        donk: vec![],
    };
    let river = StreetSizing {
        bet: vec![
            BetSize::PotPct(30.0),
            BetSize::PotPct(50.0),
            BetSize::PotPct(100.0),
        ],
        raise: vec![BetSize::PotPct(50.0), BetSize::PotPct(100.0)],
        donk: vec![],
    };
    TreeConfig {
            seven_deuce: Default::default(),
            side_gains: Default::default(),
        starting_pot: 100.0,
        effective_stack: 300.0,
        rake_pct: 0.0,
        rake_cap: 0.0,
        oop: [flop.clone(), turn.clone(), river.clone()],
        ip: [flop, turn, river],
        allin_threshold: 0.85,
        add_allin: false,
        max_raises: 2,
        carry_aggressor_through_checks: Some(false),
        icm: None,
    }
}

fn small_spot_config(board: &str, tree: TreeConfig) -> SpotConfig {
    SpotConfig {
        board: board.to_string(),
        range_oop: "AA,KK".to_string(),
        range_ip: "QQ,JJ".to_string(),
        tree,
    }
}

#[test]
fn river_xx_xx_keeps_only_b50_without_affecting_other_lines_or_ip() {
    let cfg = scenario_config();
    let board = [0u8, 4, 8]; // flop
    let xx_xx = vec![
        LineStep::Check,
        LineStep::Check,
        LineStep::Check,
        LineStep::Check,
    ];
    let lines = vec![
        LineOp::RemovePath([xx_xx.clone(), vec![LineStep::Bet(30.0)]].concat()),
        LineOp::RemovePath([xx_xx.clone(), vec![LineStep::Bet(100.0)]].concat()),
    ];

    let base_tree = TreeBuilder::build(&cfg, &board, [10, 10]).unwrap();
    let mod_tree = TreeBuilder::build_from_lines(&cfg, &board, [10, 10], &lines, None).unwrap();

    // 1. Target line: Flop X-X -> Turn X-X -> River OOP has only Check + Bet(50)
    let target_node = walk_to_node(&mod_tree, &xx_xx);
    assert_eq!(
        actions_at_node(&mod_tree, target_node),
        &[Action::Check, Action::Bet(50.0)]
    );

    // 2. Other River line: Flop B33-C -> Turn X-X -> River OOP keeps 30/50/100
    // Pot after Flop B33-C is 100 + 33 + 33 = 166 -> river bets: 49.8, 83, 166
    let b33_c_xx = vec![
        LineStep::Bet(33.0),
        LineStep::Call,
        LineStep::Check,
        LineStep::Check,
    ];
    let other_node = walk_to_node(&mod_tree, &b33_c_xx);
    assert_eq!(
        actions_at_node(&mod_tree, other_node),
        actions_at_node(&base_tree, walk_to_node(&base_tree, &b33_c_xx))
    );
    assert_eq!(actions_at_node(&mod_tree, other_node).len(), 4);

    // 3. Same line after River OOP Check: IP still has Check, B30, B50, B100
    let xx_xx_x = [xx_xx.clone(), vec![LineStep::Check]].concat();
    let ip_node = walk_to_node(&mod_tree, &xx_xx_x);
    assert_eq!(
        actions_at_node(&mod_tree, ip_node),
        &[
            Action::Check,
            Action::Bet(30.0),
            Action::Bet(50.0),
            Action::Bet(100.0)
        ]
    );

    // 8. Node count and arena size strictly drop
    assert!(mod_tree.nodes.len() < base_tree.nodes.len());
    assert!(count_action_nodes(&mod_tree) < count_action_nodes(&base_tree));
    assert!(mod_tree.data_size[0] < base_tree.data_size[0]);
    assert!(mod_tree.data_size[1] < base_tree.data_size[1]);
}

#[test]
fn remove_single_raise_only_affects_target_node() {
    let cfg = scenario_config();
    let board = [0u8, 4, 8, 12, 16]; // river root, pot 100, stack 300
    // Facing Bet(50): pot_after_call = 200, raise 50% -> to 150, raise 100% -> to 250
    let lines = vec![LineOp::RemovePath(vec![
        LineStep::Bet(50.0),
        LineStep::Raise(150.0),
    ])];
    let tree = TreeBuilder::build_from_lines(&cfg, &board, [10, 10], &lines, None).unwrap();

    let ip_vs_b50 = walk_to_node(&tree, &[LineStep::Bet(50.0)]);
    assert_eq!(
        actions_at_node(&tree, ip_vs_b50),
        &[Action::Fold, Action::Call(50.0), Action::Raise(250.0)]
    );

    // Facing Bet(100) is unaffected (pot_after_call = 300, 50% -> to 250 -> 250/300 = 83.3% < 85%? wait 250 >= 0.85*300 = 255 -> 250 stays, 100% -> allin 300)
    let ip_vs_b100 = walk_to_node(&tree, &[LineStep::Bet(100.0)]);
    let acts_100 = actions_at_node(&tree, ip_vs_b100);
    assert!(acts_100.len() >= 3, "other raise node should keep raises: {acts_100:?}");
}

#[test]
fn can_remove_all_bets_leaving_check_only_and_rejects_check_call_fold() {
    let cfg = scenario_config();
    let board = [0u8, 4, 8, 12, 16]; // river root
    let remove_all_bets = vec![
        LineOp::RemovePath(vec![LineStep::Bet(30.0)]),
        LineOp::RemovePath(vec![LineStep::Bet(50.0)]),
        LineOp::RemovePath(vec![LineStep::Bet(100.0)]),
    ];
    let tree = TreeBuilder::build_from_lines(&cfg, &board, [10, 10], &remove_all_bets, None).unwrap();
    assert_eq!(actions_at_node(&tree, 0), &[Action::Check]);

    // Check, Call, Fold cannot be removed
    assert!(TreeBuilder::build_from_lines(
        &cfg,
        &board,
        [10, 10],
        &[LineOp::RemovePath(vec![LineStep::Check])],
        None
    )
    .is_err());
    assert!(TreeBuilder::build_from_lines(
        &cfg,
        &board,
        [10, 10],
        &[LineOp::RemovePath(vec![LineStep::Bet(50.0), LineStep::Fold])],
        None
    )
    .is_err());
    assert!(TreeBuilder::build_from_lines(
        &cfg,
        &board,
        [10, 10],
        &[LineOp::RemovePath(vec![LineStep::Bet(50.0), LineStep::Call])],
        None
    )
    .is_err());
}

#[test]
fn multi_node_modifications_and_full_restore_matches_baseline() {
    let cfg = scenario_config();
    let board = "AsKd7c2h"; // turn root
    let lines = vec![
        LineOp::RemovePath(vec![LineStep::Bet(100.0)]),
        LineOp::RemovePath(vec![
            LineStep::Check,
            LineStep::Bet(50.0),
            LineStep::Raise(200.0),
        ]),
        LineOp::RemovePath(vec![
            LineStep::Check,
            LineStep::Check,
            LineStep::Bet(30.0),
        ]),
    ];

    let base_spot = Spot::new(small_spot_config(board, cfg.clone())).unwrap();
    let mod_spot = Spot::new_with_lines(small_spot_config(board, cfg.clone()), &lines, None).unwrap();
    assert!(mod_spot.tree.nodes.len() < base_spot.tree.nodes.len());
    assert!(mod_spot.arena_bytes_for(Storage::Compressed) < base_spot.arena_bytes_for(Storage::Compressed));

    // Verify all 3 target nodes were modified
    assert_eq!(actions_at_node(&mod_spot.tree, 0), &[Action::Check, Action::Bet(50.0)]);
    let oop_vs_b50 = walk_to_node(&mod_spot.tree, &[LineStep::Check, LineStep::Bet(50.0)]);
    assert_eq!(actions_at_node(&mod_spot.tree, oop_vs_b50), &[Action::Fold, Action::Call(50.0)]);
    let riv_oop = walk_to_node(&mod_spot.tree, &[LineStep::Check, LineStep::Check]);
    assert_eq!(
        actions_at_node(&mod_spot.tree, riv_oop),
        &[Action::Check, Action::Bet(50.0), Action::Bet(100.0)]
    );

    // Restoring to empty lines yields the exact unmodified tree
    let restored = Spot::new_with_lines(small_spot_config(board, cfg), &[], None).unwrap();
    assert_eq!(restored.tree.nodes.len(), base_spot.tree.nodes.len());
    assert_eq!(restored.tree.actions, base_spot.tree.actions);
    assert_eq!(restored.tree.data_size, base_spot.tree.data_size);
}

#[test]
fn decimal_non_integer_amounts_match_exactly() {
    let mut cfg = scenario_config();
    cfg.starting_pot = 10.5;
    cfg.effective_stack = 77.25;
    cfg.allin_threshold = 0.95;
    let board = [0u8, 4, 8, 12]; // turn root

    let preview = preview_line_tree(&cfg, 1, &[], &[]).unwrap();
    let bet50 = preview.columns[0]
        .actions
        .iter()
        .find(|a| a.kind == "bet" && (a.pot_pct.unwrap() - 50.0).abs() < 0.1)
        .expect("50% bet must exist");
    assert!((bet50.amount - 5.25).abs() < 1e-9, "got {}", bet50.amount);

    let lines = vec![LineOp::RemovePath(vec![bet50.step.clone()])];
    let tree = TreeBuilder::build_from_lines(&cfg, &board, [8, 8], &lines, None).unwrap();
    let root_acts = actions_at_node(&tree, 0);
    assert_eq!(root_acts, &[Action::Check, Action::Bet(10.5)]);

    // River after Turn Check-Check with decimal pot 10.5 -> B30 = 3.15
    let riv_preview = preview_line_tree(&cfg, 1, &[LineStep::Check, LineStep::Check], &[]).unwrap();
    let b30 = riv_preview
        .columns
        .last()
        .unwrap()
        .actions
        .iter()
        .find(|a| a.kind == "bet" && (a.pot_pct.unwrap() - 30.0).abs() < 0.1)
        .unwrap();
    assert!((b30.amount - 3.15).abs() < 1e-9);

    let lines2 = vec![LineOp::RemovePath(vec![
        LineStep::Check,
        LineStep::Check,
        b30.step.clone(),
    ])];
    let tree2 = TreeBuilder::build_from_lines(&cfg, &board, [8, 8], &lines2, None).unwrap();
    let riv_node = walk_to_node(&tree2, &[LineStep::Check, LineStep::Check]);
    assert!(
        !actions_at_node(&tree2, riv_node)
            .iter()
            .any(|a| matches!(a, Action::Bet(x) if (*x - 3.15).abs() < 1e-6))
    );
}

#[test]
fn allin_threshold_merge_is_deduplicated_in_preview_and_removable() {
    let mut cfg = scenario_config();
    cfg.starting_pot = 100.0;
    cfg.effective_stack = 100.0;
    cfg.allin_threshold = 0.67;
    cfg.oop[2].bet = vec![
        BetSize::PotPct(30.0),
        BetSize::PotPct(75.0),
        BetSize::PotPct(100.0),
    ];
    let board = [0u8, 4, 8, 12, 16]; // river root

    let preview = preview_line_tree(&cfg, 2, &[], &[]).unwrap();
    let acts = &preview.columns[0].actions;
    // Both 75% and 100% commit >= 67% of stack (100), so both merge into one All-in (100).
    let allins: Vec<_> = acts.iter().filter(|a| a.all_in).collect();
    assert_eq!(allins.len(), 1, "expected merged all-in: {acts:?}");
    assert_eq!(allins[0].step, LineStep::Bet(100.0));

    let lines = vec![LineOp::RemovePath(vec![allins[0].step.clone()])];
    let tree = TreeBuilder::build_from_lines(&cfg, &board, [8, 8], &lines, None).unwrap();
    assert_eq!(actions_at_node(&tree, 0), &[Action::Check, Action::Bet(30.0)]);
}

#[test]
fn invalid_rules_after_global_config_change_are_flagged_and_rejected() {
    let mut cfg = scenario_config();
    let board = [0u8, 4, 8, 12, 16]; // river root
    let lines = vec![LineOp::RemovePath(vec![LineStep::Bet(30.0)])];

    // Valid under starting_pot = 100
    let ok_preview = preview_line_tree(&cfg, 2, &[], &lines).unwrap();
    assert_eq!(ok_preview.valid_count, 1);
    assert_eq!(ok_preview.invalid_count, 0);

    // Change pot -> Bet(30) no longer exists (now 30% of 120 = 36)
    cfg.starting_pot = 120.0;
    let bad_preview = preview_line_tree(&cfg, 2, &[], &lines).unwrap();
    assert_eq!(bad_preview.valid_count, 0);
    assert_eq!(bad_preview.invalid_count, 1);
    assert!(bad_preview.modifications[0].error.is_some());
    assert!(TreeBuilder::build_from_lines(&cfg, &board, [8, 8], &lines, None).is_err());

    // Legacy LineOp::Remove with missing intermediate bet must NOT auto-create a branch
    let bad_legacy = vec![LineOp::Remove(vec![17, 50])];
    assert!(TreeBuilder::build_from_lines(&cfg, &board, [8, 8], &bad_legacy, None).is_err());
}

#[test]
fn save_and_reload_preserves_remove_path_tree() {
    let cfg = scenario_config();
    let spot_cfg = SpotConfig {
        board: "AsKd7s2h".to_string(),
        range_oop: "AA,KK".to_string(),
        range_ip: "QQ,JJ".to_string(),
        tree: cfg,
    };
    let lines = vec![
        LineOp::RemovePath(vec![
            LineStep::Check,
            LineStep::Check,
            LineStep::Bet(30.0),
        ]),
        LineOp::RemovePath(vec![
            LineStep::Check,
            LineStep::Check,
            LineStep::Bet(100.0),
        ]),
    ];
    let spot = Spot::new_with_lines(spot_cfg, &lines, None).unwrap();
    let mut solver = Solver::with_storage(Arc::new(spot), Storage::Compressed);
    for _ in 0..3 {
        solver.iterate();
    }

    let pid = std::process::id();
    let full_buf = std::env::temp_dir().join(format!("gtopen_edit_lines_full_{pid}.gto"));
    let small_buf = std::env::temp_dir().join(format!("gtopen_edit_lines_small_{pid}.gto"));
    let full = full_buf.to_str().unwrap();
    let small = small_buf.to_str().unwrap();
    solver.save_v4(full, SaveMode::Compact, |_| {}).unwrap();
    let loaded_full = Solver::load_compact(full).unwrap();
    assert_eq!(loaded_full.spot.lines, lines);
    assert_eq!(loaded_full.spot.tree.nodes.len(), solver.spot.tree.nodes.len());
    assert_eq!(loaded_full.spot.tree.actions, solver.spot.tree.actions);

    loaded_full
        .save_v4(small, SaveMode::SmallCompact, |_| {})
        .unwrap();
    let loaded_small = Solver::load(small).unwrap();
    assert_eq!(loaded_small.spot.lines, lines);
    assert_eq!(loaded_small.spot.tree.nodes.len(), solver.spot.tree.nodes.len());
    assert_eq!(loaded_small.spot.tree.actions, solver.spot.tree.actions);

    let _ = std::fs::remove_file(full_buf);
    let _ = std::fs::remove_file(small_buf);
}

#[test]
fn semantic_pot_change_invalidates_same_chip_amount() {
    let mut cfg = scenario_config();
    cfg.starting_pot = 100.0;
    cfg.effective_stack = 300.0;
    cfg.allin_threshold = 0.95;
    let board = [0u8, 4, 8, 12, 16]; // river root

    // Bet 50% of 100 = 50 chips (normal bet)
    let rule = vec![LineOp::RemoveChecked {
        steps: vec![LineStep::Bet(50.0)],
        meta: LineRemovalMeta {
            root_street: 2,
            target_street: 2,
            player: 0,
            action_kind: "bet".to_string(),
            pot_pct: Some(50.0),
            all_in: false,
            is_donk: false,
        },
    }];

    // Valid under original pot = 100
    let ok = preview_line_tree(&cfg, 2, &[], &rule).unwrap();
    assert_eq!(ok.valid_count, 1);
    assert_eq!(ok.invalid_count, 0);
    assert!(TreeBuilder::build_from_lines(&cfg, &board, [8, 8], &rule, None).is_ok());

    // Change pot to 50: Bet 100% of 50 = 50 chips! Same chip amount, different % pot.
    cfg.starting_pot = 50.0;
    let bad = preview_line_tree(&cfg, 2, &[], &rule).unwrap();
    assert_eq!(bad.valid_count, 0);
    assert_eq!(bad.invalid_count, 1);
    let err = bad.modifications[0].error.as_deref().unwrap_or("");
    assert!(err.contains("percentage") || err.contains("pot"), "unexpected error: {err}");
    assert!(TreeBuilder::build_from_lines(&cfg, &board, [8, 8], &rule, None).is_err());
}

#[test]
fn semantic_stack_change_invalidates_normal_bet_turned_allin() {
    let mut cfg = scenario_config();
    cfg.starting_pot = 100.0;
    cfg.effective_stack = 300.0;
    cfg.allin_threshold = 0.85;
    let board = [0u8, 4, 8, 12, 16]; // river root

    let rule = vec![LineOp::RemoveChecked {
        steps: vec![LineStep::Bet(50.0)],
        meta: LineRemovalMeta {
            root_street: 2,
            target_street: 2,
            player: 0,
            action_kind: "bet".to_string(),
            pot_pct: Some(50.0),
            all_in: false,
            is_donk: false,
        },
    }];
    assert!(TreeBuilder::build_from_lines(&cfg, &board, [8, 8], &rule, None).is_ok());

    // Shrink stack to 50: Bet(50) is still 50% pot AND 50 chips, but now All-in!
    cfg.effective_stack = 50.0;
    let bad = preview_line_tree(&cfg, 2, &[], &rule).unwrap();
    assert_eq!(bad.valid_count, 0);
    assert_eq!(bad.invalid_count, 1);
    let err = bad.modifications[0].error.as_deref().unwrap_or("");
    assert!(err.contains("All-in"), "unexpected error: {err}");
    assert!(TreeBuilder::build_from_lines(&cfg, &board, [8, 8], &rule, None).is_err());
}

#[test]
fn semantic_root_street_change_invalidates_rule() {
    let mut cfg = scenario_config();
    cfg.starting_pot = 100.0;
    cfg.effective_stack = 300.0;
    // Allow Bet 50% on both Turn and River so chip path [Check, Check, Bet(50)] exists on both!
    let turn_board = [0u8, 4, 8, 12];
    let flop_board = [0u8, 4, 8];
    cfg.oop[0].bet = vec![BetSize::PotPct(50.0)];
    cfg.oop[1].bet = vec![BetSize::PotPct(50.0)];
    cfg.oop[2].bet = vec![BetSize::PotPct(50.0)];

    // Rule created on Turn root (root_street = 1) targeting River OOP Bet(50)
    let rule = vec![LineOp::RemoveChecked {
        steps: vec![LineStep::Check, LineStep::Check, LineStep::Bet(50.0)],
        meta: LineRemovalMeta {
            root_street: 1,
            target_street: 2,
            player: 0,
            action_kind: "bet".to_string(),
            pot_pct: Some(50.0),
            all_in: false,
            is_donk: false,
        },
    }];

    assert!(preview_line_tree(&cfg, 1, &[], &rule).unwrap().invalid_count == 0);
    assert!(TreeBuilder::build_from_lines(&cfg, &turn_board, [8, 8], &rule, None).is_ok());

    // Switch to Flop root (root_street = 0): path [Check, Check, Bet(50)] now hits Turn OOP!
    let bad = preview_line_tree(&cfg, 0, &[], &rule).unwrap();
    assert_eq!(bad.valid_count, 0);
    assert_eq!(bad.invalid_count, 1);
    let err = bad.modifications[0].error.as_deref().unwrap_or("");
    assert!(err.contains("Starting street"), "unexpected error: {err}");
    assert!(TreeBuilder::build_from_lines(&cfg, &flop_board, [8, 8], &rule, None).is_err());
}

#[test]
fn save_and_reload_preserves_remove_checked_tree() {
    let cfg = scenario_config();
    let spot_cfg = SpotConfig {
        board: "AsKd7s2h".to_string(),
        range_oop: "AA,KK".to_string(),
        range_ip: "QQ,JJ".to_string(),
        tree: cfg,
    };
    let lines = vec![LineOp::RemoveChecked {
        steps: vec![LineStep::Check, LineStep::Check, LineStep::Bet(30.0)],
        meta: LineRemovalMeta {
            root_street: 1,
            target_street: 2,
            player: 0,
            action_kind: "bet".to_string(),
            pot_pct: Some(30.0),
            all_in: false,
            is_donk: false,
        },
    }];
    let spot = Spot::new_with_lines(spot_cfg, &lines, None).unwrap();
    let mut solver = Solver::with_storage(Arc::new(spot), Storage::Compressed);
    solver.iterate();

    let path_buf = std::env::temp_dir().join(format!("gtopen_edit_lines_checked_{}.gto", std::process::id()));
    let path = path_buf.to_str().unwrap();
    solver.save_v4(path, SaveMode::Compact, |_| {}).unwrap();
    let loaded = Solver::load_compact(path).unwrap();
    assert_eq!(loaded.spot.lines, lines);
    assert_eq!(loaded.spot.tree.nodes.len(), solver.spot.tree.nodes.len());
    assert_eq!(loaded.spot.tree.actions, solver.spot.tree.actions);
    let _ = std::fs::remove_file(path_buf);
}
