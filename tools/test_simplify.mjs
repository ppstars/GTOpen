import assert from 'node:assert/strict';
import {
  parseNonAllinBetPcts,
  nChooseK,
  rootStreetFromBoard,
  computeMenuStats,
  normalizeSimplifyConfig,
  formatSizeList,
  formatSimplifySummary,
  stageLabel,
  formatGpuNoteZh,
  validateBetSizesText,
} from '../web/js/simplify.js';

// Parsing excludes all-in and raise-multiple tokens, deduplicates & sorts.
assert.deepEqual(parseNonAllinBetPcts('75, 33 a 33 2.5x all-in'), [33, 75]);
assert.deepEqual(parseNonAllinBetPcts('33.332 33.331 33.331'), [33.331, 33.332]);
assert.deepEqual(parseNonAllinBetPcts(''), []);
assert.deepEqual(parseNonAllinBetPcts('a'), []);

// Validation rejects unsupported multiple tokens and invalid numbers in Bet fields.
assert.deepEqual(validateBetSizesText('33.331 33.332 a', 'IP River Bet'), []);
assert.equal(validateBetSizesText('50 2.5x', 'IP Flop Bet').length, 1);
assert.equal(validateBetSizesText('50 -10 abc', 'OOP Turn Bet').length, 2);

// Binomial coefficients.
assert.equal(nChooseK(2, 1), 2);
assert.equal(nChooseK(3, 1), 3);
assert.equal(nChooseK(4, 2), 6);
assert.equal(nChooseK(4, 0), 1);

// Default reference setup produces 2 * 3 * C(4,2) = 36 menus.
const refStreets = [
  { bet: '33 75', raise: '60' },
  { bet: '50 75 150', raise: '60' },
  { bet: '50 75 100 150', raise: '60' },
];
const flopStats = computeMenuStats(refStreets, [1, 1, 2], 0);
assert.equal(flopStats.total, 36);
assert.deepEqual(flopStats.effectiveKeep, [1, 1, 2]);
assert.deepEqual(flopStats.available, [2, 3, 4]);

// Turn-root ignores Flop.
assert.equal(rootStreetFromBoard('Ad8c3s'), 0);
assert.equal(rootStreetFromBoard('Ad8c3s5h'), 1);
assert.equal(rootStreetFromBoard('Ad8c3s5h2c'), 2);
const turnStats = computeMenuStats(refStreets, [1, 1, 2], 1);
assert.equal(turnStats.total, 3 * 6);
assert.equal(turnStats.effectiveKeep[0], 0);

// Empty / all-in-only street collapses to 0 kept & factor 1.
const emptyTurn = [
  { bet: '33 75' },
  { bet: 'a' },
  { bet: '50 75 100 150' },
];
const etStats = computeMenuStats(emptyTurn, [1, 1, 2], 0);
assert.equal(etStats.effectiveKeep[1], 0);
assert.equal(etStats.total, 12);

// Oversized keep clamps to available count.
const clampStats = computeMenuStats(refStreets, [9, 9, 9], 0);
assert.deepEqual(clampStats.effectiveKeep, [2, 3, 4]);
assert.equal(clampStats.total, 1);

// Missing or legacy fields default to Off (null).
assert.equal(normalizeSimplifyConfig(undefined), null);
assert.equal(normalizeSimplifyConfig({}), null);
assert.equal(normalizeSimplifyConfig({ target: 'both' }), null);
assert.deepEqual(normalizeSimplifyConfig({ target: 'ip', keep: [1, 1, 2] }), {
  target: 'ip',
  keep: [1, 1, 2],
  allow_temp_add_allin: false,
  allow_temp_no_donk: false,
});

// Summary formatting (preserves precision, handles overlap warning, and older server replies).
assert.equal(formatSizeList([50, 75]), '50 / 75');
assert.equal(formatSizeList([33.331, 33.332]), '33.331 / 33.332');
const summary = formatSimplifySummary({
  selected: {
    position: 'BTN',
    display: 'F33_T150_R75+100',
    original_sizes: [[33, 75], [50, 75, 150], [50, 75, 100, 150]],
    selected_sizes: [[33], [150], [75, 100]],
    allin_kept: true,
  },
  starting_pot: 20,
  full_ev: -1.5,
  full_exploit_pct: 1.4,
  final_ev: -1.52,
  final_exploit_pct: 0.46,
  compare_indistinguishable: true,
  shortlisted: [
    { display: 'F33_T150_R75+100', compare_ev: -1.51, compare_exploit_pct: 0.95 },
    { display: 'F33_T50_R75+100', compare_ev: -1.512, compare_exploit_pct: 0.98 },
  ],
  engine: 'gpu',
  elapsed_secs: 42.3,
});
assert.equal(summary.title, '推荐尺度菜单 · BTN · F33_T150_R75+100');
assert.match(summary.meta, /0\.46% pot/);
assert.match(summary.meta, /GPU/);
assert.equal(summary.indistinguishable, true);
assert.match(summary.note, /误差区间/);
assert.ok(summary.rows.some(r => /完整树 − 简化树/.test(r)));

// Raked summary omits constant-sum overlap warning and notes post-rake EV estimate.
const rakedSummary = formatSimplifySummary({
  selected: {
    position: 'BTN',
    display: 'F33_T50_R50+75',
    original_sizes: [[33, 75], [50], [50, 75]],
    selected_sizes: [[33], [50], [50, 75]],
    allin_kept: true,
  },
  rake_pct: 5,
  rake_cap: 50,
  is_raked: true,
  compare_indistinguishable: null,
  final_exploit_pct: 0.35,
  engine: 'gpu',
  elapsed_secs: 20,
});
assert.equal(rakedSummary.isRaked, true);
assert.equal(rakedSummary.indistinguishable, null);
assert.match(rakedSummary.note, /抽水后净 EV/);
assert.doesNotMatch(rakedSummary.note, /区间重叠/);
assert.ok(rakedSummary.rows.some(r => /抽水: 5%（封顶 50）/.test(r)));

// Older server reply without newer EV/bound fields must not throw.
const oldSummary = formatSimplifySummary({
  selected: {
    position: 'UTG',
    display: 'F33_T50_R50+75',
    original_sizes: [[33, 75], [50], [50, 75]],
    selected_sizes: [[33], [50], [50, 75]],
    allin_kept: true,
  },
  final_exploit_pct: 0.5,
  engine: 'cpu',
  elapsed_secs: 10,
});
assert.ok(oldSummary.rows.some(r => /未评估/.test(r)));

// Stage labels and GPU note translation.
assert.equal(stageLabel('building'), '正在构建完整博弈树');
assert.equal(stageLabel('full'), '完整树粗算筛选');
assert.equal(stageLabel('scoring'), '正在评估候选菜单 (RBR)');
assert.equal(stageLabel('comparing'), '正在对比入围菜单');
assert.equal(stageLabel('refining'), '正在精算胜出菜单');
assert.equal(stageLabel('done'), '已完成');
assert.equal(stageLabel('stopped'), '已停止');
assert.equal(stageLabel('error'), '运行出错');
assert.equal(stageLabel('idle'), '空闲');

assert.equal(formatGpuNoteZh('18 groups'), 'GPU 分组流式运行（18 组）');
assert.equal(formatGpuNoteZh('full resident'), 'GPU 全量常驻显存');
assert.equal(formatGpuNoteZh('terminal scratch'), 'GPU 终端缓存优化模式');
assert.equal(formatGpuNoteZh('GPU disabled (SOLVER_GPU=0)'), 'GPU 已禁用（SOLVER_GPU=0），使用 CPU 求解');
assert.equal(formatGpuNoteZh('GPU feature not compiled'), '当前版本未编译 GPU 支持，使用 CPU 求解');
assert.equal(formatGpuNoteZh('CPU fallback (out of memory)'), '已回退至 CPU 求解（out of memory）');
assert.equal(formatGpuNoteZh('GPU failed, fell back to CPU: cuda err'), 'GPU 运行失败，已回退至 CPU（cuda err）');
assert.equal(formatGpuNoteZh('GPU sync error: timeout'), 'GPU 数据同步出错：timeout');
assert.equal(formatGpuNoteZh('custom note'), 'custom note');
assert.equal(formatGpuNoteZh(''), '');

console.log('test_simplify.mjs: all assertions passed');
