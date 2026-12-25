import assert from 'node:assert/strict';
import {
  parseNonAllinBetPcts,
  nChooseK,
  rootStreetFromBoard,
  computeMenuStats,
  normalizeSimplifyConfig,
  formatSizeList,
  formatSimplifySummary,
} from '../web/js/simplify.js';

// Parsing excludes all-in and raise-multiple tokens, deduplicates & sorts.
assert.deepEqual(parseNonAllinBetPcts('75, 33 a 33 2.5x all-in'), [33, 75]);
assert.deepEqual(parseNonAllinBetPcts(''), []);
assert.deepEqual(parseNonAllinBetPcts('a'), []);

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

// Summary formatting.
assert.equal(formatSizeList([50, 75]), '50 / 75');
const summary = formatSimplifySummary({
  selected: {
    position: 'BTN',
    display: 'F33_T150_R75+100',
    original_sizes: [[33, 75], [50, 75, 150], [50, 75, 100, 150]],
    selected_sizes: [[33], [150], [75, 100]],
    allin_kept: true,
  },
  final_exploit_pct: 0.46,
  engine: 'gpu',
  elapsed_secs: 42.3,
});
assert.equal(summary.title, 'BTN simplified · F33_T150_R75+100');
assert.equal(summary.rows.length, 3);
assert.match(summary.meta, /0\.46% pot/);
assert.match(summary.meta, /GPU/);

console.log('test_simplify.mjs: all assertions passed');
