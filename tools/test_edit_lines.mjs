import assert from 'node:assert/strict';
import {
  opSteps,
  stepEqual,
  stepsEqual,
  isStepPrefix,
  makeRemovePathOp,
  addRemoval,
  removeModificationAt,
  restoreNodeModifications,
  restoreActionAtPath,
  removeInvalidModifications,
  canonicalLinesFingerprint,
  formatEditLinesSummary,
  formatPlayerLabel,
  formatLineLabel,
  groupColumnsByStreet,
} from '../web/js/edit_lines.js';

// Exact step equality with decimal tolerance
assert.equal(stepEqual({ kind: 'Check' }, { kind: 'Check' }), true);
assert.equal(stepEqual({ kind: 'Check' }, { kind: 'Call' }), false);
assert.equal(stepEqual({ kind: 'Bet', amount: 3.15 }, { kind: 'Bet', amount: 3.1500001 }), true);
assert.equal(stepEqual({ kind: 'Bet', amount: 3.15 }, { kind: 'Bet', amount: 3.16 }), false);
assert.equal(stepEqual({ kind: 'Bet', amount: 50 }, { kind: 'Raise', amount: 50 }), false);

const xx = [{ kind: 'Check' }, { kind: 'Check' }];
const xx_xx = [...xx, { kind: 'Check' }, { kind: 'Check' }];
assert.equal(stepsEqual(xx, [{ kind: 'Check' }, { kind: 'Check' }]), true);
assert.equal(isStepPrefix(xx, xx_xx), true);
assert.equal(isStepPrefix(xx_xx, xx), false);

// Add / deduplicate / restore
let lines = [];
lines = addRemoval(lines, xx_xx, { kind: 'Bet', amount: 30 });
lines = addRemoval(lines, xx_xx, { kind: 'Bet', amount: 30 }); // deduped
assert.equal(lines.length, 1);
assert.deepEqual(lines[0], makeRemovePathOp(xx_xx, { kind: 'Bet', amount: 30 }));

lines = addRemoval(lines, xx_xx, { kind: 'Bet', amount: 100 });
lines = addRemoval(lines, xx, { kind: 'Bet', amount: 50 });
assert.equal(lines.length, 3);

// Restore single action by path
const afterSingle = restoreActionAtPath(lines, xx_xx, { kind: 'Bet', amount: 30 });
assert.equal(afterSingle.length, 2);

// Restore all actions at a node
const afterNode = restoreNodeModifications(lines, xx_xx);
assert.equal(afterNode.length, 1);
assert.deepEqual(afterNode[0].RemovePath, [...xx, { kind: 'Bet', amount: 50 }]);

// Remove by index
const afterIdx = removeModificationAt(lines, 1);
assert.equal(afterIdx.length, 2);

// Remove invalid modifications
const afterClean = removeInvalidModifications(lines, [
  { index: 0, valid: true },
  { index: 1, valid: false },
  { index: 2, valid: true },
]);
assert.equal(afterClean.length, 2);

// Canonical fingerprint is order-independent
const fp1 = canonicalLinesFingerprint([
  makeRemovePathOp(xx_xx, { kind: 'Bet', amount: 100 }),
  makeRemovePathOp(xx_xx, { kind: 'Bet', amount: 30 }),
]);
const fp2 = canonicalLinesFingerprint([
  makeRemovePathOp(xx_xx, { kind: 'Bet', amount: 30 }),
  makeRemovePathOp(xx_xx, { kind: 'Bet', amount: 100 }),
]);
assert.equal(fp1, fp2);
assert.notEqual(fp1, '');
assert.equal(canonicalLinesFingerprint([]), '');

// Labels & summary formatting
assert.equal(formatEditLinesSummary({ validCount: 0, invalidCount: 0 }), '');
assert.equal(formatEditLinesSummary({ validCount: 1, invalidCount: 0 }), '1 modification');
assert.equal(formatEditLinesSummary({ validCount: 2, invalidCount: 0 }), '2 modifications');
assert.equal(formatEditLinesSummary({ validCount: 1, invalidCount: 2 }), '1 modification · 2 invalid');
assert.equal(formatPlayerLabel(0, null), 'OOP');
assert.equal(formatPlayerLabel(0, ['BB', 'BTN']), 'BB');
assert.equal(formatPlayerLabel(1, ['BB', 'BTN']), 'BTN');
assert.equal(formatLineLabel('Flop X-X → Turn X-X → River OOP', ['BB', 'BTN']), 'Flop X-X → Turn X-X → River BB');

// Grouping columns by street
const groups = groupColumnsByStreet([
  { street: 0 }, { street: 0 }, { street: 1 }, { street: 2 },
]);
assert.deepEqual(groups.map(g => [g.label, g.columns.length]), [
  ['FLOP', 2],
  ['TURN', 1],
  ['RIVER', 1],
]);

// RemoveChecked semantic metadata support (plus backward compatibility with RemovePath)
const meta30 = {
  root_street: 0,
  target_street: 2,
  player: 0,
  action_kind: 'bet',
  pot_pct: 30,
  all_in: false,
  is_donk: false,
};
let checkedLines = addRemoval([], xx_xx, { kind: 'Bet', amount: 30 }, meta30);
assert.equal(checkedLines.length, 1);
assert.deepEqual(checkedLines[0].RemoveChecked.meta, meta30);
assert.deepEqual(opSteps(checkedLines[0]), [...xx_xx, { kind: 'Bet', amount: 30 }]);
// Dedup against identical path even if caller adds legacy RemovePath
checkedLines = addRemoval(checkedLines, xx_xx, { kind: 'Bet', amount: 30 });
assert.equal(checkedLines.length, 1);
// Fingerprint changes when semantic meta changes (e.g. normal bet vs all-in)
const fpNormal = canonicalLinesFingerprint(checkedLines);
const fpAllin = canonicalLinesFingerprint([
  makeRemovePathOp(xx_xx, { kind: 'Bet', amount: 30 }, { ...meta30, all_in: true }),
]);
assert.notEqual(fpNormal, fpAllin);
assert.equal(restoreActionAtPath(checkedLines, xx_xx, { kind: 'Bet', amount: 30 }).length, 0);
assert.equal(restoreNodeModifications(checkedLines, xx_xx).length, 0);

console.log('edit_lines tests passed');
