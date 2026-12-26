import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { weightsToText } from '../web/js/cards.js';
import {
  TREE_CONFIG_SCHEMA,
  exportTreeConfig,
  parseTreeConfig,
  normalizeAllinPct,
  defaultTreeConfigFilename,
} from '../web/js/tree_config.js';

// 2-player roundtrip with positions, ICM, and full sizings
{
  const form = {
    players: 2,
    board: ['Qs', '9d', '4c'],
    positions: ['BB', 'BTN'],
    range_oop: 'AA,KK,QQ',
    range_ip: 'AKs,AQs',
    starting_pot: 60,
    effective_stack: 970,
    rake_pct: 5,
    rake_cap: 10,
    allin_threshold: 67,
    add_allin: true,
    max_raises: 4,
    oop: [
      { bet: '33 75', raise: '50', donk: '' },
      { bet: '50 100', raise: '50', donk: '33' },
      { bet: '75 a', raise: '50', donk: '' },
    ],
    ip: [
      { bet: '33 75', raise: '50', donk: '' },
      { bet: '50 100', raise: '50', donk: '' },
      { bet: '75 a', raise: '50', donk: '' },
    ],
    icm: { stacks: [1000, 1000, 500], payouts: [50, 30, 20] },
    lines: [{ RemovePath: [{ kind: 'Check' }, { kind: 'Check' }, { kind: 'Bet', amount: 30 }] }],
  };
  const exported = exportTreeConfig(form);
  assert.equal(exported.schema, TREE_CONFIG_SCHEMA);
  assert.equal(exported.board, 'Qs9d4c');
  assert.deepEqual(exported.positions, ['BB', 'BTN']);
  assert.equal(exported.allin_threshold, 67);
  assert.equal(exported.max_raises, 4);
  assert.deepEqual(exported.lines, form.lines);

  const json = JSON.stringify(exported, null, 2);
  const parsed = parseTreeConfig(json);
  assert.equal(parsed.players, 2);
  assert.equal(parsed.board, 'Qs9d4c');
  assert.deepEqual(parsed.positions, ['BB', 'BTN']);
  assert.equal(parsed.range_oop, 'AA,KK,QQ');
  assert.equal(parsed.range_ip, 'AKs,AQs');
  assert.equal(parsed.starting_pot, 60);
  assert.equal(parsed.effective_stack, 970);
  assert.equal(parsed.rake_pct, 5);
  assert.equal(parsed.rake_cap, 10);
  assert.equal(parsed.allin_threshold, 67);
  assert.equal(parsed.add_allin, true);
  assert.equal(parsed.max_raises, 4);
  assert.equal(parsed.oop[1].donk, '33');
  assert.deepEqual(parsed.icm, form.icm);
  assert.deepEqual(parsed.lines, form.lines);
  assert.equal(defaultTreeConfigFilename(exported), 'gtopen-BB-vs-BTN-Qs9d4c.json');
}

// Works with NO board selected yet (export/import at ANY time before Build/Solve)
{
  const exported = exportTreeConfig({
    players: 2,
    board: [],
    range_oop: 'AA',
    range_ip: 'KK',
    starting_pot: 55,
    effective_stack: 975,
    oop: [{ bet: '33', raise: '50', donk: '' }],
    ip: [{ bet: '33', raise: '50', donk: '' }],
  });
  assert.equal(exported.board, '');
  assert.equal(exported.oop.length, 3);
  const parsed = parseTreeConfig(JSON.stringify(exported));
  assert.equal(parsed.board, '');
  assert.equal(parsed.starting_pot, 55);
  assert.equal(defaultTreeConfigFilename(exported), 'gtopen-tree-config.json');
}

// 3-player roundtrip
{
  const exported = exportTreeConfig({
    players: 3,
    board: 'As7h4d',
    seats: ['BB', 'CO', 'BTN'],
    ranges: ['AA,KK', 'QQ,JJ', 'TT,99'],
    starting_pot: 90,
    stacks: [970, 970, 970],
    rake_pct: 0,
    rake_cap: 0,
    allin_threshold: 67,
    add_allin: false,
    max_raises: 2,
    sizes: [{ bet: '33', raise: '50' }, { bet: '75', raise: '50' }, { bet: '75', raise: '50' }],
  });
  assert.equal(exported.players, 3);
  const parsed = parseTreeConfig(JSON.stringify(exported));
  assert.equal(parsed.players, 3);
  assert.deepEqual(parsed.seats, ['BB', 'CO', 'BTN']);
  assert.deepEqual(parsed.stacks, [970, 970, 970]);
  assert.equal(defaultTreeConfigFilename(exported), 'gtopen-3p-As7h4d.json');
}

// normalizeAllinPct handles fraction, percent, and {percent} object
assert.equal(normalizeAllinPct(0.67), 67);
assert.equal(normalizeAllinPct(67), 67);
assert.equal(normalizeAllinPct({ percent: 0.5 }), 0.5);
assert.equal(normalizeAllinPct(null, 67), 67);

// Validation errors
assert.throws(() => parseTreeConfig('{bad json'), /Invalid JSON/);
assert.throws(() => parseTreeConfig('{}'), /starting_pot/);
assert.throws(() => parseTreeConfig('{"starting_pot":50,"effective_stack":-1}'), /effective_stack/);
assert.throws(() => parseTreeConfig('{"starting_pot":50,"effective_stack":100,"board":"AsK"}'), /Invalid board/);
assert.throws(() => parseTreeConfig('{"players":4,"starting_pot":50}'), /Unsupported players/);

// TT7 is a normal editable setup. Its tree must be generated from the sizing fields.
{
  const preset = JSON.parse(readFileSync(new URL('../web/presets/tt7.json', import.meta.url), 'utf8'));
  const cfg = parseTreeConfig(preset);
  assert.deepEqual(exportTreeConfig(cfg), preset);
  assert.equal(cfg.lines, undefined);
  assert.deepEqual([cfg.board, cfg.starting_pot, cfg.effective_stack, cfg.rake_pct, cfg.rake_cap],
    ['TsTh7s', 55, 975, 5, 50]);
  assert.deepEqual(cfg.oop.map(s => s.bet), ['30', '30 60 150', '30 60 150 a']);
  assert.deepEqual(cfg.ip.map(s => s.bet), ['30', '50 70 150', '70 150 a']);
  assert.deepEqual(cfg.oop.map(s => s.donk), ['', '33', '33 a']);
  for (const player of [cfg.oop, cfg.ip]) assert.deepEqual(player.map(s => s.raise), ['66', '66', '66 a']);
  assert.equal(cfg.add_allin, false);
  assert.equal(cfg.allin_threshold, 67);
  const weight = Math.fround(0.690000057);
  const combos = new Float32Array(1326);
  combos[0] = weight;
  assert.equal(Math.fround(Number(weightsToText(combos).split(':')[1])), weight);
}

console.log('tree_config tests passed');
