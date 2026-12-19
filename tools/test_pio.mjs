import test from 'node:test';
import assert from 'node:assert/strict';
import {readPioConfig, normalizePioRange, watchRangeInput} from '../web/js/pio.js';

const sample = `#Type#NoLimit
#Range0#AK,AA:0.5
#Range1#4c3c: 0.153
#Rake.Enabled#True
#Rake.Fraction#0.05
#Rake.Cap#50
#Board#As 8h 2d
#Pot#255
#EffectiveStacks#875
#AllinThreshold#67
#AddAllinOnlyIfLessThanThisTimesThePot#500
#TurnConfig.DonkBetSize#33
#RiverConfig.DonkBetSize#50
` + ['Flop','Turn','River'].flatMap(street => ['','IP'].flatMap(who =>
  ['BetSize#33,66,a', 'RaiseSize#50 100', 'AddAllin#True'].map(s => '#' + street + 'Config' + who + '.' + s))).join('\n');

test('plain and escaped Pio exports', () => {
  const result = readPioConfig(sample);
  assert.deepEqual(readPioConfig('"'+sample.split('\n').join('\\\n\\')+'"'), result);
  assert.deepEqual(result.ranges, ['AK,AA:0.5','4c3c: 0.153']);
  const {cfg} = result;
  assert.equal(cfg.rake_pct,5);
  assert.equal(cfg.board,'As8h2d');
  assert.equal(cfg.add_allin,true);
  assert.equal(cfg.ip[2].bet,'33 66 a');
  assert.equal(cfg.oop[1].donk,'33');
  assert.equal(cfg.oop[2].raise,'50 100');
});
test('mixed auto jam preserves explicit a and skips empty donks', () => {
  const {cfg} = readPioConfig(sample.replace('AddAllin#True','AddAllin#False'));
  assert.equal(cfg.add_allin,false);
  assert.equal(cfg.oop[0].raise,'50 100');
  assert.equal(cfg.ip[0].raise,'50 100 a');
  assert.equal(cfg.ip[0].bet,'33 66 a');
  assert.equal(cfg.oop[1].donk,'33 a');
  assert.equal(cfg.ip[1].donk,'');
});
test('reject lossy or invalid imports', () => {
  for (const input of [sample.replace('500','100'),sample.replace('8h','As'),sample+'\n#Pot#9',
    sample+'\n#Unknown#1',sample.replace('33,66','33,20c')]) assert.throws(()=>readPioConfig(input));
});

test('normalize quoted Pio combinations without changing weights', () => {
  assert.equal(normalizePioRange(' "4c3c: 0.153, 5d5c : 0.179" '), '4c3c:0.153, 5d5c:0.179');
});

test('an older parse cannot replace a newer draft or commit invalid input', async () => {
  const box = new EventTarget();
  box.focus = () => {};
  const editor = {textEl: box, player: 0, ranges: [], errorEl: {}, render() {}};
  let resolveFirst;
  const api = {parseRange: async text => {
    if (text === 'AA') return new Promise(resolve => { resolveFirst = resolve; });
    if (text === 'bad') throw Error('invalid range');
    return {weights: [0.5]};
  }};
  const commit = watchRangeInput(editor, api, () => {});
  function edit(text) {
    box.value = text;
    box.dispatchEvent(new Event('input'));
  }
  edit('AA');
  const pending = commit();
  edit('KK: 0.5');
  resolveFirst({weights: [1]});
  assert.equal(await pending, false);
  assert.equal(editor.ranges.length, 0);
  assert.equal(await commit(), true);
  assert.equal(editor.ranges[0][0], 0.5);
  edit('bad');
  assert.equal(await commit(), false);
  assert.equal(editor.errorEl.hidden, false);
  assert.equal(editor.ranges[0][0], 0.5);
});
