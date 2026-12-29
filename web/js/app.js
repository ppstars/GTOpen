import {readPioConfig, normalizePioRange, watchRangeInput} from './pio.js';
// App bootstrap: tabs, the Setup/Solve Postflop page, browser wiring.

import { api, toast, normalizeError, spotPlayers, setSpotPlayers, isThreeWay, spotPlayerCount, isMultiway, hasFourPlayers } from './api.js';
import { createFourSizing, fourDeadCards, fourTreeText, watchFourEstimate, renderFourResults } from './four_players.js';
import { RangeEditor } from './range_editor.js';
import { initRangeCopy } from './range_copy.js';
import { Browser, cardChip } from './browse.js';
import { RANKS, SUITS, SUIT_GLYPH, cardToString, weightsToText } from './cards.js';
import { initTooltips } from './tooltip.js';
import { initPreflopLab } from './preflop_lab.js';
import { exportPublicationLabel } from './preflop_preview.js';
import { findLabExport, labBrowseContext } from './lab_context.js';
import { initReports } from './reports.js';
import { initMyHands } from './my_hands.js';
import { initPractice } from './practice.js';
import { browsePath, browseCell, roomFor } from './hand_check.js';
import { initBrowseBestSize } from './best_size.js';
import { initTrust } from './trust.js';
import { allinThresholdPercent, allinThresholdRequest } from './threshold.js';
import { createPostflopIcm, icmFingerprint } from './postflop_icm.js';
import { createPostflopSideGame, prizeLabel, sideFingerprint } from './postflop_side_game.js';
import { initPixelGrids } from './pixel_grid.js';
import { writtenOver } from './file_name.js';
import { initVersion } from './version.js';
import { initShare, SHARE_LEVEL } from './share.js';
import { cleanName, cleanPositions, sidesText, tabLabel, withPositions } from './positions.js';
import { startTab, DEFAULT_TAB, TAB_STORE } from './start_tab.js';
import { exportTreeConfig, parseTreeConfig, defaultTreeConfigFilename } from './tree_config.js';
import { initSetupConfigs } from './setup_configs.js';
import {
  subsetSizes, parseFlopList, formatBytes, formatDuration, formatEta, defaultOutputDir, buildBatchRequest,
} from './batch_solve.js';
import {
  createGpuMemoryModal, shouldAutoOpenGpuModal, hasGpuMemoryDetails,
} from './gpu_memory_modal.js';
import {
  createEditLinesModal, canonicalLinesFingerprint, formatEditLinesSummary,
  removeInvalidModifications, cloneLines,
} from './edit_lines.js';
import {
  DEFAULT_KEEP, computeMenuStats, rootStreetFromBoard, stageLabel, formatSecs, formatSimplifySummary, normalizeSimplifyConfig, formatGpuNoteZh,
} from './simplify.js';
import { openBrowse, HANDS_OFF } from './live_solve.js';

const $ = id => document.getElementById(id);
initTooltips();
initPixelGrids();
const versionInfo = api.version().catch(() => null); // an older server has no /api/version
initVersion($('app-version'), () => versionInfo, $('app-restart'));
/** True once the running server is known to keep position names with a spot
 *  (server level 9). An older one refuses a spot request that carries them,
 *  so until then the names stay on this page only. */
let serverKeepsPositions = false;
const positionsReady = versionInfo.then(info => {
  serverKeepsPositions = (info?.server_level ?? 0) >= 9;
});
// SHARE SOLVES: the top bar's opt-in switch (off until the user turns it on)
const serverLevel = versionInfo.then(info => info?.server_level ?? 0);
let serverShares = false;
serverLevel.then(lv => { serverShares = lv >= SHARE_LEVEL; });
const SIMPLIFY_LEVEL = 28;
let serverSimplifies = false;
const simplifyState = {
  target: 'off', // 'off' | 'oop' | 'ip'
  keep: [...DEFAULT_KEEP],
  running: false,
  stopping: false,
  activePruned: false,
  pollTimer: null,
  lastStatus: null,
};
serverLevel.then(lv => {
  serverSimplifies = lv >= SIMPLIFY_LEVEL;
  if (typeof syncSimplifyUi === 'function') syncSimplifyUi();
});
initShare({
  els: {
    item: $('share-item'), label: $('share-label'), light: $('share-light'), note: $('share-note'),
    panel: $('share-panel'), toggle: $('share-switch'), word: $('share-switch-word'),
    name: $('share-name'), nameNote: $('share-name-note'),
    postflop: $('share-postflop'), reports: $('share-reports'), hands: $('share-hands'),
    pool: $('share-pool'), poolRow: $('share-pool-row'), poolWord: $('share-pool-word'), old: $('share-old'),
    counts: $('share-counts'), warn: $('share-warn'), sentOpen: $('share-sent-open'), sent: $('share-sent'),
  },
  api, toast, level: serverLevel,
});

// ---------------------------------------------------------------------------
// Tabs
// ---------------------------------------------------------------------------

const tabs = document.querySelectorAll('.tab');
// The tab this page was on before a refresh (read before anything shows a
// tab), and whether a tab has been shown since the page loaded.
let tabBeforeRefresh = null;
try { tabBeforeRefresh = sessionStorage.getItem(TAB_STORE); } catch { /* storage off */ }
let tabShown = false;
function showTab(name) {
  tabShown = true;
  const was = document.querySelector('.tab.active')?.dataset.tab;
  try { sessionStorage.setItem(TAB_STORE, name); } catch { /* storage off */ }
  tabs.forEach(t => t.classList.toggle('active', t.dataset.tab === name));
  // a phone has the tabs on one line that slides: keep the open one in view
  const strip = $('tabs'), on = strip.querySelector('.tab.active');
  if (on && strip.scrollWidth > strip.clientWidth) strip.scrollLeft = on.offsetLeft - strip.offsetLeft - 40;
  document.querySelectorAll('.view').forEach(v =>
    v.classList.toggle('active', v.id === `view-${name}`));
  $('spot-strip').classList.toggle('hidden', !STRIP_TABS.has(name));
  // gate on built, not solved: a built tree is browsable even mid-solve (the
  // server keeps mid-solve browse data fresh) — gating on solved showed the
  // PREVIOUS tree's solution until the first solve finished
  if (name === 'browse' && state.built) browser.refresh();
  if (name === 'setup') {
    drawChart(chartHistory); // canvas can't size/draw while hidden
    recheckFour();
  }
  if (name === 'hands') myHands.show();
  if (name === 'practice') practice.show();
  else if (was === 'practice') practice.hide();
  renderStrip();
}
tabs.forEach(t => t.addEventListener('click', () => showTab(t.dataset.tab)));

const state = {
  built: false,
  solved: false,
  saved: false,         // current solve persisted via save/load (gates discard confirms)
  running: false,       // last /api/status was "running" (gates discard confirms)
  stopping: false,      // STOP clicked and the solve has not ended yet
  building: false,      // a BUILD request is in flight
  loading: false,       // a save is being opened
  drift: false,         // SETUP no longer describes the built tree
  status: null,         // last /api/status payload (strip + run state derive from it)
  builtFingerprint: null, // canonical fingerprint of the spot the built tree solves
  pendingPreflop: null, // last PREFLOP LAB export applied to SETUP
  pendingPreflopKey: null, // SETUP fingerprint of that export (staleness check)

  board: [],          // card strings
  polling: null,
  customLines: [],    // LineOp[] for 2-player Edit Lines
  customLinesValidation: null, // latest { validCount, invalidCount, modifications }
};

/** Postflop screens that show the shared spot strip (the Preflop Lab has its
 *  own session). */
const STRIP_TABS = new Set(['setup', 'browse', 'reports']);

// ---------------------------------------------------------------------------
// Range editor
// ---------------------------------------------------------------------------

// Tournament payouts (ICM) for the spot, under Pot & stack.
const postflopIcm = createPostflopIcm(document.querySelector('#panel-money .field-grid'), { seats: 2, seatNames: () => seatNames(), onChange: () => postflopSide.refresh() });
// The side game of a flop from the Preflop Lab, under the payouts.
const postflopSide = createPostflopSideGame(document.querySelector('#panel-money .postflop-icm'), {
  names: () => (setupPlayers > 2 ? seatNames() : positionNames() || ['OOP', 'IP']),
  payouts: () => postflopIcm.on,
  onChange: () => scheduleSessionRefresh(),
});

/** Each player count keeps its own range slots, in acting order. */
const THREE_SLOT = 2;
const FOUR_SLOT = THREE_SLOT + 3;
const firstSlot = n => n === 4 ? FOUR_SLOT : n === 3 ? THREE_SLOT : 0;
const editor = new RangeEditor($('range-matrix'), {
  textEl: $('range-text'),
  countEl: $('range-combo-count'),
  brushEl: $('brush-weight'),
  brushValEl: $('brush-weight-val'),
  undoEl: $('range-undo'),
  redoEl: $('range-redo'),
  noteEl: $('range-note'),
  onStep: (dir, what, byKey) => {
    // the buttons are at the grid, the keys work from anywhere on the page
    if (byKey) toast(`${dir === 'undo' ? 'undid' : 'redid'}: ${what} (${document.querySelector('.rtab.active').textContent})`);
    scheduleSessionRefresh();
  },
  slots: FOUR_SLOT + 4,
});

const commitRange = watchRangeInput(editor, api, refreshSession);

/** Show one range tab (and its range in the grid). */
function selectRangeTab(slot) {
  document.querySelectorAll('.rtab').forEach(x =>
    x.classList.toggle('active', +x.dataset.player === slot));
  editor.setPlayer(slot);
}
document.querySelectorAll('.rtab').forEach(b => {
  b.addEventListener('click', async () => { if (await commitRange()) selectRangeTab(+b.dataset.player); });
});

// ---------------------------------------------------------------------------
// Players: 2 (heads-up), 3 or 4
// ---------------------------------------------------------------------------

/** How many players the form on this page is for. The spot that is loaded
 *  has its own count (spotPlayers()); the two differ only until BUILD. */
let setupPlayers = 2;
/** The count the form was on when the page was last used. */
let lastPlayers = 2;
try {
  const count = +localStorage.getItem('gtopen-setup-players');
  if (count === 3 || count === 4) lastPlayers = count;
} catch { /* storage off */ }
const SEAT_DEFAULTS = ['BB', 'CO', 'BTN'];
const THREE_RANGES = [
  '22-QQ,A2s-AJs,K5s-KJs,Q8s-QJs,J8s+,T7s+,96s+,86s+,75s+,64s+,54s,A8o-AJo,KTo+,QTo+,JTo',
  '22-JJ,A2s-AJs,K9s+,Q9s+,J9s+,T8s+,97s+,87s,76s,65s,ATo-AJo,KJo+,QJo',
  '22-QQ,A2s-AQs,K7s+,Q8s+,J8s+,T8s+,97s+,86s+,75s+,65s,54s,A9o-AQo,KTo+,QTo+,JTo',
];
// A short-stacked demo keeps the initial flop small. Each range is editable.
const FOUR_RANGES = ['77,22,KJs,76s', '99,88,KTs,87s', 'QQ,JJ,AQs,KQs', 'AA,TT,AKs,JTs'];
const seatDefaults = n => n === 4 ? ['SB', 'BB', 'CO', 'BTN'] : SEAT_DEFAULTS;
const cleanSeats = (names, n) => seatDefaults(n).map((name, i) => cleanName(names?.[i]) || name);
const seatField = (key, n = setupPlayers) => $(`cfg-${n === 4 ? 'four-' : ''}${key}`);
const seatNames = (n = setupPlayers) => cleanSeats(seatDefaults(n).map((_, i) => seatField(`seat-${i}`, n).value), n);
const stacks = () => seatDefaults(setupPlayers).map((_, i) => +seatField(`stack-${i}`).value);

function syncSeatNames() {
  if (setupPlayers > 2) seatNames().forEach((name, i) => {
    const tab = document.querySelector(`.rtab[data-player="${firstSlot(setupPlayers) + i}"]`);
    if (tab && tab.textContent !== name) tab.textContent = name;
  });
  if (setupPlayers === 4) fourSizing.showNames();
  postflopIcm.showNames();
  postflopSide.refresh();
}
document.querySelectorAll('#panel-money .seat-name').forEach(el => el.addEventListener('input', syncSeatNames));
document.querySelectorAll('#panel-money .only-4 .seat-name').forEach((el, i) => {
  el.addEventListener('change', () => { el.value = seatNames(4)[i]; });
});

/** The two-player position names typed in SETUP ([first to act, last to
 *  act]), or null when both are empty: the players are then OOP and IP. */
const positionNames = () => cleanPositions([$('cfg-pos-0').value, $('cfg-pos-1').value]);

/** The two range tabs carry the names: "BB · OOP" / "BTN · IP". */
function syncPositionNames() {
  const names = positionNames();
  [0, 1].forEach(p => {
    const tab = document.querySelector(`.rtab[data-player="${p}"]`);
    const text = tabLabel(names, p);
    if (tab && tab.textContent !== text) tab.textContent = text;
  });
  if (typeof syncSimplifyUi === 'function') syncSimplifyUi();
  postflopSide.refresh();
}

function setPositionFields(names) {
  const clean = cleanPositions(names);
  [0, 1].forEach(p => { $(`cfg-pos-${p}`).value = clean?.[p] || ''; });
  syncPositionNames();
}

/** Names are labels, so typing one never asks for a rebuild: while SETUP
 *  still describes the loaded two-player spot, the loaded spot (Browse, and
 *  the next save of it) takes the new names at once. */
let positionsTimer = null;
/** Names typed here are still on their way to the server: a status reply
 *  from before they land must not put the old ones back. */
let positionsDirty = false;
async function pushPositions() {
  positionsTimer = null;
  try {
    if (!state.built || state.building || spotPlayers() !== 2 || setupPlayers !== 2) return;
    const cfg = currentSpotRequest({ quiet: true });
    if (!cfg || spotFingerprint(cfg) !== state.builtFingerprint) return;
    const names = positionNames();
    browser.setPositions(names);
    state.builtSpot = withPositions(state.builtSpot, names);
    renderStrip();
    try { localStorage.setItem('gtopen-last-spot', JSON.stringify(withPositions(cfg, names))); } catch { /* storage off */ }
    if (serverKeepsPositions) await api.setPositions(names);
  } catch (e) {
    reportError(e, pushPositions, 'position names not saved');
  } finally {
    if (positionsTimer == null) positionsDirty = false;
  }
}
for (const p of [0, 1]) {
  $(`cfg-pos-${p}`).addEventListener('input', () => {
    syncPositionNames();
    renderStrip();
    positionsDirty = true;
    clearTimeout(positionsTimer);
    positionsTimer = setTimeout(pushPositions, 400);
  });
}

const REPORT_RUN_TIP = $('rep-run').dataset.tip || '';
/** Switching the draft never changes the loaded solve. */
function setSetupPlayers(n) {
  const refreshDeck = setupPlayers === 4 || n === 4;
  setupPlayers = n === 4 && hasFourPlayers() ? 4 : n === 3 ? 3 : 2;
  if (refreshDeck) renderDeckPicker();
  for (const count of [3, 4]) $('view-setup').classList.toggle(`players-${count}`, setupPlayers === count);
  $('seg-players').querySelectorAll('button').forEach(b => {
    const on = +b.dataset.v === setupPlayers;
    b.classList.toggle('active', on);
    b.setAttribute('aria-pressed', on ? 'true' : 'false');
  });
  postflopIcm.setSeats(setupPlayers);
  syncSeatNames();
  const first = firstSlot(setupPlayers);
  if (editor.player < first || editor.player >= first + setupPlayers) selectRangeTab(first);
  // Reports solve many flops with the two-player solver
  $('rep-run').disabled = setupPlayers > 2;
  $('rep-run').dataset.tip = setupPlayers > 2
    ? 'Reports are for two players only for now. Set Players to 2 on the Setup/Solve Postflop page to run one.'
    : REPORT_RUN_TIP;
  try { localStorage.setItem('gtopen-setup-players', String(setupPlayers)); } catch { /* storage off */ }
  if (typeof syncSimplifyUi === 'function') syncSimplifyUi();
}
$('seg-players').addEventListener('click', async e => {
  const b = e.target.closest('button');
  if (!b || b.disabled || +b.dataset.v === setupPlayers) return;
  setSetupPlayers(+b.dataset.v);
  if (setupPlayers === 4) await fillFourRanges().catch(reportError);
  refreshSession();
});
$('range-clear').addEventListener('click', () => editor.clear());
$('range-all').addEventListener('click', () => editor.fillAll());
$('range-apply-text').addEventListener('click', async () => {
  if (!await commitRange(true)) return;
  refreshSession();
});

// Range presets are Preflop Lab exports: each one restores both ranges,
// pot, stack and rake in one click (SEND TO POSTFLOP creates them).
// one-time rebrand migration: carry saved lab spots / last config over
for (const [o, n] of [['freepio-pfl-spots', 'gtopen-pfl-spots'],
                      ['freepio-last-spot', 'gtopen-last-spot']]) {
  if (localStorage.getItem(o) != null && localStorage.getItem(n) == null) {
    localStorage.setItem(n, localStorage.getItem(o));
  }
}
const pflSpots = () => JSON.parse(localStorage.getItem('gtopen-pfl-spots') || '[]');

function refreshPresetDropdown() {
  const sel = $('preset-select');
  sel.innerHTML = '<option value="">from Preflop Lab\u2026</option>';
  const labs = pflSpots();
  if (!labs.length) {
    const o = document.createElement('option');
    o.disabled = true;
    o.textContent = 'SEND TO POSTFLOP in the Preflop Lab saves spots here';
    sel.appendChild(o);
    return;
  }
  labs.forEach((sp, i) => {
    const o = document.createElement('option');
    o.value = `pfl:${i}`; o.textContent = sp.name;
    sel.appendChild(o);
  });
}
refreshPresetDropdown();
$('preset-select').addEventListener('change', async () => {
  const sel = $('preset-select');
  const v = sel.value;
  sel.value = '';
  if (!v.startsWith('pfl:')) return;
  const sp = pflSpots()[+v.slice(4)];
  if (!sp) return;
  const put = () => (Array.isArray(sp.positions) ? applyExportedThreeWay(sp) : applyExportedSpot(sp));
  await put().catch(e => reportError(e, put));
});

/** Fingerprint of the SETUP fields a Preflop Lab export pins down (ranges,
 *  pot, stack) — compared at build time so a build that no longer matches the
 *  export doesn't inherit its ribbon/positions/villain profiles. */
function preflopKey() {
  return JSON.stringify([editor.textFor(0), editor.textFor(1),
    +$('cfg-pot').value, +$('cfg-stack').value]);
}

/** The ranges of a spot into the editor, the first one into slot `first`. With
 *  one that cannot be read it rejects and leaves all of them empty: the ones
 *  of the spot before must not be solved under the new pot and board. `from`
 *  names the spot, and undo can then take each range back; without it they are
 *  the ranges the page starts with. */
async function putRanges(first, texts, { saved, from } = {}) {
  const read = await Promise.allSettled(texts.map(text => editor.weightsOf(text)));
  const failed = read.find(r => r.status === 'rejected');
  read.forEach(({ value }, i) => editor.setRange(first + i, failed ? new Float32Array(1326) : value,
    { saved: saved && !failed, text: texts[i] || '', from }));
  if (failed) throw failed.reason;
}

// A range's text as SETUP sends it (an export's own text is written
// differently), kept so each export is parsed once.
const setupTextCache = new Map();
function setupTextOf(text) {
  if (!setupTextCache.has(text)) {
    const p = api.parseRange(text)
      .then(r => weightsToText(Array.from(Float32Array.from(r.weights))));
    p.catch(() => setupTextCache.delete(text));
    setupTextCache.set(text, p);
  }
  return setupTextCache.get(text);
}

/** Give Browse the Preflop Lab hand of the spot the server holds when the
 *  page no longer has it: after a page refresh, an app restart or a loaded
 *  save. The exports SEND TO POSTFLOP kept in this browser are matched by
 *  ranges, pot and stack, so an edited spot stays without one. Looked up
 *  once per built spot. */
let labCheckedFor = null;
async function restoreLabContext() {
  const fp = state.builtFingerprint, req = state.builtSpot;
  if (!state.built || !fp || !req || isMultiway(req) || browser.preflop || labCheckedFor === fp) return;
  labCheckedFor = fp;
  const ex = await findLabExport(pflSpots(), req, setupTextOf).catch(() => null);
  if (!ex || browser.preflop || state.builtFingerprint !== fp) return;
  browser.preflop = labBrowseContext(ex);
  if ($('view-browse').classList.contains('active')) browser.refresh();
}

/** Load a preflop-lab export into SETUP: both ranges, pot, stack, tab labels.
 *  Also remembered so BUILD TREE hands the preflop line to Browse's ribbon. */
async function applyExportedSpot(ex) {
  setSetupPlayers(2);
  $('cfg-pot').value = ex.pot_bb;
  $('cfg-stack').value = ex.eff_stack_bb;
  if (ex.rake_pct != null) $('cfg-rake').value = ex.rake_pct;
  if (ex.rake_cap != null) $('cfg-rakecap').value = ex.rake_cap;
  postflopIcm.set(ex.icm || null);
  postflopSide.set(ex);
  await putRanges(0, [ex.range_oop, ex.range_ip], { from: 'the Preflop Lab spot' });
  let previewNote = $('setup-preflop-preview');
  if (!previewNote) {
    previewNote = document.createElement('div');
    previewNote.id = 'setup-preflop-preview';
    previewNote.className = 'pfl-preview-note';
    $('panel-ranges').appendChild(previewNote);
  }
  previewNote.textContent = exportPublicationLabel(ex.publication);
  previewNote.classList.toggle('hidden', !ex.publication);
  state.pendingPreflop = ex;
  state.pendingPreflopKey = preflopKey();
  // the positions from the lab: the range tabs read "BB · OOP" / "UTG · IP"
  // and Browse names the players by them
  setPositionFields([ex.oop_pos, ex.ip_pos]);
  selectRangeTab(0);
  showTab('setup');
  refreshSession();
}

/** Load a three-player Preflop Lab export into SETUP: the three ranges, seat
 *  names, stacks, pot and rake, with Players on 3. The board stays as it is. */
async function applyExportedThreeWay(ex) {
  setSetupPlayers(3);
  const num = x => +(+x).toFixed(2);
  $('cfg-pot').value = num(ex.pot_bb);
  ex.positions.forEach((pos, i) => {
    $(`cfg-seat-${i}`).value = cleanName(pos) || SEAT_DEFAULTS[i];
    $(`cfg-stack-${i}`).value = num(ex.stacks_bb[i]);
  });
  if (ex.rake_pct != null) $('cfg-rake').value = ex.rake_pct;
  if (ex.rake_cap != null) $('cfg-rakecap').value = ex.rake_cap;
  postflopIcm.set(ex.icm || null);
  postflopSide.set(ex);
  await putRanges(THREE_SLOT, ex.ranges, { from: 'the Preflop Lab spot' });
  syncSeatNames();
  selectRangeTab(THREE_SLOT);
  $('setup-preflop-preview')?.classList.add('hidden');
  showTab('setup');
  refreshSession();
}

/** Restore the fields that belong only to this player count. */
function fillSeatFields(spot) {
  const n = spotPlayerCount(spot);
  cleanSeats(spot.seats, n).forEach((name, i) => {
    seatField(`seat-${i}`, n).value = name;
    if (spot.stacks?.[i] != null) seatField(`stack-${i}`, n).value = spot.stacks[i];
  });
  if (spot.max_raises != null) seatField('maxraises', n).value = spot.max_raises;
  if (n === 4) {
    $('cfg-dead').value = spot.dead || '';
    $('run-four-algo').value = spot.algorithm === 'pcfr+' ? 'pcfr+' : 'dcfr';
    fourSizing.set(spot.sizes || []);
    return;
  }
  (spot.sizes || []).forEach((sz, st) => {
    for (const kind of ['bet', 'raise']) {
      const input = document.querySelector(
        `#sizes-body input[data-who="all"][data-kind="${kind}"][data-street="${st}"]`);
      if (input && sz[kind] != null) input.value = sz[kind];
    }
  });
}

// A checkpoint can have exact combo weights or use a different shorthand.
// Retain its original range while the corresponding grid is unchanged.
let restoredFour = [];
let fourRangesReady;
// Parse four ranges only on first use or on LOAD. A slower response for
// the starter ranges must never overwrite a newly opened solve.
function fillFourRanges(spot, from) {
  if (!spot && fourRangesReady) return fourRangesReady;
  const raw = spot?.ranges || lastSpot4?.ranges || FOUR_RANGES;
  const prev = fourRangesReady;
  const job = (async () => {
    try {
      await prev?.catch(() => {});
      await putRanges(FOUR_SLOT, raw, { from });
      restoredFour = raw.map((range, i) => ({ raw: range, text: editor.textFor(FOUR_SLOT + i) }));
    } catch (e) {
      if (fourRangesReady === job) fourRangesReady = null;
      throw e;
    }
  })();
  fourRangesReady = job;
  return job;
}

function rangeFor(i) {
  const text = editor.textFor(firstSlot(setupPlayers) + i);
  const held = setupPlayers === 4 && restoredFour[i];
  return held && held.text === text ? held.raw : text;
}

/** `ranges` and `from` as in applySpotToSetup. */
async function fillMultiwayForm(spot, { ranges = true, from } = {}) {
  const n = spotPlayerCount(spot);
  fillSeatFields(spot);
  if (spot.starting_pot != null) $('cfg-pot').value = spot.starting_pot;
  if (spot.rake_pct != null) $('cfg-rake').value = spot.rake_pct;
  if (spot.rake_cap != null) $('cfg-rakecap').value = spot.rake_cap;
  if (spot.allin_threshold != null) $('cfg-allinthr').value = +spot.allin_threshold;
  if (spot.add_allin != null) $('cfg-addallin').checked = !!spot.add_allin;
  postflopIcm.set(spot.icm || null);
  postflopSide.set(spot);
  if (spot.board) {
    state.board = spot.board.match(/.{2}/g) || state.board;
    renderBoardInput(); renderDeckPicker();
  }
  syncSeatNames();
  if (ranges) {
    if (n === 4) await fillFourRanges(spot, from);
    else await putRanges(firstSlot(n), Array.from({ length: n }, (_, i) => spot.ranges?.[i]), { saved: true, from });
    if (setupPlayers === n) selectRangeTab(firstSlot(n));
  }
}

/** Put a spot request (the shape /api/spot takes and /api/status echoes as
 *  `spot_request`) into the SETUP form; with `ranges`, the range grids too, and
 *  `from` is what undo calls the spot there (putRanges).
 *  Used by LOAD (SETUP must describe the loaded solve) and by the last-spot
 *  restore at the bottom of this file. */
async function applySpotToSetup(spot, { ranges = true, from } = {}) {
  $('setup-preflop-preview')?.classList.add('hidden');
  if (isMultiway(spot)) {
    setSetupPlayers(spotPlayerCount(spot));
    await fillMultiwayForm(spot, { ranges, from });
    refreshSession();
    return;
  }
  setSetupPlayers(2);
  setPositionFields(spot.positions);
  if (spot.starting_pot != null) $('cfg-pot').value = spot.starting_pot;
  if (spot.effective_stack != null) $('cfg-stack').value = spot.effective_stack;
  if (spot.rake_pct != null) $('cfg-rake').value = spot.rake_pct;
  if (spot.rake_cap != null) $('cfg-rakecap').value = spot.rake_cap;
  if (spot.allin_threshold != null) $('cfg-allinthr').value = allinThresholdPercent(spot.allin_threshold);
  if (spot.add_allin != null) $('cfg-addallin').checked = !!spot.add_allin;
  state.customLines = Array.isArray(spot.lines) ? cloneLines(spot.lines) : [];
  state.customLinesValidation = null;
  postflopIcm.set(spot.icm || null);
  postflopSide.set(spot);
  if (spot.board) {
    state.board = spot.board.match(/.{2}/g) || state.board;
    renderBoardInput(); renderDeckPicker();
  }
  for (const who of ['oop', 'ip']) {
    (spot[who] || []).forEach((sz, st) => {
      for (const kind of ['bet', 'raise', 'donk']) {
        const input = document.querySelector(
          `#sizes-body input[data-who="${who}"][data-kind="${kind}"][data-street="${st}"]`);
        if (input && sz[kind] !== undefined && sz[kind] !== null) input.value = sz[kind];
      }
    });
  }
  if (ranges) {
    await putRanges(0, [spot.range_oop, spot.range_ip], { saved: true, from });
    selectRangeTab(0);
  }
  syncEditLinesUi();
  scheduleLineValidation();
  if (typeof syncSimplifyUi === 'function') syncSimplifyUi();
  refreshSession();
}

// last-built spot from a previous session (the rest of it is restored into
// SETUP at the bottom of this file)
function lastBuilt(n) {
  try {
    const spot = JSON.parse(localStorage.getItem(n === 2 ? 'gtopen-last-spot' : `gtopen-last-spot-${n}`));
    return spotPlayerCount(spot) === n ? spot : null;
  } catch { return null; }
}
const lastSpot = lastBuilt(2);
const lastSpot3 = lastBuilt(3);
const lastSpot4 = lastBuilt(4);

// starting ranges: the last-built spot's when present — a rebuild after a
// reload must solve what the user configured, not the demo — else demo
// defaults so the app is usable immediately. Parse all initial ranges in
// parallel (single round-trip instead of three serial waits over remote links).
const defaultOopText = lastSpot && lastSpot.range_oop ? lastSpot.range_oop :
  '55-22,A8s-A2s,K9s-K6s,Q9s-Q6s,J9s-J7s,T8s+,97s+,86s+,75s+,64s+,54s,AJo-A8o,KTo-K9o,QTo+,JTo,T9o,98o';
const defaultIpText = lastSpot && lastSpot.range_ip ? lastSpot.range_ip :
  '22+,A2s+,K6s+,Q8s+,J8s+,T8s+,97s+,87s,76s,65s,A8o+,KTo+,QTo+,JTo';
const rangesReady = Promise.all([
  editor.setRangeText(0, defaultOopText, { saved: !!lastSpot?.range_oop }).catch(() => {}),
  editor.setRangeText(1, defaultIpText, { saved: !!lastSpot?.range_ip }).catch(() => {}),
  ...[0, 1, 2].map(i =>
    editor.setRangeText(THREE_SLOT + i, lastSpot3?.ranges?.[i] || THREE_RANGES[i], { saved: !!lastSpot3?.ranges?.[i] }).catch(() => {})),
]).then(() => {
  if (setupPlayers > 2 && editor.player < THREE_SLOT) selectRangeTab(firstSlot(setupPlayers));
  refreshSession();
});

// ---------------------------------------------------------------------------
// Board picker
// ---------------------------------------------------------------------------

function renderBoardInput() {
  const el = $('board-input-cards');
  $('setup-street').textContent = state.board.length < 3
    ? `${3 - state.board.length} more to select`
    : `${['Flop', 'Turn', 'River'][state.board.length - 3]} · ${state.board.length} cards`;
  el.innerHTML = '';
  state.board.forEach((cs, k) => {
    const chip = cardChip(cs);
    chip.dataset.tip = 'Click to remove this card from the board.';
    chip.addEventListener('click', () => {
      state.board.splice(k, 1);
      renderBoardInput(); renderDeckPicker();
    });
    el.appendChild(chip);
  });
  for (let k = state.board.length; k < 5; k++) {
    const ph = document.createElement('div');
    ph.className = 'placeholder';
    el.appendChild(ph);
  }
}

function renderDeckPicker() {
  const dead = new Set(setupPlayers === 4 ? fourDeadCards($('cfg-dead').value).match(/../g) : []);
  const el = $('deck-picker');
  el.innerHTML = '';
  // one row per suit (s/h/d/c), one column per rank (A..2)
  for (const s of [3, 2, 1, 0]) {
    for (let r = 12; r >= 0; r--) {
      const cs = RANKS[r] + SUITS[s];
      const b = document.createElement('button');
      b.className = 'pick';
      b.innerHTML = `${RANKS[r]}<span class="suit-${SUITS[s]}">${SUIT_GLYPH[SUITS[s]]}</span>`;
      if (state.board.includes(cs)) b.classList.add('on', `cbg-${SUITS[s]}`);
      else if (dead.has(cs)) {
        b.disabled = true;
        b.classList.add('used');
        b.setAttribute('aria-label', cs + ' is a dead card');
      } else if (state.board.length >= 5) b.classList.add('used');
      b.addEventListener('click', () => {
        const i = state.board.indexOf(cs);
        if (i >= 0) state.board.splice(i, 1);
        else if (state.board.length < 5) state.board.push(cs);
        renderBoardInput(); renderDeckPicker();
      });
      el.appendChild(b);
    }
  }
}
$('cfg-dead').addEventListener('input', renderDeckPicker);
$('cfg-dead').addEventListener('change', e => {
  const cards = fourDeadCards(e.target.value);
  if (/^(?:[2-9TJQKA][cdhs])*$/.test(cards)) e.target.value = (cards.match(/../g) || []).join(' ');
});
state.board = ['K' + 's', '7' + 'h', '2' + 'd'];
renderBoardInput();
renderDeckPicker();

// ---------------------------------------------------------------------------
// Sizes table
// ---------------------------------------------------------------------------

const SIZE_ROWS = [
  ['OOP bet', 'oop', 'bet'], ['OOP raise', 'oop', 'raise'], ['OOP donk', 'oop', 'donk'],
  ['IP bet', 'ip', 'bet'], ['IP raise', 'ip', 'raise'],
  // Multiway seats share a menu, separate for each player count.
  ['Bet', 'all', 'bet'], ['Raise', 'all', 'raise'],
  ['Bet', 'four', 'bet'], ['Raise', 'four', 'raise'],
];
const SIZE_TIPS = {
  'OOP bet': 'Sizes OOP may bet when no one has bet yet this street (e.g. a c-bet after raising, or a lead after a check-through).',
  'OOP raise': 'Sizes OOP may raise when facing a bet: % of pot after a hypothetical call, or a 2.5x multiple.',
  'OOP donk': 'Sizes for leading INTO the previous street&#39;s aggressor (e.g. betting the turn after check-calling the flop).',
  'IP bet': 'Sizes IP may bet when checked to (or betting first after a check-through).',
  'IP raise': 'Sizes IP may raise when facing a bet or donk: % of pot after a call, or a 2.5x multiple.',
  'Bet': 'Sizes any player may bet when no one has bet yet this street.',
  'Raise': 'Sizes any player may raise when facing a bet: % of pot after a call, a 2.5x multiple, or a for all-in.',
};
const DEFAULT_SIZES = {
  oop: { bet: ['33', '75', '75'], raise: ['60', '60', '60'], donk: ['', '', ''] },
  ip: { bet: ['33 75', '75', '75'], raise: ['60', '60', '60'], donk: ['', '', ''] },
  all: { bet: ['33', '66', '66'], raise: ['a', 'a', 'a'] },
  four: { bet: ['50', '50', '50'], raise: ['a', 'a', 'a'] },
};

function buildSizesTable() {
  const tbody = $('sizes-body');
  tbody.innerHTML = '';
  for (const [label, who, kind] of SIZE_ROWS) {
    const tr = document.createElement('tr');
    tr.className = who === 'four' ? 'only-4' : who === 'all' ? 'only-3' : 'only-2';
    tr.innerHTML = `<td data-tip="${SIZE_TIPS[label]}" tabindex="0">${label}</td>` + [0, 1, 2].map(st =>
      `<td><input type="text" data-who="${who}" data-kind="${kind}" data-street="${st}"
        aria-label="${['Flop', 'Turn', 'River'][st]} ${label}"
        value="${DEFAULT_SIZES[who][kind][st]}"
        ${kind === 'donk' && st === 0 ? 'disabled placeholder="—"' : ''}></td>`).join('');
    tbody.appendChild(tr);
  }
}
buildSizesTable();
const fourSizing = createFourSizing($('sizes-body'), $('four-seat-sizes'), () => seatNames(4));

function collectSizes(who) {
  const out = [];
  for (let st = 0; st < 3; st++) {
    const get = kind => {
      const input = document.querySelector(
        `#sizes-body input[data-who="${who}"][data-kind="${kind}"][data-street="${st}"]`);
      return input && !input.disabled ? input.value.trim() : '';
    };
    out.push({ bet: get('bet'), raise: get('raise'), donk: who === 'oop' ? get('donk') : '' });
  }
  return out;
}

// ---------------------------------------------------------------------------
// Build tree
// ---------------------------------------------------------------------------

// ---- memory / GPU-eligibility readout -------------------------------------
function gpuPlanText(info) {
  if (info.gpu_available === undefined) return ''; // server too old to report it
  if (!info.gpu_available) return '未使用 GPU：将由 CPU 求解';
  const budget = (info.gpu_cap_mb / 1000).toFixed(1);
  if (!info.vram_mb) return `可用显存 ${budget} GB`;
  if (info.vram_mb <= info.gpu_cap_mb) return `显存充足，可直接使用 GPU（可用 ${budget} GB）`;
  // a spot too big to fit whole can also run on the GPU a part at a time
  if (info.gpu_min_mb > 0) {
    return info.gpu_min_mb <= info.gpu_cap_mb
      ? `显存支持 GPU 分组流式求解（可用 ${budget} GB）`
      : `树过大，超出显存上限（可用 ${budget} GB）：将由 CPU 求解`;
  }
  return `可能超出显存上限（可用 ${budget} GB）：启动求解时自动检测`;
}
function memSummary(info) {
  const mb = info.arena_mb + (info.tree_mb || 0);
  const ram = mb < 5 ? '内存低于 0.01 GB' : `内存约 ${(mb / 1000).toFixed(2)} GB`;
  const vram = info.vram_mb ? ` · 显存峰值约 ${(info.vram_mb / 1000).toFixed(2)} GB` : '';
  const plan = gpuPlanText(info);
  return `${ram}${vram}${plan ? ' · ' + plan : ''}`;
}
// live compute indicator from a poll status. Only asserts GPU/CPU once a solve
// has actually started this session; until then the estimate line carries the plan.
function computeText(st) {
  if (!st.tree) return '';
  if (st.gpu) return st.state === 'running' ? '⚡ 正在使用 GPU 求解' : '⚡ 已由 GPU 求解完成';
  if (st.gpu_note) return `△ ${formatGpuNoteZh(st.gpu_note)}`;
  if (st.state === 'running') return st.tree.gpu_available ? '正在启动 GPU…' : '正在使用 CPU 求解';
  return ''; // built/loaded, not solved: the estimate line already covers it
}

/** The detail line under the Run controls: decision points, hands, memory
 *  and the engine note (the strip owns board/nodes/iter/exploit). */
function detailLine(info, st) {
  const compute = computeText(st);
  if (info.hands?.length === 4) return [fourTreeText(info), compute].filter(Boolean).join(' · ');
  const hands = info.hands ? info.hands.join('/') : `${info.hands_oop}/${info.hands_ip}`;
  return `${info.action_nodes.toLocaleString()} 个决策点 · 手牌组合 ${hands} · ` +
    `${memSummary(info)}${compute ? ` · ${compute}` : ''}`;
}

// Postflop 2-player GPU Memory Analysis floating popup + Details button
const gpuMemModal = createGpuMemoryModal($('gpu-mem-modal'));
window.gpuMemModal = gpuMemModal;
let latestGpuMemory = null;
let latestGpuSpotLabel = '';
let latestGpuMemorySig = '';

function syncGpuMemoryUi(treeInfo, spotReq) {
  const three = isThreeWay(spotReq);
  const hasDetails = hasGpuMemoryDetails({ threeWay: three, treeInfo });
  const btn = $('btn-gpu-details');
  if (btn) btn.classList.toggle('hidden', !hasDetails);
  if (!hasDetails) {
    latestGpuMemory = null;
    latestGpuSpotLabel = '';
    latestGpuMemorySig = '';
    if (gpuMemModal.isOpen()) gpuMemModal.close();
    return;
  }
  const spotLabel = spotReq?.board || '';
  const sig = JSON.stringify(treeInfo.gpu_memory) + '|' + spotLabel;
  latestGpuMemory = treeInfo.gpu_memory;
  latestGpuSpotLabel = spotLabel;
  if (sig !== latestGpuMemorySig) {
    latestGpuMemorySig = sig;
    if (gpuMemModal.isOpen()) {
      gpuMemModal.update(latestGpuMemory, { spotLabel });
    }
  }
}

$('btn-gpu-details')?.addEventListener('click', () => {
  if (latestGpuMemory) {
    gpuMemModal.open(latestGpuMemory, { spotLabel: latestGpuSpotLabel });
  }
});

/** The SETUP page's current spot as a SpotRequest (shared by BUILD and
 *  flop reports). Returns null when the config is incomplete. Quiet skips the
 *  error surface (used by live drift checks). */
function currentSpotRequest({ quiet = false } = {}) {
  if (state.board.length < 3) return null;
  let icm;
  try { icm = postflopIcm.request(); } catch (e) {
    if (!quiet) reportError(e);
    return null;
  }
  const sideGame = setupPlayers === 4 ? {} : postflopSide.request();
  if (setupPlayers > 2) {
    return {
      board: state.board.join(''),
      ...(setupPlayers === 4 ? {
        dead: fourDeadCards($('cfg-dead').value),
        algorithm: $('run-four-algo').value,
      } : {}),
      ranges: Array.from({ length: setupPlayers }, (_, i) => rangeFor(i)),
      starting_pot: +$('cfg-pot').value,
      stacks: stacks(),
      sizes: setupPlayers === 4 ? fourSizing.read()
        : collectSizes('all').map(({ bet, raise }) => ({ bet, raise })),
      rake_pct: +$('cfg-rake').value,
      rake_cap: +$('cfg-rakecap').value,
      max_raises: +seatField('maxraises').value,
      allin_threshold: +$('cfg-allinthr').value,
      add_allin: $('cfg-addallin').checked,
      seats: seatNames(),
      ...(icm ? { icm } : {}),
      ...sideGame,
    };
  }
  const request = {
    board: state.board.join(''),
    range_oop: editor.textFor(0),
    range_ip: editor.textFor(1),
    starting_pot: +$('cfg-pot').value,
    effective_stack: +$('cfg-stack').value,
    rake_pct: +$('cfg-rake').value,
    rake_cap: +$('cfg-rakecap').value,
    allin_threshold: allinThresholdRequest(+$('cfg-allinthr').value),
    add_allin: $('cfg-addallin').checked,
    max_raises: 10,
    oop: collectSizes('oop'),
    ip: collectSizes('ip'),
    ...(icm ? { icm } : {}),
    ...(state.customLines.length ? { lines: cloneLines(state.customLines) } : {}),
    ...sideGame,
    // labels only (not part of the fingerprint below): BB, BTN, …
    ...(serverKeepsPositions && positionNames() ? { positions: positionNames() } : {}),
  };
  // SETUP has no raise cap for two players. A spot that solve-cli saved can
  // have another one: keep it for as long as nothing else was edited.
  const cap = state.built && !isThreeWay(state.builtSpot) ? state.builtSpot?.max_raises : null;
  if (cap != null && cap !== request.max_raises) {
    const held = { ...request, max_raises: cap };
    if (spotFingerprint(held) === state.builtFingerprint) return held;
  }
  return request;
}

/** Canonical fingerprint of a SpotRequest: fixed field order + normalized
 *  values, so the client's own request object and the server's /api/status
 *  echo of it compare equal regardless of JSON key order or f64 round-trip
 *  noise. SOLVE compares SETUP's fingerprint against the built tree's to
 *  catch edits that would otherwise silently solve a stale spot. */
function spotFingerprint(req) {
  if (!req) return null;
  const num = x => Math.round(+x * 1e6) / 1e6; // absorb float round-trips
  const sizes = a => (a || []).map(s =>
    [(s.bet || '').trim(), (s.raise || '').trim(), (s.donk || '').trim()]);
  if (isMultiway(req)) {
    return JSON.stringify([
      req.ranges.length, req.board, req.dead || '', req.ranges,
      num(req.starting_pot), (req.stacks || []).map(num),
      num(req.rake_pct || 0), num(req.rake_cap || 0),
      num(req.allin_threshold), !!req.add_allin, +req.max_raises,
      Array.isArray(req.sizes?.[0]) ? req.sizes.map(sizes) : sizes(req.sizes),
      cleanSeats(req.seats, req.ranges.length),
      icmFingerprint(req.icm), sideFingerprint(req),
    ]);
  }
  return JSON.stringify([
    req.board, req.range_oop, req.range_ip,
    num(req.starting_pot), num(req.effective_stack),
    num(req.rake_pct), num(req.rake_cap),
    num(allinThresholdPercent(req.allin_threshold)),
    !!req.add_allin, +req.max_raises,
    sizes(req.oop), sizes(req.ip),
    icmFingerprint(req.icm), sideFingerprint(req),
    canonicalLinesFingerprint(req.lines),
  ]);
}

// ---------------------------------------------------------------------------
// Session strip + SETUP drift + one error surface
// ---------------------------------------------------------------------------

/** The last failed action, shown in the persistent error bar with a retry. */
let lastFailure = null;

function reportError(e, retry = null, prefix = '') {
  const err = normalizeError(e);
  lastFailure = { message: prefix ? `${prefix} · ${err.message}` : err.message, retry };
  $('error-text').textContent = lastFailure.message;
  $('error-retry').classList.toggle('hidden', !retry);
  $('error-bar').classList.remove('hidden');
}

function clearError() {
  lastFailure = null;
  $('error-bar').classList.add('hidden');
}

$('error-dismiss').addEventListener('click', clearError);
$('error-retry').addEventListener('click', () => {
  const failure = lastFailure;
  if (!failure?.retry) return;
  clearError();
  try {
    const out = failure.retry();
    if (out && typeof out.catch === 'function') out.catch(err => reportError(err, failure.retry));
  } catch (err) {
    reportError(err, failure.retry);
  }
});

const estimateFour = watchFourEstimate(api.estimateFour, (text, blocked) => {
  const box = $('four-estimate');
  box.textContent = text;
  box.classList.toggle('over', blocked);
  state.fourBlocked = blocked;
  syncSolveActions();
});

/** A four-player spot was too big for the memory that was free: look again
 *  when the user comes back, maybe after closing something. */
function recheckFour() {
  if (setupPlayers === 4 && state.fourBlocked) refreshSession();
}
window.addEventListener('focus', recheckFour);

let setupTimer = null;
/** Recompute drift after an edit (debounced: range text is serialized). */
function scheduleSessionRefresh() {
  clearTimeout(setupTimer);
  setupTimer = setTimeout(refreshSession, 150);
  scheduleLineValidation();
}

// ---------------------------------------------------------------------------
// Edit Lines (2-player local action removal)
// ---------------------------------------------------------------------------

function linePreviewBaseRequest() {
  if (setupPlayers !== 2) return null;
  const starting_pot = +$('cfg-pot').value;
  const effective_stack = +$('cfg-stack').value;
  if (!Number.isFinite(starting_pot) || starting_pot <= 0) return null;
  if (!Number.isFinite(effective_stack) || effective_stack <= 0) return null;
  return {
    board: state.board.join(''),
    starting_pot,
    effective_stack,
    rake_pct: +$('cfg-rake').value || 0,
    rake_cap: +$('cfg-rakecap').value || 0,
    allin_threshold: allinThresholdRequest(+$('cfg-allinthr').value),
    add_allin: $('cfg-addallin').checked,
    max_raises: 10,
    oop: collectSizes('oop'),
    ip: collectSizes('ip'),
  };
}

function syncEditLinesUi() {
  const statusEl = $('edit-lines-status');
  const cleanBtn = $('btn-edit-lines-clean');
  if (!statusEl || !cleanBtn) return;
  const total = state.customLines.length;
  if (total === 0) {
    statusEl.textContent = '';
    statusEl.className = 'edit-lines-status dim';
    cleanBtn.classList.add('hidden');
    return;
  }
  const val = state.customLinesValidation;
  const validCount = val ? val.validCount : total;
  const invalidCount = val ? val.invalidCount : 0;
  statusEl.textContent = formatEditLinesSummary({ validCount, invalidCount, totalCount: total });
  statusEl.className = `edit-lines-status ${invalidCount > 0 ? 'is-invalid' : 'has-mods'}`;
  cleanBtn.classList.toggle('hidden', invalidCount === 0);
}

let lineValTimer = null;
let lineValSeq = 0;
let lastLineValKey = '';
function scheduleLineValidation({ force = false } = {}) {
  if (setupPlayers !== 2 || state.customLines.length === 0) {
    clearTimeout(lineValTimer);
    ++lineValSeq;
    state.customLinesValidation = null;
    lastLineValKey = '';
    syncEditLinesUi();
    return;
  }
  const base = linePreviewBaseRequest();
  if (!base) return;
  const key = JSON.stringify([base, state.customLines]);
  if (!force && key === lastLineValKey) return;
  clearTimeout(lineValTimer);
  lineValTimer = setTimeout(async () => {
    const seq = ++lineValSeq;
    lastLineValKey = key;
    try {
      const resp = await api.linePreview({ ...base, path: [], lines: state.customLines });
      if (seq !== lineValSeq) return;
      state.customLinesValidation = {
        validCount: resp.valid_count || 0,
        invalidCount: resp.invalid_count || 0,
        modifications: resp.modifications || [],
      };
      syncEditLinesUi();
    } catch {
      if (seq !== lineValSeq) return;
      // Keep previous validation text on transient errors; build will strictly validate.
    }
  }, force ? 0 : 250);
}

const editLinesModal = createEditLinesModal({
  fetchPreview: body => api.linePreview(body),
  getPreviewBase: linePreviewBaseRequest,
  getPositions: () => positionNames(),
  onApply: (nextLines, preview) => {
    state.customLines = cloneLines(nextLines);
    state.customLinesValidation = preview
      ? {
          validCount: preview.valid_count || 0,
          invalidCount: preview.invalid_count || 0,
          modifications: preview.modifications || [],
        }
      : null;
    lastLineValKey = '';
    syncEditLinesUi();
    refreshSession();
    toast(state.customLines.length
      ? `Applied ${state.customLines.length} line modification${state.customLines.length === 1 ? '' : 's'} — rebuild tree to solve`
      : 'Cleared all line modifications');
  },
});

$('btn-edit-lines')?.addEventListener('click', () => {
  editLinesModal.open(state.customLines);
});
$('btn-edit-lines-clean')?.addEventListener('click', () => {
  const mods = state.customLinesValidation?.modifications || [];
  state.customLines = removeInvalidModifications(state.customLines, mods);
  state.customLinesValidation = null;
  lastLineValKey = '';
  syncEditLinesUi();
  scheduleLineValidation({ force: true });
  refreshSession();
  toast('Removed invalid line modifications');
});

/** Recompute the strip, the run-state line and the action labels from the
 *  live SETUP + last /api/status. Cheap enough to run on every poll. */
function refreshSession() {
  const cfg = currentSpotRequest({ quiet: true });
  const sig = spotFingerprint(cfg);
  estimateFour(setupPlayers === 4, cfg);
  state.drift = !!(state.built && state.builtFingerprint && sig !== state.builtFingerprint);
  renderStrip();
  syncRunState();
  syncSolveActions();
  state.onSessionRefresh?.(); // Browse's list of locks names the solve button
}

// The strip describes the LOADED spot; while SETUP drifts it keeps showing
// what the tree actually solved, and the state pill says they disagree.
function stripSource() {
  if (state.built && state.builtSpot) return state.builtSpot;
  return currentSpotRequest({ quiet: true }) || {
    board: state.board.join(''),
    starting_pot: +$('cfg-pot').value,
    rake_pct: +$('cfg-rake').value,
    rake_cap: +$('cfg-rakecap').value,
    ...(setupPlayers > 2 ? {
      ranges: Array(setupPlayers).fill(''),
      stacks: stacks(),
      sizes: setupPlayers === 4 ? fourSizing.read() : collectSizes('all'),
      max_raises: +seatField('maxraises').value,
      seats: seatNames(),
    } : {
      effective_stack: +$('cfg-stack').value,
      oop: collectSizes('oop'),
      ip: collectSizes('ip'),
    }),
  };
}

/** "33/75" or "33/75·75·75": streets separated by ·, sizes by /. */
function sizeSeq(rows, kind) {
  const streets = (rows || []).map(r => (r?.[kind] || '').trim().replace(/\s+/g, '/'));
  const present = streets.filter(Boolean);
  if (!present.length) return '';
  if (present.length === 3 && present.every(s => s === present[0])) return present[0];
  return streets.map(s => s || '—').join('·');
}

function sizeSummary(spot) {
  if (isMultiway(spot)) {
    const separate = Array.isArray(spot.sizes?.[0]);
    const bets = !separate && sizeSeq(spot.sizes, 'bet');
    const raises = !separate && sizeSeq(spot.sizes, 'raise');
    const n = +spot.max_raises;
    return [separate && 'sizes by seat', bets && `bet ${bets}`, raises && `raise ${raises}`,
      Number.isFinite(n) && `max ${n} raise${n === 1 ? '' : 's'}`].filter(Boolean).join(' · ');
  }
  const parts = [];
  for (const who of ['oop', 'ip']) {
    const rows = spot[who] || [];
    const bits = [];
    const bets = sizeSeq(rows, 'bet');
    const raises = sizeSeq(rows, 'raise');
    const donks = who === 'oop' ? sizeSeq(rows, 'donk') : '';
    if (bets) bits.push(`b ${bets}`);
    if (raises) bits.push(`r ${raises}`);
    if (donks) bits.push(`d ${donks}`);
    if (bits.length) parts.push(`${who.toUpperCase()} ${bits.join(' ')}`);
  }
  return parts.join(' · ');
}

function renderStripBoard(board) {
  const el = $('ss-board');
  el.replaceChildren();
  const cards = (board || '').match(/.{2}/g) || [];
  if (!cards.length) {
    el.textContent = 'no board';
    return;
  }
  for (const cs of cards) {
    const span = document.createElement('span');
    span.className = `ss-card suit-${cs[1]}`;
    span.textContent = cs[0] + SUIT_GLYPH[cs[1]];
    el.append(span);
  }
}

function renderStrip() {
  const spot = stripSource();
  renderStripBoard(spot.board);
  const multi = Array.isArray(spot.ranges);
  // two players as Browse names them; SETUP's own names are those of the next spot, once it has changed
  $('ss-pos').textContent = multi ? cleanSeats(spot.seats, spot.ranges.length).join(' · ')
    : sidesText(state.built && state.builtSpot ? browser.positions : positionNames());
  const amount = x => Number.isFinite(+x) ? +x : '—';
  const stacks = spot.stacks || [];
  const money = [`pot ${amount(spot.starting_pot)}`, !multi
    ? `stack ${amount(spot.effective_stack)}`
    : stacks.every(x => x === stacks[0]) ? `stacks ${amount(stacks[0])}`
      : `stacks ${stacks.map(amount).join(' / ')}`];
  if (+spot.rake_pct > 0) {
    money.push(`rake ${+spot.rake_pct}%${+spot.rake_cap > 0 ? ` cap ${+spot.rake_cap}` : ''}`);
  }
  if (prizeLabel(spot)) money.push(prizeLabel(spot));
  if (spot.dead) money.push(`dead ${spot.dead}`);
  $('ss-money').textContent = money.join(' · ');
  $('ss-sizes').textContent = sizeSummary(spot);

  const info = stripStateInfo();
  const btn = $('ss-state');
  // write only on change: a poll tick that repeats the same state must not
  // churn the DOM (and must not re-announce)
  if (btn.textContent !== info.text) btn.textContent = info.text;
  btn.dataset.tone = info.tone;
  const label = `Loaded spot: ${info.text}. Go to the control that sets it.`;
  if (btn.getAttribute('aria-label') !== label) btn.setAttribute('aria-label', label);
  // The live region carries the phase, not the numbers: while solving, the
  // iteration count changes every second and would be read out forever.
  if (info.phase !== stripPhase) {
    stripPhase = info.phase;
    const live = $('ss-live');
    if (live) live.textContent = STRIP_SAY[info.phase] || info.text;
  }
}

/** " · 1.32%", the accuracy as it follows the round count, or nothing before
 *  the first check. A solve that ended without a last check (STOP on a game too
 *  slow for one) says which round the number is from. */
function accuracyText(st) {
  if (!(st?.exploit_pct > 0 || st?.history?.length)) return '';
  const at = st.history?.at(-1)?.iteration;
  const earlier = st.state !== 'running' && at != null && at !== st.iteration;
  return ` · ${st.exploit_pct.toFixed(2)}%${earlier ? ` at iter ${at.toLocaleString()}` : ''}`;
}

function engineToken(st) {
  if (!st?.tree) return '';
  if (st.gpu) return 'GPU · ';
  if (st.state === 'running' || st.gpu_note) return 'CPU · ';
  return '';
}

/** The strip's state: what to show, its tone, where clicking it should go
 *  (`target`: 'setup' = BUILD TREE, 'solve' = the SOLVE button; both are on
 *  the Setup/Solve Postflop page), and the phase to announce. `phase` changes only on a real state change, so the
 *  live region does not read the iteration count on every poll. */
function stripStateInfo() {
  const st = state.status;
  if (state.building) return { text: 'building…', tone: 'warn', target: 'setup', phase: 'building' };
  if (state.drift) return { text: 'SETUP changed', tone: 'warn', target: 'setup', phase: 'drift' };
  if (!state.built) return { text: 'not built', tone: '', target: 'setup', phase: 'unbuilt' };
  const iter = st?.iteration || 0;
  const pct = accuracyText(st);
  const fits = st?.fits?.length ? ` · fitting ${st.fits.length}` : '';
  if (st?.state === 'running') {
    if (state.stopping) return { text: `stopping · iter ${iter.toLocaleString()}${pct}`, tone: 'live', target: 'solve', phase: 'stopping' };
    return { text: `${engineToken(st)}iter ${iter.toLocaleString()}${pct}`, tone: 'live', target: 'solve', phase: 'running' };
  }
  if (iter > 0) {
    const word = st?.state === 'stopped' ? 'stopped' : 'solved';
    return {
      text: `${engineToken(st)}${word} · iter ${iter.toLocaleString()}${pct}${fits}`,
      tone: 'ok', target: 'solve', phase: `solve-${word}`,
    };
  }
  return {
    text: st?.tree?.nodes
      ? `${engineToken(st)}built ${st.tree.nodes.toLocaleString()} nodes`
      : `${engineToken(st)}built`,
    tone: 'ok',
    target: 'setup',
    phase: 'built',
  };
}

/** What the live region says for a phase: one short phrase, never the numbers. */
const STRIP_SAY = {
  building: 'building the tree',
  drift: 'SETUP changed — the tree no longer matches it',
  unbuilt: 'no tree built',
  running: 'solving',
  stopping: 'stopping the solve',
  'solve-solved': 'solve finished',
  'solve-stopped': 'solve stopped',
  built: 'tree built',
};
let stripPhase = null;

/** What the run line's tooltip says in each state: the explanation that used
 *  to be a notice box across the top of the page. */
const RUN_TIPS = {
  building: 'Building the tree from the setup on this page.',
  loading: 'The save is being opened. It takes the place of what is open now.',
  drift: 'The setup on this page no longer matches the tree that was built. BUILD TREE or SOLVE builds it again from what is on the page now.',
  unbuilt: 'No tree yet. SOLVE builds one from the setup on this page, then solves it.',
  running: 'The solve is running. The % compares what a perfect opponent could still gain with the starting pot in chips.',
  ended: 'How the last solve ended. The % compares what a perfect opponent could still gain with the starting pot in chips.',
  built: 'The tree is built. Press SOLVE to solve it.',
};

/** One short line under BUILD TREE / SOLVE / STOP: what state the tree is in,
 *  or how far the run got. Same numbers as the strip, local to the controls
 *  that use them. */
function syncRunState() {
  const st = state.status;
  const running = st?.state === 'running';
  const el = $('run-state');
  let text = '', tone = '', tip = '';
  if (state.building) { text = 'building…'; tone = 'warn'; tip = RUN_TIPS.building; }
  else if (state.loading) { text = 'opening the save…'; tone = 'warn'; tip = RUN_TIPS.loading; }
  else if (state.drift) { text = 'SETUP changed'; tone = 'warn'; tip = RUN_TIPS.drift; }
  else if (!state.built) { text = 'not built'; tone = 'warn'; tip = RUN_TIPS.unbuilt; }
  else if (running) {
    const pct = accuracyText(st);
    text = `${state.stopping ? 'stopping · ' : engineToken(st)}iter ${st.iteration.toLocaleString()}${pct}`;
    tone = 'live'; tip = RUN_TIPS.running;
  } else if ((st?.iteration || 0) > 0) {
    const pct = accuracyText(st);
    const fits = st.fits?.length
      ? ` · fitting ${st.fits.length} (off ${(Math.max(...st.fits.map(f => f.max_error)) * 100).toFixed(1)} pts)`
      : '';
    text = `${engineToken(st)}${st.state} · iter ${st.iteration.toLocaleString()}${pct}${fits}`;
    tone = 'ok'; tip = RUN_TIPS.ended;
  } else {
    text = 'built · not solved'; tip = RUN_TIPS.built;
  }
  // write only on change: this runs on every poll
  if (el.textContent !== text) el.textContent = text;
  el.dataset.tone = tone;
  if (el.dataset.tip !== tip) el.dataset.tip = tip;
  // a changed setup marks the button that rebuilds, instead of a notice box
  $('btn-build').classList.toggle('due', state.drift && !state.building);
  // Browse is the next step as soon as there is a tree (it is browsable mid-solve)
  $('btn-browse').classList.toggle('hidden', !state.built || state.building);
}

/** SOLVE/RE-SOLVE/REBUILD & SOLVE, and the controls that only apply mid-run. */
function syncSolveActions() {
  const st = state.status;
  const running = st?.state === 'running' || simplifyState.running;
  const done = !!st && st.iteration > 0 && (st.state === 'done' || st.state === 'stopped');
  const blocked = setupPlayers === 4 && state.fourBlocked;
  // a save that is being opened takes the place of what is open, as a build
  // does: neither starts while the other is at work
  const busy = !!(state.building || state.loading);
  $('btn-build').disabled = !!(busy || blocked);
  $('btn-load').disabled = busy;
  const label = state.drift ? 'REBUILD & SOLVE' : done ? 'RE-SOLVE' : 'SOLVE';
  for (const id of ['btn-solve', 'btn-solve-top']) {
    // while the tree builds the button keeps the word that was pressed and
    // is dimmed: the status still describes the tree being replaced, so the
    // label would flip to RE-SOLVE for the length of the build
    if (!state.building && $(id).textContent !== label) $(id).textContent = label;
    $(id).disabled = !!(busy || (blocked && (!state.built || state.drift)));
  }
  $('solve-controls').classList.toggle('hidden', !state.built);
  // SOLVE and STOP share one place, in the header and on the page (as in the
  // Preflop Lab): STOP takes it while a solve runs
  for (const id of ['btn-solve', 'btn-solve-top']) $(id).classList.toggle('hidden', running);
  for (const id of ['btn-stop', 'btn-stop-top']) $(id).classList.toggle('hidden', !running);
  // STOP answers at once: both buttons say "stopping" from the click until
  // the solve has ended (it finishes its iteration and measures one last time)
  const stopping = running && (state.stopping || simplifyState.stopping);
  for (const id of ['btn-stop', 'btn-stop-top']) {
    $(id).disabled = !running || stopping;
    $(id).classList.toggle('busy', stopping);
    const word = stopping ? 'STOPPING\u2026' : 'STOP';
    if ($(id).textContent !== word) $(id).textContent = word;
  }
}

// Clicking the state goes to the control that owns it, on the Postflop Setup
// & Solve page: BUILD TREE for built/not-built/SETUP-changed, SOLVE for a run.
$('ss-state').addEventListener('click', () => {
  const info = stripStateInfo();
  showTab('setup');
  const btn = info.target === 'solve' ? $('btn-solve') : $('btn-build');
  $('panel-solve').scrollIntoView({ block: 'nearest' });
  // STOP takes SOLVE's place while a run is on
  (btn.classList.contains('hidden') ? $('btn-stop') : btn).focus({ preventScroll: true });
});
$('btn-browse').addEventListener('click', () => showTab('browse'));

// SETUP is the source of truth: any edit re-checks drift. Range painting only
// commits on mouseup, so that is the event the matrix can be watched through.
for (const ev of ['input', 'change', 'click']) {
  $('view-setup').addEventListener(ev, scheduleSessionRefresh);
}
window.addEventListener('mouseup', scheduleSessionRefresh);

/** Build the tree from SETUP. Resolves true when the build landed — shared by
 *  the BUILD TREE button, SOLVE's auto-rebuild on a changed SETUP, and the
 *  reports' OPEN IN BROWSE build-then-solve. */
async function buildTree({ trigger = 'auto', quiet = false, sure = false } = {}) {
  if (state.building || state.loading) return false;
  if (!await commitRange()) return false;
  await positionsReady; // whether the request may carry the position names
  const cfg = currentSpotRequest();
  if (!cfg) {
    if (state.board.length < 3) reportError(new Error('pick at least a 3-card flop'));
    return false;
  }
  const multi = Array.isArray(cfg.ranges);
  if (multi) {
    const empty = cfg.ranges.findIndex(r => !r);
    if (empty >= 0) { reportError(new Error(`${cfg.seats[empty]} range is empty`)); return false; }
  } else {
    if (!cfg.range_oop) { reportError(new Error('OOP range is empty')); return false; }
    if (!cfg.range_ip) { reportError(new Error('IP range is empty')); return false; }
  }
  // a running solve is destroyed by the session swap (the server stops it
  // once the new spot validates) — never do that unprompted
  // a new tree throws the node locks away (a save made after them keeps a
  // copy), so every discard question names them. Editing a field never
  // raises a modal on its own (the run line carries it).
  const locks = state.built && !sure ? await api.locks().catch(() => null) : [];
  const lockNote = locks === null
    ? ' Node locks could not be checked and will be discarded if any exist.'
    : locks.length
      ? ` It also throws away your ${locks.length} locked decision${locks.length > 1 ? 's' : ''}.` : '';
  if (!sure && state.running &&
      !confirm(`A solve is RUNNING. Building a new tree stops and discards it.${lockNote} Continue?`)) {
    return false;
  }
  if (!sure && state.solved && !state.saved &&
      !confirm(`The current solve has not been saved. Building a new tree discards it.${lockNote} Continue?`)) {
    return false;
  }
  if (!sure && (locks === null || locks.length) && !state.running && !(state.solved && !state.saved) && !confirm(
    locks === null
      ? 'Could not check whether the current spot has node locks — building a new tree discards any locks on it. Continue?'
      : `Building a new tree throws away your ${locks.length} locked decision${locks.length > 1 ? 's' : ''}. Continue?`)) {
    return false;
  }
  $('btn-build').disabled = true;
  $('btn-build').textContent = 'BUILDING…';
  // the server validates the new spot BEFORE swapping sessions, so the old
  // tree (and any solve on it) survives until the build actually lands. Reset
  // the client's claims optimistically for the in-flight build, but keep the
  // old values to restore if the build is refused.
  const prevBuilt = state.built;
  const prevSolved = state.solved;
  const prevBuiltSpot = state.builtSpot;
  const prevFingerprint = state.builtFingerprint;
  state.building = true;
  state.built = false;
  state.solved = false;
  refreshSession();
  try {
    const info = await api.buildSpot(cfg);
    clearError();
    state.treeInfo = info;
    state.built = true;
    state.running = false; // the server reset its session to "ready"
    state.builtFingerprint = spotFingerprint(cfg); // what the tree now solves
    state.builtSpot = cfg;
    editor.settle(); // a range that undo brought back belongs to this spot now
    browser.reset(); // new tree: drop any stale browse line
    // Preflop context for Browse (position labels + ribbon prefix) comes from
    // the last Preflop Lab export — but only while SETUP still matches it. A
    // build with edited ranges/pot/stack is a different spot: drop the stale
    // lab context (ribbon, villain profiles) for good. The position names
    // are SETUP's own fields now, so they stay until they are changed there.
    if (!multi && state.pendingPreflop && preflopKey() !== state.pendingPreflopKey) {
      state.pendingPreflop = null;
      state.pendingPreflopKey = null;
    }
    browser.seats = multi ? cfg.seats.slice() : null;
    browser.setPositions(multi ? null : positionNames());
    // (With no export on the page, e.g. after a refresh, the status poll
    // below looks the spot up among the exports this browser kept.)
    browser.preflop = !multi && state.pendingPreflop ? labBrowseContext(state.pendingPreflop) : null;
    labCheckedFor = null;
    try { localStorage.setItem(multi ? `gtopen-last-spot-${cfg.ranges.length}` : 'gtopen-last-spot', JSON.stringify(cfg)); } catch { /* storage full: the tree is built all the same */ }
    // the server reset its status to "ready" (iteration 0, no history): resync
    // the pill, strip, readouts, chart and header solve bar — after a finished
    // solve nothing polls any more, so they kept describing the previous solve
    state.building = false;
    syncGpuMemoryUi(info, cfg);
    if (!quiet && shouldAutoOpenGpuModal({ trigger, threeWay: multi, treeInfo: info })) {
      gpuMemModal.open(info.gpu_memory, { spotLabel: cfg.board || '' });
    }
    refreshSession();
    updateIps({ state: 'ready' }); // not left to the status: SOLVE can start before it is back, and it is dropped then
    pollStatus();
    if (!quiet) toast('tree built');
    // building used to jump to the Solve tab; SOLVE is now on this page, so
    // only make sure it is in view (and leave Browse or Reports alone)
    if ($('view-setup').classList.contains('active')) {
      $('panel-solve').scrollIntoView({ block: 'nearest', behavior: 'smooth' });
    }
    return true;
  } catch (e) {
    // validate-then-swap on the server: a refused build leaves the previous
    // session — tree, and any completed solve — fully intact. Restore the
    // client's claims to match. Restoring `solved` BEFORE pollStatus is what
    // keeps the completion branch there from mistaking the surviving done
    // session for a fresh solve and toasting 'solve done' over this failure
    // (plus a needless Browse refresh) — that toast must fire only when a run
    // actually finishes.
    state.built = prevBuilt;
    state.solved = prevSolved;
    state.builtSpot = prevBuiltSpot;
    state.builtFingerprint = prevFingerprint;
    state.building = false;
    if (!quiet) reportError(e, () => buildTree({ trigger }));
    refreshSession();
    pollStatus(); // resync pill + header solve bar with the surviving session
    return quiet ? null : false;
  } finally {
    $('btn-build').disabled = !!state.fourBlocked;
    $('btn-build').textContent = 'BUILD TREE';
    state.building = false;
  }
}
$('btn-build').addEventListener('click', () => { buildTree({ trigger: 'build-button' }); });

// ---------------------------------------------------------------------------
// Solve (step 05 of the Setup/Solve Postflop page)
// ---------------------------------------------------------------------------

/** SOLVE: rebuild first when SETUP no longer describes the tree, then run.
 *  buildTree carries the only discard confirms (running/unsaved/locks); an
 *  edited field alone never raises a modal — the run line shows it. */
async function startSolve(isResolve = false) {
  if (state.running || state.building || state.loading || simplifyState.running) return;
  if (!await commitRange()) return;
  if (!isResolve && setupPlayers === 2 && simplifyState.target !== 'off') {
    await startSimplifySolve();
    return;
  }
  // If continuing an already-loaded pruned simplified session via RE-SOLVE,
  // bypass SETUP drift rebuild so the pruned tree continues directly.
  const continuePruned = isResolve && state.built && simplifyState.activePruned;
  const cur = currentSpotRequest({ quiet: true });
  if (!continuePruned && (!state.built || !cur || spotFingerprint(cur) !== state.builtFingerprint)) {
    if (!await buildTree({ trigger: 'solve-auto' })) return;
  }
  if (!continuePruned) simplifyState.activePruned = false;
  try {
    await api.solve({
      max_iterations: 1000000,
      max_seconds: +($('run-timeout')?.value || 3000),
      target_exploit_pct: +$('run-target').value,
      engine: $('run-engine').value,
      algorithm: $(spotPlayers() === 4 ? 'run-four-algo' : 'run-algo').value,
    });
    clearError();
    solveErrorShown = '';
    // a fresh run: completion (toast + Browse refresh below) keys on this
    // transition, and the new strategies aren't on disk yet
    state.solved = false;
    state.saved = false;
    toast('solving…');
    solveTarget = +$('run-target').value;
    browseOpener = { target: solveTarget };
    lastTouch = 0; // the press on SOLVE is not somebody busy with the page
    startPolling();
  } catch (e) {
    reportError(e, startSolve);
  }
}
$('btn-solve').addEventListener('click', () => startSolve(false));

$('btn-stop').addEventListener('click', async () => {
  if (simplifyState.running) {
    if (simplifyState.stopping) return;
    simplifyState.stopping = true;
    syncSolveActions();
    $('status-text').textContent = '正在停止简化…';
    try { await api.simplifyStop(); } catch (e) { simplifyState.stopping = false; syncSolveActions(); reportError(e); }
    pollSimplifyStatus();
    return;
  }
  if (state.stopping) return;
  state.stopping = true;
  refreshSession(); // the buttons and the status lines say "stopping" at once
  $('status-text').textContent = $('status-text').textContent.replace(/^求解中/, '正在停止');
  // the request returns when the solve has ended, so show that end right away
  try { await api.stop(); } catch (e) { state.stopping = false; reportError(e, () => api.stop()); }
  pollStatus();
});

// Header solve controls — solve/stop/monitor from any screen, so Browse is the
// operational home and re-solving (e.g. after a node lock) never needs a tab switch.
$('btn-solve-top').addEventListener('click', () => startSolve(true));
$('btn-stop-top').addEventListener('click', () => $('btn-stop').click());
let firstPoll = true;
/** The last solve error put in the error bar (a three-player solve that
 *  could not run says so in its status). */
let solveErrorShown = '';
/** The aim of the solve started on this page (% of the pot); after a refresh
 *  of the page nobody knows it, and the line in Browse leaves it out. */
let solveTarget = null;

// iterations/sec from successive status polls (client-side delta, so it
// survives resumed solves where iteration is cumulative but elapsed resets);
// lightly smoothed to keep the readout steady.
let ipsPrev = null, ipsEma = null;

// Browse opens by itself once per solve started here, when the solve is close
// enough to read (live_solve.js): never from another tab, never off somebody
// who is using this one.
let browseOpener = null; // { target } until it has opened, or need not
let lastTouch = 0, pointerDown = false;
for (const ev of ['pointerdown', 'pointerup', 'pointercancel', 'keydown', 'input', 'wheel', 'touchmove']) {
  window.addEventListener(ev, () => {
    lastTouch = Date.now();
    if (ev.startsWith('pointer')) pointerDown = ev === 'pointerdown';
  }, { capture: true, passive: true });
}
function busyOnSetup() {
  return pointerDown || Date.now() - lastTouch < HANDS_OFF || state.drift || state.building ||
    /^(INPUT|TEXTAREA|SELECT)$/.test(document.activeElement?.tagName || '');
}
function maybeOpenBrowse(st) {
  if (!browseOpener) return;
  const tab = document.querySelector('.tab.active')?.dataset.tab;
  const what = openBrowse({ st, target: browseOpener.target, tab, busy: busyOnSetup() });
  if (what === 'wait') return;
  browseOpener = null;
  if (what !== 'open') return;
  showTab('browse');
  window.scrollTo(0, 0); // SOLVE is far down the page on a phone
  if (st.state === 'running') toast('close enough to browse \u2014 the solve goes on');
}

function updateIps(st) {
  const el = $('ips-now');
  if (!el) return;
  if (st.state !== 'running') {
    ipsPrev = null; ipsEma = null;
    // a finished solve keeps its last speed on show; a tree that has not been
    // solved (just built or loaded) has none, so do not leave the old one up
    if (!st.iteration || !(st.elapsed_secs > 0)) el.textContent = '—';
    return;
  }
  const now = performance.now();
  if (ipsPrev && st.iteration > ipsPrev.iter) {
    const inst = (st.iteration - ipsPrev.iter) / ((now - ipsPrev.t) / 1000);
    ipsEma = ipsEma == null ? inst : 0.7 * ipsEma + 0.3 * inst;
    el.textContent = ipsEma >= 10 ? ipsEma.toFixed(0) : ipsEma.toFixed(1);
  }
  if (!ipsPrev || st.iteration !== ipsPrev.iter) ipsPrev = { iter: st.iteration, t: now };
}

// What a running My Hands check says in the top bar ('' when none runs).
let handsBusy = () => '';
// A status read sent before a solve starts (after BUILD, a lock edit, STOP
// or the page-load poll) can come back after the solve's startPolling(). It
// still describes the old session, so it must not mark the new run done or
// stop its polling. Each startPolling() opens a new generation, and replies
// from an older one are dropped. The next read is scheduled only after the
// last one came back, so at most one is in flight.
let statusPollEpoch = 0;
function stopPolling(epoch) {
  if (epoch !== statusPollEpoch) return;
  if (state.polling !== null) clearTimeout(state.polling);
  state.polling = null;
  statusPollEpoch++;
}
function startPolling() {
  if (state.polling !== null) clearTimeout(state.polling);
  const epoch = ++statusPollEpoch;
  const tick = async () => {
    // finally: a read whose handling threw must not end the chain (with
    // setInterval the next read came anyway)
    try { await pollStatus(epoch); } finally {
      if (epoch === statusPollEpoch && state.polling !== null) {
        state.polling = setTimeout(tick, 1000);
      }
    }
  };
  state.polling = setTimeout(tick, 0);
}

async function pollStatus(epoch = statusPollEpoch) {
  let st;
  try { st = await api.status(); } catch { return; }
  if (epoch !== statusPollEpoch) return;
  state.status = st;
  if (st.state !== 'running') state.stopping = false;
  const pill = $('status-pill');
  if (!simplifyState.running || st.state === 'running') {
    const stateZh = {
      running: '求解中',
      done: '已完成',
      stopped: '已停止',
      ready: '已就绪',
      idle: '空闲',
    };
    pill.className = '';
    if (st.state === 'running') pill.classList.add('running');
    else if (st.state === 'done') pill.classList.add('done');
    else if (st.state === 'ready') pill.classList.add('ready');
    $('status-text').textContent = (state.stopping ? '正在停止' : (stateZh[st.state] || st.state)) + (st.state === 'running' ? ` · 第 ${st.iteration} 轮` : '');
  }
  // a My Hands check works the solver too (it solves each hand's flop): say
  // so here, on every tab, with the way to its progress and its STOP
  const hands = st.state === 'running' ? '' : handsBusy();
  pill.classList.toggle('hands', !!hands);
  if (hands) {
    pill.classList.add('running');
    $('status-text').textContent = hands;
    pill.dataset.tip = 'My Hands is checking your hands: each flop you played is solved on its own, which keeps the GPU busy. Click to see how far it is, or to stop it.';
  } else delete pill.dataset.tip;

  $('iter-now').textContent = st.iteration;
  $('elapsed-now').textContent = `${Math.round(st.elapsed_secs)}s`;
  updateIps(st);
  $('exploit-now').textContent = st.exploit_pct > 0 || st.history?.length ? st.exploit_pct.toFixed(3) : '—';
  drawChart(st.history || []);
  trustDial.update(st);

  // The strip, run state and action labels all derive from server truth:
  // load (and any other session swap) must not keep describing the previous
  // build. `spot_request` follows the session too, so SOLVE knows when SETUP
  // no longer describes it.
  state.built = !!st.tree;
  if ('spot_request' in st) {
    state.builtFingerprint = spotFingerprint(st.spot_request);
    state.builtSpot = st.spot_request;
  }
  state.running = st.state === 'running';
  browser.followSolve(st, solveTarget); // before anything is read below: it counts as this accurate
  $('mem-info').textContent = st.tree ? detailLine(st.tree, st) : '';
  syncGpuMemoryUi(st.tree, st.spot_request);
  browser.seats = isMultiway(st.spot_request) ? cleanSeats(st.spot_request.seats, spotPlayers()) : null;
  renderFourResults($('four-results'), st, browser.seats);
  // ... and two players by their positions; the server keeps those with the
  // spot, so they are there after a reload and on a loaded save. (An older
  // server does not: the names set at BUILD then stay as they are.)
  if (serverKeepsPositions && !positionsDirty && st.spot_request &&
      browser.setPositions(isMultiway(st.spot_request) ? null : st.spot_request.positions) &&
      $('view-browse').classList.contains('active')) {
    browser.refresh();
  }
  refreshSession();
  restoreLabContext();
  if (st.error && st.error !== solveErrorShown) {
    solveErrorShown = st.error;
    reportError(new Error(st.error), null, 'solve');
  }
  if (st.state === 'error' && state.polling !== null) stopPolling(epoch);
  // solve completion: toast once per run, and refresh an open Browse view so
  // the lock → re-solve → inspect loop shows the adapted strategies (the view
  // renders from a cached node payload until refreshed)
  if (st.state === 'done' || st.state === 'stopped') {
    if (!state.solved && st.iteration > 0) {
      state.solved = true;
      const measured = st.exploit_pct > 0 || st.history?.length ? `exploitability ${st.exploit_pct.toFixed(3)}% pot` : 'accuracy not measured yet';
      toast(`solve ${st.state} — ${measured}${st.fit_note ? ` · ${st.fit_note}` : ''}`);
      if ($('view-browse').classList.contains('active')) browser.reread();
    }
    if (state.polling !== null) stopPolling(epoch);
  }
  maybeOpenBrowse(st);
  // first poll after the page loads: the page opens on the Preflop Lab
  // unless this is a refresh (then the tab it was on) or a link to a Browse
  // node (start_tab.js). AFTER state.solved is settled above, so the tab
  // switch renders. A tab the user clicked in the meantime stays.
  if (firstPoll) {
    firstPoll = false;
    // Deep link: open Browse at a node, e.g. /#line=a1,a1,cQh
    // (a<i> = action index i, c<card> = turn/river card). Honored whenever
    // a tree exists — done, stopped and mid-solve are all browsable.
    const m = location.hash.match(/^#line=([a-zA-Z0-9,]+)$/);
    const tab = startTab({
      navType: performance.getEntriesByType?.('navigation')[0]?.type,
      saved: tabBeforeRefresh, hasTree: !!st.tree, deepLink: !!m,
    });
    if (m && st.tree) {
      // set the path first: the tab switch does the (single) node fetch,
      // and a malformed link falls back to the root via refresh()'s recovery
      browser.path = m[1].split(',').map(t =>
        t[0] === 'a' ? { type: 'action', index: +t.slice(1) }
                     : { type: 'card', card: t.slice(1) });
      showTab('browse');
    } else if (!tabShown && tab !== DEFAULT_TAB) {
      showTab(tab);
    }
  }
}

let chartHistory = []; // last drawn data, for redraws on tab switch / resize
function drawChart(history) {
  chartHistory = history;
  const cv = $('convergence-chart');
  // render at the element's CSS size x devicePixelRatio so text stays crisp
  // (the CSS stretches the canvas to width:100%); skip while the page is
  // hidden (zero rect) — showTab redraws on entry
  const rect = cv.getBoundingClientRect();
  if (rect.width < 10) return;
  const dpr = window.devicePixelRatio || 1;
  const wantW = Math.round(rect.width * dpr);
  const wantH = Math.round(rect.height * dpr);
  if (cv.width !== wantW || cv.height !== wantH) {
    cv.width = wantW;
    cv.height = wantH;
  }
  const ctx = cv.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  const W = rect.width, H = rect.height;
  ctx.clearRect(0, 0, W, H);
  ctx.font = '11px IBM Plex Mono';
  if (history.length < 2) {
    ctx.fillStyle = '#4d5564';
    ctx.fillText('convergence chart appears here during solving', 20, H / 2);
    return;
  }
  const target = +$('run-target').value || 0.3;
  const xs = history.map(h => h.iteration);
  const ys = history.map(h => Math.max(h.exploit_pct, 1e-3));
  const xMax = Math.max(...xs);
  const yMax = Math.max(...ys, target * 2);
  const yMin = Math.min(...ys, target / 2);
  const lY = v => {
    const t = (Math.log10(v) - Math.log10(yMin)) / (Math.log10(yMax) - Math.log10(yMin) + 1e-12);
    return H - 28 - t * (H - 48);
  };
  const lX = v => 46 + (v / xMax) * (W - 66);

  // grid lines at decades
  ctx.strokeStyle = '#262b34';
  ctx.fillStyle = '#5b6474';
  for (let d = Math.ceil(Math.log10(yMin)); d <= Math.floor(Math.log10(yMax)); d++) {
    const v = Math.pow(10, d);
    ctx.beginPath(); ctx.moveTo(46, lY(v)); ctx.lineTo(W - 20, lY(v)); ctx.stroke();
    ctx.fillText(`${v}%`, 8, lY(v) + 4);
  }
  // target line
  ctx.strokeStyle = '#3d86c6'; ctx.setLineDash([5, 4]);
  ctx.beginPath(); ctx.moveTo(46, lY(target)); ctx.lineTo(W - 20, lY(target)); ctx.stroke();
  ctx.setLineDash([]);
  // curve
  ctx.strokeStyle = '#2fc26e'; ctx.lineWidth = 2;
  ctx.beginPath();
  history.forEach((h, k) => {
    const x = lX(h.iteration), y = lY(Math.max(h.exploit_pct, 1e-3));
    if (k === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  });
  ctx.stroke();
  ctx.lineWidth = 1;
  ctx.fillStyle = '#7f8898';
  ctx.fillText(`iter ${xMax}`, W - 80, H - 8);
}
window.addEventListener('resize', () => drawChart(chartHistory));
// the dashed target line follows the box as it is edited
$('run-target').addEventListener('input', () => drawChart(chartHistory));

// ---------------------------------------------------------------------------
// Save / load
// ---------------------------------------------------------------------------

let savedSolves = []; // [{ name, players }], for the list and the overwrite confirm
async function refreshSaves() {
  try {
    const now = await api.saves();
    const sel = $('load-select'), picked = sel.value && savedSolves[+sel.value];
    savedSolves = now;
    sel.innerHTML = '<option value="">saved solves…</option>';
    savedSolves.forEach((sv, i) => {
      const o = document.createElement('option');
      o.value = String(i);
      o.textContent = sv.players > 2 ? `${sv.name} · ${sv.players} players` : sv.name;
      o.selected = !!picked && sv.name === picked.name && sv.players === picked.players;
      sel.appendChild(o);
    });
  } catch {}
}
refreshSaves();

// The server strips filename-hostile characters before writing (main.rs
// sanitize_name keeps letters/digits and "- _ . space", then trims), so the
// overwrite check must compare the REAL on-disk name: 'f/o/o' saves as 'foo'
// and has to warn when 'foo' already exists. Replicated here; the server
// stays authoritative (it sanitizes again).
const sanitizeSaveName = s => String(s).replace(/[^\p{L}\p{N} ._-]/gu, '').trim();

async function whileBusy(button, words, work) {
  const label = button.textContent;
  button.disabled = true;
  button.textContent = words;
  try { return await work(); } finally {
    button.disabled = false;
    button.textContent = label;
  }
}

async function waitForFile(status, render) {
  for (;;) {
    const st = await status();
    render(st);
    if (st.state === 'done') return;
    if (st.state !== 'saving' && st.state !== 'loading') throw new Error(st.error || 'file operation interrupted');
    await new Promise(resolve => setTimeout(resolve, 150));
  }
}

function renderSaveProgress(st) {
  const box = $('save-progress');
  const bar = $('save-progress-bar');
  const txt = $('save-progress-text');
  if (!box || !bar || !txt) return;
  if (!st || st.state === 'idle') {
    box.classList.add('hidden');
    box.classList.remove('error');
    return;
  }
  box.classList.remove('hidden');
  box.classList.toggle('error', st.state === 'error');
  const pct = st.state === 'done' ? 100 : Math.max(0, Math.min(100, Number(st.percent) || 0));
  bar.style.width = `${pct.toFixed(1)}%`;
  const mb = formatBytes(st.bytes_written || 0);
  const secs = (Number(st.elapsed_secs) || 0).toFixed(1);
  if (st.state === 'saving') {
    const nodes = st.nodes_total ? ` · ${st.nodes_done.toLocaleString()}/${st.nodes_total.toLocaleString()} nodes` : '';
    txt.textContent = `Saving (${st.phase || 'writing'}) · ${pct.toFixed(0)}% · ${mb}${nodes} · ${secs}s`;
  } else if (st.state === 'done') {
    txt.textContent = `Saved ${st.path || ''} (${mb} in ${secs}s)`;
  } else if (st.state === 'error') {
    txt.textContent = `Save failed: ${st.error || 'unknown error'}`;
  }
}

async function saveSolve() {
  const name = sanitizeSaveName($('save-name').value);
  if (!name) return reportError(new Error('enter a save name (letters, digits, - _ . space)'));
  const mode = $('save-mode')?.value || 'compact_gto';
  const checkName = spotPlayers() === 2 && mode.endsWith('_cfr') && !name.toLowerCase().endsWith('.cfr') ? name + '.cfr' : name;
  // Saves are separate by player count, so only a save of the
  // loaded spot's kind can be overwritten
  const there = writtenOver(savedSolves.filter(sv => sv.players === spotPlayers()).map(sv => sv.name), checkName);
  if (there && !confirm(`"${there}" already exists — overwrite it?`)) return;
  const spot = state.builtFingerprint;
  try {
    await whileBusy($('btn-save'), 'saving…', async () => {
      const out = await api.save(name, { mode, async: true });
      if (out?.started) await waitForFile(api.saveStatus, renderSaveProgress);
    });
    clearError();
    // (another spot can be built and solved before a big one is written)
    if (state.builtFingerprint === spot) state.saved = true;
    toast('saved');
    refreshSaves();
  } catch (e) { reportError(e, saveSolve); }
}
$('btn-save').addEventListener('click', saveSolve);

function renderLoadProgress(st) {
  const box = $('load-progress');
  const bar = $('load-progress-bar');
  const txt = $('load-progress-text');
  if (!box || !bar || !txt) return;
  if (!st || st.state === 'idle') {
    box.classList.add('hidden');
    box.classList.remove('error');
    return;
  }
  box.classList.remove('hidden');
  box.classList.toggle('error', st.state === 'error');
  const pct = st.state === 'done' ? 100 : Math.max(0, Math.min(100, Number(st.percent) || 0));
  bar.style.width = `${pct.toFixed(1)}%`;
  const readMb = formatBytes(st.bytes_read || 0);
  const totalMb = st.bytes_total ? `/${formatBytes(st.bytes_total)}` : '';
  const secs = (Number(st.elapsed_secs) || 0).toFixed(1);
  if (st.state === 'loading') {
    const nodes = st.nodes_total
      ? ` · ${st.nodes_done.toLocaleString()}/${st.nodes_total.toLocaleString()} nodes`
      : st.nodes_done
        ? ` · ${st.nodes_done.toLocaleString()} nodes`
        : '';
    txt.textContent = `Loading (${st.phase || 'reading'}) · ${pct.toFixed(0)}% · ${readMb}${totalMb}${nodes} · ${secs}s`;
  } else if (st.state === 'done') {
    txt.textContent = `Loaded ${st.path || ''} (${formatBytes(st.bytes_total || st.bytes_read || 0)} in ${secs}s)`;
  } else if (st.state === 'error') {
    txt.textContent = `Load failed: ${st.error || 'unknown error'}`;
  }
}

async function loadSolve() {
  if (state.building || state.loading) return;
  const opening = on => { state.loading = on; syncRunState(); syncSolveActions(); };
  opening(true);
  try { await whileBusy($('btn-load'), 'loading…', loadPicked); } finally { opening(false); }
}
async function loadPicked(customPath = null) {
  const pick = customPath ? { name: null, players: 2 } : savedSolves[+$('load-select').value];
  if (!customPath && ($('load-select').value === '' || !pick)) return reportError(new Error('pick a save'));
  const name = pick.name;
  // a running solve is stopped and dropped by the session swap — confirm it
  // (state.solved is false mid-run, so the unsaved check below can't fire).
  // Node locks go with it, also those set before the first iteration;
  // if the check fails, ask rather than assuming there are no locks.
  const locks = state.built ? await api.locks().catch(() => null) : [];
  const lockNote = locks === null
    ? ' Node locks could not be checked and will be discarded if any exist.'
    : locks.length
      ? ` It also throws away your ${locks.length} locked decision${locks.length > 1 ? 's' : ''}.` : '';
  if (state.running &&
      !confirm(`A solve is RUNNING — loading a save stops and discards it.${lockNote} Continue?`)) return;
  if (state.solved && !state.saved &&
      !confirm(`The current solve has not been saved — loading discards it.${lockNote} Continue?`)) return;
  if ((locks === null || locks.length) && !state.running && !(state.solved && !state.saved) && !confirm(
    locks === null
      ? 'Could not check whether the current spot has node locks — loading a save discards any locks on it. Continue?'
      : `The current spot has ${locks.length} node lock${locks.length > 1 ? 's' : ''} — loading a save discards them. Continue?`)) {
    return;
  }
  try {
    const out = await api.load(name, pick.players, customPath, { async: true });
    if (out?.started) await waitForFile(api.loadStatus, renderLoadProgress);
    clearError();
    state.built = true; state.solved = true;
    state.running = false; // the loaded session is settled, not running
    state.saved = true; // it IS the on-disk copy
    browser.reset(); // different solve: drop any stale browse line
    labCheckedFor = null; // ... and look its Preflop Lab hand up again
    // SETUP must describe the loaded solve: SOLVE compares SETUP's
    // fingerprint against the session's and rebuilds on a mismatch. Left
    // holding the previous spot, that would throw the loaded solve (and its
    // node locks) away and re-solve a different spot from scratch.
    try {
      const st = await api.status();
      if (st && st.spot_request) {
        browser.setPositions(pick.players > 2 ? null : st.spot_request.positions);
        // a page refresh restores SETUP from this key: left on the last BUILT
        // spot, the refreshed page would call the loaded solve "SETUP changed"
        // and offer to rebuild it
        try {
          localStorage.setItem(pick.players > 2 ? `gtopen-last-spot-${pick.players}` : 'gtopen-last-spot',
            JSON.stringify(st.spot_request));
        } catch { /* storage full */ }
        await applySpotToSetup(st.spot_request, { from: 'the loaded solve' });
      }
    } catch (e) { reportError(e, null, 'SETUP not updated'); }
    toast('loaded — go to BROWSE');
    await pollStatus(); // also refreshes the memory line under SOLVE from the new session
    // gone to BROWSE before the save was open: the page still shows a decision of the solve that is gone
    if ($('view-browse').classList.contains('active')) browser.refresh();
  } catch (e) {
    refreshSaves();   // the save may be gone: the list lets go of it
    reportError(e, customPath ? null : loadSolve);
  }
}
$('btn-load').addEventListener('click', loadSolve);

$('btn-load-path')?.addEventListener('click', async () => {
  const p = ($('load-path-input')?.value || '').trim();
  if (!p) return reportError(new Error('enter a .cfr or .gto file path'));
  if (state.building || state.loading) return;
  state.loading = true; syncSolveActions();
  try { await whileBusy($('btn-load-path'), 'loading…', () => loadPicked(p)); }
  finally { state.loading = false; syncRunState(); syncSolveActions(); }
});

// ---------------------------------------------------------------------------
// Tree Config JSON Export / Import (works at any time before Build/Solve)
// ---------------------------------------------------------------------------

function readCurrentSetupFormForConfig() {
  if (Object.keys(postflopSide.request()).length) throw new Error('Save the solve to keep side-game prizes. Setup JSON does not include them.');
  if (setupPlayers === 4) throw new Error('Saved Configs supports two or three players. Use SAVE for a four-player solve.');
  let icm = null;
  try { icm = postflopIcm.request(); } catch { icm = null; }
  if (setupPlayers === 3) {
    return {
      players: 3,
      board: state.board,
      seats: seatNames(),
      ranges: [0, 1, 2].map(i => editor.textFor(THREE_SLOT + i)),
      starting_pot: +$('cfg-pot').value,
      stacks: [0, 1, 2].map(i => +$(`cfg-stack-${i}`).value),
      rake_pct: +$('cfg-rake').value,
      rake_cap: +$('cfg-rakecap').value,
      allin_threshold: +$('cfg-allinthr').value,
      add_allin: $('cfg-addallin').checked,
      max_raises: +$('cfg-maxraises').value,
      sizes: collectSizes('all').map(({ bet, raise }) => ({ bet, raise })),
      icm,
    };
  }
  return {
    players: 2,
    board: state.board,
    positions: positionNames(),
    range_oop: editor.textFor(0),
    range_ip: editor.textFor(1),
    starting_pot: +$('cfg-pot').value,
    effective_stack: +$('cfg-stack').value,
    rake_pct: +$('cfg-rake').value,
    rake_cap: +$('cfg-rakecap').value,
    allin_threshold: +$('cfg-allinthr').value,
    add_allin: $('cfg-addallin').checked,
    max_raises: 10,
    oop: collectSizes('oop'),
    ip: collectSizes('ip'),
    icm,
    ...(state.customLines.length ? { lines: cloneLines(state.customLines) } : {}),
  };
}

function downloadTreeConfigJson(cfg) {
  const blob = new Blob([JSON.stringify(cfg, null, 2) + '\n'], { type: 'application/json' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = defaultTreeConfigFilename(cfg);
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
  return a.download;
}

async function captureSetupConfig() {
  await rangesReady;
  if (!await commitRange()) throw Error('Check the hand range before saving.');
  const form = readCurrentSetupFormForConfig();
  form.icm = postflopIcm.request(); // Reject invalid payouts instead of silently dropping them.
  const config = exportTreeConfig(form);
  parseTreeConfig(config);
  const target = +$('run-target').value;
  const timeout = +$('run-timeout').value;
  if (!(target > 0 && timeout > 0)) throw Error('Enter a positive solve target and timeout.');
  config.setup_options = { target, timeout };
  if (form.players === 2) {
    config.setup_options.simplify = currentSimplifyRequest();
  } else {
    config.setup_options.engine = $('run-engine').value;
    config.setup_options.algorithm = $('run-algo').value;
  }
  return config;
}

async function applyStoredSetup(raw) {
  const cfg = parseTreeConfig(raw);
  const opts = raw.setup_options;
  // Validate all ranges in parallel with initial range setup so remote links
  // don't pay extra serial round-trips.
  const texts = cfg.players === 3 ? cfg.ranges : [cfg.range_oop, cfg.range_ip];
  const [, weights] = await Promise.all([
    rangesReady,
    Promise.all(texts.map(async text => text.trim()
      ? Float32Array.from((await api.parseRange(text)).weights) : new Float32Array(1326))),
  ]);
  const first = cfg.players === 3 ? THREE_SLOT : 0;
  commitRange.discard();
  weights.forEach((w, i) => editor.put(first + i, w, { what: 'loading a setup', from: 'the loaded setup' }));
  // Clear board explicitly when imported config has no board
  if (!cfg.board) {
    state.board = [];
    renderBoardInput();
    renderDeckPicker();
  }
  await applySpotToSetup(cfg, { ranges: false });
  selectRangeTab(first);
  editor.errorEl.hidden = true;
  if (opts) {
    if (Number.isFinite(opts.target) && opts.target > 0) $('run-target').value = opts.target;
    if (Number.isFinite(opts.timeout) && opts.timeout > 0) $('run-timeout').value = opts.timeout;
    if (cfg.players === 2) {
      const simp = normalizeSimplifyConfig(opts.simplify);
      simplifyState.target = simp?.target ?? 'off';
      simplifyState.keep = simp?.keep ?? [...DEFAULT_KEEP];
      syncSimplifyUi();
    } else {
      if (['auto', 'cpu', 'gpu'].includes(opts.engine)) $('run-engine').value = opts.engine;
      if (['dcfr', 'cfr+', 'pcfr+'].includes(opts.algorithm)) $('run-algo').value = opts.algorithm;
    }
    refreshSession();
  }
  clearError();
}

initSetupConfigs({ api, serverLevel, capture: captureSetupConfig, apply: applyStoredSetup, toast });

async function applyImportedTreeConfig(text, sourceLabel = 'config') {
  await applyStoredSetup(JSON.parse(text));
  toast(`Imported ${sourceLabel}`);
}

function legacyCopyText(text) {
  const previousFocus = document.activeElement;
  const field = Object.assign(document.createElement('textarea'), { value: text });
  field.setAttribute('readonly', '');
  field.style.cssText = 'position:fixed;inset-block-start:0;opacity:0';
  document.body.append(field);
  field.select();
  try {
    return document.execCommand('copy');
  } finally {
    field.remove();
    previousFocus?.focus({ preventScroll: true });
  }
}

async function copyTextWithFallback(text) {
  if (navigator.clipboard?.writeText) {
    try {
      await navigator.clipboard.writeText(text);
      return true;
    } catch { /* non-HTTPS LAN origin falls back to execCommand */ }
  }
  return legacyCopyText(text);
}

$('btn-export-cfg')?.addEventListener('click', () => {
  try {
    const cfg = exportTreeConfig(readCurrentSetupFormForConfig());
    const name = downloadTreeConfigJson(cfg);
    toast(`Exported ${name}`);
  } catch (e) { reportError(e); }
});

$('btn-import-cfg')?.addEventListener('click', () => {
  const input = $('import-cfg-file');
  if (!input) return;
  input.value = '';
  input.click();
});

$('import-cfg-file')?.addEventListener('change', async ev => {
  const file = ev.target.files?.[0];
  if (!file) return;
  try {
    const text = await file.text();
    await applyImportedTreeConfig(text, file.name);
  } catch (e) { reportError(e); }
});

const cfgDialog = $('cfg-json-dialog');
const cfgJsonText = $('cfg-json-text');
const cfgJsonErr = $('cfg-json-err');
const cfgCopyStatus = $('cfg-copy-status');
let cfgCopyStatusTimer = null;

function setCfgDialogError(msg = '') {
  if (!cfgJsonErr) return;
  cfgJsonErr.textContent = msg;
  cfgJsonErr.classList.toggle('hidden', !msg);
}

if (cfgDialog && !('closedBy' in HTMLDialogElement.prototype)) {
  const outside = (e) => {
    const r = cfgDialog.getBoundingClientRect();
    return e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom;
  };
  let pressedOutside = false;
  cfgDialog.addEventListener('pointerdown', (e) => { pressedOutside = outside(e); });
  cfgDialog.addEventListener('pointerup', (e) => { if (pressedOutside && outside(e)) cfgDialog.close(); });
}

cfgDialog?.addEventListener('close', () => {
  cfgDialog.returnValue = '';
});

$('btn-cfg-text')?.addEventListener('click', () => {
  if (!cfgDialog || !cfgJsonText) return;
  try {
    const cfg = exportTreeConfig(readCurrentSetupFormForConfig());
    cfgJsonText.value = JSON.stringify(cfg, null, 2) + '\n';
    setCfgDialogError('');
    if (cfgCopyStatus) cfgCopyStatus.textContent = '';
    cfgDialog.showModal();
    cfgJsonText.focus();
    cfgJsonText.select();
  } catch (e) { reportError(e); }
});

$('btn-cfg-close')?.addEventListener('click', () => cfgDialog?.close());

$('btn-cfg-clear')?.addEventListener('click', () => {
  if (!cfgJsonText) return;
  cfgJsonText.value = '';
  setCfgDialogError('');
  cfgJsonText.focus();
});

$('btn-cfg-copy')?.addEventListener('click', async () => {
  if (!cfgJsonText) return;
  const text = cfgJsonText.value;
  if (!text.trim()) return;
  const ok = await copyTextWithFallback(text);
  if (cfgCopyStatus) {
    clearTimeout(cfgCopyStatusTimer);
    cfgCopyStatus.textContent = ok ? 'Copied' : 'Copy failed — select text and press Ctrl+C';
    cfgCopyStatusTimer = setTimeout(() => { cfgCopyStatus.textContent = ''; }, 2500);
  }
});

$('btn-cfg-download')?.addEventListener('click', () => {
  if (!cfgJsonText) return;
  try {
    const cfg = parseTreeConfig(cfgJsonText.value);
    const name = downloadTreeConfigJson(cfg);
    setCfgDialogError('');
    toast(`Exported ${name}`);
  } catch (e) {
    setCfgDialogError(normalizeError(e).message);
  }
});

$('btn-cfg-apply')?.addEventListener('click', async () => {
  if (!cfgJsonText) return;
  try {
    await applyImportedTreeConfig(cfgJsonText.value, 'pasted JSON');
    setCfgDialogError('');
    cfgDialog?.close();
  } catch (e) {
    setCfgDialogError(normalizeError(e).message);
  }
});

// ---------------------------------------------------------------------------
// Batch Solve Queue
// ---------------------------------------------------------------------------

let batchPollTimer = null;

const subsetSelect = $('batch-subset');
for (const n of subsetSizes) {
  subsetSelect.add(new Option(`PioSolver 2021 · ${n} flops`, `pio-${n}`));
}

function updateBatchSubsetVisibility() {
  const subset = $('batch-subset')?.value || 'custom';
  $('batch-flops-wrap')?.classList.toggle('hidden', subset !== 'custom');
}
$('batch-subset')?.addEventListener('change', updateBatchSubsetVisibility);
updateBatchSubsetVisibility();

function updateBatchFlopHint() {
  const hint = $('batch-flops-hint');
  if (!hint) return;
  const parsed = parseFlopList($('batch-flops')?.value || '');
  if (!parsed.flops.length && !parsed.invalid.length) {
    hint.textContent = '';
    return;
  }
  const parts = [`${parsed.flops.length} valid flop${parsed.flops.length === 1 ? '' : 's'}`];
  if (parsed.duplicates) parts.push(`${parsed.duplicates} duplicate${parsed.duplicates === 1 ? '' : 's'} ignored`);
  if (parsed.invalid.length) parts.push(`invalid: ${parsed.invalid.slice(0, 5).join(', ')}`);
  hint.textContent = parts.join(' · ');
}
$('batch-flops')?.addEventListener('input', updateBatchFlopHint);

function renderBatchStatus(st) {
  const box = $('batch-status-box');
  const bar = $('batch-bar');
  const summary = $('batch-summary');
  const list = $('batch-items');
  const btnStart = $('btn-batch-start');
  const btnStop = $('btn-batch-stop');
  if (!box || !st || !st.total) return;

  box.classList.remove('hidden');
  if (btnStart) {
    btnStart.disabled = !!st.running;
    btnStart.classList.toggle('is-busy', !!st.running);
    btnStart.textContent = st.running ? '批量求解中…' : 'START BATCH';
  }
  if (btnStop) {
    btnStop.classList.toggle('hidden', !st.running);
    btnStop.disabled = !!st.stopping;
    btnStop.textContent = st.stopping ? 'STOPPING…' : 'STOP BATCH';
  }
  const pct = st.total ? (st.done / st.total) * 100 : 0;
  if (bar) {
    const indet = !!st.running && st.done === 0;
    bar.classList.toggle('is-indeterminate', indet);
    bar.classList.toggle('is-active', !!st.running && !indet);
    bar.style.width = `${pct.toFixed(1)}%`;
  }

  const elapsed = formatDuration(st.elapsed_secs || 0);
  const eta = st.running ? formatEta(st.elapsed_secs || 0, st.done - (st.skipped || 0), st.total - (st.skipped || 0)) : '';
  const engTag = st.current_engine ? ` · ${st.current_engine.toUpperCase()}` : '';
  const simpTag = st.simplify_stage
    ? ` [${stageLabel(st.simplify_stage)}${st.simplify_target ? ` · ${st.simplify_target}` : ''}${st.simplify_selected_menu ? ` · ${st.simplify_selected_menu}` : ''}${st.simplify_candidate_total ? ` (${st.simplify_candidate_index || 0}/${st.simplify_candidate_total})` : ''}]`
    : '';
  const cur = st.running && st.current_flop
    ? `${st.current_flop} (${st.current_phase}${engTag}${st.current_iter ? ` · it ${st.current_iter} · ${st.current_exploit_pct.toFixed(2)}%` : ''})${simpTag}`
    : `${st.current_phase}${simpTag}`;
  const parts = [
    `${st.done}/${st.total}`,
    cur,
    st.skipped ? `${st.skipped} skipped` : null,
    st.failed ? `${st.failed} failed` : null,
    elapsed,
    eta && eta !== '—' ? eta : null,
    st.output_dir ? `→ ${st.output_dir}` : null,
  ].filter(Boolean);
  if (summary) {
    summary.replaceChildren();
    if (st.running) {
      const dot = document.createElement('span');
      dot.className = 'batch-live-dot';
      dot.setAttribute('aria-hidden', 'true');
      summary.append(dot);
    }
    const text = document.createElement('span');
    text.textContent = parts.join(' · ');
    summary.append(text);
  }

  if (list && Array.isArray(st.items)) {
    list.innerHTML = '';
    for (const item of st.items) {
      const row = document.createElement('div');
      row.className = `batch-item st-${item.status}`;
      const eng = item.engine ? ` (${item.engine.toUpperCase()})` : '';
      const detail = item.status === 'done'
        ? `it ${item.iterations} · ${item.exploit_pct.toFixed(2)}% · ${formatBytes(item.bytes)} · ${formatDuration(item.seconds)}${eng}`
        : item.status === 'skipped'
          ? `exists (${formatBytes(item.bytes)})`
          : item.status === 'failed'
            ? `${item.error}${eng}`
            : item.status === 'solving'
              ? `${item.iterations ? `it ${item.iterations} · ${item.exploit_pct.toFixed(2)}%` : 'starting…'}${eng}`
              : item.status === 'stopped' && item.iterations
                ? `it ${item.iterations} · ${item.exploit_pct.toFixed(2)}% · ${formatDuration(item.seconds)}${eng}`
                : '';
      row.innerHTML = `<span><b>${item.flop}</b> <span class="dim">${detail}</span></span><span class="b-st">${item.status}</span>`;
      list.appendChild(row);
    }
  }
}

async function pollBatchStatus() {
  clearTimeout(batchPollTimer);
  try {
    const st = await api.batchStatus();
    if (st && st.total) renderBatchStatus(st);
    if (st && st.running) {
      batchPollTimer = setTimeout(pollBatchStatus, 500);
    } else if (st && st.total && st.current_phase === 'done') {
      refreshSaves();
    }
  } catch { /* ignore transient poll errors */ }
}

function buildCurrentBatchRequest() {
  // Build a 2-player SpotRequest from the Setup form (board is overridden per flop)
  const form = readCurrentSetupFormForConfig();
  if (form.players === 3) {
    throw new Error('Batch Solve supports 2-player (heads-up) spots only');
  }
  const spot = {
    board: 'AhKs2d',
    range_oop: form.range_oop,
    range_ip: form.range_ip,
    starting_pot: form.starting_pot,
    effective_stack: form.effective_stack,
    rake_pct: form.rake_pct,
    rake_cap: form.rake_cap,
    allin_threshold: allinThresholdRequest(form.allin_threshold),
    add_allin: form.add_allin,
    max_raises: form.max_raises,
    oop: form.oop,
    ip: form.ip,
    ...(form.icm ? { icm: form.icm } : {}),
    ...(form.lines?.length ? { lines: form.lines } : {}),
    ...(serverKeepsPositions && form.positions ? { positions: form.positions } : {}),
  };
  const simpReq = currentSimplifyRequest();
  return buildBatchRequest({
    name: $('batch-name')?.value || 'batch',
    subset: $('batch-subset')?.value || 'custom',
    flopsText: $('batch-flops')?.value || '',
    outputDir: $('batch-outdir')?.value || '',
    saveMode: $('batch-mode')?.value || 'compact_gto',
    targetExploit: +($('batch-target')?.value || 0.3),
    maxSeconds: +($('batch-timeout')?.value || 3000),
    skipExisting: !!$('batch-skip')?.checked,
    spot,
    simplify: simpReq,
  });
}

async function refreshBatchTasks(selectName = null) {
  const sel = $('batch-task-select');
  if (!sel) return;
  const keep = selectName ?? sel.value;
  try {
    const tasks = await api.batchTasks();
    sel.innerHTML = '<option value="">saved batch tasks…</option>';
    for (const t of tasks || []) {
      const opt = document.createElement('option');
      opt.value = t.name;
      opt.textContent = `${t.name} (${t.existing}/${t.total} done · ${t.save_mode})`;
      sel.appendChild(opt);
    }
    if (keep && [...sel.options].some(o => o.value === keep)) sel.value = keep;
  } catch { /* ignore when server is older */ }
}

$('btn-batch-save-task')?.addEventListener('click', async () => {
  try {
    if (!await commitRange()) return;
    const req = buildCurrentBatchRequest();
    const res = await api.batchSaveTask(req);
    clearError();
    toast(`Saved batch task "${res.name}" (${res.existing}/${res.total} done → ${res.output_dir})`);
    refreshBatchTasks(res.name);
  } catch (e) { reportError(e); }
});

$('btn-batch-load-task')?.addEventListener('click', async () => {
  const name = $('batch-task-select')?.value;
  if (!name) return toast('Pick a saved batch task first');
  try {
    const res = await api.batchLoadTask({ name });
    const t = res.task;
    if (t.spot) await applySpotToSetup(t.spot, { ranges: true });
    if ($('batch-name')) $('batch-name').value = t.name || 'batch';
    subsetSelect.querySelector('option[hidden]')?.remove();
    if (t.subset) {
      const legacy = new Option(`Legacy · ${t.subset} flops`, String(t.subset));
      legacy.hidden = true;
      subsetSelect.add(legacy);
    }
    subsetSelect.value = t.subset ? String(t.subset) : 'custom';
    if ($('batch-flops')) $('batch-flops').value = Array.isArray(t.flops) ? t.flops.join('\n') : '';
    if ($('batch-mode') && t.save_mode) $('batch-mode').value = t.save_mode;
    if ($('batch-target') && t.target_exploit_pct != null) $('batch-target').value = t.target_exploit_pct;
    if ($('batch-timeout')) $('batch-timeout').value = t.max_seconds || 3000;
    if ($('batch-outdir')) $('batch-outdir').value = t.output_dir || '';
    if ($('batch-skip')) $('batch-skip').checked = t.skip_existing !== false;
    updateBatchSubsetVisibility();
    updateBatchFlopHint();
    clearError();
    const remain = Math.max(0, (res.total || 0) - (res.existing || 0));
    toast(`Loaded "${t.name}" (${res.existing}/${res.total} done, ${remain} remaining — click START BATCH to resume)`);
  } catch (e) { reportError(e); }
});

$('btn-batch-delete-task')?.addEventListener('click', async () => {
  const name = $('batch-task-select')?.value;
  if (!name) return toast('Pick a saved batch task first');
  if (!confirm(`Remove saved batch task "${name}"? (Solved .gto/.cfr files are kept.)`)) return;
  try {
    await api.batchDeleteTask({ name });
    toast(`Removed saved task "${name}"`);
    refreshBatchTasks('');
  } catch (e) { reportError(e); }
});

$('btn-batch-start')?.addEventListener('click', async () => {
  const btnStart = $('btn-batch-start');
  const box = $('batch-status-box');
  const bar = $('batch-bar');
  const summary = $('batch-summary');
  const wasHidden = box?.classList.contains('hidden');
  const setStarting = (on) => {
    if (btnStart) {
      btnStart.disabled = on;
      btnStart.classList.toggle('is-busy', on);
      btnStart.textContent = on ? '启动中…' : 'START BATCH';
    }
    if (on) {
      box?.classList.remove('hidden');
      if (bar) {
        bar.classList.add('is-indeterminate');
        bar.classList.remove('is-active');
      }
      if (summary) {
        summary.replaceChildren();
        const dot = document.createElement('span');
        dot.className = 'batch-live-dot';
        dot.setAttribute('aria-hidden', 'true');
        const text = document.createElement('span');
        text.textContent = '正在启动批量任务…';
        summary.append(dot, text);
      }
    } else {
      if (bar) bar.classList.remove('is-indeterminate', 'is-active');
      if (wasHidden) box?.classList.add('hidden');
    }
  };
  setStarting(true);
  try {
    if (!await commitRange()) {
      setStarting(false);
      return;
    }
    const req = buildCurrentBatchRequest();
    await api.batchStart(req);
    clearError();
    toast(`Batch started (${req.subset || req.flops.length} flops → ${req.output_dir})`);
    refreshBatchTasks(req.name);
    pollBatchStatus();
  } catch (e) {
    setStarting(false);
    reportError(e);
  }
});

$('btn-batch-stop')?.addEventListener('click', async () => {
  try {
    await api.batchStop();
    toast('Stopping batch after current step…');
    pollBatchStatus();
  } catch (e) { reportError(e); }
});

// Resume polling if a batch, save, or load is already running on page reload
refreshBatchTasks();
pollBatchStatus();

// ---------------------------------------------------------------------------
// Single-sided automatic bet sizing simplification controller
// ---------------------------------------------------------------------------
function currentSimplifyRequest(overrides = {}) {
  if (setupPlayers !== 2 || simplifyState.target === 'off') return null;
  return {
    target: simplifyState.target,
    keep: [...simplifyState.keep],
    allow_temp_add_allin: Boolean(overrides.allow_temp_add_allin),
    allow_temp_no_donk: Boolean(overrides.allow_temp_no_donk),
  };
}

function populateKeepSelect(sel, available, currentVal) {
  if (!sel) return;
  sel.innerHTML = '';
  if (available <= 0) {
    const opt = document.createElement('option');
    opt.value = '0';
    opt.textContent = '0';
    sel.appendChild(opt);
    sel.value = '0';
    sel.disabled = true;
    return;
  }
  sel.disabled = false;
  for (let k = 1; k <= available; k++) {
    const opt = document.createElement('option');
    opt.value = String(k);
    opt.textContent = String(k);
    sel.appendChild(opt);
  }
  sel.value = String(Math.max(1, Math.min(currentVal, available)));
}

function syncSimplifyUi() {
  const pos = positionNames() || [];
  const oopLabel = (pos[0] || '').trim() ? `OOP · ${pos[0].trim()}` : 'OOP';
  const ipLabel = (pos[1] || '').trim() ? `IP · ${pos[1].trim()}` : 'IP';
  const btnOop = $('btn-simplify-oop');
  const btnIp = $('btn-simplify-ip');
  if (btnOop) { btnOop.textContent = oopLabel; btnOop.disabled = !serverSimplifies; }
  if (btnIp) { btnIp.textContent = ipLabel; btnIp.disabled = !serverSimplifies; }
  $('simplify-old-note')?.classList.toggle('hidden', serverSimplifies || simplifyState.target === 'off');

  document.querySelectorAll('#simplify-target-seg .seg-btn').forEach(btn => {
    const val = btn.dataset.simplifyTarget;
    const active = val === simplifyState.target;
    btn.classList.toggle('active', active);
    btn.setAttribute('aria-pressed', active ? 'true' : 'false');
  });

  const controls = $('simplify-controls');
  const activeTarget = simplifyState.target !== 'off' && setupPlayers === 2;
  if (controls) controls.classList.toggle('hidden', !activeTarget);

  const batchNote = $('batch-simplify-note');
  if (batchNote) {
    if (activeTarget) {
      const targetPos = simplifyState.target === 'oop' ? (pos[0]?.trim() || 'OOP') : (pos[1]?.trim() || 'IP');
      const subsetVal = $('batch-subset')?.value || 'custom';
      const countText = subsetVal === 'custom'
        ? `${parseFlopList($('batch-flops')?.value || '').flops.length || 'N'} flops`
        : `${subsetVal.replace(/^pio-/, '')} flops`;
      batchNote.textContent = `All ${countText} in this batch share one ${targetPos} menu.`;
      batchNote.classList.remove('hidden');
    } else {
      batchNote.classList.add('hidden');
    }
  }

  if (!activeTarget) return;
  const rs = rootStreetFromBoard(state.board.join(''));
  const streets = collectSizes(simplifyState.target);
  const stats = computeMenuStats(streets, simplifyState.keep, rs);
  const wraps = ['simplify-keep-flop-wrap', 'simplify-keep-turn-wrap', 'simplify-keep-river-wrap'];
  const sels = ['simplify-keep-flop', 'simplify-keep-turn', 'simplify-keep-river'];
  for (let s = 0; s < 3; s++) {
    $(wraps[s])?.classList.toggle('hidden', s < rs);
    populateKeepSelect($(sels[s]), stats.available[s], stats.effectiveKeep[s]);
    if (stats.available[s] > 0) simplifyState.keep[s] = stats.effectiveKeep[s];
  }
  const countEl = $('simplify-count');
  if (countEl) {
    countEl.textContent = stats.total === 1
      ? '1 套候选菜单 · 直接求解（无需 RBR 筛选）'
      : `${stats.total} 套候选菜单 · 跨牌面统一选一套`;
  }
}

document.querySelectorAll('#simplify-target-seg .seg-btn').forEach(btn => {
  btn.addEventListener('click', () => {
    const val = btn.dataset.simplifyTarget;
    if (val !== 'off' && !serverSimplifies) {
      toast('请重启 GTOpen 以启用自动尺度简化', true);
      return;
    }
    simplifyState.target = val;
    syncSimplifyUi();
  });
});

['simplify-keep-flop', 'simplify-keep-turn', 'simplify-keep-river'].forEach((id, s) => {
  $(id)?.addEventListener('change', e => {
    const v = parseInt(e.target.value, 10);
    if (Number.isFinite(v) && v >= 0) simplifyState.keep[s] = v;
    syncSimplifyUi();
  });
});

$('sizes-body')?.addEventListener('input', syncSimplifyUi);
$('batch-subset')?.addEventListener('change', syncSimplifyUi);
$('batch-flops')?.addEventListener('input', syncSimplifyUi);
$('board-bar')?.addEventListener('click', () => setTimeout(syncSimplifyUi, 0));

function renderSimplifyStatus(st) {
  const card = $('simplify-status-card');
  const titleEl = $('simplify-status-title');
  const metaEl = $('simplify-status-meta');
  const rowsEl = $('simplify-status-rows');
  const noteEl = $('simplify-status-note');
  if (!card || !st || st.stage === 'idle') return;
  card.classList.remove('hidden');

  if (st.stage === 'done' && st.selected) {
    const sum = formatSimplifySummary(st);
    if (sum) {
      titleEl.textContent = sum.title;
      metaEl.textContent = sum.meta;
      rowsEl.innerHTML = sum.rows.map(r => `<div>${r}</div>`).join('');
      noteEl.textContent = sum.note;
    }
    return;
  }
  const cand = st.candidate_total ? ` · 候选 ${st.candidate_index || 0}/${st.candidate_total}` : '';
  const acc = st.current_exploit_pct > 0 ? ` · ${st.current_exploit_pct.toFixed(2)}% pot` : '';
  const eta = st.eta_secs != null && st.eta_secs > 0 ? ` · 预计剩余 ${formatSecs(st.eta_secs)}` : '';
  const eng = st.engine ? ` · ${st.engine.toUpperCase()}` : '';
  titleEl.textContent = `${stageLabel(st.stage)}${st.position ? ` · ${st.position}` : ''}`;
  metaEl.textContent = `${st.board || ''}${cand}${acc}${eng} · ${formatSecs(st.elapsed_secs)}${eta}`.replace(/^\s*·\s*/, '');
  rowsEl.innerHTML = st.error ? `<div class="simplify-warn">${st.error}</div>` : '';
  noteEl.textContent = formatGpuNoteZh(st.gpu_note || '');
}

async function pollSimplifyStatus() {
  clearTimeout(simplifyState.pollTimer);
  try {
    const st = await api.simplifyStatus();
    simplifyState.lastStatus = st;
    simplifyState.running = !!st?.running;
    if (!simplifyState.running) simplifyState.stopping = false;
    renderSimplifyStatus(st);
    syncSolveActions();
    if (simplifyState.running) {
      const pill = $('status-pill');
      pill.className = 'running';
      $('status-text').textContent = simplifyState.stopping
        ? '正在停止简化…'
        : `${stageLabel(st.stage)}${st.position ? ` · ${st.position}` : ''}`;
      simplifyState.pollTimer = setTimeout(pollSimplifyStatus, 450);
    } else if (st?.stage === 'done') {
      simplifyState.activePruned = true;
      await pollStatus();
      toast(`简化完成 ${st.position}：${st.selected?.display || ''}`);
    } else if (st?.stage === 'error') {
      reportError(new Error(st.error || '自动尺度简化失败'));
    } else if (st?.stage === 'stopped') {
      toast('已停止自动尺度简化');
    }
  } catch { /* ignore transient poll errors */ }
}

async function startSimplifySolve() {
  const spot = currentSpotRequest();
  if (!spot) return;
  const targetPct = +($('run-target')?.value || 0.5);
  const maxSeconds = +($('run-timeout')?.value || 3000);
  try {
    let simp = currentSimplifyRequest();
    let pre = await api.simplifyPreflight({ spot, simplify: simp, target_exploit_pct: targetPct });
    if (!pre.report.ok) {
      const blocking = pre.report.issues.filter(i => !i.overridable);
      if (blocking.length > 0) {
        reportError(new Error(blocking.map(i => i.message).join(' | ')));
        return;
      }
      const overridable = pre.report.issues.filter(i => i.overridable);
      const issueText = i => {
        if (i.kind === 'add_allin_off') {
          return '简化过程中会单独保留合法全下，但当前 Setup 中未开启全局「Add all-in」。';
        }
        if (i.kind === 'donk_enabled') {
          return '简化过程中会临时关闭 OOP 的 Donk 下注（保留 Probe），但当前 Setup 中已配置 OOP Donk 尺度。';
        }
        return i.message;
      };
      const msg = overridable.map(i => `• ${issueText(i)}`).join('\n')
        + '\n\n是否仅对本次简化临时应用以上设置？（不会修改你原本的 Setup 配置）';
      if (!confirm(msg)) return;
      simp = currentSimplifyRequest({
        allow_temp_add_allin: overridable.some(i => i.kind === 'add_allin_off'),
        allow_temp_no_donk: overridable.some(i => i.kind === 'donk_enabled'),
      });
      pre = await api.simplifyPreflight({ spot, simplify: simp, target_exploit_pct: targetPct });
      if (!pre.report.ok) {
        reportError(new Error(pre.report.issues.map(i => i.message).join(' | ')));
        return;
      }
    }
    const rs = rootStreetFromBoard(spot.board);
    const localStats = computeMenuStats(collectSizes(simp.target), simp.keep, rs);
    const serverCount = pre.report.candidate_count;
    const serverKeep = pre.report.effective_keep || [];
    const keepDiff = serverKeep.some((v, i) => v !== localStats.effectiveKeep[i]);
    if (serverCount !== localStats.total || keepDiff) {
      const msg = `服务端预检结果与本地预览不一致：\n`
        + `• 本地预览：${localStats.total} 套菜单（保留 ${localStats.effectiveKeep.join('/')}）\n`
        + `• 服务端实际：${serverCount} 套菜单（保留 ${serverKeep.join('/')}）\n\n`
        + `是否按服务端的实际预检结果继续？`;
      if (!confirm(msg)) return;
    }
    clearError();
    simplifyState.activePruned = false;
    await api.simplifyStart({
      spot,
      simplify: simp,
      target_exploit_pct: targetPct,
      max_seconds: maxSeconds,
    });
    simplifyState.running = true;
    syncSolveActions();
    toast(`开始自动尺度简化 ${simp.target.toUpperCase()}（共 ${pre.report.candidate_count} 套候选）…`);
    pollSimplifyStatus();
  } catch (e) {
    reportError(e);
  }
}

syncSimplifyUi();
api.simplifyStatus().then(st => {
  if (st && st.stage && st.stage !== 'idle') {
    renderSimplifyStatus(st);
    if (st.running) pollSimplifyStatus();
  }
}).catch(() => {});
// Reattach to file work that was already running when the page reopened.
api.saveStatus().then(async st => {
  if (st?.state !== 'saving') return;
  renderSaveProgress(st);
  await whileBusy($('btn-save'), 'saving…', () => waitForFile(api.saveStatus, renderSaveProgress));
  await refreshSaves();
}).catch(e => reportError(e));
api.loadStatus().then(async st => {
  if (st?.state !== 'loading') return;
  state.loading = true;
  syncSolveActions();
  try {
    renderLoadProgress(st);
    await whileBusy($('btn-load'), 'loading…', () => waitForFile(api.loadStatus, renderLoadProgress));
    setSpotPlayers(2); // only HU file operations run in the background
    browser.reset();
    const loaded = await api.status();
    if (loaded.spot_request) await applySpotToSetup(loaded.spot_request, { from: 'the loaded solve' });
    await pollStatus();
    state.saved = true;
    if ($('view-browse').classList.contains('active')) browser.refresh();
  } finally {
    state.loading = false;
    syncRunState();
    syncSolveActions();
  }
}).catch(e => reportError(e));

// ---------------------------------------------------------------------------
// Browser
// ---------------------------------------------------------------------------

const browser = new Browser({
  matrix: $('browse-matrix'),
  legend: $('matrix-legend'),
  history: $('history-bar'),
  histLeft: $('hist-left'),
  histRight: $('hist-right'),
  pot: $('browse-pot'),
  actionList: $('action-list'),
  actionsTitle: $('actions-title'),
  cardPicker: $('card-picker'),
  handsContent: $('hands-content'),
  handsLabel: $('hands-label'),
  handsTabs: document.querySelector('.hands-tabs'),
  eqCanvas: $('equity-chart'),
  eqStats: $('eqchart-stats'),
  segPlayer: $('seg-player'),
  segMode: $('seg-mode'),
}, { onError: reportError, currentSpot: () => state.builtSpot });
// expose for console debugging / tooling
window.browser = browser;
browser.onGrid = initRangeCopy($('copy-range'), () => browser.copyRanges());
// the list of locks offers the solve button by its current name, and says so
// when that button would rebuild the tree (and drop the locks)
browser.solveInfo = () => ({
  label: $('btn-solve-top').textContent,
  drift: !!state.drift,
  running: !!state.running,
});
state.onSessionRefresh = () => browser.renderLocksBar();
// Trust the read: the exploit dial under a villain profile lock
const trustDial = initTrust($('trust-panel'), {
  toast,
  villain: () => browser.villainLocked,
  posLabel: p => browser.posLabel(p),
  // the box hangs under the model's chip in the LOCKS list, which shows the level
  anchor: () => document.querySelector('#view-browse .lb-chip.model'),
  evidence: () => browser.modelEvidence(),
  onChange: () => browser.renderLocksBar(),
  startSweep: async () => {
    // A sweep is a solve: it discards a running or unsaved solve, so it takes
    // the same discard confirms as LOAD and BUILD rather than silently losing work.
    if (state.running && !confirm('A solve is RUNNING — starting the sweep discards it. Continue?')) return;
    if (state.solved && !state.saved &&
        !confirm('The current solve has not been saved — starting the sweep discards it. Continue?')) return;
    await api.solve({
      max_iterations: 1000000,
      max_seconds: +($('run-timeout')?.value || 3000),
      target_exploit_pct: +$('run-target').value,
      sweep: [],
    });
    state.solved = false;
    state.saved = false;
    solveTarget = +$('run-target').value;
    toast('trust sweep: solving each level…');
    startPolling();
  },
});
browser.onVillainLocksChange = () => trustDial.refresh();
browser.modelDial = () => trustDial.chip();
browser.onModelChip = () => trustDial.toggle();
browser.onLocksBar = () => trustDial.place();
// lock edits mark the session unsaved and resync the server's trust readout
browser.onLockEdit = () => { state.saved = false; pollStatus(); };
// Browse "find best size": a one-board size sweep of the bet at this node
const browseBestSize = initBrowseBestSize($('bestsize-browse'), {
  toast,
  // the tree being browsed (not SETUP, which may have been edited since)
  currentSpot: () => state.builtSpot ? JSON.parse(JSON.stringify(state.builtSpot)) : currentSpotRequest(),
  tree: () => state.builtFingerprint,
  // the bettor's name in the box: its seat (BB, BTN) when the spot has one
  posLabel: p => browser.posLabel(p),
  openInBrowse: (spot, board) => openReportSpot(spot, board, []),
  // the saved sweep lives in the Reports library: refresh it, then open the
  // report by name (the library search may not list its card)
  refreshReports: () => reports.refreshLibrary(),
  openReport: name => reports.openReport(name),
});
// Find best size sweeps the two-player solver.
browser.onNodeChange = (view, path) => browseBestSize.update(spotPlayers() > 2 ? null : view, path);

// HANDS OF has a button per player, so listen on the group
$('seg-player').addEventListener('click', e => {
  const b = e.target.closest('button');
  if (!b) return;
  browser.player = +b.dataset.v;
  browser.syncSegs(); browser.renderActions(); browser.renderMatrix(); browser.renderLegend();
  browser.renderHandsPanel(); browser.drawEquityChart();
});
$('seg-mode').querySelectorAll('button').forEach(b =>
  b.addEventListener('click', () => {
    browser.mode = b.dataset.v;
    // WHY opens its story beside the grid
    if (browser.mode === 'why') browser.handsTab = 'why';
    // renderActions too: the EXPLOIT banner lives in the actions panel and
    // must appear/disappear with the mode
    browser.syncSegs(); browser.renderActions(); browser.renderMatrix(); browser.renderLegend();
    browser.renderHandsPanel(); // the combo tiles follow EXPLOIT
  }));

// cell-display menu: fill mode (Normalized/Range/Full) + orientation (Vertical/Horizontal)
const viewMenu = $('view-menu');
const viewMenuBtn = $('view-menu-btn');
function syncViewMenu() {
  viewMenu.querySelectorAll('[data-fill]').forEach(b =>
    b.classList.toggle('sel', b.dataset.fill === browser.fillMode));
  viewMenu.querySelectorAll('[data-orient]').forEach(b =>
    b.classList.toggle('sel', (b.dataset.orient === 'vertical') === browser.comboRows));
}
viewMenuBtn.addEventListener('click', () => {
  const open = viewMenu.classList.toggle('hidden') === false;
  viewMenuBtn.classList.toggle('open', open);
  if (open) syncViewMenu();
});
viewMenu.querySelectorAll('.vm-item').forEach(b =>
  b.addEventListener('click', (e) => {
    e.stopPropagation();
    if (b.dataset.fill) browser.fillMode = b.dataset.fill;
    else browser.comboRows = b.dataset.orient === 'vertical';
    syncViewMenu();
    browser.renderMatrix();
  }));
document.addEventListener('click', (e) => {
  if (!viewMenu.classList.contains('hidden') && !viewMenu.parentElement.contains(e.target)) {
    viewMenu.classList.add('hidden');
    viewMenuBtn.classList.remove('open');
  }
});
syncViewMenu();

// ---------------------------------------------------------------------------
// Preflop lab (multiway preflop solver) + its bridge into SETUP
// ---------------------------------------------------------------------------

initPreflopLab({
  els: {
    preset: $('pfl-preset'), scnSave: $('pfl-scn-save'), scnDel: $('pfl-scn-del'),
    players: $('pfl-players'), stack: $('pfl-stack'),
    smallBlind: $('pfl-sb'), bigBlind: $('pfl-bb'),
    straddleType: $('pfl-straddle-type'), straddle: $('pfl-straddle'),
    straddleMore: $('pfl-straddle-more'), straddleNote: $('pfl-straddle-note'),
    straddleSeat: $('pfl-straddle-seat'), straddleFirst: $('pfl-straddle-first'), straddleAmounts: $('pfl-straddle-amounts'),
    opens: $('pfl-opens'), mult: $('pfl-mult'), maxRaises: $('pfl-maxraises'),
    ante: $('pfl-ante'), anteBy: $('pfl-ante-by'), splash: $('pfl-splash'),
    sideGame: $('pfl-side-game'), sideGameBox: $('pfl-side-game-box'), rakeType: $('pfl-raketype'), rakePct: $('pfl-rakepct'), rakeCap: $('pfl-rakecap'),
    limp: $('pfl-limp'), allin: $('pfl-allin'), jamPct: $('pfl-jampct'), eq3: $('pfl-eq3'),
    build: $('pfl-build'), solve: $('pfl-solve'), stop: $('pfl-stopbtn'),
    prog: $('pfl-prog'),
    buildInfo: $('pfl-buildinfo'), status: $('pfl-status'),
    ribbon: $('pfl-ribbon'), nodeTitle: $('pfl-nodetitle'),
    ribbonLeft: $('pfl-ribbon-left'), ribbonRight: $('pfl-ribbon-right'),
    seats: $('pfl-seats'), rangeSeg: $('pfl-rangeseg'), grid: $('pfl-grid'),
    lockPanel: $('pfl-lock-panel'), locks: $('pfl-locks'), stale: $('pfl-stale'),
    legend: $('pfl-legend'), gridCap: $('pfl-gridcap'), exportBtn: $('pfl-export'),
    source: $('pfl-source'), sourceHint: $('pfl-source-hint'), canonBox: $('pfl-canon'), canonGame: $('pfl-canon-game'),
    canonVariant: $('pfl-canon-variant'), canonDepth: $('pfl-canon-depth'),
    canonRakePct: $('pfl-canon-rakepct'), canonRakeCap: $('pfl-canon-rakecap'), canonNote: $('pfl-canon-note'),
    solveSetup: $('pfl-solve-setup'), solveSaved: $('pfl-solve-saved'), step5: $('pfl-step5'),
    fillSeg: $('pfl-fillseg'), copyRange: $('pfl-copy-range'), estimate: $('pfl-estimate'),
    modelBox: $('pfl-model'), editor: $('pfl-editor'),
    hero: $('pfl-hero'), applyBtn: $('pfl-apply'), trust: $('pfl-trust'),
    savedSel: $('pfl-savedsel'), saveGame: $('pfl-savegame'),
  },
  toast,
  gotoSetup: () => showTab('setup'),
  // a three-player flop: the same page, with Players on 3
  onExport3: async ex => {
    ex.name = `${ex.positions.join(' vs ')} \u00b7 ${+(+ex.pot_bb).toFixed(2)}bb pot \u00b7 3 players`;
    const spots = pflSpots().filter(sp => sp.name !== ex.name);
    spots.unshift(ex);
    try { localStorage.setItem('gtopen-pfl-spots', JSON.stringify(spots.slice(0, 20))); } catch { /* storage full: SETUP gets it all the same */ }
    refreshPresetDropdown();
    await applyExportedThreeWay(ex);
    toast('3-player spot loaded: pick a board, then SOLVE');
  },
  onExport: async (ex, lineText) => {
    ex.name = `${ex.oop_pos} vs ${ex.ip_pos} \u00b7 ${ex.pot_bb}bb pot \u00b7 ${lineText}`;
    const spots = pflSpots().filter(sp => sp.name !== ex.name);
    spots.unshift(ex);
    try { localStorage.setItem('gtopen-pfl-spots', JSON.stringify(spots.slice(0, 20))); } catch { /* storage full: SETUP gets it all the same */ }
    refreshPresetDropdown();
    await applyExportedSpot(ex);
  },
});

// ---------------------------------------------------------------------------
// Flop reports
// ---------------------------------------------------------------------------

// A spot (a report's, or a hand's from My Hands) and a board put into SETUP.
// `ranges: false` leaves the range editor alone (the same spot again with
// other sizes); `from` is what undo calls the spot (putRanges).
async function applySpot(spot, board, { ranges = true, from } = {}) {
  setSetupPlayers(2); // reports and hands are two-player spots
  setPositionFields(spot.positions);
  $('cfg-pot').value = spot.starting_pot;
  $('cfg-stack').value = spot.effective_stack;
  $('cfg-rake').value = spot.rake_pct;
  $('cfg-rakecap').value = spot.rake_cap;
  $('cfg-allinthr').value = allinThresholdPercent(spot.allin_threshold);
  $('cfg-addallin').checked = spot.add_allin;
  // its payouts, or none: the last spot's must not stay in the form either
  postflopIcm.set(spot.icm || null);
  postflopSide.set(spot);
  state.board = board.match(/.{2}/g) || [];
  renderBoardInput(); renderDeckPicker();
  for (const who of ['oop', 'ip']) {
    (spot[who] || []).forEach((sz, st) => {
      for (const kind of ['bet', 'raise', 'donk']) {
        const input = document.querySelector(
          `#sizes-body input[data-who="${who}"][data-kind="${kind}"][data-street="${st}"]`);
        if (input && sz[kind] != null) input.value = sz[kind];
      }
    });
  }
  if (!ranges) return;
  await putRanges(0, [spot.range_oop, spot.range_ip], { from });
  selectRangeTab(0);
}

/** Apply a report's spot + a chosen board into SETUP, then build and solve.
 *  `steps` is where Browse lands: action indices up to the first card. */
async function openReportSpot(spot, board, steps = []) {
  try { await applySpot(spot, board, { from: "the report's spot" }); } catch (e) { return reportError(e, () => openReportSpot(spot, board, steps)); }
  showTab('setup');
  refreshSession();
  toast(`report spot loaded on ${board} — building…`);
  // await the build directly (polling a client flag raced against in-flight
  // builds), then solve, then land in Browse
  if (!await buildTree()) return;
  startSolve();
  // land at the report's line on this flop (its action steps up to the
  // first card; the tree is browsable mid-solve)
  if (steps.length) browser.path = steps.map(i => (typeof i === 'number' ? { type: 'action', index: i } : i));
  showTab('browse');
}

/** A hand of My Hands into SETUP, built, solved and open in Browse at one of
 *  its decisions with the user's cards picked. `spot` is the hand's flop as
 *  the check solved it; `menus` are wider Bet sizing for it, widest first
 *  (`browseMenus`): the first one the machine has room for is kept, and with
 *  room for none the check's own sizes. `steps` are the hand's own steps to
 *  the decision, found again in the tree that was built (`browsePath`). */
async function openHandSpot(hand) {
  // what fails on the way is said: the click has nobody else to tell
  try { await handSpot(hand); } catch (e) { reportError(e, () => openHandSpot(hand)); }
}
async function handSpot({ spot, board, menus = [], steps = [], player, cell }) {
  const tries = [...menus.map(m => ({ ...spot, ...m })), spot];
  const from = 'the hand from My Hands';
  showTab('setup');
  toast(`hand loaded on ${board} — building…`);
  let built = false;
  for (let i = 0; i < tries.length && !built; i++) {
    if (isMultiway(spot)) {
      setSetupPlayers(spotPlayerCount(spot)); // a flop that three players saw
      await fillMultiwayForm(tries[i], { ranges: i === 0, from });
    } else await applySpot(tries[i], board, { ranges: i === 0, from });
    refreshSession();
    const last = i === tries.length - 1;
    // a wider tree the server refuses (not enough memory) is no error: the
    // next one down is tried; only the first build asks before it discards
    const ok = await buildTree({ quiet: !last, sure: i > 0 });
    if (ok === false) return;
    built = ok && (last || roomFor(state.treeInfo));
  }
  // the hand's line in this tree, read before the solve takes the machine
  const path = await browsePath(steps, p => api.node(p));
  startSolve();
  browser.path = path;
  browser.player = player;
  browser.selectedCell = cell;
  showTab('browse');
}

const reports = initReports({
  els: {
    name: $('rep-name'), flops: $('rep-flops'), vsVillain: $('rep-vsvillain'),
    run: $('rep-run'), stop: $('rep-stop'), progress: $('rep-progress'),
    library: $('rep-library'), viewer: $('rep-viewer'), title: $('rep-title'),
    subtitle: $('rep-subtitle'), controls: $('rep-controls'),
    canvas: $('rep-canvas'), detail: $('rep-detail'),
    aggregate: $('rep-aggregate'), table: $('rep-table'), legend: $('rep-legend'),
    ribbon: $('rep-ribbon'), cats: $('rep-cats'), textures: $('rep-textures'),
    features: $('rep-features'), stdSizes: $('rep-stdsizes'), compare: $('rep-compare'),
  },
  toast,
  onError: reportError,
  currentSpot: opts => (setupPlayers > 2 ? null : currentSpotRequest(opts)),
  villains: () => {
    const pf = browser.preflop;
    if (!pf || !pf.villains) return null;
    for (const [side, p] of [['oop', 0], ['ip', 1]]) {
      const v = pf.villains[side];
      if (v) return { player: p, name: v.name, stats: v.stats, aggressor: pf.aggressor,
        pot_type: pf.pot_type ?? null };
    }
    return null;
  },
  openInBrowse: openReportSpot,
  // a card of a turn or river report: the open solve at that line
  openLine: path => { browser.path = path; showTab('browse'); },
});
// MY HANDS: played hands checked against the solve
const myHands = initMyHands({
  els: {
    drop: $('mh-drop'), file: $('mh-file'), addNote: $('mh-add-note'),
    sessions: $('mh-sessions'), count: $('mh-count'), main: $('mh-main'),
    live: $('mh-live'), liveOpen: $('mh-live-open'),
  },
  toast,
  // a hand's flop, solved again in Browse at one of its decisions
  openHand: openHandSpot,
  // an older server refuses a job that names its Lab export
  namesLab: () => serverShares,
});
handsBusy = myHands.busy;
$('status-pill').addEventListener('click', () => { if (handsBusy()) showTab('hands'); });
// PRACTICE: hands dealt again from the user's leaks and the open solves
const practice = initPractice({
  el: $('practice'),
  toast,
  openInMyHands: (session, id, k) => { showTab('hands'); myHands.openAt(session, id, k); },
  openLine: (path, player, hand) => {
    browser.path = path;
    browser.player = player;
    browser.selectedCell = browseCell(hand);
    showTab('browse');
  },
  goTab: showTab,
});
// Browse's TURN REPORT / RIVER REPORT button at the card picker
browser.onStreetReport = path => { showTab('reports'); reports.buildStreetReport(path, browser.pendingLockEdits > 0); };

// Browse's DRILL HERE button at a decision
browser.onDrill = (path, history, solve) => practice.drill(path, history, solve);

// ---------------------------------------------------------------------------
// State lines for controls this file does not drive
// ---------------------------------------------------------------------------

/** SEND TO POSTFLOP SETUP is disabled until the lab's line reaches an
 *  exportable flop; the line must say so instead of leaving a dead button. */
const exportBtn = $('pfl-export');
const exportState = $('pfl-export-state');
function syncExportState() {
  const ready = !exportBtn.disabled;
  // preflop_lab writes the destination it resolved (2-way vs 3-way); the
  // button label stays "SEND" so the line does not depend on its text.
  exportState.textContent = ready
    ? (exportBtn.dataset.dest === '3-way' ? '3-way flop ready' : 'flop line ready')
    : 'needs a flop line';
  exportState.dataset.tone = ready ? 'ok' : 'warn';
}
new MutationObserver(syncExportState).observe(exportBtn, {
  attributes: true, attributeFilter: ['disabled', 'data-dest'], childList: true, characterData: true, subtree: true,
});
syncExportState();

// Restore the separate stacks and sizing menus without changing the pot or board.
if (lastSpot3) fillSeatFields(lastSpot3);
if (lastSpot4) fillSeatFields(lastSpot4);
if (lastSpot) applySpotToSetup(lastSpot, { ranges: false }).catch(() => {});

// On refresh the loaded spot wins over local preferences, even mid-solve.
(async () => {
  let want = await api.detectSpot(await serverLevel);
  $('players-four').disabled = !hasFourPlayers();
  $('players-four').classList.toggle('hidden', !hasFourPlayers());
  const st = await api.status().catch(() => null);
  if (want === 2 && !st?.tree) want = lastPlayers === 4 && !hasFourPlayers() ? 2 : lastPlayers;
  if (want !== setupPlayers) setSetupPlayers(want);
  if (want > 2) {
    const saved = want === 4 ? lastSpot4 : lastSpot3;
    const held = st?.tree && spotPlayerCount(st.spot_request) === want ? st.spot_request : null;
    await rangesReady.catch(() => {});
    if (held || saved) {
      const ranges = want === 4 || (!!held && spotFingerprint(held) !== spotFingerprint(saved));
      await fillMultiwayForm(held || saved, { ranges }).catch(e => reportError(e, null, 'SETUP not updated'));
      if (held && want === 4 && st.algorithm) $('run-four-algo').value = st.algorithm;
    } else if (want === 4) await fillFourRanges().catch(reportError);
  }
  // the server's names for the two-player spot it holds win over the ones
  // this browser remembered (they may have been typed somewhere else)
  await positionsReady;
  const held2 = st?.spot_request && !isMultiway(st.spot_request) ? st.spot_request : null;
  if (serverKeepsPositions && held2 && spotFingerprint(held2) === spotFingerprint(lastSpot)) {
    setPositionFields(held2.positions);
  }
  refreshSession();
  // initial status poll (startPolling reads at once)
  startPolling();
})();

function mountPioImport() {
  const open = document.createElement('button');
  open.id = 'pio-open';
  open.className = 'btn sm';
  open.textContent = 'Import PioSolver';
  $('btn-import-cfg').before(open);
  const dialog = document.createElement('dialog');
  dialog.className = 'cfg-dialog';
  dialog.style.cssText = 'margin:auto;background:var(--panel);overflow:auto;grid-template-columns:minmax(0,1fr)';
  dialog.id = 'pio-import';
  dialog.setAttribute('aria-labelledby', 'pio-title');
  dialog.innerHTML = '<div class="cfg-dialog-head"><h1 id="pio-title">导入 PioSolver 建树设置</h1>' +
    '<button class="btn ghost sm" id="pio-close" aria-label="关闭">✕</button></div>' +
    '<p class="cfg-dialog-hint">粘贴双人 NoLimit 配置。Range0 对应 OOP，Range1 对应 IP。应用会替换 Setup 表单并关闭 ICM，不会自动建树。</p>' +
    '<textarea id="pio-source" spellcheck="false" rows="10" autofocus aria-label="PioSolver 配置" placeholder="#Type#NoLimit&#10;#Range0#…&#10;#Range1#…" style="width:100%;box-sizing:border-box;padding:10px;background:var(--bg2);color:inherit;border:1px solid var(--line);border-radius:6px;resize:vertical"></textarea>' +
    '<div id="pio-message" class="mono" role="status" style="background:var(--bg);padding:10px;border-radius:6px;white-space:pre-wrap;overflow-wrap:anywhere;line-height:1.6"></div>' +
    '<div class="cfg-dialog-foot"><button id="pio-clear" class="btn ghost">清空</button><div class="btn-row">' +
    '<button id="pio-check" class="btn">检查并预览</button><button id="pio-apply" class="btn primary" disabled>应用到 Setup</button></div></div>';
  document.body.append(dialog);
  const box = $('pio-source'), msg = $('pio-message'), apply = $('pio-apply');
  let revision = 0, prepared;
  function reset() {
    revision++;
    prepared = null;
    apply.disabled = true;
    msg.hidden = true;
    msg.textContent = '';
    msg.style.color = '';
  }
  reset();
  open.onclick = () => dialog.showModal();
  $('pio-close').onclick = () => dialog.close();
  $('pio-clear').onclick = () => { box.value = ''; reset(); box.focus(); };
  box.oninput = reset;
  function fail(error) {
    msg.style.color = '#ff9087';
    msg.textContent = error.message;
  }
  $('pio-check').onclick = async () => {
    reset();
    msg.hidden = false;
    const ticket = revision;
    try {
      const {cfg, ranges, limit, mixed} = readPioConfig(box.value);
      msg.textContent = '正在核对双方范围…';
      const results = await Promise.all(ranges.map(async (text,i) => {
        try {
          const result = await api.parseRange(normalizePioRange(text));
          if (!(result.combos > 0)) throw Error('范围为空');
          return result;
        } catch (err) { throw Error('Range' + i + ' · ' + err.message); }
      }));
      if (ticket !== revision) return;
      const lines = [
        cfg.board.match(/../g).join(' ') + '   ·   底池 ' + cfg.starting_pot + '   ·   有效筹码 ' + cfg.effective_stack,
        '抽水 ' + cfg.rake_pct + '%，封顶 ' + cfg.rake_cap + '   ·   全下阈值 ' + cfg.allin_threshold + '%',
        '加权组合（未扣公共牌）   OOP ' + results[0].combos.toFixed(3) + '    IP ' + results[1].combos.toFixed(3),
        '自动全下 ' + (cfg.add_allin ? '开启' : mixed ? '按各街展开为 a' : '关闭') +
          (limit == null ? '' : '   ·   Pio 上限 ' + limit + '%（GTOpen 无此开关）'),
      ];
      for (const who of ['oop','ip']) cfg[who].forEach((s,i) => lines.push(
        who.toUpperCase() + ' ' + ['Flop','Turn','River'][i] + '   Bet ' + (s.bet || '—') +
        '   Raise ' + (s.raise || '—') + (s.donk ? '   Donk ' + s.donk : '')));
      lines.push('按 GTOpen 的尺度与全下规则建树，跨街阈值和筹码取整可能与 Pio 不同。');
      msg.textContent = lines.join('\n');
      prepared = {cfg, weights: results.map(r => Float32Array.from(r.weights))};
      apply.disabled = false;
    } catch (err) { if (ticket === revision) fail(err); }
  };
  apply.onclick = async () => {
    if (!prepared) return;
    const {cfg, weights} = prepared;
    apply.disabled = true;
    try {
      await rangesReady;
      if (prepared?.cfg !== cfg) return;
      commitRange.discard();
      [editor.ranges[0], editor.ranges[1]] = weights;
      await applySpotToSetup({...cfg, positions: positionNames()}, {ranges:false});
      selectRangeTab(0);
      editor.errorEl.hidden = true;
      dialog.close();
      toast('PioSolver 配置已填入 Setup，请核对后建树');
    } catch (err) { fail(err); }
    finally { apply.disabled = !prepared; }
  };
}
mountPioImport();
