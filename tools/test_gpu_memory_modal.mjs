// Tests for the Postflop 2-player GPU Memory Analysis popup (web/js/gpu_memory_modal.js).
//   node tools/test_gpu_memory_modal.mjs
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import {
  formatMemBytes,
  formatPct,
  modeTone,
  analysisTone,
  isOverBudget,
  modeDisplayLabel,
  shouldAutoOpenGpuModal,
  hasGpuMemoryDetails,
  computeBreakdownItems,
  formatGroupingSummary,
  renderGpuMemoryModalHtml,
  createGpuMemoryModal,
} from '../web/js/gpu_memory_modal.js';

const MiB = 1024 * 1024;
const GiB = 1024 * 1024 * 1024;

// 1. Formatting helpers
{
  assert.equal(formatMemBytes(null), 'N/A');
  assert.equal(formatMemBytes(undefined), 'N/A');
  assert.equal(formatMemBytes(-1), 'N/A');
  assert.equal(formatMemBytes(Number.NaN), 'N/A');
  assert.equal(formatMemBytes(0), '0 B');
  assert.equal(formatMemBytes(512), '512 B');
  assert.equal(formatMemBytes(2048), '2.0 KB');
  assert.equal(formatMemBytes(512 * MiB), '512.0 MB');
  assert.equal(formatMemBytes(24 * GiB), '24.00 GB');

  assert.equal(formatPct(null), 'N/A');
  assert.equal(formatPct(undefined), 'N/A');
  assert.equal(formatPct(Number.NaN), 'N/A');
  assert.equal(formatPct(0), '0.0%');
  assert.equal(formatPct(26.26), '26.3%');
  assert.equal(formatPct(114.52), '114.5%');
}

// 2. Color state mapping & display labels
{
  assert.equal(modeTone('full_resident'), 'green');
  assert.equal(modeTone('full_resident', { exceedsBudget: true }), 'orange');
  assert.equal(modeTone('terminal_scratch'), 'yellow');
  assert.equal(modeTone('turn_grouping'), 'yellow');
  assert.equal(modeTone('river_grouping'), 'yellow');
  assert.equal(modeTone('turn_grouping', { exceedsBudget: true }), 'orange');
  assert.equal(modeTone('cpu_fallback'), 'red');
  assert.equal(modeTone('cpu_fallback', { exceedsBudget: true }), 'red');
  assert.equal(modeTone('unavailable'), 'gray');
  assert.equal(modeTone('unavailable', { exceedsBudget: true }), 'gray');
  assert.equal(modeTone(undefined), 'gray');
  assert.equal(modeTone('unknown_future_mode'), 'gray');

  assert.equal(modeDisplayLabel({ mode: 'full_resident' }), 'Full Resident');
  assert.equal(modeDisplayLabel({ mode: 'terminal_scratch' }), 'Terminal Scratch');
  assert.equal(modeDisplayLabel({ mode: 'turn_grouping' }), 'Turn Grouping');
  assert.equal(modeDisplayLabel({ mode: 'river_grouping' }), 'River Grouping');
  assert.equal(modeDisplayLabel({ mode: 'cpu_fallback' }), 'CPU Fallback');
  assert.equal(modeDisplayLabel({ mode: 'unavailable' }), 'Unavailable / CPU-only');
  assert.equal(modeDisplayLabel({ mode: 'turn_grouping', mode_label: 'Custom Label' }), 'Custom Label');
}

// 3. Auto-popup vs SOLVE auto-build gating & Details visibility
{
  const withMem = { nodes: 1000, gpu_memory: { mode: 'full_resident' } };
  const olderServer = { nodes: 1000 }; // no gpu_memory

  // ONLY explicit BUILD TREE button on 2-player spot with gpu_memory auto-opens
  assert.equal(shouldAutoOpenGpuModal({ trigger: 'build-button', threeWay: false, treeInfo: withMem }), true);
  assert.equal(shouldAutoOpenGpuModal({ trigger: 'solve-auto', threeWay: false, treeInfo: withMem }), false);
  assert.equal(shouldAutoOpenGpuModal({ trigger: 'auto', threeWay: false, treeInfo: withMem }), false);
  assert.equal(shouldAutoOpenGpuModal({ trigger: 'report-auto', threeWay: false, treeInfo: withMem }), false);
  assert.equal(shouldAutoOpenGpuModal({ trigger: 'build-button', threeWay: true, treeInfo: withMem }), false);
  assert.equal(shouldAutoOpenGpuModal({ trigger: 'build-button', threeWay: false, treeInfo: olderServer }), false);
  assert.equal(shouldAutoOpenGpuModal({ trigger: 'build-button', threeWay: false, treeInfo: null }), false);

  assert.equal(hasGpuMemoryDetails({ threeWay: false, treeInfo: withMem }), true);
  assert.equal(hasGpuMemoryDetails({ threeWay: true, treeInfo: withMem }), false);
  assert.equal(hasGpuMemoryDetails({ threeWay: false, treeInfo: olderServer }), false);
  assert.equal(hasGpuMemoryDetails({ threeWay: false, treeInfo: null }), false);
}

// Sample payloads covering all modes
const fullResidentPayload = {
  estimated: true,
  gpu: {
    name: 'NVIDIA GeForce RTX 3090',
    total_bytes: 24 * GiB,
    free_bytes: 22 * GiB,
    budget_bytes: 21.5 * GiB,
    headroom_bytes: 512 * MiB,
  },
  mode: 'full_resident',
  mode_label: 'Full Resident',
  fits_budget: true,
  fallback_reason: null,
  full_resident_device_bytes: 4 * GiB,
  full_resident_total_bytes: 4 * GiB + 512 * MiB,
  planned_device_bytes: 4 * GiB,
  planned_total_bytes: 4 * GiB + 512 * MiB,
  minimum_device_bytes: 1.5 * GiB,
  minimum_total_bytes: 1.5 * GiB + 512 * MiB,
  safety_headroom_bytes: 512 * MiB,
  vram_saved_bytes: 0,
  vram_saved_pct: 0,
  budget_usage_pct: 18.6,
  breakdown: {
    regret_strategy_bytes: 2 * GiB,
    reach_bytes: 1 * GiB,
    cfv_bytes: 768 * MiB,
    tables_bytes: 256 * MiB,
    read_buffers_bytes: 0,
    safety_headroom_bytes: 512 * MiB,
  },
  grouping: null,
  system_ram: {
    solver_arena_bytes: 1 * GiB,
    tree_bytes: 120 * MiB,
    cpu_storage_mode: 'compressed_i16',
    cpu_storage_label: 'Compressed 16-bit',
    gpu_storage_precision: 'FP32',
    gpu_arena_packing: 'compact',
    suit_isomorphism: true,
    compression_note: 'CPU storage reduces host RAM only; GPU runs FP32; grouping reduces scratch VRAM; saves use separate compression.',
  },
};

const turnGroupingPayload = {
  ...fullResidentPayload,
  mode: 'turn_grouping',
  mode_label: 'Turn Grouping',
  fits_budget: true,
  full_resident_device_bytes: 18 * GiB,
  full_resident_total_bytes: 18 * GiB + 512 * MiB,
  planned_device_bytes: 8 * GiB,
  planned_total_bytes: 8 * GiB + 512 * MiB,
  minimum_device_bytes: 4 * GiB,
  minimum_total_bytes: 4 * GiB + 512 * MiB,
  vram_saved_bytes: 10 * GiB,
  vram_saved_pct: 55.56,
  budget_usage_pct: 74.4,
  breakdown: {
    regret_strategy_bytes: 4 * GiB,
    reach_bytes: 1.5 * GiB,
    cfv_bytes: 1.5 * GiB,
    tables_bytes: 512 * MiB,
    read_buffers_bytes: 512 * MiB,
    safety_headroom_bytes: 512 * MiB,
  },
  grouping: {
    street: 'turn',
    total_groups: 3,
    total_cards: 47,
    cards_per_group: [16, 16, 15],
    groups: [
      ['2c', '2d', '2h', '2s'],
      ['7c', '7d', '7h', '7s'],
      ['Ac', 'Ad', 'Ah'],
    ],
    before_device_bytes: 14 * GiB,
    before_total_bytes: 14 * GiB + 512 * MiB,
    after_device_bytes: 8 * GiB,
    after_total_bytes: 8 * GiB + 512 * MiB,
    saved_by_grouping_bytes: 6 * GiB,
    saved_by_grouping_pct: 42.86,
  },
};

const cpuFallbackPayload = {
  ...fullResidentPayload,
  mode: 'cpu_fallback',
  mode_label: 'CPU Fallback',
  fits_budget: false,
  fallback_reason: 'Minimum GPU memory exceeds available VRAM budget.',
  budget_usage_pct: 128.4,
};

const unavailablePayload = {
  estimated: true,
  gpu: null,
  mode: 'unavailable',
  mode_label: 'Unavailable / CPU-only',
  fits_budget: false,
  fallback_reason: 'No CUDA GPU available in this build.',
  full_resident_device_bytes: 2 * GiB,
  full_resident_total_bytes: 2 * GiB + 512 * MiB,
  planned_device_bytes: 2 * GiB,
  planned_total_bytes: 2 * GiB + 512 * MiB,
  minimum_device_bytes: 1 * GiB,
  minimum_total_bytes: 1 * GiB + 512 * MiB,
  safety_headroom_bytes: 512 * MiB,
  vram_saved_bytes: 0,
  vram_saved_pct: 0,
  budget_usage_pct: null,
  breakdown: {
    regret_strategy_bytes: 1 * GiB,
    reach_bytes: 512 * MiB,
    cfv_bytes: 384 * MiB,
    tables_bytes: 128 * MiB,
    read_buffers_bytes: 0,
    safety_headroom_bytes: 512 * MiB,
  },
  grouping: null,
  system_ram: {
    solver_arena_bytes: 512 * MiB,
    cpu_storage_mode: 'compressed_i16',
    cpu_storage_label: 'Compressed 16-bit',
    gpu_storage_precision: 'FP32',
    compression_note: 'CPU compression is separate from GPU grouping and save compression.',
  },
};

// 4. Breakdown percentages and sum consistency
{
  const bdFull = computeBreakdownItems(fullResidentPayload);
  assert.equal(bdFull.deviceBytes, 4 * GiB);
  assert.equal(bdFull.headroomBytes, 512 * MiB);
  assert.equal(bdFull.totalBytes, 4 * GiB + 512 * MiB);
  // read_buffers_bytes is 0 -> omitted
  assert.equal(bdFull.items.some(i => i.key === 'read_buffers'), false);
  const pctSumFull = bdFull.items.reduce((s, i) => s + i.pct, 0);
  assert.ok(Math.abs(pctSumFull - 100) < 1e-6, `pct sum should be 100, got ${pctSumFull}`);

  const bdGroup = computeBreakdownItems(turnGroupingPayload);
  assert.equal(bdGroup.deviceBytes, 8 * GiB);
  assert.equal(bdGroup.headroomBytes, 512 * MiB);
  assert.equal(bdGroup.totalBytes, 8 * GiB + 512 * MiB);
  // read_buffers_bytes > 0 -> included
  assert.equal(bdGroup.items.some(i => i.key === 'read_buffers'), true);
  const pctSumGroup = bdGroup.items.reduce((s, i) => s + i.pct, 0);
  assert.ok(Math.abs(pctSumGroup - 100) < 1e-6, `pct sum should be 100, got ${pctSumGroup}`);
}

// 5. Grouping summary & HTML rendering across all states
{
  const g = formatGroupingSummary(turnGroupingPayload.grouping);
  assert.equal(g.streetLabel, 'Turn');
  assert.equal(g.totalGroups, 3);
  assert.equal(g.totalCards, 47);
  assert.equal(g.cardsPerGroupText, '16 / 16 / 15');
  assert.equal(g.groups.length, 3);
  assert.equal(g.groups[0].count, 16);

  const htmlGreen = renderGpuMemoryModalHtml(fullResidentPayload, { spotLabel: 'Ks7h2d' });
  assert.match(htmlGreen, /GPU Memory Analysis/);
  assert.match(htmlGreen, /Estimated/);
  assert.match(htmlGreen, /NVIDIA GeForce RTX 3090/);
  assert.match(htmlGreen, /tone-green/);
  assert.match(htmlGreen, /Full Resident/);
  assert.match(htmlGreen, /24\.00 GB/);
  assert.match(htmlGreen, /Compressed 16-bit/);
  assert.match(htmlGreen, /FP32/);
  assert.doesNotMatch(htmlGreen, /Read Buffers/);

  const htmlGroup = renderGpuMemoryModalHtml(turnGroupingPayload);
  assert.match(htmlGroup, /tone-yellow/);
  assert.match(htmlGroup, /Turn Grouping/);
  assert.match(htmlGroup, /16 \/ 16 \/ 15/);
  assert.match(htmlGroup, /Show exact cards per group \(3 groups\)/);
  assert.match(htmlGroup, /14\.00 GB → 8\.00 GB/);
  assert.match(htmlGroup, /Read Buffers/);
  assert.match(htmlGroup, /gm-seg-bar/);
  assert.match(htmlGroup, /A♥/);

  const htmlRed = renderGpuMemoryModalHtml(cpuFallbackPayload);
  assert.match(htmlRed, /tone-red/);
  assert.match(htmlRed, /CPU Fallback/);
  assert.match(htmlRed, /128\.4%/);
  assert.match(htmlRed, /width:100\.0%/); // progress bar clamped at 100%
  assert.match(htmlRed, /Minimum GPU memory exceeds available VRAM budget/);

  const htmlGray = renderGpuMemoryModalHtml(unavailablePayload);
  assert.match(htmlGray, /tone-gray/);
  assert.match(htmlGray, /GPU unavailable \(CPU-only\)/);
  assert.match(htmlGray, /Unavailable \/ CPU-only/);
  assert.match(htmlGray, /N\/A/);
}

// 5b. Round 2: Over-budget Full Resident (>100%), exact 100.0% boundary, remaining budget & headroom non-double-counting
{
  // Over-budget Full Resident (e.g., 102.6%): NEVER green, shows orange warning, Over Budget bytes + %, and explicit warning banner
  const overBudgetFull = {
    ...fullResidentPayload,
    gpu: {
      name: 'NVIDIA GeForce RTX 3090',
      total_bytes: 24 * GiB,
      free_bytes: 20 * GiB,
      budget_bytes: 19.5 * GiB,
      headroom_bytes: 512 * MiB,
    },
    mode: 'full_resident',
    mode_label: 'Full Resident',
    fits_budget: true,
    exceeds_budget: true,
    planned_device_bytes: 19.5 * GiB,
    safety_headroom_bytes: 512 * MiB,
    planned_total_bytes: 20 * GiB,
    budget_usage_pct: 102.56,
    remaining_budget_bytes: 0,
    over_budget_bytes: 512 * MiB,
    over_budget_pct: 2.56,
    budget_warning: 'Estimated memory exceeds the available budget (legacy Full Resident admission omits read-only tables). Actual GPU allocation may fail.',
    breakdown: {
      regret_strategy_bytes: 10 * GiB,
      reach_bytes: 4 * GiB,
      cfv_bytes: 4 * GiB,
      tables_bytes: 1.5 * GiB,
      read_buffers_bytes: 0,
      safety_headroom_bytes: 512 * MiB,
    },
  };
  assert.equal(isOverBudget(overBudgetFull), true);
  assert.equal(analysisTone(overBudgetFull), 'orange');
  const htmlOver = renderGpuMemoryModalHtml(overBudgetFull, { spotLabel: 'AsKd7c' });
  assert.match(htmlOver, /tone-orange/);
  assert.doesNotMatch(htmlOver, /tone-green/, 'over-budget Full Resident must NEVER render green');
  assert.match(htmlOver, /102\.6%/);
  assert.match(htmlOver, /width:100\.0%/);
  assert.match(htmlOver, /Over Budget/);
  assert.match(htmlOver, /\+512\.0 MB \(\+2\.6%\)/);
  assert.match(htmlOver, /Estimated memory exceeds the available budget\. Actual GPU allocation may fail\./);
  assert.match(htmlOver, /legacy Full Resident admission omits read-only tables/);
  assert.match(htmlOver, /Physical Total VRAM/);
  assert.match(htmlOver, /Live Free VRAM/);
  assert.match(htmlOver, /Solver Available Budget/);
  assert.match(htmlOver, /Planned Allocation \(device\)/);
  assert.match(htmlOver, /Safety Headroom \(separate, counted once\)/);

  // Verify headroom is counted once (device + headroom === planned_total_bytes)
  const bdOver = computeBreakdownItems(overBudgetFull);
  assert.equal(bdOver.deviceBytes, overBudgetFull.planned_device_bytes);
  assert.equal(bdOver.headroomBytes, overBudgetFull.safety_headroom_bytes);
  assert.equal(bdOver.totalBytes, overBudgetFull.planned_total_bytes);

  // Exact 100.0% boundary: within budget -> green, Remaining Budget 0 B, no over-budget banner
  const exact100 = {
    ...fullResidentPayload,
    gpu: {
      name: 'NVIDIA GeForce RTX 3090',
      total_bytes: 24 * GiB,
      free_bytes: 20 * GiB,
      budget_bytes: 4.5 * GiB,
      headroom_bytes: 512 * MiB,
    },
    mode: 'full_resident',
    exceeds_budget: false,
    planned_device_bytes: 4 * GiB,
    safety_headroom_bytes: 512 * MiB,
    planned_total_bytes: 4.5 * GiB,
    budget_usage_pct: 100.0,
    remaining_budget_bytes: 0,
    over_budget_bytes: 0,
    over_budget_pct: 0.0,
    budget_warning: null,
  };
  assert.equal(isOverBudget(exact100), false);
  assert.equal(analysisTone(exact100), 'green');
  const htmlExact = renderGpuMemoryModalHtml(exact100);
  assert.match(htmlExact, /tone-green/);
  assert.match(htmlExact, /100\.0%/);
  assert.match(htmlExact, /Remaining Budget/);
  assert.match(htmlExact, /0 B/);
  assert.doesNotMatch(htmlExact, /gm-over-banner/);

  // Within budget with positive remaining budget
  const withinBudget = {
    ...fullResidentPayload,
    exceeds_budget: false,
    remaining_budget_bytes: 17 * GiB,
    over_budget_bytes: 0,
    over_budget_pct: 0,
    budget_warning: null,
  };
  const htmlWithin = renderGpuMemoryModalHtml(withinBudget);
  assert.match(htmlWithin, /Remaining Budget/);
  assert.match(htmlWithin, /17\.00 GB/);
  assert.doesNotMatch(htmlWithin, /Over Budget/);
}

// 6. Older-server / missing-field safety (never throws, escapes HTML)
{
  for (const weird of [null, undefined, {}, { gpu: { name: '<img src=x>' } }]) {
    const html = renderGpuMemoryModalHtml(weird);
    assert.match(html, /GPU Memory Analysis/);
    assert.ok(!html.includes('<img'), 'HTML must be escaped');
  }
}

// 7. Modal controller lifecycle (open, refresh without stale data, close)
{
  const hidden = new Set(['hidden']);
  const closeListeners = [];
  const root = {
    innerHTML: '',
    scrollTop: 40,
    classList: {
      add: c => hidden.add(c),
      remove: c => hidden.delete(c),
      contains: c => hidden.has(c),
    },
    querySelectorAll: () => [
      { addEventListener: (_ev, fn) => closeListeners.push(fn) },
    ],
  };
  const modal = createGpuMemoryModal(root);
  assert.equal(modal.isOpen(), false);
  modal.open(fullResidentPayload, { spotLabel: 'Ks7h2d' });
  assert.equal(modal.isOpen(), true);
  assert.equal(hidden.has('hidden'), false);
  assert.equal(root.scrollTop, 0);
  assert.match(root.innerHTML, /Full Resident/);

  // Consecutive Build Tree with different config refreshes cleanly
  modal.open(turnGroupingPayload, { spotLabel: 'AsKd7c' });
  assert.match(root.innerHTML, /Turn Grouping/);
  assert.match(root.innerHTML, /AsKd7c/);
  assert.doesNotMatch(root.innerHTML, /Ks7h2d/);

  // Close via close button callback
  closeListeners.at(-1)();
  assert.equal(modal.isOpen(), false);
  assert.equal(hidden.has('hidden'), true);
  modal.destroy();
}

// 8. Static wiring checks on web/index.html and web/js/app.js
{
  const html = readFileSync(new URL('../web/index.html', import.meta.url), 'utf8');
  assert.ok(html.includes('id="gpu-mem-modal"'), 'index.html needs #gpu-mem-modal');
  assert.ok(html.includes('id="btn-gpu-details"'), 'index.html needs #btn-gpu-details');
  assert.ok(html.includes('id="mem-info"'), 'index.html keeps #mem-info');

  const appJs = readFileSync(new URL('../web/js/app.js', import.meta.url), 'utf8');
  assert.ok(appJs.includes("trigger: 'build-button'"), 'BUILD TREE button passes build-button trigger');
  assert.ok(appJs.includes("trigger: 'solve-auto'"), 'SOLVE auto-build passes solve-auto trigger');
}

console.log('gpu memory modal tests passed');
