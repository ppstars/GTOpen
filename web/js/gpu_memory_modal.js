// Postflop 2-player GPU Memory Analysis floating popup.
// Pure formatting / view-model helpers are exported for Node unit tests.

const MODE_LABELS = {
  full_resident: 'Full Resident',
  terminal_scratch: 'Terminal Scratch',
  turn_grouping: 'Turn Grouping',
  river_grouping: 'River Grouping',
  cpu_fallback: 'CPU Fallback',
  unavailable: 'Unavailable / CPU-only',
};

const BREAKDOWN_SPEC = [
  { key: 'regret_strategy', field: 'regret_strategy_bytes', label: 'Regret + Strategy Arenas', color: '#3d86c6' },
  { key: 'reach', field: 'reach_bytes', label: 'Reach Buffers', color: '#2fc26e' },
  { key: 'cfv', field: 'cfv_bytes', label: 'CFV Buffers', color: '#d49a3a' },
  { key: 'tables', field: 'tables_bytes', label: 'Tables', color: '#9b6fd4' },
  { key: 'read_buffers', field: 'read_buffers_bytes', label: 'Read Buffers', color: '#45b8b8', omitIfZero: true },
  { key: 'safety_headroom', field: 'safety_headroom_bytes', label: 'Safety Headroom', color: '#6b7280', isHeadroom: true },
];

const DEFAULT_COMPRESSION_NOTE =
  'CPU storage (Compressed 16-bit vs FP32) reduces host RAM only; GPU arenas run in FP32. ' +
  'GPU turn/river grouping reduces device scratch VRAM without changing CFR precision. ' +
  'Save files use separate disk compression.';

const DEFAULT_OVER_BUDGET_WARNING =
  'Estimated memory exceeds the available budget. Actual GPU allocation may fail.';

const SUIT_GLYPHS = { s: '♠', h: '♥', d: '♦', c: '♣' };

/** Escape text for safe HTML interpolation. */
export function escapeHtml(str) {
  return String(str ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

/** Format byte size for VRAM/RAM display (binary KiB/MiB/GiB units). */
export function formatMemBytes(bytes) {
  if (bytes === null || bytes === undefined) return 'N/A';
  const b = Number(bytes);
  if (!Number.isFinite(b) || b < 0) return 'N/A';
  if (b === 0) return '0 B';
  if (b < 1024) return `${Math.round(b)} B`;
  if (b < 1024 * 1024) return `${(b / 1024).toFixed(1)} KB`;
  if (b < 1024 * 1024 * 1024) return `${(b / (1024 * 1024)).toFixed(1)} MB`;
  return `${(b / (1024 * 1024 * 1024)).toFixed(2)} GB`;
}

/** Format a percentage value cleanly, or 'N/A' when absent. */
export function formatPct(pct, digits = 1) {
  if (pct === null || pct === undefined) return 'N/A';
  const n = Number(pct);
  if (!Number.isFinite(n)) return 'N/A';
  return `${n.toFixed(digits)}%`;
}

/** Whether the planned total exceeds the solver's available GPU budget. */
export function isOverBudget(data) {
  if (!data || typeof data !== 'object') return false;
  if (data.mode === 'unavailable' || !data.gpu) return false;
  if (typeof data.exceeds_budget === 'boolean') return data.exceeds_budget;
  const usage = Number(data.budget_usage_pct);
  if (Number.isFinite(usage) && usage > 100) return true;
  const planned = Number(data.planned_total_bytes);
  const budget = Number(data.gpu?.budget_bytes);
  return Number.isFinite(planned) && Number.isFinite(budget) && budget > 0 && planned > budget;
}

/** Map execution mode to semantic color tone: green | yellow | orange | red | gray.
 *  When `exceedsBudget` is true, never returns green (uses orange warning unless red/gray). */
export function modeTone(mode, { exceedsBudget = false } = {}) {
  if (mode === 'cpu_fallback') return 'red';
  if (mode === 'unavailable' || !mode) return 'gray';
  if (exceedsBudget) return 'orange';
  switch (mode) {
    case 'full_resident':
      return 'green';
    case 'terminal_scratch':
    case 'turn_grouping':
    case 'river_grouping':
      return 'yellow';
    default:
      return 'gray';
  }
}

/** Semantic color tone for a full GpuMemoryAnalysis payload. */
export function analysisTone(data) {
  return modeTone(data?.mode, { exceedsBudget: isOverBudget(data) });
}

/** Display label for an execution mode. */
export function modeDisplayLabel(data) {
  if (data?.mode_label) return String(data.mode_label);
  if (data?.mode && MODE_LABELS[data.mode]) return MODE_LABELS[data.mode];
  return MODE_LABELS.unavailable;
}

/** Whether the GPU Memory Analysis popup should auto-open after a tree build.
 *  ONLY opens when the user explicitly clicked BUILD TREE on a 2-player spot
 *  and the server returned `gpu_memory`. Never opens on SOLVE auto-build. */
export function shouldAutoOpenGpuModal({ trigger, threeWay, treeInfo } = {}) {
  if (trigger !== 'build-button') return false;
  if (threeWay) return false;
  return Boolean(treeInfo && treeInfo.gpu_memory && typeof treeInfo.gpu_memory === 'object');
}

/** Whether the "Details" button beside #mem-info should be shown. */
export function hasGpuMemoryDetails({ threeWay, treeInfo } = {}) {
  if (threeWay) return false;
  return Boolean(treeInfo && treeInfo.gpu_memory && typeof treeInfo.gpu_memory === 'object');
}

/** Compute breakdown items, totals, and exact % shares from a GpuMemoryAnalysis payload. */
export function computeBreakdownItems(data) {
  const bd = data?.breakdown && typeof data.breakdown === 'object' ? data.breakdown : null;
  if (!bd) {
    return { items: [], deviceBytes: 0, headroomBytes: 0, totalBytes: 0 };
  }
  const raw = [];
  let deviceBytes = 0;
  let headroomBytes = 0;

  for (const spec of BREAKDOWN_SPEC) {
    const val = Number(bd[spec.field] ?? 0);
    const bytes = Number.isFinite(val) && val > 0 ? val : 0;
    if (spec.isHeadroom) headroomBytes += bytes;
    else deviceBytes += bytes;
    if (spec.omitIfZero && bytes === 0) continue;
    raw.push({
      key: spec.key,
      label: spec.label,
      color: spec.color,
      bytes,
      isHeadroom: !!spec.isHeadroom,
    });
  }

  const totalBytes = deviceBytes + headroomBytes;
  const items = raw.map(item => ({
    ...item,
    pct: totalBytes > 0 ? (item.bytes / totalBytes) * 100 : 0,
  }));

  return { items, deviceBytes, headroomBytes, totalBytes };
}

/** Extract normalized grouping summary, or null when not grouped. */
export function formatGroupingSummary(grouping) {
  if (!grouping || typeof grouping !== 'object') return null;
  const counts = Array.isArray(grouping.cards_per_group)
    ? grouping.cards_per_group.map(n => Number(n) || 0)
    : [];
  const rawGroups = Array.isArray(grouping.groups) ? grouping.groups : [];
  const totalGroups = Number(grouping.total_groups) || counts.length || rawGroups.length;
  const totalCards = Number(grouping.total_cards) || counts.reduce((a, b) => a + b, 0);
  const streetRaw = String(grouping.street || '').toLowerCase();
  const streetLabel = streetRaw === 'river' ? 'River' : streetRaw === 'turn' ? 'Turn' : (grouping.street || 'Street');

  const groups = rawGroups.map((cards, idx) => {
    const list = Array.isArray(cards) ? cards.map(String) : [];
    return {
      index: idx + 1,
      count: counts[idx] ?? list.length,
      cards: list,
    };
  });

  return {
    street: streetRaw || 'turn',
    streetLabel,
    totalGroups,
    totalCards,
    cardsPerGroup: counts,
    cardsPerGroupText: counts.length ? counts.join(' / ') : 'N/A',
    groups,
    beforeDeviceBytes: grouping.before_device_bytes ?? null,
    beforeTotalBytes: grouping.before_total_bytes ?? null,
    afterDeviceBytes: grouping.after_device_bytes ?? null,
    afterTotalBytes: grouping.after_total_bytes ?? null,
    savedBytes: grouping.saved_by_grouping_bytes ?? null,
    savedPct: grouping.saved_by_grouping_pct ?? null,
  };
}

function renderCardChip(card) {
  const s = String(card || '');
  if (s.length === 2 && SUIT_GLYPHS[s[1]]) {
    return `<span class="gm-card suit-${escapeHtml(s[1])}">${escapeHtml(s[0])}${SUIT_GLYPHS[s[1]]}</span>`;
  }
  return `<span class="gm-card">${escapeHtml(s)}</span>`;
}

/** Render the inner HTML of the GPU Memory Analysis popup. */
export function renderGpuMemoryModalHtml(data, { spotLabel = '' } = {}) {
  const safe = data && typeof data === 'object' ? data : null;
  const gpu = safe?.gpu && typeof safe.gpu === 'object' ? safe.gpu : null;
  const mode = safe?.mode || 'unavailable';
  const overBudget = isOverBudget(safe);
  const tone = analysisTone(safe);
  const modeLabel = modeDisplayLabel(safe);
  const gpuName = gpu?.name ? gpu.name : 'GPU unavailable (CPU-only)';

  const usagePct = safe?.budget_usage_pct;
  const usageValid = usagePct !== null && usagePct !== undefined && Number.isFinite(Number(usagePct));
  const usageNum = usageValid ? Number(usagePct) : null;
  const barWidth = usageValid ? Math.max(0, Math.min(100, usageNum)) : 0;

  const fullDevice = safe?.full_resident_device_bytes ?? null;
  const plannedDevice = safe?.planned_device_bytes ?? null;
  const plannedTotal = safe?.planned_total_bytes ?? null;
  const minDevice = safe?.minimum_device_bytes ?? null;
  const headroom = safe?.safety_headroom_bytes ?? gpu?.headroom_bytes ?? null;
  const savedBytes = safe?.vram_saved_bytes ?? null;
  const savedPct = safe?.vram_saved_pct ?? null;

  const budgetBytes = gpu?.budget_bytes ?? null;
  const remainingBytes = gpu
    ? (safe?.remaining_budget_bytes ?? (budgetBytes != null && plannedTotal != null ? Math.max(0, budgetBytes - plannedTotal) : null))
    : null;
  const overBytes = gpu && overBudget
    ? (safe?.over_budget_bytes ?? (budgetBytes != null && plannedTotal != null ? Math.max(0, plannedTotal - budgetBytes) : null))
    : null;
  const overPct = gpu && overBudget
    ? (safe?.over_budget_pct ?? (budgetBytes > 0 && overBytes != null ? (overBytes / budgetBytes) * 100 : null))
    : null;

  const budgetDeltaHtml = gpu
    ? (overBudget
        ? `<div class="gm-kv gm-budget-delta tone-${tone}">
             <span>Over Budget</span>
             <span class="mono">+${escapeHtml(formatMemBytes(overBytes))}${overPct != null ? ` (+${escapeHtml(formatPct(overPct))})` : ''}</span>
           </div>`
        : `<div class="gm-kv gm-budget-delta">
             <span>Remaining Budget</span>
             <span class="mono">${escapeHtml(formatMemBytes(remainingBytes))}</span>
           </div>`)
    : '';

  const extraWarningDetail = safe?.budget_warning && safe.budget_warning !== DEFAULT_OVER_BUDGET_WARNING
    ? `<div class="gm-over-detail">${escapeHtml(safe.budget_warning)}</div>`
    : '';
  const overBudgetBannerHtml = overBudget
    ? `<div class="gm-over-banner tone-${tone}" role="alert">
         <div>⚠ ${escapeHtml(DEFAULT_OVER_BUDGET_WARNING)}</div>
         ${extraWarningDetail}
       </div>`
    : '';

  const hasSavings = savedBytes !== null && Number.isFinite(Number(savedBytes)) && Number(savedBytes) > 0;
  const savedText = hasSavings
    ? `${formatMemBytes(savedBytes)} (${formatPct(savedPct)})`
    : (savedBytes !== null && Number.isFinite(Number(savedBytes)) ? '0 B (0.0%)' : 'N/A');

  const grouping = formatGroupingSummary(safe?.grouping);
  const breakdown = computeBreakdownItems(safe);
  const sysRam = safe?.system_ram && typeof safe.system_ram === 'object' ? safe.system_ram : null;
  const cpuStorageLabel = sysRam?.cpu_storage_label || sysRam?.cpu_storage_mode || 'N/A';
  const gpuPrecision = sysRam?.gpu_storage_precision || 'FP32';
  const compressionNote = sysRam?.compression_note || DEFAULT_COMPRESSION_NOTE;

  const fallbackHtml = safe?.fallback_reason
    ? `<div class="gm-fallback-note tone-${tone}">${escapeHtml(safe.fallback_reason)}</div>`
    : '';

  let groupingHtml = '';
  if (grouping) {
    const groupRows = grouping.groups.map(g => `
      <div class="gm-group-item">
        <span class="gm-group-idx mono">Group ${g.index} (${g.count})</span>
        <div class="gm-group-cards mono">${g.cards.map(renderCardChip).join('')}</div>
      </div>
    `).join('');

    const beforeAfter = grouping.beforeDeviceBytes != null && grouping.afterDeviceBytes != null
      ? `<div class="gm-kv">
           <span>Before vs After Grouping</span>
           <span class="mono">${escapeHtml(formatMemBytes(grouping.beforeDeviceBytes))} → ${escapeHtml(formatMemBytes(grouping.afterDeviceBytes))}${grouping.savedBytes > 0 ? ` <em class="gm-saved">(-${escapeHtml(formatMemBytes(grouping.savedBytes))}, -${escapeHtml(formatPct(grouping.savedPct))})</em>` : ''}</span>
         </div>`
      : '';

    groupingHtml = `
      <div class="gm-grouping-box">
        <div class="gm-kv"><span>Grouping Street</span><span class="mono">${escapeHtml(grouping.streetLabel)} (${grouping.totalCards} cards)</span></div>
        <div class="gm-kv"><span>Total Groups</span><span class="mono">${grouping.totalGroups}</span></div>
        <div class="gm-kv"><span>Cards per Group</span><span class="mono">${escapeHtml(grouping.cardsPerGroupText)}</span></div>
        ${beforeAfter}
        ${groupRows ? `
          <details class="gm-group-details">
            <summary>Show exact cards per group (${grouping.totalGroups} groups)</summary>
            <div class="gm-group-list">${groupRows}</div>
          </details>
        ` : ''}
      </div>
    `;
  }

  const segBarHtml = breakdown.items.length
    ? `<div class="gm-seg-bar" role="img" aria-label="Memory breakdown composition">
        ${breakdown.items
          .filter(it => it.pct > 0)
          .map(it => `<span class="gm-seg" style="width:${it.pct.toFixed(2)}%;background:${it.color}" title="${escapeHtml(it.label)}: ${escapeHtml(formatMemBytes(it.bytes))} (${it.pct.toFixed(1)}%)"></span>`)
          .join('')}
      </div>`
    : '';

  const breakdownRowsHtml = breakdown.items.length
    ? breakdown.items.map(it => `
        <div class="gm-bd-row${it.isHeadroom ? ' is-headroom' : ''}">
          <span class="gm-bd-label"><i class="gm-swatch" style="background:${it.color}"></i>${escapeHtml(it.label)}</span>
          <span class="gm-bd-size mono">${escapeHtml(formatMemBytes(it.bytes))}</span>
          <span class="gm-bd-pct mono dim">${it.pct.toFixed(1)}%</span>
        </div>
      `).join('')
    : '<div class="dim mono">Breakdown unavailable</div>';

  return `
    <div class="gm-head tone-${tone}">
      <div class="gm-head-left">
        <div class="gm-title-row">
          <h2 id="gpu-mem-title">GPU Memory Analysis</h2>
          <span class="gm-est-pill">Estimated</span>
        </div>
        <div class="gm-gpu-name mono">${escapeHtml(gpuName)}${spotLabel ? ` · <span class="dim">${escapeHtml(spotLabel)}</span>` : ''}</div>
      </div>
      <button type="button" class="gm-close-x btn ghost xs" data-gm-close aria-label="Close GPU Memory Analysis">×</button>
    </div>
    <div class="gm-est-note">
      Estimated before solve — actual execution plan depends on free GPU VRAM at Solve start.
    </div>
    <div class="gm-body">
      <section class="gm-sec">
        <h3>GPU Basic Info</h3>
        <div class="gm-grid-3">
          <div class="gm-stat"><span>Physical Total VRAM</span><strong class="mono">${escapeHtml(formatMemBytes(gpu?.total_bytes ?? null))}</strong></div>
          <div class="gm-stat"><span>Live Free VRAM</span><strong class="mono">${escapeHtml(formatMemBytes(gpu?.free_bytes ?? null))}</strong></div>
          <div class="gm-stat"><span>Solver Available Budget</span><strong class="mono">${escapeHtml(formatMemBytes(gpu?.budget_bytes ?? null))}</strong></div>
        </div>
        <div class="gm-usage-row">
          <span>Estimated Budget Usage</span>
          <span class="mono gm-usage-val tone-${tone}">${escapeHtml(formatPct(usageNum))}</span>
        </div>
        <div class="gm-prog-track" role="progressbar" aria-valuenow="${usageValid ? Math.round(usageNum) : 0}" aria-valuemin="0" aria-valuemax="100">
          <div class="gm-prog-fill tone-${tone}" style="width:${barWidth.toFixed(1)}%"></div>
        </div>
        ${budgetDeltaHtml}
        ${overBudgetBannerHtml}
      </section>

      <section class="gm-sec">
        <h3>VRAM Estimates <span class="dim">(Device Allocation vs Safety Headroom)</span></h3>
        <div class="gm-kv"><span>Full Tree Estimate (Full Resident, device)</span><span class="mono">${escapeHtml(formatMemBytes(fullDevice))}</span></div>
        <div class="gm-kv"><span>Planned Allocation (device)</span><span class="mono">${escapeHtml(formatMemBytes(plannedDevice))}</span></div>
        <div class="gm-kv"><span>Safety Headroom (separate, counted once)</span><span class="mono">${escapeHtml(formatMemBytes(headroom))}</span></div>
        <div class="gm-kv gm-kv-total"><span>Planned Total (device + headroom)</span><span class="mono">${escapeHtml(formatMemBytes(plannedTotal))}</span></div>
        <div class="gm-kv"><span>Minimum VRAM Required (device)</span><span class="mono">${escapeHtml(formatMemBytes(minDevice))}</span></div>
        <div class="gm-kv"><span>VRAM Saved vs Full Resident</span><span class="mono${hasSavings ? ' gm-saved' : ''}">${escapeHtml(savedText)}</span></div>
      </section>

      <section class="gm-sec">
        <h3>Execution Plan</h3>
        <div class="gm-plan-row">
          <span>Selected Mode</span>
          <span class="gm-mode-badge tone-${tone}">${escapeHtml(modeLabel)}</span>
        </div>
        ${fallbackHtml}
        ${groupingHtml}
      </section>

      <section class="gm-sec">
        <h3>Memory Breakdown <span class="dim">(Estimated · ${escapeHtml(formatMemBytes(breakdown.totalBytes))})</span></h3>
        ${segBarHtml}
        <div class="gm-bd-list">${breakdownRowsHtml}</div>
      </section>

      <section class="gm-sec">
        <h3>System RAM &amp; Storage</h3>
        <div class="gm-kv"><span>Solver Arena RAM Estimate</span><span class="mono">${escapeHtml(formatMemBytes(sysRam?.solver_arena_bytes ?? null))}</span></div>
        <div class="gm-kv"><span>CPU Storage Mode</span><span class="mono">${escapeHtml(cpuStorageLabel)}</span></div>
        <div class="gm-kv"><span>GPU Storage Precision</span><span class="mono">${escapeHtml(gpuPrecision)}</span></div>
        <p class="gm-note">${escapeHtml(compressionNote)}</p>
      </section>
    </div>
    <div class="gm-foot">
      <button type="button" class="btn sm" data-gm-close>Close</button>
    </div>
  `;
}

/** Create controller for the top-center floating GPU Memory Analysis popup. */
export function createGpuMemoryModal(rootEl, { onClose } = {}) {
  let currentData = null;
  let currentOpts = {};
  let openState = false;

  function render() {
    if (!rootEl) return;
    rootEl.innerHTML = renderGpuMemoryModalHtml(currentData, currentOpts);
    rootEl.querySelectorAll('[data-gm-close]').forEach(btn => {
      btn.addEventListener('click', close);
    });
  }

  function open(data, opts = {}) {
    currentData = data ?? null;
    currentOpts = opts || {};
    openState = true;
    render();
    if (rootEl) {
      rootEl.classList.remove('hidden');
      rootEl.scrollTop = 0;
    }
  }

  function update(data, opts = {}) {
    currentData = data ?? null;
    currentOpts = opts || {};
    if (openState) {
      render();
    }
  }

  function close() {
    if (!openState) return;
    openState = false;
    if (rootEl) {
      rootEl.classList.add('hidden');
    }
    onClose?.();
  }

  const onKeyDown = (e) => {
    if (e.key === 'Escape' && openState) {
      e.stopPropagation();
      close();
    }
  };
  if (typeof document !== 'undefined' && document?.addEventListener) {
    document.addEventListener('keydown', onKeyDown);
  }

  return {
    open,
    update,
    close,
    isOpen: () => openState,
    getData: () => currentData,
    destroy: () => {
      if (typeof document !== 'undefined' && document?.removeEventListener) {
        document.removeEventListener('keydown', onKeyDown);
      }
    },
  };
}
