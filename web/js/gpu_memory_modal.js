// Postflop 2-player GPU Memory Analysis floating popup.
// Pure formatting / view-model helpers are exported for Node unit tests.

const MODE_LABELS = {
  full_resident: '全量常驻 (Full Resident)',
  terminal_scratch: '终端暂存 (Terminal Scratch)',
  turn_grouping: '转牌分组 (Turn Grouping)',
  river_grouping: '河牌分组 (River Grouping)',
  cpu_fallback: '回退 CPU (CPU Fallback)',
  unavailable: '不可用 / 仅 CPU',
};

const BREAKDOWN_SPEC = [
  { key: 'regret_strategy', field: 'regret_strategy_bytes', label: '遗憾值 + 策略区 (Regret + Strategy)', color: '#3d86c6' },
  { key: 'reach', field: 'reach_bytes', label: '到达概率缓冲 (Reach)', color: '#2fc26e' },
  { key: 'cfv', field: 'cfv_bytes', label: '反事实价值缓冲 (CFV)', color: '#d49a3a' },
  { key: 'tables', field: 'tables_bytes', label: '只读查找表 (Tables)', color: '#9b6fd4' },
  { key: 'read_buffers', field: 'read_buffers_bytes', label: '读取缓冲 (Read Buffers)', color: '#45b8b8', omitIfZero: true },
  { key: 'safety_headroom', field: 'safety_headroom_bytes', label: '安全预留 (Safety Headroom)', color: '#6b7280', isHeadroom: true },
];

const DEFAULT_COMPRESSION_NOTE =
  'CPU 存储模式（16 位压缩 vs FP32）仅降低主机内存占用，GPU 求解始终使用 FP32。' +
  'GPU 转牌/河牌分组仅降低设备暂存显存，不影响 CFR 计算精度。' +
  '存档文件使用独立的磁盘压缩。';

const DEFAULT_OVER_BUDGET_WARNING =
  '预估显存超出可用预算，实际 GPU 分配可能失败。';

const ENGLISH_OVER_BUDGET_WARNING =
  'Estimated memory exceeds the available budget. Actual GPU allocation may fail.';

const LEGACY_FULL_RESIDENT_WARNING =
  'Estimated memory exceeds the available budget (legacy Full Resident admission omits read-only tables). Actual GPU allocation may fail.';

function localizeCpuStorageLabel(label, mode) {
  if (label === 'Compressed 16-bit' || mode === 'compressed_i16') return '16 位压缩 (i16)';
  if (label === 'FP32' || mode === 'f32') return 'FP32 (32 位浮点)';
  return label || mode || 'N/A';
}

function localizeCompressionNote(note) {
  if (!note) return DEFAULT_COMPRESSION_NOTE;
  if (
    note.startsWith('CPU storage (Compressed 16-bit vs FP32)') ||
    note.startsWith('CPU storage reduces host RAM only') ||
    note.startsWith('CPU compression is separate')
  ) {
    return DEFAULT_COMPRESSION_NOTE;
  }
  return note;
}

function localizeFallbackReason(reason) {
  if (!reason) return '';
  switch (reason) {
    case 'GPU unavailable (CPU-only build or no CUDA device)':
      return 'GPU 不可用（当前为纯 CPU 构建或未检测到 CUDA 设备）';
    case 'GPU unavailable (CPU-only build or no CUDA device); PCFR+ runs on CPU':
      return 'GPU 不可用（纯 CPU 构建或无 CUDA 设备）；PCFR+ 仅在 CPU 运行';
    case 'GPU disabled (SOLVER_GPU=0)':
      return '已禁用 GPU（SOLVER_GPU=0）';
    case 'GPU solver supports DCFR and CFR+ only (PCFR+ runs on CPU)':
      return 'GPU 求解器仅支持 DCFR 和 CFR+（PCFR+ 仅在 CPU 运行）';
    case 'No CUDA GPU available in this build.':
      return '当前构建不包含可用 CUDA GPU。';
    case 'Minimum GPU memory exceeds available VRAM budget.':
      return '最低所需 GPU 显存超出当前可用显存预算。';
    default:
      return reason;
  }
}

function localizeBudgetWarning(warning) {
  if (!warning || warning === DEFAULT_OVER_BUDGET_WARNING || warning === ENGLISH_OVER_BUDGET_WARNING) {
    return '';
  }
  if (warning === LEGACY_FULL_RESIDENT_WARNING) {
    return '（传统全量常驻准入估算未计入只读查找表，实际 GPU 分配可能失败。）';
  }
  return warning;
}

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
  if (data?.mode && MODE_LABELS[data.mode]) return MODE_LABELS[data.mode];
  if (data?.mode_label) return String(data.mode_label);
  return MODE_LABELS.unavailable;
}

/** Whether the GPU Memory Analysis popup should auto-open after a tree build.
 *  Disabled: the popup opens only when the user clicks the Details button. */
export function shouldAutoOpenGpuModal() {
  return false;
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
  const streetLabel = streetRaw === 'river' ? '河牌 (River)' : streetRaw === 'turn' ? '转牌 (Turn)' : (grouping.street || '街道');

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
  const gpuName = gpu?.name ? gpu.name : 'GPU 不可用（仅 CPU 运行）';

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
             <span>超出预算</span>
             <span class="mono">+${escapeHtml(formatMemBytes(overBytes))}${overPct != null ? ` (+${escapeHtml(formatPct(overPct))})` : ''}</span>
           </div>`
        : `<div class="gm-kv gm-budget-delta">
             <span>剩余预算</span>
             <span class="mono">${escapeHtml(formatMemBytes(remainingBytes))}</span>
           </div>`)
    : '';

  const localizedWarning = localizeBudgetWarning(safe?.budget_warning);
  const extraWarningDetail = localizedWarning
    ? `<div class="gm-over-detail">${escapeHtml(localizedWarning)}</div>`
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
  const cpuStorageLabel = localizeCpuStorageLabel(sysRam?.cpu_storage_label, sysRam?.cpu_storage_mode);
  const gpuPrecision = sysRam?.gpu_storage_precision || 'FP32';
  const compressionNote = localizeCompressionNote(sysRam?.compression_note);

  const fallbackText = localizeFallbackReason(safe?.fallback_reason);
  const fallbackHtml = fallbackText
    ? `<div class="gm-fallback-note tone-${tone}">${escapeHtml(fallbackText)}</div>`
    : '';

  let groupingHtml = '';
  if (grouping) {
    const groupRows = grouping.groups.map(g => `
      <div class="gm-group-item">
        <span class="gm-group-idx mono">第 ${g.index} 组 (${g.count})</span>
        <div class="gm-group-cards mono">${g.cards.map(renderCardChip).join('')}</div>
      </div>
    `).join('');

    const beforeAfter = grouping.beforeDeviceBytes != null && grouping.afterDeviceBytes != null
      ? `<div class="gm-kv">
           <span>分组前后显存对比</span>
           <span class="mono">${escapeHtml(formatMemBytes(grouping.beforeDeviceBytes))} → ${escapeHtml(formatMemBytes(grouping.afterDeviceBytes))}${grouping.savedBytes > 0 ? ` <em class="gm-saved">(-${escapeHtml(formatMemBytes(grouping.savedBytes))}, -${escapeHtml(formatPct(grouping.savedPct))})</em>` : ''}</span>
         </div>`
      : '';

    groupingHtml = `
      <div class="gm-grouping-box">
        <div class="gm-kv"><span>分组街道</span><span class="mono">${escapeHtml(grouping.streetLabel)}（${grouping.totalCards} 张牌）</span></div>
        <div class="gm-kv"><span>总分组数</span><span class="mono">${grouping.totalGroups}</span></div>
        <div class="gm-kv"><span>每组牌数</span><span class="mono">${escapeHtml(grouping.cardsPerGroupText)}</span></div>
        ${beforeAfter}
        ${groupRows ? `
          <details class="gm-group-details">
            <summary>查看每组具体牌面（共 ${grouping.totalGroups} 组）</summary>
            <div class="gm-group-list">${groupRows}</div>
          </details>
        ` : ''}
      </div>
    `;
  }

  const segBarHtml = breakdown.items.length
    ? `<div class="gm-seg-bar" role="img" aria-label="显存占用构成">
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
    : '<div class="dim mono">明细暂不可用</div>';

  return `
    <div class="gm-head tone-${tone}">
      <div class="gm-head-left">
        <div class="gm-title-row">
          <h2 id="gpu-mem-title">GPU 显存分析</h2>
          <span class="gm-est-pill">预估</span>
        </div>
        <div class="gm-gpu-name mono">${escapeHtml(gpuName)}${spotLabel ? ` · <span class="dim">${escapeHtml(spotLabel)}</span>` : ''}</div>
      </div>
      <button type="button" class="gm-close-x btn ghost xs" data-gm-close aria-label="关闭 GPU 显存分析">×</button>
    </div>
    <div class="gm-est-note">
      求解前预估值 — 实际执行方案取决于点击求解时的可用 GPU 显存。
    </div>
    <div class="gm-body">
      <section class="gm-sec">
        <h3>GPU 基本信息</h3>
        <div class="gm-grid-3">
          <div class="gm-stat"><span>物理总显存</span><strong class="mono">${escapeHtml(formatMemBytes(gpu?.total_bytes ?? null))}</strong></div>
          <div class="gm-stat"><span>当前可用显存</span><strong class="mono">${escapeHtml(formatMemBytes(gpu?.free_bytes ?? null))}</strong></div>
          <div class="gm-stat"><span>求解器可用预算</span><strong class="mono">${escapeHtml(formatMemBytes(gpu?.budget_bytes ?? null))}</strong></div>
        </div>
        <div class="gm-usage-row">
          <span>预计预算占用</span>
          <span class="mono gm-usage-val tone-${tone}">${escapeHtml(formatPct(usageNum))}</span>
        </div>
        <div class="gm-prog-track" role="progressbar" aria-valuenow="${usageValid ? Math.round(usageNum) : 0}" aria-valuemin="0" aria-valuemax="100">
          <div class="gm-prog-fill tone-${tone}" style="width:${barWidth.toFixed(1)}%"></div>
        </div>
        ${budgetDeltaHtml}
        ${overBudgetBannerHtml}
      </section>

      <section class="gm-sec">
        <h3>显存预估 <span class="dim">（设备分配 vs 安全预留）</span></h3>
        <div class="gm-kv"><span>完整树预估（全量常驻，设备显存）</span><span class="mono">${escapeHtml(formatMemBytes(fullDevice))}</span></div>
        <div class="gm-kv"><span>计划分配（设备显存）</span><span class="mono">${escapeHtml(formatMemBytes(plannedDevice))}</span></div>
        <div class="gm-kv"><span>安全预留（单独计入一次）</span><span class="mono">${escapeHtml(formatMemBytes(headroom))}</span></div>
        <div class="gm-kv gm-kv-total"><span>计划总计（设备显存 + 安全预留）</span><span class="mono">${escapeHtml(formatMemBytes(plannedTotal))}</span></div>
        <div class="gm-kv"><span>最低所需显存（设备显存）</span><span class="mono">${escapeHtml(formatMemBytes(minDevice))}</span></div>
        <div class="gm-kv"><span>相比全量常驻节省显存</span><span class="mono${hasSavings ? ' gm-saved' : ''}">${escapeHtml(savedText)}</span></div>
      </section>

      <section class="gm-sec">
        <h3>执行方案</h3>
        <div class="gm-plan-row">
          <span>所选模式</span>
          <span class="gm-mode-badge tone-${tone}">${escapeHtml(modeLabel)}</span>
        </div>
        ${fallbackHtml}
        ${groupingHtml}
      </section>

      <section class="gm-sec">
        <h3>显存明细 <span class="dim">（预估 · ${escapeHtml(formatMemBytes(breakdown.totalBytes))}）</span></h3>
        ${segBarHtml}
        <div class="gm-bd-list">${breakdownRowsHtml}</div>
      </section>

      <section class="gm-sec">
        <h3>系统内存与存储</h3>
        <div class="gm-kv"><span>求解器内存区预估</span><span class="mono">${escapeHtml(formatMemBytes(sysRam?.solver_arena_bytes ?? null))}</span></div>
        <div class="gm-kv"><span>CPU 存储模式</span><span class="mono">${escapeHtml(cpuStorageLabel)}</span></div>
        <div class="gm-kv"><span>GPU 存储精度</span><span class="mono">${escapeHtml(gpuPrecision)}</span></div>
        <p class="gm-note">${escapeHtml(compressionNote)}</p>
      </section>
    </div>
    <div class="gm-foot">
      <button type="button" class="btn sm" data-gm-close>关闭</button>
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
