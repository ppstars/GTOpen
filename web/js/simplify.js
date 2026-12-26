// Single-sided automatic bet sizing simplification helpers (pure ES module).

export const DEFAULT_KEEP = [1, 1, 2];

/** Parse non-allin positive percentage bet sizes from a sizing text field (e.g. "33 75, a").
 *  Deduplicates within 1e-9 and returns sorted ascending numeric values. */
export function parseNonAllinBetPcts(text) {
  if (!text || typeof text !== 'string') return [];
  const vals = [];
  for (const raw of text.split(/[\s,;]+/)) {
    const tok = raw.trim().toLowerCase();
    if (!tok) continue;
    if (tok === 'a' || tok === 'allin' || tok === 'all-in') continue;
    if (tok.endsWith('x')) continue;
    const n = Number(tok);
    if (Number.isFinite(n) && n > 0) vals.push(n);
  }
  vals.sort((a, b) => a - b);
  const out = [];
  for (const v of vals) {
    if (out.length === 0 || Math.abs(v - out[out.length - 1]) >= 1e-9) out.push(v);
  }
  return out;
}

/** Binomial coefficient C(n, k) for small non-negative integers. */
export function nChooseK(n, k) {
  if (k < 0 || k > n) return 0;
  if (k === 0 || k === n) return 1;
  const r = Math.min(k, n - k);
  let num = 1;
  let den = 1;
  for (let i = 1; i <= r; i++) {
    num *= (n - r + i);
    den *= i;
  }
  return Math.round(num / den);
}

/** Infer starting street (0 = flop, 1 = turn, 2 = river) from board string. */
export function rootStreetFromBoard(board) {
  const clean = String(board || '').replace(/\s+/g, '');
  const cards = Math.floor(clean.length / 2);
  if (cards >= 5) return 2;
  if (cards === 4) return 1;
  return 0;
}

/** Normalize keep counts against available non-allin sizes for each street.
 *  Returns `{ available, effectiveKeep, counts, total, activeStreets }`. */
export function computeMenuStats(targetStreets, requestedKeep, rootStreet = 0) {
  const rs = Math.max(0, Math.min(2, Number(rootStreet) || 0));
  const available = [0, 1, 2].map(s => {
    const entry = Array.isArray(targetStreets) ? targetStreets[s] : null;
    return parseNonAllinBetPcts(entry?.bet ?? '').length;
  });
  const effectiveKeep = [0, 0, 0];
  const counts = [1, 1, 1];
  const activeStreets = [false, false, false];
  let total = 1;
  for (let s = rs; s < 3; s++) {
    const n = available[s];
    const req = Number.isInteger(requestedKeep?.[s]) ? requestedKeep[s] : DEFAULT_KEEP[s];
    if (n === 0) {
      effectiveKeep[s] = 0;
      counts[s] = 1;
      activeStreets[s] = false;
    } else {
      const k = Math.max(1, Math.min(req, n));
      effectiveKeep[s] = k;
      counts[s] = nChooseK(n, k);
      activeStreets[s] = true;
    }
    total *= counts[s];
  }
  return { available, effectiveKeep, counts, total, activeStreets };
}

/** Normalize a stored/optional simplify object; missing or invalid values mean Off (`null`). */
export function normalizeSimplifyConfig(raw) {
  if (!raw || typeof raw !== 'object') return null;
  const target = raw.target === 'oop' || raw.target === 'ip' ? raw.target : null;
  if (!target) return null;
  const keep = [0, 1, 2].map(i => {
    const v = Number(raw.keep?.[i]);
    return Number.isInteger(v) && v >= 0 ? v : DEFAULT_KEEP[i];
  });
  return {
    target,
    keep,
    allow_temp_add_allin: Boolean(raw.allow_temp_add_allin),
    allow_temp_no_donk: Boolean(raw.allow_temp_no_donk),
  };
}

/** Validate a Bet sizing text field (positive finite pot percentages only; `a` / `all-in` allowed).
 *  Returns an array of descriptive error strings for unsupported tokens (e.g. `2.5x` in Bet). */
export function validateBetSizesText(text, label = 'Bet') {
  if (!text || typeof text !== 'string') return [];
  const errs = [];
  for (const raw of text.split(/[\s,;]+/)) {
    const tok = raw.trim();
    if (!tok) continue;
    const low = tok.toLowerCase();
    if (low === 'a' || low === 'allin' || low === 'all-in') continue;
    if (low.endsWith('x')) {
      errs.push(`${label}: unsupported multiple token "${tok}" (use positive pot percentages)`);
      continue;
    }
    const n = Number(tok);
    if (!Number.isFinite(n) || n <= 0) {
      errs.push(`${label}: invalid bet size "${tok}" (must be a positive finite number)`);
    }
  }
  return errs;
}

/** Format a list of percentage numbers preserving full numeric precision (no rounding collision). */
export function formatSizeList(list) {
  if (!Array.isArray(list) || list.length === 0) return 'none';
  return list.map(v => {
    const n = Number(v);
    if (!Number.isFinite(n)) return String(v);
    return Math.abs(n - Math.round(n)) < 1e-12 ? String(Math.round(n)) : String(n);
  }).join(' / ');
}

/** Format seconds concisely for UI timing breakdown. */
export function formatSecs(s) {
  const n = Number(s);
  if (!Number.isFinite(n) || n < 0) return '—';
  if (n < 60) return `${n.toFixed(n < 10 ? 1 : 0)}s`;
  const m = Math.floor(n / 60);
  const rem = Math.round(n - m * 60);
  return rem ? `${m}m ${rem}s` : `${m}m`;
}

/** Human-readable stage label for progress UI. */
export function stageLabel(stage) {
  switch (stage) {
    case 'building': return '正在构建完整博弈树';
    case 'full': return '完整树粗算筛选';
    case 'scoring': return '正在评估候选菜单 (RBR)';
    case 'comparing': return '正在对比入围菜单';
    case 'refining': return '正在精算胜出菜单';
    case 'done': return '已完成';
    case 'stopped': return '已停止';
    case 'error': return '运行出错';
    default: return '空闲';
  }
}

/** Translate backend `gpu_note` messages to Chinese, preserving unknown strings verbatim. */
export function formatGpuNoteZh(note) {
  if (!note || typeof note !== 'string') return '';
  const trimmed = note.trim();
  if (!trimmed) return '';
  let m = /^(\d+)\s+groups$/i.exec(trimmed);
  if (m) return `GPU 分组流式运行（${m[1]} 组）`;
  if (/^full resident$/i.test(trimmed)) return 'GPU 全量常驻显存';
  if (/^terminal scratch$/i.test(trimmed)) return 'GPU 终端缓存优化模式';
  if (/^GPU disabled \(SOLVER_GPU=0\)$/i.test(trimmed)) return 'GPU 已禁用（SOLVER_GPU=0），使用 CPU 求解';
  if (/^GPU feature not compiled$/i.test(trimmed)) return '当前版本未编译 GPU 支持，使用 CPU 求解';
  m = /^CPU fallback \((.+)\)$/i.exec(trimmed);
  if (m) return `已回退至 CPU 求解（${m[1]}）`;
  m = /^GPU failed, fell back to CPU:\s*(.+)$/i.exec(trimmed);
  if (m) return `GPU 运行失败，已回退至 CPU（${m[1]}）`;
  m = /^GPU sync error:\s*(.+)$/i.exec(trimmed);
  if (m) return `GPU 数据同步出错：${m[1]}`;
  return trimmed;
}

/** Build the completion summary object for a finished simplification run.
 *  Safely handles replies from older servers where newer EV/bound fields are absent. */
export function formatSimplifySummary(status) {
  const sel = status?.selected;
  if (!sel) return null;
  const names = ['Flop', 'Turn', 'River'];
  const rows = [];
  for (let s = 0; s < 3; s++) {
    const orig = sel.original_sizes?.[s] || [];
    const pick = sel.selected_sizes?.[s] || [];
    if (orig.length === 0 && pick.length === 0) continue;
    rows.push(`${names[s]}: ${formatSizeList(orig)} → ${formatSizeList(pick)}${sel.allin_kept ? ' + All-in' : ''}`);
  }
  const pot = Number(status.starting_pot);
  const hasPot = Number.isFinite(pot) && pot > 0;
  const isRaked = Boolean(status.is_raked) || (Number(status.rake_pct) > 0);
  const rakePct = Number(status.rake_pct);
  const rakeCap = Number(status.rake_cap);
  const rakeLabel = Number.isFinite(rakePct) && rakePct > 0
    ? (Number.isFinite(rakeCap) && rakeCap > 0 ? `${rakePct}%（封顶 ${rakeCap}）` : `${rakePct}%（无封顶）`)
    : (Number.isFinite(rakeCap) && rakeCap > 0 ? `0%（封顶 ${rakeCap} 未生效）` : '0%');
  rows.push(`抽水: ${rakeLabel}`);

  const fmtPct = ev => (hasPot && Number.isFinite(ev) ? ` (${(ev / pot * 100).toFixed(3)}% pot)` : '');
  const shortlisted = Array.isArray(status.shortlisted) ? status.shortlisted : [];
  if (shortlisted.length > 1) {
    rows.push('入围候选对比：');
    for (const c of shortlisted) {
      const evStr = Number.isFinite(c.compare_ev) ? `${c.compare_ev.toFixed(4)} ch${fmtPct(c.compare_ev)}` : '—';
      const exStr = Number.isFinite(c.compare_exploit_pct) ? ` @ ${c.compare_exploit_pct.toFixed(2)}%` : '';
      rows.push(`  • ${c.display}: ${evStr}${exStr}`);
    }
  }
  if (Number.isFinite(status.full_ev) && Number.isFinite(status.final_ev)) {
    const diff = status.full_ev - status.final_ev;
    const fAcc = Number.isFinite(status.full_exploit_pct) ? `${status.full_exploit_pct.toFixed(2)}%` : '—';
    rows.push(`完整树 − 简化树（估算）：${diff.toFixed(4)} ch${fmtPct(diff)}（完整树 @ ${fAcc}）`);
  } else {
    rows.push('完整树 − 简化树：未评估');
  }
  const acc = Number.isFinite(status.final_exploit_pct)
    ? `${status.final_exploit_pct.toFixed(2)}% pot`
    : '—';
  const eng = status.engine ? status.engine.toUpperCase() : '—';
  let extraNote = '';
  if (isRaked) {
    extraNote = ' 按抽水后净 EV 估算；带抽水场景不提供严格常和区间。';
  } else if (status.compare_indistinguishable === true) {
    extraNote = ' 提示：当前对比精度下前两名差距在误差区间内（区间重叠）。';
  }
  return {
    title: `推荐尺度菜单 · ${sel.position} · ${sel.display}`,
    rows,
    meta: `最终精度 ${acc} · 引擎 ${eng} · 总耗时 ${formatSecs(status.elapsed_secs)}`,
    note: `对手下注尺度、所有加注及合法全下均保持不变。${extraNote}`,
    isRaked,
    indistinguishable: isRaked ? null : (status.compare_indistinguishable ?? null),
  };
}
