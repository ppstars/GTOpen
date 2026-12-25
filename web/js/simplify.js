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

/** Format a list of percentage numbers cleanly, e.g. [50, 75] -> "50 / 75". */
export function formatSizeList(list) {
  if (!Array.isArray(list) || list.length === 0) return 'none';
  return list.map(v => {
    const n = Number(v);
    if (!Number.isFinite(n)) return String(v);
    return Math.abs(n - Math.round(n)) < 1e-6 ? String(Math.round(n)) : String(Number(n.toFixed(2)));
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
    case 'building': return 'Building full tree';
    case 'full': return 'Full-tree screening';
    case 'scoring': return 'Scoring candidate menus (RBR)';
    case 'comparing': return 'Comparing shortlisted menus';
    case 'refining': return 'Solving winning menu';
    case 'done': return 'Done';
    case 'stopped': return 'Stopped';
    case 'error': return 'Error';
    default: return 'Idle';
  }
}

/** Build the plain-English completion summary text for a finished simplification run. */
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
  const acc = Number.isFinite(status.final_exploit_pct)
    ? `${status.final_exploit_pct.toFixed(2)}% pot`
    : '—';
  const eng = status.engine ? status.engine.toUpperCase() : '—';
  return {
    title: `${sel.position} simplified · ${sel.display}`,
    rows,
    meta: `Accuracy ${acc} · Engine ${eng} · Total ${formatSecs(status.elapsed_secs)}`,
    note: 'Opponent bet sizes, all raises, and legal all-ins were kept unchanged.',
  };
}
