import { flopSubsets } from './flop_subsets.js';
export const subsetSizes = Object.keys(flopSubsets);

// Batch Solve Queue helpers: flop list parsing, save modes, ETA formatting, and request building.

export const SAVE_MODES = [
  { value: 'small_cfr', label: 'Small .cfr (Pio, no river)', ext: '.cfr' },
  { value: 'full_cfr', label: 'Full .cfr (Pio)', ext: '.cfr' },
  { value: 'small_gto', label: 'Small .gto (compact, no river)', ext: '.gto' },
  { value: 'full_gto', label: 'Full .gto (compact + zstd)', ext: '.gto' },
  { value: 'compact_gto', label: 'Compact Full .gto (max compression, all streets)', ext: '.gto' },
];

const VALID_RANKS = new Set('23456789TJQKA');
const VALID_SUITS = new Set('shdc');

/** Parse and normalize a single 3-card flop token (e.g. "AsKd7c" or "askd7c:1.0").
 *  Returns normalized 6-char flop string ("AsKd7c") or null if invalid. */
export function normalizeFlopToken(raw) {
  if (typeof raw !== 'string') return null;
  let token = raw.trim();
  if (!token) return null;
  // Strip Pio weight suffix like "AsKd7c:1.0" or "AsKd7c:0.75"
  const colonIdx = token.indexOf(':');
  if (colonIdx !== -1) token = token.slice(0, colonIdx).trim();
  // Strip optional spaces/hyphens inside a single flop like "As Kd 7c" if passed directly
  token = token.replace(/[\s-]+/g, '');
  if (token.length !== 6) return null;
  const seen = new Set();
  let out = '';
  for (let i = 0; i < 6; i += 2) {
    const r = token[i].toUpperCase();
    const s = token[i + 1].toLowerCase();
    if (!VALID_RANKS.has(r) || !VALID_SUITS.has(s)) return null;
    const card = r + s;
    if (seen.has(card)) return null;
    seen.add(card);
    out += card;
  }
  return out;
}

/** Parse a pasted flop list (newline, comma, semicolon, or space separated).
 *  Preserves Pio weights like "AsKd7c:1.0" or trailing numeric weights ("Tc9c8d 1.5").
 *  Returns { flops: string[], weights: number[], invalid: string[], duplicates: number }. */
export function parseFlopList(text) {
  if (!text || typeof text !== 'string') {
    return { flops: [], weights: [], invalid: [], duplicates: 0 };
  }
  const flops = [];
  const weights = [];
  const invalid = [];
  const seen = new Set();
  let duplicates = 0;

  // Split by newlines, commas, semicolons, or whitespace
  const rawTokens = text
    .split(/[\r\n,;\t ]+/)
    .map(t => t.trim())
    .filter(Boolean);

  for (let i = 0; i < rawTokens.length; i++) {
    const tok = rawTokens[i];
    // Bare numeric weight that follows a flop (e.g. "Tc9c8d 1.5")
    if (/^\d+(?:\.\d+)?$/.test(tok)) {
      if (weights.length > 0) {
        const w = Number(tok);
        if (Number.isFinite(w) && w >= 0) weights[weights.length - 1] = w;
      }
      continue;
    }
    // Handle 3 separate space-separated cards like "As Kd 7c"
    if (tok.length === 2 && i + 2 < rawTokens.length &&
        rawTokens[i + 1].length === 2 && rawTokens[i + 2].length === 2) {
      const combined = normalizeFlopToken(tok + rawTokens[i + 1] + rawTokens[i + 2]);
      if (combined) {
        if (seen.has(combined)) duplicates++;
        else { seen.add(combined); flops.push(combined); weights.push(1); }
        i += 2;
        continue;
      }
    }
    const colonIdx = tok.indexOf(':');
    let weight = 1;
    if (colonIdx !== -1) {
      const wStr = tok.slice(colonIdx + 1).trim();
      if (wStr !== '') {
        const w = Number(wStr);
        if (Number.isFinite(w) && w >= 0) weight = w;
      }
    }
    const norm = normalizeFlopToken(tok);
    if (!norm) {
      invalid.push(tok);
    } else if (seen.has(norm)) {
      duplicates++;
    } else {
      seen.add(norm);
      flops.push(norm);
      weights.push(weight);
    }
  }
  return { flops, weights, invalid, duplicates };
}

/** Format byte count cleanly for UI display. */
export function formatBytes(bytes) {
  const b = Number(bytes);
  if (!Number.isFinite(b) || b <= 0) return '0 B';
  if (b < 1024) return `${Math.round(b)} B`;
  if (b < 1024 * 1024) return `${(b / 1024).toFixed(1)} KB`;
  if (b < 1024 * 1024 * 1024) return `${(b / (1024 * 1024)).toFixed(1)} MB`;
  return `${(b / (1024 * 1024 * 1024)).toFixed(2)} GB`;
}

/** Format duration in seconds as "12s", "4m 15s", or "1h 12m". */
export function formatDuration(secs) {
  const s = Math.max(0, Math.round(Number(secs) || 0));
  if (s < 60) return `${s}s`;
  const m = Math.floor(s / 60);
  const rem = s % 60;
  if (m < 60) return rem ? `${m}m ${rem}s` : `${m}m`;
  const h = Math.floor(m / 60);
  const remM = m % 60;
  return remM ? `${h}h ${remM}m` : `${h}h`;
}

/** Estimate remaining time string from elapsed seconds, completed count, and total count. */
export function formatEta(elapsedSecs, done, total) {
  if (!done || !total || done >= total || elapsedSecs <= 0) return '—';
  const rate = elapsedSecs / done;
  const remaining = rate * (total - done);
  return `~${formatDuration(remaining)} left`;
}

/** Sanitize a batch name into a safe default output directory under saves/. */
export function defaultOutputDir(batchName) {
  const clean = String(batchName || '')
    .replace(/[^\p{L}\p{N} ._-]/gu, '')
    .trim();
  return clean ? `saves/${clean}` : 'saves/batch';
}

/** Validate and build the POST /api/batch/start payload. */
export function buildBatchRequest({
  name,
  subset,
  flopsText,
  outputDir,
  saveMode = 'compact_gto',
  targetExploit = 0.3,
  maxSeconds = 3000,
  skipExisting = true,
  spot,
  simplify = null,
}) {
  if (!spot || typeof spot !== 'object') {
    throw new Error('Configure the Postflop Setup form first');
  }
  if (Array.isArray(spot.ranges)) {
    throw new Error('Batch Solve supports 2-player (heads-up) spots only');
  }
  const validModes = new Set(SAVE_MODES.map(m => m.value));
  if (!validModes.has(saveMode)) {
    throw new Error(`Invalid save mode: ${saveMode}`);
  }
  const target = Number(targetExploit);
  const maxSec = Number(maxSeconds);
  if (!Number.isFinite(target) || target <= 0) {
    throw new Error('target_exploit_pct must be > 0');
  }
  if (!Number.isFinite(maxSec) || maxSec < 1) {
    throw new Error('max_seconds must be >= 1');
  }

  let flops = null;
  let subsetSize = null;
  if (String(subset).startsWith('pio-')) {
    const size = subset.slice(4);
    if (!subsetSizes.includes(size)) throw new Error(`Unsupported flop subset: ${subset}`);
    flops = [...flopSubsets[size]];
  } else if (subset && subset !== 'custom') {
    // Older saved tasks use the server's canonical subsets, not Pio weights.
    subsetSize = Number(subset);
    if (![47, 95, 184].includes(subsetSize)) {
      throw new Error(`Unsupported flop subset: ${subset}`);
    }
  } else {
    const parsed = parseFlopList(flopsText);
    if (parsed.invalid.length > 0) {
      throw new Error(`Invalid flop(s): ${parsed.invalid.slice(0, 5).join(', ')}`);
    }
    if (parsed.flops.length === 0) {
      throw new Error('Paste at least one flop or pick a PioSolver subset');
    }
    flops = parsed.flops.map((f, i) => `${f}:${parsed.weights[i]}`);
  }

  const trimmedDir = String(outputDir || '').trim();
  const outDir = trimmedDir || defaultOutputDir(name);

  return {
    name: String(name || 'batch').trim() || 'batch',
    spot,
    ...(flops ? { flops } : {}),
    ...(subsetSize ? { subset: subsetSize } : {}),
    output_dir: outDir,
    save_mode: saveMode,
    target_exploit_pct: target,
    max_seconds: maxSec,
    skip_existing: Boolean(skipExisting),
    ...(simplify ? { simplify } : {}),
  };
}
