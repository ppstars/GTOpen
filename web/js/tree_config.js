// Postflop Setup tree config JSON export & import.
// Works at any time on the Setup form — no need to Build Tree or Solve first.

export const TREE_CONFIG_SCHEMA = 'gtopen-tree-config/1';

const DEFAULT_3P_SEATS = ['BB', 'CO', 'BTN'];

function cleanStreetSizes(arr, includeDonk) {
  const out = [];
  for (let i = 0; i < 3; i++) {
    const s = (Array.isArray(arr) && arr[i]) || {};
    if (includeDonk) {
      out.push({
        bet: String(s.bet ?? '').trim(),
        raise: String(s.raise ?? '').trim(),
        donk: String(s.donk ?? '').trim(),
      });
    } else {
      out.push({
        bet: String(s.bet ?? '').trim(),
        raise: String(s.raise ?? '').trim(),
      });
    }
  }
  return out;
}

/** Normalize all-in threshold to a 0..100 percentage number. */
export function normalizeAllinPct(val, fallback = 67) {
  if (val == null || val === '') return fallback;
  if (typeof val === 'object' && val.percent != null) {
    const n = Number(val.percent);
    return Number.isFinite(n) && n >= 0 && n <= 100 ? n : fallback;
  }
  const n = Number(val);
  if (!Number.isFinite(n) || n < 0) return fallback;
  if (n > 0 && n <= 1) return Math.round(n * 10000) / 100;
  return Math.min(100, n);
}

/** Normalize a board string or card array into a concatenated card string (may be empty). */
function normalizeBoard(board) {
  if (Array.isArray(board)) return board.join('').trim();
  if (typeof board === 'string') return board.replace(/\s+/g, '');
  return '';
}

/** Build a clean, portable JSON object from Setup form values (2p or 3p). */
export function exportTreeConfig(input) {
  const players = input?.players === 3 || Array.isArray(input?.ranges) ? 3 : 2;
  const board = normalizeBoard(input?.board);
  const starting_pot = Number(input?.starting_pot ?? 60);
  const rake_pct = Number(input?.rake_pct ?? 0);
  const rake_cap = Number(input?.rake_cap ?? 0);
  const allin_threshold = normalizeAllinPct(input?.allin_threshold, 67);
  const add_allin = Boolean(input?.add_allin);
  const icm = input?.icm || null;

  if (players === 3) {
    const seats = Array.isArray(input?.seats) && input.seats.length === 3
      ? input.seats.map((s, i) => String(s || DEFAULT_3P_SEATS[i]).trim() || DEFAULT_3P_SEATS[i])
      : [...DEFAULT_3P_SEATS];
    const ranges = Array.isArray(input?.ranges) && input.ranges.length === 3
      ? input.ranges.map(r => String(r ?? '').trim())
      : ['', '', ''];
    const stacks = Array.isArray(input?.stacks) && input.stacks.length === 3
      ? input.stacks.map(s => Number(s ?? 975))
      : [975, 975, 975];
    const max_raises = Number(input?.max_raises ?? 2);
    const out = {
      schema: TREE_CONFIG_SCHEMA,
      players: 3,
      board,
      seats,
      ranges,
      starting_pot,
      stacks,
      rake_pct,
      rake_cap,
      allin_threshold,
      add_allin,
      max_raises,
      sizes: cleanStreetSizes(input?.sizes, false),
    };
    if (icm) out.icm = icm;
    return out;
  }

  const positions = Array.isArray(input?.positions) && input.positions.length === 2
    ? input.positions.map(p => String(p ?? '').trim())
    : null;
  const hasPos = positions && positions.some(Boolean);
  const out = {
    schema: TREE_CONFIG_SCHEMA,
    players: 2,
    board,
    ...(hasPos ? { positions } : {}),
    range_oop: String(input?.range_oop ?? '').trim(),
    range_ip: String(input?.range_ip ?? '').trim(),
    starting_pot,
    effective_stack: Number(input?.effective_stack ?? 970),
    rake_pct,
    rake_cap,
    allin_threshold,
    add_allin,
    max_raises: Number(input?.max_raises ?? 10),
    oop: cleanStreetSizes(input?.oop, true),
    ip: cleanStreetSizes(input?.ip, true),
  };
  if (icm) out.icm = icm;
  if (Array.isArray(input?.lines) && input.lines.length > 0) {
    out.lines = JSON.parse(JSON.stringify(input.lines));
  }
  return out;
}

/** Parse and validate a tree config JSON string (or raw SpotRequest JSON) into
 *  the shape `applySpotToSetup` accepts. Throws a descriptive Error on invalid input. */
export function parseTreeConfig(jsonText) {
  let raw;
  try {
    raw = typeof jsonText === 'string' ? JSON.parse(jsonText) : jsonText;
  } catch (e) {
    throw new Error(`Invalid JSON: ${e.message}`);
  }
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) {
    throw new Error('Tree config must be a JSON object');
  }

  const players = raw.players === 3 || Array.isArray(raw.ranges) ? 3 : 2;
  if (raw.players != null && raw.players !== 2 && raw.players !== 3) {
    throw new Error(`Unsupported players count: ${raw.players} (expected 2 or 3)`);
  }

  const starting_pot = Number(raw.starting_pot);
  if (!Number.isFinite(starting_pot) || starting_pot <= 0) {
    throw new Error('starting_pot must be a positive number');
  }

  const board = normalizeBoard(raw.board);
  if (board && (board.length % 2 !== 0 || board.length > 10)) {
    throw new Error(`Invalid board "${board}" (expected 0, 3, 4, or 5 cards)`);
  }

  const rake_pct = raw.rake_pct == null ? 0 : Number(raw.rake_pct);
  const rake_cap = raw.rake_cap == null ? 0 : Number(raw.rake_cap);
  if (!Number.isFinite(rake_pct) || rake_pct < 0) throw new Error('rake_pct must be >= 0');
  if (!Number.isFinite(rake_cap) || rake_cap < 0) throw new Error('rake_cap must be >= 0');

  const allin_threshold = normalizeAllinPct(raw.allin_threshold, 67);
  const add_allin = Boolean(raw.add_allin);
  const icm = raw.icm || null;

  if (players === 3) {
    if (!Array.isArray(raw.ranges) || raw.ranges.length !== 3) {
      throw new Error('3-player config requires a 3-element "ranges" array');
    }
    if (!Array.isArray(raw.stacks) || raw.stacks.length !== 3 ||
        raw.stacks.some(s => !Number.isFinite(Number(s)) || Number(s) <= 0)) {
      throw new Error('3-player config requires 3 positive "stacks"');
    }
    const max_raises = raw.max_raises == null ? 2 : Number(raw.max_raises);
    return {
      players: 3,
      board,
      seats: Array.isArray(raw.seats) && raw.seats.length === 3
        ? raw.seats.map((s, i) => String(s || DEFAULT_3P_SEATS[i]).trim() || DEFAULT_3P_SEATS[i])
        : [...DEFAULT_3P_SEATS],
      ranges: raw.ranges.map(r => String(r ?? '')),
      starting_pot,
      stacks: raw.stacks.map(Number),
      rake_pct,
      rake_cap,
      allin_threshold,
      add_allin,
      max_raises: Number.isFinite(max_raises) ? max_raises : 2,
      sizes: cleanStreetSizes(raw.sizes, false),
      ...(icm ? { icm } : {}),
    };
  }

  const effective_stack = Number(raw.effective_stack);
  if (!Number.isFinite(effective_stack) || effective_stack <= 0) {
    throw new Error('effective_stack must be a positive number');
  }
  const max_raises = raw.max_raises == null ? 10 : Number(raw.max_raises);
  const positions = Array.isArray(raw.positions) && raw.positions.length === 2
    ? raw.positions.map(p => String(p ?? '').trim())
    : null;
  const hasPos = positions && positions.some(Boolean);

  return {
    players: 2,
    board,
    ...(hasPos ? { positions } : {}),
    range_oop: String(raw.range_oop ?? ''),
    range_ip: String(raw.range_ip ?? ''),
    starting_pot,
    effective_stack,
    rake_pct,
    rake_cap,
    allin_threshold,
    add_allin,
    max_raises: Number.isFinite(max_raises) ? max_raises : 10,
    oop: cleanStreetSizes(raw.oop, true),
    ip: cleanStreetSizes(raw.ip, true),
    ...(icm ? { icm } : {}),
    ...(Array.isArray(raw.lines) && raw.lines.length > 0
      ? { lines: JSON.parse(JSON.stringify(raw.lines)) }
      : {}),
  };
}

/** Suggest a clean .json filename for an exported tree config. */
export function defaultTreeConfigFilename(cfg) {
  const parts = ['gtopen'];
  if (cfg?.players === 3) {
    parts.push('3p');
  } else if (Array.isArray(cfg?.positions) && cfg.positions.some(Boolean)) {
    const p0 = (cfg.positions[0] || 'OOP').replace(/[^A-Za-z0-9_-]/g, '');
    const p1 = (cfg.positions[1] || 'IP').replace(/[^A-Za-z0-9_-]/g, '');
    parts.push(`${p0}-vs-${p1}`);
  }
  const board = normalizeBoard(cfg?.board);
  if (board) parts.push(board.replace(/[^A-Za-z0-9]/g, ''));
  if (parts.length === 1) parts.push('tree-config');
  return `${parts.join('-')}.json`;
}
