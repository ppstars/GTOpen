// Parse Pio's exported #Key#Value lines. No changes to the active solver session.
export function readPioConfig(source) {
  const fields = new Map();
  const clean = source.trim().replace(/^"([\s\S]*)"$/, '$1')
    .replace(/\\r\\n|\\n/g, '\n').replace(/\\(?=#|\r?\n|$)/g, '');
  for (const row of clean.split(/\r?\n/)) {
    if (!row.trim()) continue;
    const m = row.trim().match(/^#([^#]+)#(.*)$/);
    if (!m) throw Error('格式应为 #字段#值，请检查 ' + row.slice(0, 35));
    const key = m[1].trim();
    if (fields.has(key)) throw Error('重复字段 ' + key);
    fields.set(key, m[2].trim());
  }
  function get(key, fallback) {
    const value = fields.get(key) ?? fallback;
    fields.delete(key);
    if (value == null) throw Error('缺少 ' + key);
    return value;
  }
  function num(key, fallback) {
    const value = get(key, fallback);
    if (!/^(?:\d+\.?\d*|\.\d+)$/.test(value) || !Number.isFinite(+value)) throw Error(key + ' 需要非负数字');
    return +value;
  }
  function bool(key, fallback) {
    const value = get(key, fallback);
    if (!/^(true|false|0|1)$/i.test(value)) throw Error(key + ' 需要 True 或 False');
    return /^(true|1)$/i.test(value);
  }
  function sizes(key, raise = false) {
    return get(key, '').toLowerCase().split(/[\s,;]+/).filter(Boolean).map(token => {
      if (['a', 'allin', 'all-in'].includes(token)) return 'a';
      if (raise && /^\d+(?:\.\d+)?x$/.test(token) && parseFloat(token) >= 2) return token;
      if (/^\d+(?:\.\d+)?%?$/.test(token) && parseFloat(token) > 0 && Number.isFinite(parseFloat(token))) return token.replace('%', '');
      throw Error(key + ' 不支持尺度 ' + token);
    }).join(' ');
  }
  if (get('Type').toLowerCase() !== 'nolimit') throw Error('目前只支持双人 NoLimit');
  const board = get('Board').replace(/\s+/g, '');
  if (!/^(?:[2-9TJQKA][cdhs]){3,5}$/.test(board) || new Set(board.match(/../g)).size !== board.length / 2)
    throw Error('Board 需要 3–5 张不重复的公共牌');
  const rake = bool('Rake.Enabled', 'False');
  const fraction = num('Rake.Fraction', rake ? undefined : '0');
  const cap = num('Rake.Cap', rake ? undefined : '0');
  const threshold = num('AllinThreshold');
  const pot = num('Pot'), stack = num('EffectiveStacks');
  if (!pot || !stack || fraction > 1 || !threshold || threshold > 100)
    throw Error('请检查底池和筹码（正数）、抽水比例（0–1）、全下阈值（大于 0 且不超过 100）');
  const cfg = { board, starting_pot: pot, effective_stack: stack, rake_pct: rake ? +(fraction * 100).toFixed(8) : 0,
    rake_cap: rake ? cap : 0, allin_threshold: threshold, oop: [], ip: [] };
  const ranges = [0,1].map(i => get('Range' + i));
  const limitKey = 'AddAllinOnlyIfLessThanThisTimesThePot';
  const limit = fields.has(limitKey) ? num(limitKey) : null;
  const flags = [];
  for (const who of ['oop','ip']) {
    for (const street of ['Flop','Turn','River']) {
      const prefix = street + 'Config' + (who === 'ip' ? 'IP.' : '.');
      const row = {bet: sizes(prefix + 'BetSize'), raise: sizes(prefix + 'RaiseSize', true),
        donk: who === 'oop' && street !== 'Flop' ? sizes(prefix + 'DonkBetSize') : ''};
      cfg[who].push(row);
      flags.push(bool(prefix + 'AddAllin', 'False'));
    }
  }
  if (fields.size) throw Error('无法映射这些字段，请先检查：' + [...fields.keys()].join(', '));
  const rows = [...cfg.oop, ...cfg.ip];
  if (flags.some(Boolean) && limit !== null && 100 * stack >= pot * limit)
    throw Error('自动全下上限 ' + limit + '% 可能生效，GTOpen 无对应选项，无法直接导入。');
  cfg.add_allin = flags.every(Boolean) && rows.every(row => row.bet && row.raise);
  // Native has one global switch. For mixed flags add explicit jams to nonempty lists only.
  if (!cfg.add_allin) rows.forEach((row,i) => {
    if (flags[i]) for (const key of Object.keys(row))
      if (row[key] && !row[key].split(' ').includes('a')) row[key] += ' a';
  });
  return {cfg, ranges, limit, mixed: !cfg.add_allin && flags.some(Boolean)};
}

// Loaded in GTOpen's setup module. Delegate combo expansion and validation
// to the native parser, including its last-token-wins rule.
export function normalizePioRange(text) {
  const value = text.trim().replace(/^(["'])([\s\S]*)\1$/, '$2');
  return value.replace(/\s*:\s*/g, ':');
}

export function watchRangeInput(editor, api, refreshSession) {
  const box = editor.textEl;
  box.placeholder = '4c3c: 0.153, 5d5c: 0.179  /  AA, AK, AQs, AQo:0.698';
  let draft = null;
  box.addEventListener('input', () => {
    draft = { player: editor.player, text: box.value };
  });

  // A newer edit, grid paint or programmatic range load invalidates a pending response.
  const current = d => d === draft && editor.player === d.player && box.value === d.text;
  async function commitRange(force = false) {
    if (force && (!draft || !current(draft))) draft = { player: editor.player, text: box.value };
    const d = draft;
    if (!d || !current(d)) return true;
    try {
      const result = await (d.request ??= api.parseRange(normalizePioRange(d.text)));
      if (!current(d)) return draft === null;
      editor.ranges[d.player] = Float32Array.from(result.weights);
      editor.errorEl.hidden = true;
      editor.render();
      draft = null;
      if (!force) refreshSession();
      return true;
    } catch (error) {
      if (current(d)) {
        d.request = null;
        editor.errorEl.textContent = 'Range error: ' + error.message;
        editor.errorEl.hidden = false;
        box.focus();
      }
      return false;
    }
  }
  commitRange.discard = () => { draft = null; };
  return commitRange;
}
