// Edit Lines: visual local action removal for 2-player postflop trees.
// Pure helpers are exported for Node unit tests.

const STREET_NAMES = ['FLOP', 'TURN', 'RIVER'];
const AMOUNT_EPS = 1e-6;

/** Exact equality for two LineStep objects (`{ kind, amount? }`). */
export function stepEqual(a, b) {
  if (!a || !b || a.kind !== b.kind) return false;
  if (a.kind === 'Bet' || a.kind === 'Raise') {
    const x = Number(a.amount);
    const y = Number(b.amount);
    return Number.isFinite(x) && Number.isFinite(y) && Math.abs(x - y) < AMOUNT_EPS;
  }
  return true;
}

/** Exact equality for two LineStep arrays. */
export function stepsEqual(a, b) {
  if (!Array.isArray(a) || !Array.isArray(b) || a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) {
    if (!stepEqual(a[i], b[i])) return false;
  }
  return true;
}

/** True if `prefix` is a prefix (equal or shorter) of `path`. */
export function isStepPrefix(prefix, path) {
  if (!Array.isArray(prefix) || !Array.isArray(path) || prefix.length > path.length) return false;
  for (let i = 0; i < prefix.length; i++) {
    if (!stepEqual(prefix[i], path[i])) return false;
  }
  return true;
}

/** Extract the `LineStep[]` path from either a `RemoveChecked` or legacy `RemovePath` op. */
export function opSteps(op) {
  if (Array.isArray(op?.RemoveChecked?.steps)) return op.RemoveChecked.steps;
  if (Array.isArray(op?.RemovePath)) return op.RemovePath;
  return null;
}

/** Build a `LineOp::RemoveChecked` (when semantic `meta` is supplied) or legacy `LineOp::RemovePath`. */
export function makeRemovePathOp(nodePath, step, meta = null) {
  const cloneStep = s => (s.kind === 'Bet' || s.kind === 'Raise')
    ? { kind: s.kind, amount: Number(s.amount) }
    : { kind: s.kind };
  const steps = [...(nodePath || []).map(cloneStep), cloneStep(step)];
  if (meta && typeof meta === 'object') {
    const cleanMeta = {
      root_street: Number(meta.root_street),
      target_street: Number(meta.target_street),
      player: Number(meta.player),
      action_kind: String(meta.action_kind || ''),
      all_in: Boolean(meta.all_in),
      is_donk: Boolean(meta.is_donk),
    };
    if (meta.pot_pct != null && Number.isFinite(Number(meta.pot_pct))) {
      cleanMeta.pot_pct = Number(meta.pot_pct);
    }
    return { RemoveChecked: { steps, meta: cleanMeta } };
  }
  return { RemovePath: steps };
}

/** Deep-clone a LineOp array. */
export function cloneLines(lines) {
  if (!Array.isArray(lines)) return [];
  return JSON.parse(JSON.stringify(lines));
}

/** Immutably add a RemoveChecked / RemovePath op if an identical path is not already present. */
export function addRemoval(lines, nodePath, step, meta = null) {
  const next = cloneLines(lines);
  const op = makeRemovePathOp(nodePath, step, meta);
  const targetSteps = opSteps(op);
  const exists = next.some(item => {
    const s = opSteps(item);
    return Array.isArray(s) && stepsEqual(s, targetSteps);
  });
  if (!exists) next.push(op);
  return next;
}

/** Remove the modification at `index`. */
export function removeModificationAt(lines, index) {
  const src = Array.isArray(lines) ? lines : [];
  return cloneLines(src.filter((_, i) => i !== index));
}

/** Restore every RemoveChecked / RemovePath modification targeting `nodePath`. */
export function restoreNodeModifications(lines, nodePath) {
  const src = Array.isArray(lines) ? lines : [];
  return cloneLines(src.filter(item => {
    const rp = opSteps(item);
    if (!Array.isArray(rp) || rp.length === 0) return true;
    return !stepsEqual(rp.slice(0, -1), nodePath);
  }));
}

/** Remove all modifications marked invalid by the backend preview. */
export function removeInvalidModifications(lines, modifications) {
  const src = Array.isArray(lines) ? lines : [];
  const bad = new Set(
    (Array.isArray(modifications) ? modifications : [])
      .filter(m => m && !m.valid && Number.isInteger(m.index))
      .map(m => m.index),
  );
  return cloneLines(src.filter((_, i) => !bad.has(i)));
}

/** Remove a specific action step from `lines` matching `fullPath` (for inline restore). */
export function restoreActionAtPath(lines, nodePath, step) {
  const target = [...(nodePath || []), step];
  const src = Array.isArray(lines) ? lines : [];
  return cloneLines(src.filter(item => {
    const rp = opSteps(item);
    if (!Array.isArray(rp)) return true;
    return !stepsEqual(rp, target);
  }));
}

/** Canonical string fingerprint for `spotFingerprint`. */
export function canonicalLinesFingerprint(lines) {
  if (!Array.isArray(lines) || lines.length === 0) return '';
  const roundAmt = x => Math.round(Number(x) * 1e6) / 1e6;
  const normStep = s => (s?.kind === 'Bet' || s?.kind === 'Raise')
    ? [s.kind, roundAmt(s.amount)]
    : [s?.kind || ''];
  const normMeta = m => [
    Number(m?.root_street ?? -1),
    Number(m?.target_street ?? -1),
    Number(m?.player ?? -1),
    String(m?.action_kind ?? ''),
    m?.pot_pct != null && Number.isFinite(Number(m.pot_pct)) ? roundAmt(m.pot_pct) : null,
    Boolean(m?.all_in),
    Boolean(m?.is_donk),
  ];
  const normOp = op => {
    if (Array.isArray(op?.RemoveChecked?.steps)) {
      return ['RC', op.RemoveChecked.steps.map(normStep), normMeta(op.RemoveChecked.meta)];
    }
    if (Array.isArray(op?.RemovePath)) return ['RP', op.RemovePath.map(normStep)];
    if (Array.isArray(op?.Remove)) return ['R', op.Remove];
    if (Array.isArray(op?.Add)) return ['A', op.Add];
    return ['?', op];
  };
  const ops = lines.map(normOp);
  ops.sort((a, b) => JSON.stringify(a).localeCompare(JSON.stringify(b)));
  return JSON.stringify(ops);
}

/** Human-readable status summary next to the Edit Lines button. */
export function formatEditLinesSummary({ validCount = 0, invalidCount = 0, totalCount = 0 } = {}) {
  const valid = Number(validCount) || 0;
  const invalid = Number(invalidCount) || 0;
  const total = Number(totalCount) || (valid + invalid);
  if (total === 0) return '';
  const parts = [];
  if (valid > 0) parts.push(`${valid} modification${valid === 1 ? '' : 's'}`);
  if (invalid > 0) parts.push(`${invalid} invalid`);
  return parts.join(' · ');
}

/** Display label for a player (0 = OOP, 1 = IP), respecting custom positions. */
export function formatPlayerLabel(player, positions) {
  const fallback = player === 0 ? 'OOP' : 'IP';
  if (!Array.isArray(positions)) return fallback;
  const custom = String(positions[player] || '').trim();
  return custom || fallback;
}

/** Replace OOP / IP tokens in a backend line label with custom position names if set. */
export function formatLineLabel(label, positions) {
  if (!label) return '';
  const p0 = formatPlayerLabel(0, positions);
  const p1 = formatPlayerLabel(1, positions);
  let out = String(label);
  if (p0 !== 'OOP') out = out.replace(/\bOOP\b/g, p0);
  if (p1 !== 'IP') out = out.replace(/\bIP\b/g, p1);
  return out;
}

/** Group preview columns by street preserving order. */
export function groupColumnsByStreet(columns) {
  const groups = [];
  for (const col of (Array.isArray(columns) ? columns : [])) {
    const last = groups[groups.length - 1];
    if (last && last.street === col.street) {
      last.columns.push(col);
    } else {
      groups.push({
        street: col.street,
        label: STREET_NAMES[col.street] || `STREET ${col.street}`,
        columns: [col],
      });
    }
  }
  return groups;
}

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined && text !== null) node.textContent = String(text);
  return node;
}

/** Create and mount the Edit Lines `<dialog>` modal. */
export function createEditLinesModal({ fetchPreview, getPreviewBase, getPositions, onApply }) {
  const dialog = document.createElement('dialog');
  dialog.id = 'edit-lines-modal';
  dialog.className = 'edit-lines-dialog';
  dialog.setAttribute('aria-labelledby', 'el-title');

  dialog.innerHTML = `
    <div class="el-head">
      <div class="el-head-title">
        <h2 id="el-title">Edit Lines</h2>
        <span class="el-head-sub dim">Remove specific bet, raise, donk, or all-in sizes at exact lines</span>
      </div>
      <button type="button" class="btn ghost sm" id="el-close" aria-label="Close">×</button>
    </div>
    <div class="el-body">
      <div id="el-error" class="el-error hidden" role="alert"></div>
      <div class="el-navigator" id="el-columns" role="region" aria-label="Action tree navigator"></div>
      <div class="el-current-bar">
        <span class="el-current-k dim">Current Line</span>
        <span id="el-current-line" class="el-current-v mono"></span>
        <span id="el-terminal-badge" class="el-terminal-badge hidden"></span>
        <span id="el-loading" class="el-loading dim hidden">Updating…</span>
      </div>
      <div id="el-invalid-box" class="el-invalid-box hidden"></div>
      <div class="el-mod-section">
        <div class="el-mod-head">
          <h3>Modified Lines</h3>
          <span id="el-mod-count" class="dim mono"></span>
        </div>
        <div id="el-mod-list" class="el-mod-list"></div>
      </div>
    </div>
    <div class="el-foot">
      <button type="button" class="btn ghost" id="el-reset-all">Reset All</button>
      <div class="btn-row">
        <button type="button" class="btn ghost" id="el-cancel">Cancel</button>
        <button type="button" class="btn primary" id="el-apply">Apply</button>
      </div>
    </div>
  `;
  document.body.append(dialog);

  const $q = sel => dialog.querySelector(sel);
  const colsEl = $q('#el-columns');
  const curLineEl = $q('#el-current-line');
  const termEl = $q('#el-terminal-badge');
  const loadEl = $q('#el-loading');
  const errEl = $q('#el-error');
  const invalidBox = $q('#el-invalid-box');
  const modListEl = $q('#el-mod-list');
  const modCountEl = $q('#el-mod-count');
  const resetBtn = $q('#el-reset-all');
  const applyBtn = $q('#el-apply');

  let draftLines = [];
  let draftPath = [];
  let lastPreview = null;
  let reqSeq = 0;

  function showError(msg) {
    if (!msg) {
      errEl.textContent = '';
      errEl.classList.add('hidden');
      return;
    }
    errEl.textContent = String(msg);
    errEl.classList.remove('hidden');
  }

  async function refreshPreview() {
    const base = getPreviewBase();
    if (!base) {
      showError('Enter a valid pot, stack, and bet sizing before editing lines.');
      return;
    }
    const seq = ++reqSeq;
    loadEl.classList.remove('hidden');
    showError('');
    try {
      const resp = await fetchPreview({
        ...base,
        path: draftPath,
        lines: draftLines,
      });
      if (seq !== reqSeq) return;
      lastPreview = resp;
      // Sync path if backend clamped it cleanly (e.g. removed or invalidated step)
      draftPath = Array.isArray(resp.path) ? resp.path : [];
      renderPreview(resp);
    } catch (e) {
      if (seq !== reqSeq) return;
      showError(e?.message || String(e));
    } finally {
      if (seq === reqSeq) loadEl.classList.add('hidden');
    }
  }

  function renderPreview(resp) {
    const positions = getPositions?.();
    const groups = groupColumnsByStreet(resp.columns);
    colsEl.innerHTML = '';

    for (const grp of groups) {
      const streetWrap = el('div', 'el-street-group');
      streetWrap.append(el('div', 'el-street-title', grp.label));
      const row = el('div', 'el-street-cols');

      for (const col of grp.columns) {
        const colEl = el('div', 'el-col');
        const head = el('div', 'el-col-head');
        const who = formatPlayerLabel(col.player, positions);
        head.append(el('span', `el-col-who p${col.player}`, who));
        head.append(el('span', 'el-col-meta mono dim', `Pot ${Math.round(col.pot * 100) / 100}`));
        if (col.is_donk) {
          head.append(el('span', 'el-badge-donk', 'Donk'));
        }
        colEl.append(head);

        const list = el('div', 'el-act-list');
        for (const act of col.actions) {
          const rowEl = el('div', 'el-act-row');
          if (act.selected) rowEl.classList.add('selected');
          if (act.removed) rowEl.classList.add('removed');
          if (act.all_in) rowEl.classList.add('allin');

          const mainBtn = el('button', `el-act-btn kind-${act.kind}`);
          mainBtn.type = 'button';
          mainBtn.title = act.removed
            ? `${act.label} (removed — click restore to bring back)`
            : act.label;
          const displayShort = act.kind === 'check' ? 'Check'
            : act.kind === 'call' ? (act.all_in ? 'Call AI' : 'Call')
            : act.kind === 'fold' ? 'Fold'
            : act.short_label;
          mainBtn.append(el('span', 'el-act-short', displayShort));
          if (act.removable && !act.all_in && act.pot_pct != null) {
            const sub = act.kind === 'raise' ? `to ${Math.round(act.amount * 100) / 100}` : `${Math.round(act.amount * 100) / 100}`;
            mainBtn.append(el('span', 'el-act-sub mono', sub));
          } else if (act.all_in && act.removable) {
            mainBtn.append(el('span', 'el-act-sub mono', `${Math.round(act.amount * 100) / 100}`));
          }

          if (act.removed) {
            mainBtn.disabled = true;
          } else {
            mainBtn.addEventListener('click', () => {
              draftPath = [...col.node_path, act.step];
              refreshPreview();
            });
          }
          rowEl.append(mainBtn);

          if (act.removable) {
            if (act.removed) {
              const resBtn = el('button', 'el-act-icon restore', '↩');
              resBtn.type = 'button';
              resBtn.title = `Restore ${act.label}`;
              resBtn.setAttribute('aria-label', `Restore ${act.label}`);
              resBtn.addEventListener('click', e => {
                e.stopPropagation();
                draftLines = restoreActionAtPath(draftLines, col.node_path, act.step);
                refreshPreview();
              });
              rowEl.append(resBtn);
            } else {
              const delBtn = el('button', 'el-act-icon delete', '×');
              delBtn.type = 'button';
              delBtn.title = `Remove ${act.label} at this node only`;
              delBtn.setAttribute('aria-label', `Remove ${act.label}`);
              delBtn.addEventListener('click', e => {
                e.stopPropagation();
                const full = [...col.node_path, act.step];
                const meta = {
                  root_street: resp.root_street,
                  target_street: col.street,
                  player: col.player,
                  action_kind: act.kind,
                  ...(act.pot_pct != null ? { pot_pct: act.pot_pct } : {}),
                  all_in: !!act.all_in,
                  is_donk: !!act.is_donk,
                };
                draftLines = addRemoval(draftLines, col.node_path, act.step, meta);
                if (isStepPrefix(full, draftPath)) {
                  draftPath = col.node_path.slice();
                }
                refreshPreview();
              });
              rowEl.append(delBtn);
            }
          }

          list.append(rowEl);
        }
        colEl.append(list);
        row.append(colEl);
      }

      streetWrap.append(row);
      colsEl.append(streetWrap);
    }

    // Keep the active column visible
    colsEl.scrollLeft = colsEl.scrollWidth;

    curLineEl.textContent = formatLineLabel(resp.current_line_label, positions);
    if (resp.terminal_label) {
      termEl.textContent = resp.terminal_label;
      termEl.classList.remove('hidden');
    } else {
      termEl.textContent = '';
      termEl.classList.add('hidden');
    }

    // Invalid modifications banner
    const invalids = (resp.modifications || []).filter(m => !m.valid);
    if (invalids.length > 0) {
      invalidBox.classList.remove('hidden');
      invalidBox.innerHTML = '';
      const hdr = el('div', 'el-invalid-head');
      hdr.append(el('span', 'el-invalid-title', `${invalids.length} invalid modification${invalids.length === 1 ? '' : 's'} (global settings changed)`));
      const cleanAll = el('button', 'btn ghost xs danger', 'Remove All Invalid');
      cleanAll.type = 'button';
      cleanAll.addEventListener('click', () => {
        draftLines = removeInvalidModifications(draftLines, resp.modifications);
        refreshPreview();
      });
      hdr.append(cleanAll);
      invalidBox.append(hdr);

      for (const m of invalids) {
        const item = el('div', 'el-invalid-item');
        const info = el('div', 'el-invalid-info');
        info.append(el('div', 'el-invalid-line mono', `${formatLineLabel(m.line_label, positions)} · ${m.action_label}`));
        info.append(el('div', 'el-invalid-err', m.error || 'No longer matches the current tree'));
        const rmBtn = el('button', 'btn ghost xs danger', 'Remove');
        rmBtn.type = 'button';
        rmBtn.addEventListener('click', () => {
          draftLines = removeModificationAt(draftLines, m.index);
          refreshPreview();
        });
        item.append(info, rmBtn);
        invalidBox.append(item);
      }
    } else {
      invalidBox.classList.add('hidden');
      invalidBox.innerHTML = '';
    }

    // Modified lines list
    const groupsMod = resp.modified_nodes || [];
    modCountEl.textContent = groupsMod.length
      ? `${resp.valid_count} action${resp.valid_count === 1 ? '' : 's'} across ${groupsMod.length} node${groupsMod.length === 1 ? '' : 's'}`
      : 'None';
    resetBtn.disabled = draftLines.length === 0;
    modListEl.innerHTML = '';

    if (groupsMod.length === 0) {
      modListEl.append(el('div', 'el-mod-empty dim', 'No actions removed yet. Click × next to any bet, raise, donk, or all-in above.'));
    } else {
      groupsMod.forEach((node, idx) => {
        const card = el('div', 'el-mod-card');
        if (node.under_removed_ancestor) card.classList.add('shadowed');

        const top = el('div', 'el-mod-card-top');
        const jumpBtn = el('button', 'el-mod-jump mono', `${idx + 1}. ${formatLineLabel(node.line_label, positions)}`);
        jumpBtn.type = 'button';
        jumpBtn.title = 'Jump to this node in the navigator';
        jumpBtn.addEventListener('click', () => {
          draftPath = node.node_path.slice();
          refreshPreview();
        });
        const restoreAllBtn = el('button', 'btn ghost xs', 'Restore');
        restoreAllBtn.type = 'button';
        restoreAllBtn.addEventListener('click', () => {
          draftLines = restoreNodeModifications(draftLines, node.node_path);
          refreshPreview();
        });
        top.append(jumpBtn, restoreAllBtn);
        card.append(top);

        if (node.under_removed_ancestor) {
          card.append(el('div', 'el-mod-note', 'Under a removed ancestor action (already pruned by its parent).'));
        }

        const rmRow = el('div', 'el-mod-row');
        rmRow.append(el('span', 'el-mod-k dim', 'Removed:'));
        const chips = el('div', 'el-mod-chips');
        for (const r of node.removed) {
          const chip = el('span', 'el-chip-removed mono');
          chip.append(el('span', '', r.short_label || r.label));
          chip.title = r.label;
          const xBtn = el('button', 'el-chip-x', '↩');
          xBtn.type = 'button';
          xBtn.title = `Restore ${r.label}`;
          xBtn.setAttribute('aria-label', `Restore ${r.label}`);
          xBtn.addEventListener('click', () => {
            draftLines = removeModificationAt(draftLines, r.index);
            refreshPreview();
          });
          chip.append(xBtn);
          chips.append(chip);
        }
        rmRow.append(chips);
        card.append(rmRow);

        const remRow = el('div', 'el-mod-row');
        remRow.append(el('span', 'el-mod-k dim', 'Remaining:'));
        remRow.append(el('span', 'el-mod-rem mono', (node.remaining || []).join(', ') || '—'));
        card.append(remRow);

        modListEl.append(card);
      });
    }

    // Warn cleanly if user tries to apply with invalid rules remaining? Allow applying cleaned or kept so user explicitly decides.
    applyBtn.textContent = invalids.length > 0 ? 'Apply (with invalid)' : 'Apply';
  }

  $q('#el-close').addEventListener('click', () => dialog.close());
  $q('#el-cancel').addEventListener('click', () => dialog.close());
  resetBtn.addEventListener('click', () => {
    if (draftLines.length === 0) return;
    draftLines = [];
    refreshPreview();
  });
  applyBtn.addEventListener('click', () => {
    onApply?.(cloneLines(draftLines), lastPreview);
    dialog.close();
  });

  // Backdrop click closes dialog cleanly without saving draft changes.
  dialog.addEventListener('click', e => {
    if (e.target === dialog) dialog.close();
  });

  return {
    open(initialLines = []) {
      draftLines = cloneLines(initialLines);
      draftPath = [];
      lastPreview = null;
      showError('');
      dialog.showModal();
      refreshPreview();
    },
    close() {
      dialog.close();
    },
  };
}
