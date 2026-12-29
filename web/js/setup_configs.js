// Keep the library separate from saved solves and the active solver session.
export function initSetupConfigs({ api, serverLevel, capture, apply, toast }) {
  const byId = id => document.getElementById(id);
  const dialog = byId('saved-configs');
  const nameInput = byId('setup-config-name');
  const list = byId('setup-config-list');
  const message = byId('setup-config-message');
  let busy = false;

  function show(text, error = false) {
    message.textContent = text;
    message.toggleAttribute('data-error', error);
  }

  async function perform(action, pendingText = '') {
    if (busy) return;
    busy = true;
    show(pendingText);
    dialog.querySelectorAll('button, input').forEach(el => { el.disabled = true; });
    try {
      await action();
      if (pendingText && message.textContent === pendingText) show('');
    }
    catch (e) { show(e?.message || String(e), true); }
    finally {
      busy = false;
      dialog.querySelectorAll('button, input').forEach(el => { el.disabled = false; });
    }
  }

  function button(label, onClick, style = '', pendingText = '') {
    const el = document.createElement('button');
    el.type = 'button';
    el.className = 'btn sm ' + style;
    el.textContent = label;
    el.onclick = () => perform(onClick, pendingText);
    return el;
  }

  async function refresh() {
    const names = await api.listSetupConfigs();
    list.replaceChildren();
    const preset = document.createElement('div');
    preset.className = 'setup-config-row';
    const label = document.createElement('span');
    label.textContent = 'TT7 · built-in';
    preset.append(label, button('Load', async () => {
      const response = await fetch('/presets/tt7.json');
      if (!response.ok) throw new Error('TT7 preset is unavailable.');
      await apply(await response.json());
      nameInput.value = '';
      dialog.close();
      toast('Loaded TT7');
    }, '', '正在加载 TT7…'));
    list.append(preset);
    for (const name of names) {
      const row = document.createElement('div');
      row.className = 'setup-config-row';
      const title = document.createElement('span');
      title.textContent = name;
      row.append(title, button('Load', async () => {
        const config = await api.loadSetupConfig(name);
        await apply(config);
        nameInput.value = name;
        dialog.close();
        toast(`Loaded ${name}`);
      }, '', `正在加载 ${name}…`), button('Delete', async () => {
        if (!confirm(`Delete saved config “${name}”? This leaves the current setup and saved solves unchanged.`)) return;
        await api.deleteSetupConfig(name);
        if (nameInput.value === name) nameInput.value = '';
        await refresh();
      }, 'ghost danger', `正在删除 ${name}…`));
      list.append(row);
    }
  }

  byId('btn-saved-configs').onclick = async () => {
    if (await serverLevel < 43) {
      toast('Restart GTOpen to use Saved Configs.', true);
      return;
    }
    dialog.showModal();
    list.replaceChildren();
    await perform(refresh, '正在读取配置列表…');
    nameInput.focus();
    nameInput.select();
  };
  byId('saved-configs-close').onclick = () => dialog.close();
  dialog.oncancel = e => { if (busy) e.preventDefault(); };
  byId('save-setup-form').onsubmit = e => {
    e.preventDefault();
    const name = nameInput.value.trim();
    if (!name) return show('Enter a config name.', true);
    perform(async () => {
      const config = await capture();
      try { await api.saveSetupConfig(name, config); }
      catch (err) {
        if (err.status !== 409) throw err;
        if (!confirm(`Replace saved config “${name}” with the current setup?`)) return;
        await api.saveSetupConfig(name, config, true);
      }
      nameInput.value = name;
      await refresh();
      show(`Saved ${name}`);
    });
  };
}
