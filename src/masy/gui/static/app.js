/* MSL — Case designer (GUI Phase 1).
 * Plain browser JavaScript; talks only to the same-origin MSL worker API.
 * All dynamic text is inserted with textContent / DOM nodes; no dynamic HTML.
 * No model physics, no synthesized data, no client YAML parser.
 */
'use strict';

(() => {
  // ------------------------------------------------------------------
  // Constants
  // ------------------------------------------------------------------
  const FILES = ['case.yaml', 'model.yaml', 'wind.yaml', 'water.yaml', 'leaf.yaml', 'slope.yaml'];
  const MODE_ORDER = ['maple', 'syrup', 'maple_syrup', 'syrup_leaf', 'msl'];
  const MODE_FALLBACK = {
    maple: { label: 'MAPLE', wind: true, water: false, plants: 'prescribed', growth: false },
    syrup: { label: 'SYRUP', wind: false, water: true, plants: 'prescribed', growth: false },
    maple_syrup: { label: 'MAPLE–SYRUP', wind: true, water: true, plants: 'none', growth: false },
    syrup_leaf: { label: 'SYRUP–LEAF', wind: false, water: true, plants: 'growing', growth: true },
    msl: { label: 'MAPLE–SYRUP–LEAF', wind: true, water: true, plants: 'growing', growth: true },
  };
  const PHASES = [
    { name: 'Case designer', active: true },
    { name: 'Scheduler' },
    { name: 'Run setup & restart' },
    { name: 'Run monitor' },
    { name: 'Results studio' },
  ];
  const EXCLUDED_SEGMENTS = new Set(['processed', 'outputs', 'diagnostics', 'masks']);
  const TABS = [
    { id: 'case', label: 'Case' },
    { id: 'grid', label: 'Grid' },
    { id: 'terrain', label: 'Terrain' },
    { id: 'sediment', label: 'Sediment' },
    { id: 'soil', label: 'Soil & water', when: (m) => m.water },
    { id: 'plants', label: 'Plants', when: (m) => m.plants !== 'none' },
    { id: 'wind', label: 'Wind parameters', when: (m) => m.wind },
    { id: 'files', label: 'Native files' },
    { id: 'prov', label: 'Provenance & assets' },
  ];
  const COLOR_STOPS = [
    [0.00, [45, 95, 74]],
    [0.25, [111, 154, 95]],
    [0.50, [201, 183, 125]],
    [0.75, [162, 114, 74]],
    [1.00, [242, 239, 233]],
  ];

  // ------------------------------------------------------------------
  // State
  // ------------------------------------------------------------------
  const state = {
    boot: null,
    token: null,
    connected: false,
    saved: null,           // last saved full case from server
    draft: null,           // {name, mode, files}
    editEpoch: 0,
    gen: 0,                // incremented whenever a different case/revision is loaded
    parsed: null,          // {filename: object}
    parseError: null,
    parsing: false,
    validation: null,
    validationRef: null,   // {files, mode} the validation applies to
    validating: false,
    preview: null,
    previewRef: null,
    previewing: false,
    row: 0,
    activeTab: 'case',
    activeDoc: 'case.yaml',
    windSource: 'calibration',
    selectedCalibration: '',
    calPreview: null,      // {caseId, revision, calibrationId, result}
    templateNotice: false,
    conflict: null,
    mapGeom: null,
    pendingScalars: new Map(),
    pendingJson: new Map(), // unapplied JSON editor text keyed by file|path (survives re-render)
  };

  // ------------------------------------------------------------------
  // DOM helpers
  // ------------------------------------------------------------------
  const $ = (id) => document.getElementById(id);
  const enc = encodeURIComponent;

  function h(tag, props, ...kids) {
    const el = document.createElement(tag);
    if (props) {
      for (const [k, v] of Object.entries(props)) {
        if (v === undefined || v === null || v === false) continue;
        if (k === 'class') el.className = v;
        else if (k === 'text') el.textContent = String(v);
        else if (k === 'value') el.value = v;
        else if (k === 'checked') el.checked = !!v;
        else if (k === 'disabled') el.disabled = !!v;
        else if (k === 'hidden') el.hidden = !!v;
        else if (k.startsWith('on') && typeof v === 'function') el.addEventListener(k.slice(2).toLowerCase(), v);
        else if (v === true) el.setAttribute(k, '');
        else el.setAttribute(k, String(v));
      }
    }
    appendKids(el, kids);
    return el;
  }
  function appendKids(el, kids) {
    for (const k of kids) {
      if (k === null || k === undefined || k === false) continue;
      if (Array.isArray(k)) appendKids(el, k);
      else if (k instanceof Node) el.appendChild(k);
      else el.appendChild(document.createTextNode(String(k)));
    }
  }
  function clear(el) { while (el.firstChild) el.removeChild(el.firstChild); }
  let uidCounter = 0;
  const uid = (p) => `${p}-${++uidCounter}`;

  function fmtBytes(n) {
    if (typeof n !== 'number' || !isFinite(n)) return String(n);
    const u = ['B', 'KiB', 'MiB', 'GiB', 'TiB'];
    let i = 0; let v = n;
    while (Math.abs(v) >= 1024 && i < u.length - 1) { v /= 1024; i++; }
    return `${i === 0 ? v : v.toFixed(v < 10 ? 2 : 1)} ${u[i]} (${n.toLocaleString()} bytes)`;
  }
  function fmtLimit(key, v) {
    if (typeof v === 'number') {
      if (/bytes/i.test(key)) return fmtBytes(v);
      if (/seconds|_s$|_sec/i.test(key)) return `${v.toLocaleString()} s`;
      if (/cells/i.test(key)) return `${v.toLocaleString()} cells`;
      return v.toLocaleString();
    }
    if (v === null) return 'not set';
    if (typeof v === 'object') return JSON.stringify(v);
    return String(v);
  }
  function fmtNum(v, digits = 4) {
    if (typeof v !== 'number' || !isFinite(v)) return '—';
    const a = Math.abs(v);
    if (a !== 0 && (a >= 1e6 || a < 1e-3)) return v.toExponential(3);
    return Number(v.toPrecision(digits + 2)).toString();
  }
  function fmtTime(s) {
    if (!s) return '';
    const d = new Date(s);
    return isNaN(d.getTime()) ? String(s) : d.toLocaleString();
  }
  function display(v) {
    if (v === undefined) return '—';
    if (v === null) return 'null';
    if (typeof v === 'object') return JSON.stringify(v);
    return String(v);
  }

  // ------------------------------------------------------------------
  // API
  // ------------------------------------------------------------------
  class ApiError extends Error {
    constructor(status, code, message) { super(message); this.status = status; this.code = code; }
  }

  async function api(method, path, body) {
    const headers = { Accept: 'application/json' };
    const init = { method, headers, credentials: 'same-origin', cache: 'no-store' };
    if (method !== 'GET') {
      if (!state.token) throw new ApiError(0, 'no_token', 'No session token from /api/bootstrap; reload the page.');
      headers['X-MSL-Token'] = state.token;
      if (body !== undefined) {
        headers['Content-Type'] = 'application/json';
        init.body = JSON.stringify(body);
      }
    }
    let res;
    try {
      res = await fetch(path, init);
    } catch (e) {
      setConn(false, 'Worker unreachable');
      throw new ApiError(0, 'network', `Cannot reach the MSL worker (${e && e.message ? e.message : 'network error'}).`);
    }
    setConn(true);
    const text = await res.text();
    let data = null;
    if (text) {
      try { data = JSON.parse(text); } catch (_) {
        throw new ApiError(res.status, 'bad_response',
          res.ok ? 'Worker returned a response that is not JSON.' : `HTTP ${res.status} ${res.statusText || ''}`.trim());
      }
    }
    if (!res.ok) {
      const err = data && data.error;
      throw new ApiError(res.status,
        (err && typeof err.code === 'string') ? err.code : `http_${res.status}`,
        (err && typeof err.message === 'string') ? err.message : `HTTP ${res.status} ${res.statusText || ''}`.trim());
    }
    return data;
  }

  function setConn(ok, msg) {
    state.connected = ok;
    const el = $('conn-status');
    el.className = `conn ${ok ? 'conn-ok' : 'conn-error'}`;
    el.textContent = ok ? 'Connected to worker' : (msg || 'Disconnected');
  }

  // ------------------------------------------------------------------
  // Notifications
  // ------------------------------------------------------------------
  function notify(kind, message, opts = {}) {
    const box = $('toasts');
    const close = h('button', { type: 'button', class: 'btn btn-quiet btn-small', 'aria-label': 'Dismiss notification', text: '×' });
    const t = h('div', { class: `toast toast-${kind}`, role: kind === 'error' ? 'alert' : 'status' },
      h('span', { class: 'toast-msg', text: message }), close);
    const remove = () => { if (t.parentNode) t.parentNode.removeChild(t); };
    close.addEventListener('click', remove);
    box.appendChild(t);
    const ms = opts.sticky ? 0 : (kind === 'error' ? 14000 : kind === 'warn' ? 9000 : 5000);
    if (ms) setTimeout(remove, ms);
    while (box.children.length > 6) box.removeChild(box.firstChild);
  }
  function reportError(context, e) {
    const code = e && e.code ? ` [${e.code}]` : '';
    notify('error', `${context}: ${e && e.message ? e.message : String(e)}${code}`);
  }

  // ------------------------------------------------------------------
  // Modal dialogs
  // ------------------------------------------------------------------
  function openModal({ title, body, actions, wide, initialFocus }) {
    return new Promise((resolve) => {
      let result;
      const dlg = h('dialog', { class: `modal${wide ? ' wide' : ''}`, 'aria-labelledby': uid('dlg-title') });
      const titleId = dlg.getAttribute('aria-labelledby');
      const errBox = h('div', { class: 'banner banner-error modal-error', role: 'alert', hidden: true });
      const closeBtn = h('button', { type: 'button', class: 'btn btn-quiet btn-small', 'aria-label': 'Close dialog', text: '×' });
      closeBtn.addEventListener('click', () => dlg.close());
      const actionBar = h('div', { class: 'modal-actions' });
      const ctx = {
        close(v) { result = v; dlg.close(); },
        error(msg) { errBox.textContent = msg; errBox.hidden = !msg; },
        dialog: dlg,
      };
      for (const a of actions || []) {
        const btn = h('button', { type: 'button', class: `btn ${a.primary ? 'btn-primary' : ''} ${a.danger ? 'btn-danger' : ''}`, text: a.label });
        btn.addEventListener('click', async () => {
          if (!a.run) { ctx.close(a.value); return; }
          ctx.error('');
          const btns = actionBar.querySelectorAll('button');
          btns.forEach((b) => { b.disabled = true; });
          try {
            const r = await a.run(ctx);
            if (r === false) return;
            ctx.close(r === undefined ? true : r);
          } catch (e) {
            ctx.error(`${e && e.message ? e.message : String(e)}${e && e.code ? ` [${e.code}]` : ''}`);
          } finally {
            btns.forEach((b) => { b.disabled = false; });
          }
        });
        actionBar.appendChild(btn);
      }
      const bodyEl = typeof body === 'function' ? body(ctx) : body;
      dlg.appendChild(h('div', { class: 'modal-inner' },
        h('div', { class: 'modal-head' }, h('h2', { id: titleId, text: title }), closeBtn),
        h('div', { class: 'modal-body' }, bodyEl),
        errBox,
        actionBar));
      dlg.addEventListener('close', () => {
        if (dlg.parentNode) dlg.parentNode.removeChild(dlg);
        resolve(result);
      });
      document.body.appendChild(dlg);
      dlg.showModal();
      const focusEl = initialFocus ? dlg.querySelector(initialFocus) : dlg.querySelector('input:not([type=hidden]), select, textarea');
      if (focusEl) focusEl.focus();
    });
  }

  function confirmDialog(title, message, okLabel, { danger } = {}) {
    return openModal({
      title,
      body: h('p', { text: message }),
      actions: [
        { label: 'Cancel', value: false },
        { label: okLabel || 'OK', primary: !danger, danger, value: true },
      ],
      initialFocus: '.modal-actions .btn',
    }).then((v) => v === true);
  }

  function labeled(labelText, control, { unit, help, path } = {}) {
    const id = control.id || uid('f');
    control.id = id;
    return h('div', { class: 'field' },
      h('label', { class: 'field-label', for: id }, labelText,
        unit ? h('span', { class: 'unit', text: unit }) : null,
        path ? h('span', { class: 'path', text: path }) : null),
      control,
      help ? h('span', { class: 'field-help', text: help }) : null);
  }

  // ------------------------------------------------------------------
  // Mode helpers
  // ------------------------------------------------------------------
  function modeInfo(id) {
    const fb = MODE_FALLBACK[id] || { label: String(id), wind: false, water: false, plants: 'none', growth: false };
    const fromBoot = state.boot && Array.isArray(state.boot.modes) ? state.boot.modes.find((m) => m && m.id === id) : null;
    const m = Object.assign({}, fb, fromBoot || {});
    m.id = id;
    m.label = fb.label || m.label; // contract labels
    if (typeof m.plants !== 'string') m.plants = fb.plants;
    return m;
  }
  function modeLabel(id) { return modeInfo(id).label; }
  function currentMode() { return modeInfo(state.draft ? state.draft.mode : 'maple'); }
  function docUsedByMode(file, m) {
    if (file === 'case.yaml' || file === 'model.yaml') return true;
    if (file === 'wind.yaml') return !!m.wind;
    if (file === 'water.yaml') return !!m.water;
    if (file === 'leaf.yaml') return !!m.growth;
    return true;
  }

  // ------------------------------------------------------------------
  // Draft management
  // ------------------------------------------------------------------
  function isDirty() {
    if (!state.saved || !state.draft) return false;
    if (state.draft.name !== state.saved.name || state.draft.mode !== state.saved.mode) return true;
    const sf = state.saved.files || {};
    for (const f of new Set([...FILES, ...Object.keys(sf), ...Object.keys(state.draft.files)])) {
      const a = Object.prototype.hasOwnProperty.call(state.draft.files, f) ? state.draft.files[f] : null;
      const b = Object.prototype.hasOwnProperty.call(sf, f) ? sf[f] : null;
      if (a !== b) return true;
    }
    return false;
  }
  function hasLocalEdits() {
    return isDirty() || state.pendingScalars.size > 0 || state.pendingJson.size > 0;
  }
  function docDirty(f) {
    if (!state.saved) return false;
    const a = state.draft.files[f] ?? null;
    const b = (state.saved.files || {})[f] ?? null;
    return a !== b;
  }
  function validationCurrent() {
    return !!(state.validation && state.validationRef &&
      state.validationRef.files === state.draft.files && state.validationRef.mode === state.draft.mode);
  }
  function previewCurrent() {
    return !!(state.preview && state.previewRef &&
      state.previewRef.files === state.draft.files && state.previewRef.mode === state.draft.mode);
  }

  function upsertSummary(c) {
    if (!state.boot) return;
    if (!Array.isArray(state.boot.cases)) state.boot.cases = [];
    const s = { id: c.id, name: c.name, mode: c.mode, revision: c.revision, revision_id: c.revision_id, updated_at: c.updated_at };
    const i = state.boot.cases.findIndex((x) => x.id === c.id);
    if (i >= 0) state.boot.cases[i] = s; else state.boot.cases.unshift(s);
  }

  function loadCase(c, { keepAnalysis = false, rebaseDraft = false } = {}) {
    const sameCase = state.saved && state.saved.id === c.id;
    const oldDraft = state.draft;
    state.saved = c;
    state.gen++;
    state.previewing = false; state.validating = false;
    $('btn-preview').disabled = false;
    if (rebaseDraft && sameCase && oldDraft) {
      // Server files unchanged (e.g. asset upload): keep the local draft on the new base revision.
      state.draft = oldDraft;
    } else {
      state.draft = { name: c.name, mode: c.mode, files: Object.assign({}, c.files || {}) };
      if (!keepAnalysis) {
        state.validation = c.validation || null;
        state.validationRef = c.validation ? { files: state.draft.files, mode: state.draft.mode } : null;
        state.preview = null; state.previewRef = null;
      } else {
        // Only analyses that matched the previous (now saved, unchanged) draft stay current.
        const matched = (ref) => !!(ref && oldDraft && ref.files === oldDraft.files && ref.mode === oldDraft.mode);
        if (matched(state.validationRef)) state.validationRef = { files: state.draft.files, mode: state.draft.mode };
        else if (c.validation) { state.validation = c.validation; state.validationRef = { files: state.draft.files, mode: state.draft.mode }; }
        else state.validationRef = null;
        state.previewRef = matched(state.previewRef) ? { files: state.draft.files, mode: state.draft.mode } : null;
      }
      state.parsed = null; state.parseError = null;
      if (!sameCase) { state.pendingJson.clear(); state.pendingScalars.clear(); }
    }
    if (!sameCase) {
      state.editEpoch++;
      state.previewing = false; state.validating = false;
      state.calPreview = null;
      state.selectedCalibration = '';
      state.activeDoc = 'case.yaml';
      state.templateNotice = false;
      if (!keepAnalysis) state.row = 0;
    }
    state.conflict = null;
    upsertSummary(c);
    renderAll();
    parseDraft();
  }

  function setDraftFiles(files) {
    state.draft.files = files;
    afterDraftChange();
  }
  function afterDraftChange() {
    updateDirtyUI();
    renderValidation();
    updatePreviewStale();
  }

  async function guardDiscard() {
    if (!isDirty() && !state.pendingJson.size && !state.pendingScalars.size) return true;
    return confirmDialog('Discard unsaved draft?',
      `“${state.draft.name}” has unsaved changes on this page. They are not stored on the worker and will be lost.`,
      'Discard draft', { danger: true });
  }

  // ------------------------------------------------------------------
  // Structured editing via backend parse/render
  // ------------------------------------------------------------------
  let parseTimer = null;
  function scheduleParse(delay = 700) {
    clearTimeout(parseTimer);
    parseTimer = setTimeout(parseDraft, delay);
  }
  async function parseDraft() {
    clearTimeout(parseTimer);
    if (!state.saved) return;
    const gen = state.gen;
    const files = state.draft.files;
    state.parsing = true;
    updateParseStatus();
    try {
      const r = await api('POST', '/api/editor/parse', { files });
      if (gen !== state.gen || files !== state.draft.files) return;
      state.parsed = (r && r.documents && typeof r.documents === 'object') ? r.documents : {};
      state.parseError = null;
    } catch (e) {
      if (gen !== state.gen || files !== state.draft.files) return;
      state.parsed = null;
      state.parseError = e;
    } finally {
      if (gen === state.gen) state.parsing = false;
    }
    if (state.activeTab === 'files') updateParseStatus();
    else renderInspector();
  }

  let editChain = Promise.resolve();
  function applyEdits(edits, description) {
    const gen = state.gen;
    editChain = editChain.then(async () => {
      if (gen !== state.gen) return false;
      try {
        const baseFiles = state.draft.files;
        const r = await api('POST', '/api/editor/render', { files: baseFiles, edits });
        if (gen !== state.gen) return false;
        if (baseFiles !== state.draft.files) {
          notify('warn', 'The native document changed while this structured edit was being prepared. Your newer document was kept; apply the structured edit again.');
          return false;
        }
        if (!r || typeof r.files !== 'object' || r.files === null) throw new ApiError(0, 'bad_response', 'Render response has no files.');
        const next = Object.assign({}, state.draft.files);
        for (const [k, v] of Object.entries(r.files)) if (typeof v === 'string') next[k] = v;
        setDraftFiles(next);
        await parseDraft();
        return true;
      } catch (e) {
        reportError(`Could not apply ${description || 'edit'} (draft unchanged)`, e);
        renderInspector();
        return false;
      }
    });
    return editChain;
  }


  async function flushStructuredEdits() {
    const active = document.activeElement;
    if (active && active.matches('input[data-key]') && state.pendingScalars.has(active.dataset.key)) {
      active.dispatchEvent(new Event('change', { bubbles: true }));
    }
    await editChain;
    if (state.pendingJson.size || state.pendingScalars.size) {
      notify('warn', 'Finish or apply the edited input fields before saving, validating or previewing. Your field buffers are kept.');
      return false;
    }
    return true;
  }

  function getAt(obj, path) {
    let cur = obj;
    for (const p of path) {
      if (cur === null || cur === undefined || typeof cur !== 'object') return undefined;
      cur = cur[p];
    }
    return cur;
  }
  function docValue(file, path) {
    if (!state.parsed) return undefined;
    return getAt(state.parsed[file], path);
  }
  function structuredReady() { return !!state.parsed && !state.parseError; }

  // Field-finding matching ----------------------------------------
  function normalizeField(field) {
    let rest = String(field || '').trim();
    let file = null;
    for (const f of FILES) {
      const i = rest.indexOf(f);
      if (i === 0 || (i > 0 && /[\s/\\:]/.test(rest[i - 1]))) {
        file = f; rest = rest.slice(i + f.length); break;
      }
    }
    rest = rest.replace(/^[\s:/#.>]+/, '').replace(/\[(\d+)\]/g, '.$1').replace(/\//g, '.');
    return { file, path: rest };
  }
  function findingsFor(file, path) {
    if (!state.validation || !Array.isArray(state.validation.findings)) return [];
    const p = path.join('.');
    return state.validation.findings.filter((f) => {
      if (!f || !f.field) return false;
      const n = normalizeField(f.field);
      if (n.file && n.file !== file) return false;
      return n.path === p || n.path.startsWith(`${p}.`);
    });
  }
  function inlineFindings(file, path) {
    const list = findingsFor(file, path);
    if (!list.length) return null;
    return h('ul', { class: 'inline-findings' }, list.map((f) =>
      h('li', { class: f.severity === 'error' ? 'field-error' : 'field-help', text: `${(f.severity || 'info').toUpperCase()}: ${f.message || ''}` })));
  }

  // Structured controls --------------------------------------------
  function numField({ file, path, label, unit, integer, help }) {
    const v = docValue(file, path);
    const input = h('input', {
      class: 'input', type: 'text', inputmode: integer ? 'numeric' : 'decimal', spellcheck: 'false', autocomplete: 'off',
      value: v === undefined || v === null ? '' : (typeof v === 'object' ? JSON.stringify(v) : String(v)),
      placeholder: v === undefined ? 'not present' : '',
      disabled: !structuredReady(), 'data-key': `num:${file}|${path.join('.')}`,
    });
    const scalarKey = input.dataset.key;
    if (state.pendingScalars.has(scalarKey)) input.value = state.pendingScalars.get(scalarKey);
    input.addEventListener('input', () => { state.pendingScalars.set(scalarKey, input.value); updateDirtyUI(); });
    const err = h('span', { class: 'field-error', role: 'alert', hidden: true });
    input.addEventListener('change', () => {
      const raw = input.value.trim();
      err.hidden = true; input.classList.remove('invalid');
      if (raw === '') { showErr('Enter a value. To remove a key, use the native file editor.'); return; }
      const n = Number(raw);
      if (!isFinite(n) || !/^[-+]?(\d+\.?\d*|\.\d+)([eE][-+]?\d+)?$/.test(raw)) { showErr('Not a finite number.'); return; }
      if (integer && !Number.isSafeInteger(n)) { showErr('Must be an exactly representable integer.'); return; }
      const submitted = input.value;
      applyEdits([{ file, path, value: n }], `${file} ${path.join('.')}`).then(ok => {
        if (ok && state.pendingScalars.get(scalarKey) === submitted) state.pendingScalars.delete(scalarKey);
      });
    });
    function showErr(m) { err.textContent = m; err.hidden = false; input.classList.add('invalid'); }
    const fld = labeled(label, input, { unit, help, path: `${file} · ${path.join('.')}` });
    fld.appendChild(err);
    const inl = inlineFindings(file, path); if (inl) fld.appendChild(inl);
    return fld;
  }
  function textField({ file, path, label, help }) {
    const v = docValue(file, path);
    const input = h('input', {
      class: 'input', type: 'text', spellcheck: 'false', autocomplete: 'off',
      value: v === undefined || v === null ? '' : (typeof v === 'object' ? JSON.stringify(v) : String(v)),
      placeholder: v === undefined ? 'not present' : '',
      disabled: !structuredReady(), 'data-key': `text:${file}|${path.join('.')}`,
    });
    const scalarKey = input.dataset.key;
    if (state.pendingScalars.has(scalarKey)) input.value = state.pendingScalars.get(scalarKey);
    input.addEventListener('input', () => { state.pendingScalars.set(scalarKey, input.value); updateDirtyUI(); });
    input.addEventListener('change', () => {
      const submitted = input.value;
      applyEdits([{ file, path, value: submitted }], `${file} ${path.join('.')}`).then(ok => {
        if (ok && state.pendingScalars.get(scalarKey) === submitted) state.pendingScalars.delete(scalarKey);
      });
    });
    const fld = labeled(label, input, { help, path: `${file} · ${path.join('.')}` });
    const inl = inlineFindings(file, path); if (inl) fld.appendChild(inl);
    return fld;
  }
  function boolField({ file, path, label }) {
    const v = docValue(file, path);
    const id = uid('chk');
    const input = h('input', { type: 'checkbox', id, checked: v === true, disabled: !structuredReady(), 'data-key': `bool:${file}|${path.join('.')}` });
    input.addEventListener('change', () => {
      applyEdits([{ file, path, value: input.checked }], `${file} ${path.join('.')}`);
    });
    const note = (v !== true && v !== false) ? h('span', { class: 'field-help', text: v === undefined ? '(not present)' : `(current: ${display(v)})` }) : null;
    const wrap = h('div', { class: 'field' },
      h('div', { class: 'check' }, input, h('label', { for: id }, label, ' ', h('span', { class: 'field-help mono', text: `${file} · ${path.join('.')}` })), note));
    const inl = inlineFindings(file, path); if (inl) wrap.appendChild(inl);
    return wrap;
  }
  function jsonField({ file, path, label, help, rows = 8 }) {
    const v = docValue(file, path);
    const original = v === undefined ? '' : JSON.stringify(v, null, 2);
    const key = `${file}|${path.join('.')}`;
    const pending = state.pendingJson.get(key);
    const ta = h('textarea', {
      class: 'input code-area', rows, spellcheck: 'false', autocomplete: 'off', wrap: 'off',
      placeholder: v === undefined ? 'Not present in file. Enter JSON to create it.' : '',
      disabled: !structuredReady(), 'data-key': `json:${key}`,
    });
    ta.value = pending !== undefined ? pending : original;
    const err = h('span', { class: 'field-error', role: 'alert', hidden: true });
    const pendNote = h('span', { class: 'field-help', text: 'Unapplied edits — not yet in the draft.', hidden: true });
    const applyBtn = h('button', { type: 'button', class: 'btn btn-small', text: 'Apply to draft', disabled: true });
    const resetBtn = h('button', { type: 'button', class: 'btn btn-small btn-quiet', text: 'Reset', disabled: true });
    const sync = () => {
      const ch = ta.value !== original;
      if (ch) state.pendingJson.set(key, ta.value); else state.pendingJson.delete(key);
      applyBtn.disabled = !ch || !structuredReady(); resetBtn.disabled = !ch; pendNote.hidden = !ch;
      updateDirtyUI();
    };
    ta.addEventListener('input', sync);
    resetBtn.addEventListener('click', () => { ta.value = original; err.hidden = true; ta.classList.remove('invalid'); sync(); });
    applyBtn.addEventListener('click', () => {
      let value;
      const text = ta.value;
      try { value = JSON.parse(text); } catch (e) {
        err.textContent = `Invalid JSON: ${e.message}`; err.hidden = false; ta.classList.add('invalid'); return;
      }
      err.hidden = true; ta.classList.remove('invalid');
      state.pendingJson.delete(key);
      const caseId = state.saved.id; const epoch = state.editEpoch;
      applyEdits([{ file, path, value }], `${file} ${path.join('.')}`).then((ok) => {
        if (!ok && state.saved && state.saved.id === caseId && state.editEpoch === epoch) {
          if (!state.pendingJson.has(key)) state.pendingJson.set(key, text);
          renderInspector();
        }
      });
    });
    sync();
    const fld = labeled(label, ta, { help: help || 'Structured JSON view of the native value. All fields, including ones MSL does not recognise, are shown and kept.', path: `${file} · ${path.join('.')}` });
    fld.appendChild(err);
    fld.appendChild(h('div', { class: 'row-actions' }, applyBtn, resetBtn, pendNote));
    const inl = inlineFindings(file, path); if (inl) fld.appendChild(inl);
    return fld;
  }
  function summaryTable(list, preferred, maxRows = 200) {
    if (!Array.isArray(list) || !list.length) return null;
    const objs = list.filter((x) => x && typeof x === 'object' && !Array.isArray(x));
    if (!objs.length) return null;
    const keys = new Set();
    for (const o of objs.slice(0, 50)) Object.keys(o).forEach((k) => keys.add(k));
    let cols = preferred.filter((k) => keys.has(k));
    for (const k of keys) { if (cols.length >= 7) break; if (!cols.includes(k)) cols.push(k); }
    cols = cols.slice(0, 7);
    const body = objs.slice(0, maxRows).map((o, i) => h('tr', null, h('td', { class: 'num', text: String(i) }),
      cols.map((c) => h('td', { class: typeof o[c] === 'number' ? 'num' : '', text: o[c] === undefined ? '' : display(o[c]) }))));
    return h('div', null,
      h('div', { class: 'table-scroll' }, h('table', { class: 'data' },
        h('thead', null, h('tr', null, h('th', { text: '#' }), cols.map((c) => h('th', { text: c })))),
        h('tbody', null, body))),
      objs.length > maxRows ? h('p', { class: 'small muted', text: `Showing ${maxRows} of ${objs.length} entries.` }) : null,
      keys.size > cols.length ? h('p', { class: 'small muted', text: `Table shows ${cols.length} of ${keys.size} keys; the JSON editor shows all.` }) : null);
  }

  // ------------------------------------------------------------------
  // Rendering: header, library, workspace
  // ------------------------------------------------------------------
  function renderHeader() {
    const m = (state.boot && state.boot.machine) || {};
    $('machine-host').textContent = m.hostname || '—';
    $('machine-platform').textContent = m.platform || '—';
    $('machine-location').textContent = m.location || '—';
    $('machine-store').textContent = m.store || '—';
    $('machine-store').title = m.store || '';
    $('machine-host').title = m.hostname || '';
  }

  function renderPhases() {
    const ol = $('phase-list'); clear(ol);
    PHASES.forEach((p, i) => {
      ol.appendChild(h('li', {
        class: `phase-item${p.active ? ' active' : ''}`,
        'aria-current': p.active ? 'page' : null,
        'aria-disabled': p.active ? null : 'true',
        title: p.active ? 'Current workspace' : 'Planned for a later GUI phase',
      }, h('span', { class: 'phase-num', text: String(i + 1) }), h('span', { text: p.name }),
      p.active ? null : h('span', { class: 'phase-tag', text: 'later' })));
    });
  }

  function renderLibrary() {
    const list = $('case-list'); clear(list);
    const cases = (state.boot && Array.isArray(state.boot.cases)) ? state.boot.cases : [];
    const q = $('case-filter').value.trim().toLowerCase();
    const shown = cases.filter((c) => !q || String(c.name || '').toLowerCase().includes(q) || modeLabel(c.mode).toLowerCase().includes(q));
    $('case-count').textContent = String(cases.length);
    $('case-list-empty').hidden = cases.length > 0;
    for (const c of shown) {
      const current = state.saved && state.saved.id === c.id;
      const btn = h('button', { type: 'button', class: 'case-item', 'aria-current': current ? 'true' : 'false' },
        h('span', { class: 'case-name', text: c.name || '(unnamed)' }),
        h('span', { class: 'case-sub' },
          h('span', { text: modeLabel(c.mode) }),
          h('span', { text: `rev ${c.revision}` }),
          current && hasLocalEdits() ? h('span', { class: 'badge badge-warn', text: 'draft' }) : null));
      btn.title = `${c.name || ''}\nUpdated ${fmtTime(c.updated_at)}`;
      btn.addEventListener('click', () => openCase(c.id));
      list.appendChild(h('li', null, btn));
    }
    if (cases.length && !shown.length) list.appendChild(h('li', { class: 'small muted', text: 'No cases match the filter.' }));
    const cals = (state.boot && state.boot.calibrations) || [];
    const ps = (state.boot && state.boot.parameter_sets) || [];
    $('cal-summary').textContent = `${cals.length} calibration record${cals.length === 1 ? '' : 's'} · ${ps.length} manual parameter set${ps.length === 1 ? '' : 's'}`;
  }

  function renderAll() {
    renderHeader();
    renderLibrary();
    const has = !!state.saved;
    $('empty-state').hidden = has;
    $('case-workspace').hidden = !has;
    if (has) {
      renderModeSelector();
      renderBanners();
      updateDirtyUI();
      renderPreview();
    }
    renderTabs();
    renderInspector();
    renderValidation();
  }

  function updateDirtyUI() {
    if (!state.saved) { document.title = 'MSL — Case designer'; return; }
    const dirty = isDirty() || state.pendingScalars.size > 0 || state.pendingJson.size > 0;
    $('case-title').textContent = state.draft.name || '(unnamed)';
    $('case-title').title = state.draft.name || '';
    $('dirty-badge').hidden = !dirty;
    $('case-meta').textContent = `${modeLabel(state.saved.mode)} · revision ${state.saved.revision} · saved ${fmtTime(state.saved.updated_at)}`;
    $('btn-save').disabled = !dirty;
    $('btn-revert').disabled = !dirty;
    document.title = `${dirty ? '• ' : ''}${state.draft.name || 'Case'} — MSL`;
    renderLibrary();
    // Update doc-tab dirty dots if visible
    document.querySelectorAll('.doc-tab').forEach((b) => {
      const f = b.dataset.file;
      const dot = b.querySelector('.dot');
      if (dot) dot.hidden = !docDirty(f);
    });
  }

  function renderModeSelector() {
    const box = $('mode-options');
    const hadFocus = box.contains(document.activeElement);
    clear(box);
    if (hadFocus) setTimeout(() => { const r = box.querySelector('input:checked'); if (r) r.focus(); }, 0);
    const name = 'mode-radio';
    for (const id of MODE_ORDER) {
      const m = modeInfo(id);
      const input = h('input', { type: 'radio', name, value: id, checked: state.draft.mode === id, 'aria-label': m.label });
      input.addEventListener('change', () => { if (input.checked) changeMode(id); });
      const lab = h('label', { class: `mode-option${state.draft.mode === id ? ' checked' : ''}` },
        input,
        h('span', { class: 'mode-name', text: m.label }),
        h('span', { class: 'mode-flags' },
          h('span', { class: `flag${m.wind ? ' on' : ''}`, text: m.wind ? 'wind' : 'no wind' }),
          h('span', { class: `flag${m.water ? ' on' : ''}`, text: m.water ? 'water' : 'no water' }),
          h('span', { class: `flag${m.plants !== 'none' ? ' on' : ''}`, text: m.plants === 'none' ? 'no plants' : `${m.plants} plants` })));
      box.appendChild(lab);
    }
    const m = currentMode();
    const parts = [];
    parts.push(m.wind && m.water ? 'Sequential wind and water transport.' : m.wind ? 'Wind transport.' : 'Water transport.');
    parts.push(m.plants === 'none' ? 'No plants.' : m.plants === 'prescribed' ? 'Prescribed plants; growth disabled (native vegetation treatment).' : 'Growing plants with coupled subsurface hydrology (shared growing-plant engine).');
    if (m.id === 'syrup_leaf') parts.push('SYRUP–LEAF uses the same growing-plant engine as MAPLE–SYRUP–LEAF with a schedule containing no wind events.');
    if (state.saved && state.draft.mode !== state.saved.mode) parts.push(`Saved mode is ${modeLabel(state.saved.mode)}; switching modes keeps every document and re-validates.`);
    $('mode-detail').textContent = parts.join(' ');
  }

  async function changeMode(id) {
    if (!state.draft || state.draft.mode === id) return;
    state.draft.mode = id;
    renderModeSelector();
    renderTabs();
    renderInspector();
    renderBanners();
    afterDraftChange();
    renderPreview();
    notify('info', `Mode set to ${modeLabel(id)} in the draft. All input documents are kept; re-validating.`);
    await validateDraft();
  }

  function renderBanners() {
    const box = $('banners'); clear(box);
    if (!state.saved) return;
    if (state.templateNotice) {
      box.appendChild(h('div', { class: 'banner banner-warn', role: 'note' },
        h('p', null, h('strong', { text: 'Illustrative native input template. ' }),
          'This new case was created from the worker’s illustrative template. Its values are placeholders for authoring, not scientific defaults or recommendations; review every document before use.')));
    }
    if (state.conflict) {
      const c = state.conflict;
      box.appendChild(h('div', { class: 'banner banner-error', role: 'alert' },
        h('p', null, h('strong', { text: 'Save refused: the case changed on the worker. ' }),
          `Your draft (based on revision ${state.saved.revision}) is still here and has not been saved. ${c.message || ''}`),
        h('div', { class: 'banner-actions' },
          h('button', { type: 'button', class: 'btn btn-small btn-primary', text: 'Save draft as a new case…', onclick: saveDraftAsNewCase }),
          h('button', { type: 'button', class: 'btn btn-small', text: 'Copy current document to clipboard', onclick: copyActiveDoc }),
          h('button', { type: 'button', class: 'btn btn-small btn-danger', text: 'Load worker version (discard draft)', onclick: reloadFromServer }))));
    }
    const caps = (state.boot && state.boot.capabilities) || {};
    if (caps.native_validation === false) {
      box.appendChild(h('div', { class: 'banner banner-info', role: 'note' },
        h('p', { text: 'Native validation is not available on this worker. Validation results cannot establish that a case is valid for the native models.' })));
    }
  }

  // ------------------------------------------------------------------
  // Inspector
  // ------------------------------------------------------------------
  function visibleTabs() {
    if (!state.saved) return [];
    const m = currentMode();
    return TABS.filter((t) => !t.when || t.when(m));
  }
  function renderTabs() {
    const bar = $('inspector-tabs'); clear(bar);
    const tabs = visibleTabs();
    if (!tabs.find((t) => t.id === state.activeTab)) state.activeTab = 'case';
    tabs.forEach((t) => {
      const b = h('button', {
        type: 'button', class: 'tab', role: 'tab', id: `tab-${t.id}`,
        'aria-selected': state.activeTab === t.id ? 'true' : 'false',
        'aria-controls': 'inspector-body',
        tabindex: state.activeTab === t.id ? '0' : '-1',
        text: t.label,
      });
      b.addEventListener('click', () => selectTab(t.id));
      b.addEventListener('keydown', (ev) => {
        const i = tabs.findIndex((x) => x.id === t.id);
        let j = null;
        if (ev.key === 'ArrowRight') j = (i + 1) % tabs.length;
        else if (ev.key === 'ArrowLeft') j = (i - 1 + tabs.length) % tabs.length;
        else if (ev.key === 'Home') j = 0;
        else if (ev.key === 'End') j = tabs.length - 1;
        if (j !== null) { ev.preventDefault(); selectTab(tabs[j].id); const nb = $(`tab-${tabs[j].id}`); if (nb) nb.focus(); }
      });
      bar.appendChild(b);
    });
    $('inspector-body').setAttribute('aria-labelledby', `tab-${state.activeTab}`);
  }
  function selectTab(id) {
    state.activeTab = id;
    renderTabs();
    renderInspector();
  }

  function renderInspector() {
    const body = $('inspector-body');
    const scroll = body.scrollTop;
    const active = document.activeElement;
    const focusKey = active && body.contains(active) && active.dataset ? active.dataset.key : null;
    // Focus moved to another structured control while an edit was committing: restore it after re-render.
    const restore = () => {
      if (!focusKey) return;
      const el = Array.from(body.querySelectorAll('[data-key]')).find((x) => x.dataset.key === focusKey);
      if (el && !el.disabled) {
        if (state.pendingScalars.has(focusKey)) el.value = state.pendingScalars.get(focusKey);
        el.focus({ preventScroll: true });
      }
    };
    clear(body);
    if (!state.saved) {
      body.appendChild(h('div', { class: 'section' },
        h('h3', { text: 'No case open' }),
        h('p', { class: 'section-note', text: 'Create a case, import a native case, or choose one from the case library to edit its documents here.' })));
      return;
    }
    const panel = {
      case: panelCase, grid: panelGrid, terrain: panelTerrain, sediment: panelSediment,
      soil: panelSoil, plants: panelPlants, wind: panelWind, files: panelFiles, prov: panelProvenance,
    }[state.activeTab] || panelCase;
    if (state.activeTab !== 'files' && state.activeTab !== 'prov' && state.activeTab !== 'case') {
      const s = parseStatusBanner(); if (s) body.appendChild(s);
    }
    body.appendChild(panel());
    body.scrollTop = scroll;
    restore();
  }

  function parseStatusBanner() {
    if (state.parseError) {
      return h('div', { class: 'banner banner-error', role: 'alert' },
        h('p', { text: `Structured controls are unavailable because the documents could not be parsed: ${state.parseError.message}` }),
        h('div', { class: 'banner-actions' },
          h('button', { type: 'button', class: 'btn btn-small', text: 'Open native editor', onclick: () => selectTab('files') })));
    }
    if (!state.parsed) return h('div', { class: 'banner banner-info', role: 'status', text: 'Reading documents through the worker…' });
    return null;
  }

  function section(title, ...kids) {
    return h('section', { class: 'section' }, h('h3', null, title), ...kids);
  }
  function note(text) { return h('p', { class: 'section-note', text }); }
  function openDocButton(file, label) {
    return h('button', { type: 'button', class: 'btn btn-small btn-quiet', text: label || `Edit ${file} natively`, onclick: () => { state.activeDoc = file; selectTab('files'); } });
  }

  function panelCase() {
    const frag = h('div');
    const nameInput = h('input', { class: 'input', type: 'text', value: state.draft.name, autocomplete: 'off', maxlength: '200' });
    nameInput.addEventListener('input', () => { state.draft.name = nameInput.value; updateDirtyUI(); });
    const m = currentMode();
    frag.appendChild(section('Case',
      labeled('Case name', nameInput, { help: 'Display name stored with the case record (not inside native documents).' }),
      h('dl', { class: 'kv' },
        h('dt', { text: 'Mode (draft)' }), h('dd', { text: m.label }),
        h('dt', { text: 'Plants' }), h('dd', { text: m.plants }),
        h('dt', { text: 'Transport' }), h('dd', { text: [m.wind ? 'wind' : null, m.water ? 'water' : null].filter(Boolean).join(' then ') || '—' }))));
    const ps = parseStatusBanner();
    frag.appendChild(section('Location',
      ps,
      note('Latitude belongs to the MAPLE case document.'),
      numField({ file: 'case.yaml', path: ['location', 'latitude_deg'], label: 'Latitude', unit: 'degrees (native)' })));
    frag.appendChild(section('Documents for this mode',
      note('All authored native documents are kept for every mode. Documents not used by the selected mode are preserved unchanged and remain editable in Native files.'),
      h('ul', { class: 'small' }, FILES.map((f) => h('li', null,
        h('span', { class: 'mono', text: f }), ' — ',
        docUsedByMode(f, m) ? 'used by this mode' : 'preserved, not used by this mode',
        docDirty(f) ? ' · edited in draft' : '')))));
    return frag;
  }

  function panelGrid() {
    const f = 'case.yaml';
    const g = (k) => docValue(f, ['geometry', k]);
    const nx = g('nx'); const ny = g('ny'); const dx = g('dx_m'); const dy = g('dy_m'); const nz = docValue(f, ['topography', 'nz']); const dz = g('voxel_dz_m');
    let derived = 'Extent will be shown once nx, ny, dx_m and dy_m are numeric.';
    if ([nx, ny, dx, dy].every((v) => typeof v === 'number')) {
      derived = `Extent ${fmtNum(nx * dx)} m (x, east) × ${fmtNum(ny * dy)} m (y, north) · ${(nx * ny).toLocaleString()} surface cells`;
      if (typeof nz === 'number') derived += ` · ${(nx * ny * nz).toLocaleString()} voxels`;
      if (typeof nz === 'number' && typeof dz === 'number') derived += ` · voxel column ${fmtNum(nz * dz)} m`;
    }
    const lim = (state.boot && state.boot.limits) || {};
    const cellLimits = Object.entries(lim).filter(([k, v]) => /cell/i.test(k) && typeof v === 'number');
    return h('div', null,
      section('Grid geometry',
        note('Values in native units. Changing the grid is a scientific case change, not a resource budget.'),
        h('div', { class: 'field-grid' },
          numField({ file: f, path: ['geometry', 'nx'], label: 'nx', unit: 'cells', integer: true }),
          numField({ file: f, path: ['geometry', 'ny'], label: 'ny', unit: 'cells', integer: true }),
          numField({ file: f, path: ['geometry', 'dx_m'], label: 'dx', unit: 'm' }),
          numField({ file: f, path: ['geometry', 'dy_m'], label: 'dy', unit: 'm' }),
          numField({ file: f, path: ['topography', 'nz'], label: 'nz', unit: 'voxel layers', integer: true }),
          numField({ file: f, path: ['geometry', 'voxel_dz_m'], label: 'Voxel dz', unit: 'm' })),
        h('div', { class: 'derived', text: derived }),
        cellLimits.length ? h('p', { class: 'small muted', text: `Worker limits: ${cellLimits.map(([k, v]) => `${k} = ${fmtLimit(k, v)}`).join('; ')}` }) : null),
      section('Boundaries',
        jsonField({ file: f, path: ['geometry', 'boundary_x'], label: 'x boundary (native string or mapping)', rows: 3 }),
        jsonField({ file: f, path: ['geometry', 'boundary_y'], label: 'y boundary (native string or mapping)', rows: 3 }),
        note('Other native boundary and mask settings are edited in the native case document.'),
        openDocButton('case.yaml')),
      section('Full geometry block',
        jsonField({ file: f, path: ['geometry'], label: 'geometry', rows: 10 })));
  }

  function panelTerrain() {
    const f = 'case.yaml';
    return h('div', null,
      section('Topography',
        note('Terrain is defined natively. To use a terrain file, upload it under Provenance & assets, then reference its native path here or in the native editor.'),
        jsonField({ file: f, path: ['topography', 'base'], label: 'Base surface (topography.base)', rows: 6 }),
        numField({ file: f, path: ['topography', 'perturbation', 'relief_m'], label: 'Perturbation relief', unit: 'm' })),
      section('Full topography block',
        jsonField({ file: f, path: ['topography'], label: 'topography', rows: 12 })),
      section('Preview',
        note('The map and cross-section show a bounded native preview of the current draft; request it with Preview. MSL never draws synthesized terrain.'),
        h('button', { type: 'button', class: 'btn btn-small', text: 'Preview current draft', onclick: requestPreview })));
  }

  function panelSediment() {
    const f = 'case.yaml';
    const classes = docValue(f, ['grain_classes']);
    const fractions = docValue(f, ['grain_mixture', 'fractions']);
    let sumNote = null;
    if (fractions && typeof fractions === 'object' && !Array.isArray(fractions)) {
      const vals = Object.values(fractions).filter((v) => typeof v === 'number');
      if (vals.length) {
        const sum = vals.reduce((a, b) => a + b, 0);
        sumNote = h('p', { class: 'small muted', text: `Arithmetic sum of ${vals.length} listed numeric fractions: ${fmtNum(sum, 8)} (informational; native validation decides acceptability).` });
      }
    }
    return h('div', null,
      section('Grain classes',
        note('Class order and properties are native. Units follow the native field names.'),
        summaryTable(classes, ['class_id', 'diameter_m', 'particle_density_kg_m3', 'is_aggregate']),
        jsonField({ file: f, path: ['grain_classes'], label: 'grain_classes', rows: 10 })),
      section('Mixture',
        sumNote,
        jsonField({ file: f, path: ['grain_mixture', 'fractions'], label: 'grain_mixture.fractions', rows: 6 })),
      section('Stratigraphy and other sediment settings',
        note('Additional stratigraphy settings remain in the native case document.'),
        openDocButton('case.yaml')));
  }

  function panelSoil() {
    const f = 'water.yaml';
    const doc = state.parsed ? state.parsed[f] : undefined;
    const empty = state.parsed && (doc === null || doc === undefined || (typeof doc === 'object' && Object.keys(doc).length === 0));
    const edges = docValue(f, ['soil_layers', 'depth_edges_m']);
    return h('div', null,
      empty ? h('div', { class: 'banner banner-warn', role: 'note', text: 'water.yaml is empty or a draft. Author native soil and water values; MSL does not supply scientific defaults. Validation will report required fields.' }) : null,
      section('Soil layers (water.yaml)',
        Array.isArray(edges) ? h('div', { class: 'derived', text: `Depth edges (m): ${edges.map((e) => display(e)).join(', ')} → ${Math.max(0, edges.length - 1)} layer(s)` }) : null,
        jsonField({ file: f, path: ['soil_layers', 'depth_edges_m'], label: 'depth_edges_m (m)', rows: 3 }),
        jsonField({ file: f, path: ['soil_layers'], label: 'soil_layers (all native fields: theta_residual, theta_field_capacity, theta_saturation, diffusivity_m2_s, …)', rows: 12 })),
      section('Starting water',
        jsonField({ file: f, path: ['initial_theta'], label: 'initial_theta (volumetric, per layer)', rows: 4 })),
      section('Other water settings', openDocButton('water.yaml')));
  }

  function panelPlants() {
    const m = currentMode();
    const f = 'case.yaml';
    const plants = docValue(f, ['vegetation', 'plants']);
    const out = h('div', null,
      section(`Plants — ${m.plants}`,
        note(m.plants === 'prescribed'
          ? 'Prescribed plants are present; growth is disabled. The native vegetation treatment applies; MSL defines no burial, damage or mortality law.'
          : 'Growing plants: LEAF population inputs and species traits are configured in leaf.yaml. Native case vegetation imports use vegetation.leaf; avoid authoring two competing populations.'),
        textField({ file: f, path: ['vegetation', 'source'], label: 'vegetation.source' }),
        summaryTable(plants, ['id', 'species', 'x_m', 'y_m', 'height_m', 'semi_major_m', 'semi_minor_m', 'orientation_deg']),
        jsonField({ file: f, path: ['vegetation', 'plants'], label: 'vegetation.plants', rows: 10 })));
    if (m.growth) {
      const lf = 'leaf.yaml';
      const doc = state.parsed ? state.parsed[lf] : undefined;
      const empty = state.parsed && (doc === null || doc === undefined || (typeof doc === 'object' && Object.keys(doc).length === 0));
      out.appendChild(section('Growth (leaf.yaml)',
        empty ? h('div', { class: 'banner banner-warn', role: 'note', text: 'leaf.yaml is empty or a draft. Author native species and population values; MSL does not invent them.' }) : null,
        jsonField({ file: lf, path: ['species_catalog'], label: 'species_catalog', rows: 10 }),
        jsonField({ file: lf, path: ['population'], label: 'population', rows: 8 }),
        openDocButton('leaf.yaml')));
    }
    return out;
  }

  // ---------- Wind parameters / calibration ----------
  function calibrations() { return (state.boot && Array.isArray(state.boot.calibrations)) ? state.boot.calibrations : []; }
  function parameterSets() { return (state.boot && Array.isArray(state.boot.parameter_sets)) ? state.boot.parameter_sets : []; }
  function calLabel(c) { return `${c.name || '(unnamed)'} · ${c.status || 'status unknown'} · ${c.id}`; }

  function impactOnlyCallout() {
    return h('div', { class: 'callout' },
      h('p', null, h('strong', { text: 'Impact-only reduced wind. ' }),
        'The reduced editor offers u*it and C only. There is no manual u*ft field because the production impact_only approximation does not use the fluid threshold to activate this mode.'),
      h('p', { text: 'Local shear strictly above u*it can permit new reduced detachment, even from rest and below u*ft, subject to the other native detachment/supply conditions. At or below u*it the new reduced source is zero; existing mobile sediment still follows native routing and deposition. There is no separate fluid-initiation gate and no initiation/continuation hysteresis. The fluid threshold’s role in other native wind physics is unchanged.' }));
  }

  function panelWind() {
    const m = currentMode();
    const caps = (state.boot && state.boot.capabilities) || {};
    const out = h('div');
    if (m.wind && m.water) {
      out.appendChild(h('div', { class: 'banner banner-info', role: 'note' },
        h('p', { text: 'Persistent-water wind profile: wind treats the soil as dry regardless of soil moisture or surface water (temporary approximation; moisture suppression of entrainment is missing). Actual SYRUP water inventories are preserved, never reset.' })));
    }
    out.appendChild(section('Native wind model selection',
      note('Choose physics independently of parameter source. Attaching a manual set changes only reduced_detachment; it does not switch this model selection.'),
      jsonField({ file: 'model.yaml', path: ['aeolian_process_mode'], label: 'aeolian_process_mode (native block)', rows: 3 }),
      jsonField({ file: 'model.yaml', path: ['detachment_source'], label: 'detachment_source (native block)', rows: 3 })));
    const linkedPs = state.saved.parameter_set_id ? parameterSets().find((p) => p.id === state.saved.parameter_set_id) : null;
    const linkedCal = state.saved.calibration_id ? calibrations().find((c) => c.id === state.saved.calibration_id) : null;
    out.appendChild(section('Currently bound to this case (saved revision)',
      h('dl', { class: 'kv' },
        h('dt', { text: 'Calibration' }), h('dd', { text: state.saved.calibration_id ? (linkedCal ? calLabel(linkedCal) : `${state.saved.calibration_id} (record not in library list)`) : 'none' }),
        h('dt', { text: 'Manual parameter set' }), h('dd', { text: state.saved.parameter_set_id ? (linkedPs ? `${linkedPs.name} · ${linkedPs.id}` : `${state.saved.parameter_set_id} (record not in library list)`) : 'none' })),
      linkedPs ? paramValuesTable(linkedPs, 'Manual entry (user-prescribed)') : null));

    const choiceName = uid('src');
    const choices = [
      ['calibration', 'Saved calibration'],
      ['manual', 'Manual parameter set'],
      ['native', 'Native case values'],
    ];
    out.appendChild(section('Reduced-wind parameter source',
      note('This choice only changes which editor is displayed. It never rewrites YAML by itself.'),
      h('div', { class: 'choice-row', role: 'radiogroup', 'aria-label': 'Parameter source editor' },
        choices.map(([v, l]) => {
          const id = uid('src');
          const r = h('input', { type: 'radio', name: choiceName, id, value: v, checked: state.windSource === v });
          r.addEventListener('change', () => { if (r.checked) { state.windSource = v; renderInspector(); } });
          return h('label', { for: id }, r, l);
        }))));

    if (state.windSource === 'calibration') out.appendChild(calibrationSection());
    else if (state.windSource === 'manual') out.appendChild(manualSection(caps));
    else {
      out.appendChild(section('Native case values',
        note('The advanced native editor is the authoritative fallback. Reduced-wind settings authored in the native documents are used as written; MSL does not reinterpret them.'),
        h('div', { class: 'row-actions' }, openDocButton('model.yaml'), openDocButton('wind.yaml'))));
    }
    out.appendChild(section('Approximation', impactOnlyCallout()));
    return out;
  }

  function paramValuesTable(p, source) {
    const caps = (state.boot && state.boot.capabilities) || {};
    const reducedActive = docValue('model.yaml', ['detachment_source', 'mode']) === 'reduced';
    const used = !reducedActive ? 'stored; inactive until reduced wind is explicitly selected' : caps.manual_parameters ? 'native manual authoring reported available; confirm with validation' : 'pending native manual-parameter support — draft only, cannot pass validation';
    return h('div', { class: 'table-scroll' }, h('table', { class: 'data' },
      h('thead', null, h('tr', null, ['Parameter', 'Value', 'Units', 'Source', 'Native use'].map((t) => h('th', { text: t })))),
      h('tbody', null,
        h('tr', null, h('td', { text: 'u*it — impact threshold friction velocity' }), h('td', { class: 'num', text: display(p.impact_threshold_m_s) }), h('td', { text: 'm/s' }), h('td', { text: source }), h('td', { text: used })),
        h('tr', null, h('td', { text: 'C — reduced transport coefficient' }), h('td', { class: 'num', text: display(p.coefficient_c) }), h('td', { text: 'dimensionless' }), h('td', { text: source }), h('td', { text: used })))));
  }

  function calibrationSection() {
    const cals = calibrations();
    const sel = h('select', { class: 'input' }, h('option', { value: '', text: cals.length ? 'Choose a calibration record…' : 'No calibration records registered' }),
      cals.map((c) => h('option', { value: c.id, text: calLabel(c) })));
    sel.value = state.selectedCalibration;
    sel.addEventListener('change', () => { state.selectedCalibration = sel.value; renderInspector(); });
    const chosen = cals.find((c) => c.id === state.selectedCalibration);
    const sec = section('Saved calibration',
      note('Choosing reduced physics and applying a calibration are distinct. Preview checks the saved case revision through the native compatibility path; Apply creates a new case revision.'),
      labeled('Calibration record', sel),
      chosen ? calRecordDetails(chosen) : null,
      h('div', { class: 'row-actions' },
        h('button', { type: 'button', class: 'btn btn-small', text: 'Open calibration library…', onclick: openCalibrationLibrary })));
    if (chosen) {
      const pv = state.calPreview;
      const matches = pv && pv.caseId === state.saved.id && pv.revision === state.saved.revision && pv.calibrationId === chosen.id;
      const previewBtn = h('button', { type: 'button', class: 'btn btn-small', text: 'Preview native application', onclick: () => previewCalibration(chosen.id) });
      sec.appendChild(h('div', { class: 'row-actions' }, previewBtn,
        hasLocalEdits() ? h('span', { class: 'small muted', text: 'Unsaved edits will be saved first; preview uses the saved revision.' }) : null));
      if (matches) {
        const r = pv.result || {};
        const changes = Array.isArray(r.changes) ? r.changes : [];
        const box = h('div', { class: `banner ${r.compatible ? 'banner-ok' : 'banner-error'}`, role: 'status' },
          h('p', null, h('strong', { text: r.compatible ? 'Compatible with saved revision. ' : 'Not compatible. ' }), r.message ? String(r.message) : ''),
          h('p', { class: 'small mono', text: `preview_hash: ${display(r.preview_hash)}` }),
          changes.length ? h('div', null, h('p', { class: 'small', text: `Proposed changes (${changes.length}):` }),
            h('ul', { class: 'small' }, changes.slice(0, 200).map((c) => h('li', { class: 'mono', text: typeof c === 'string' ? c : JSON.stringify(c) })))) : h('p', { class: 'small', text: 'No document changes reported.' }),
          rawDetails('Full preview response', r));
        const canApply = r.compatible === true && !hasLocalEdits() && r.preview_hash !== undefined && r.preview_hash !== null;
        if (canApply) {
          box.appendChild(h('div', { class: 'banner-actions' },
            h('button', { type: 'button', class: 'btn btn-small btn-primary', text: 'Apply calibration (new revision)', onclick: () => applyCalibration(chosen.id, r.preview_hash) })));
        } else if (r.compatible === true && hasLocalEdits()) {
          box.appendChild(h('p', { class: 'small', text: 'The draft changed after preview. Save and preview again before applying.' }));
        }
        sec.appendChild(box);
      }
    }
    return sec;
  }

  function calRecordDetails(c) {
    return h('div', null,
      h('dl', { class: 'kv' },
        h('dt', { text: 'Record ID' }), h('dd', { class: 'mono', text: display(c.id) }),
        h('dt', { text: 'Native family / label' }), h('dd', { text: display(c.family_id) }),
        h('dt', { text: 'Status' }), h('dd', { text: display(c.status) }),
        h('dt', { text: 'Native application' }), h('dd', { text: c.native_supported === true ? 'supported by native report reader' : c.native_supported === false ? 'not supported natively (retained as evidence)' : 'unknown' }),
        c.reason ? h('dt', { text: 'Reason' }) : null, c.reason ? h('dd', { text: display(c.reason) }) : null),
      h('p', { class: 'small muted', text: 'A shared native label or family does not mean the same campaign. Imported reports are retained as recorded; they are never applied or refitted automatically.' }),
      rawDetails('All record fields (provenance)', c));
  }

  function rawDetails(label, obj) {
    return h('details', { class: 'raw' }, h('summary', { text: label }), h('pre', { text: JSON.stringify(obj, null, 2) }));
  }

  function manualSection(caps) {
    const sets = parameterSets();
    const sec = section('Manual parameter set');
    if (!caps.manual_parameters) {
      sec.appendChild(h('div', { class: 'banner banner-warn', role: 'note' },
        h('p', { text: 'Native manual-parameter authoring is pending on this worker. You can create prescribed sets and attach them to a draft case, but validation cannot pass until the native extension exists.' })));
    }
    if (Array.isArray(caps.details) && caps.details.length) {
      sec.appendChild(h('ul', { class: 'small muted' }, caps.details.map((d) => h('li', { text: String(d) }))));
    }
    sec.appendChild(note('Manual values are user-prescribed. They carry no measured acceptance, uncertainty or validity claim, even when prefilled from a calibration.'));
    if (sets.length) {
      sets.forEach((p) => {
        const bound = state.saved.parameter_set_id === p.id;
        sec.appendChild(h('div', { class: 'list-card' },
          h('header', null, h('span', { class: 'title', text: p.name || '(unnamed)' }),
            bound ? h('span', { class: 'badge badge-ok', text: 'bound to case' }) : null,
            h('span', { class: 'small muted mono', text: p.id })),
          h('p', { class: 'small', text: `C = ${display(p.coefficient_c)} (dimensionless) · u*it = ${display(p.impact_threshold_m_s)} m/s${p.parent_calibration_id ? ` · parent calibration ${p.parent_calibration_id}` : ''}` }),
          h('div', { class: 'row-actions' },
            bound ? null : h('button', { type: 'button', class: 'btn btn-small btn-primary', text: 'Attach to case (saves revision)', onclick: () => applyParameterSet(p.id) }),
            h('button', { type: 'button', class: 'btn btn-small', text: 'Prefill new set', onclick: () => openParameterSetDialog(p) }))));
      });
    } else {
      sec.appendChild(h('p', { class: 'small muted', text: 'No manual parameter sets yet.' }));
    }
    sec.appendChild(h('div', { class: 'row-actions' },
      h('button', { type: 'button', class: 'btn btn-small', text: 'New manual parameter set…', onclick: () => openParameterSetDialog(null) })));
    return sec;
  }

  function parameterSetForm(prefill) {
    const name = h('input', { class: 'input', type: 'text', autocomplete: 'off', value: prefill ? `${prefill.name || 'set'} (edited)` : '' });
    const c = h('input', { class: 'input', type: 'text', inputmode: 'decimal', spellcheck: 'false', autocomplete: 'off', value: prefill && prefill.coefficient_c !== undefined ? String(prefill.coefficient_c) : '' });
    const u = h('input', { class: 'input', type: 'text', inputmode: 'decimal', spellcheck: 'false', autocomplete: 'off', value: prefill && prefill.impact_threshold_m_s !== undefined ? String(prefill.impact_threshold_m_s) : '' });
    const parent = h('select', { class: 'input' }, h('option', { value: '', text: 'None' }),
      calibrations().map((cal) => h('option', { value: cal.id, text: calLabel(cal) })));
    if (prefill && prefill.parent_calibration_id) parent.value = prefill.parent_calibration_id;
    const el = h('div', null,
      labeled('Name', name),
      h('div', { class: 'field-grid' },
        labeled('C — reduced transport coefficient', c, { unit: 'dimensionless', help: 'Entered text is sent exactly as typed to preserve precision.' }),
        labeled('u*it — impact threshold friction velocity', u, { unit: 'm/s' })),
      labeled('Parent calibration (optional provenance link)', parent, { help: 'Records where values came from. The new set does not inherit the parent’s acceptance, uncertainty or validity.' }),
      impactOnlyCallout());
    return {
      el,
      read() {
        const nv = name.value.trim(); const cv = c.value.trim(); const uv = u.value.trim();
        if (!nv) throw new Error('Enter a name.');
        const numRe = /^[-+]?(\d+\.?\d*|\.\d+)([eE][-+]?\d+)?$/;
        if (!numRe.test(cv)) throw new Error('C must be a decimal number.');
        if (!numRe.test(uv)) throw new Error('u*it must be a decimal number in m/s.');
        const body = { name: nv, coefficient_c: cv, impact_threshold_m_s: uv };
        if (parent.value) body.parent_calibration_id = parent.value;
        return body;
      },
    };
  }

  async function openParameterSetDialog(prefill) {
    const form = parameterSetForm(prefill);
    const rec = await openModal({
      title: prefill ? 'New manual parameter set (prefilled)' : 'New manual parameter set',
      body: form.el,
      actions: [
        { label: 'Cancel' },
        { label: 'Create set', primary: true, run: async () => api('POST', '/api/parameters', form.read()) },
      ],
    });
    if (rec && typeof rec === 'object') {
      notify('success', `Manual parameter set “${rec.name || rec.id}” created. It is not attached to any case until you attach it.`);
      await refreshBootstrap();
    }
  }

  // ---------- Native files ----------
  let parseStatusEl = null;
  function updateParseStatus() {
    if (!parseStatusEl || !parseStatusEl.isConnected) return;
    clear(parseStatusEl);
    if (state.parsing) parseStatusEl.appendChild(h('span', { class: 'badge badge-info', text: 'Parsing…' }));
    else if (state.parseError) parseStatusEl.appendChild(h('span', { class: 'field-error', text: `Parse error: ${state.parseError.message}` }));
    else if (state.parsed) parseStatusEl.appendChild(h('span', { class: 'badge badge-ok', text: 'Parsed by worker' }));
  }

  function panelFiles() {
    const m = currentMode();
    const wrap = h('div');
    const tabs = h('div', { class: 'doc-tabs', role: 'group', 'aria-label': 'Native documents' });
    FILES.forEach((f) => {
      const used = docUsedByMode(f, m);
      const b = h('button', {
        type: 'button', class: `doc-tab${used ? '' : ' unused'}`, 'aria-pressed': state.activeDoc === f ? 'true' : 'false',
        title: used ? `${f} (used by ${m.label})` : `${f} (preserved; not used by ${m.label})`,
      }, f, h('span', { class: 'dot', hidden: !docDirty(f), 'aria-label': 'edited' }));
      b.dataset.file = f;
      b.addEventListener('click', () => { state.activeDoc = f; renderInspector(); });
      tabs.appendChild(b);
    });
    const f = state.activeDoc;
    const exists = Object.prototype.hasOwnProperty.call(state.draft.files, f);
    const ta = h('textarea', {
      class: 'input code-area yaml-editor', id: 'native-editor', spellcheck: 'false', autocomplete: 'off', autocapitalize: 'off', wrap: 'off',
      'aria-label': `Native YAML document ${f}`,
    });
    ta.value = exists ? state.draft.files[f] : '';
    ta.addEventListener('input', () => {
      const next = Object.assign({}, state.draft.files, { [f]: ta.value });
      setDraftFiles(next);
      scheduleParse();
    });
    ta.addEventListener('keydown', (ev) => {
      if (ev.key === 'Tab' && !ev.shiftKey && !ev.ctrlKey && !ev.metaKey && !ev.altKey) {
        // Insert two spaces; Esc then Tab leaves the editor.
        if (ta.dataset.escape === '1') { ta.dataset.escape = ''; return; }
        ev.preventDefault();
        const s = ta.selectionStart; const e = ta.selectionEnd;
        ta.setRangeText('  ', s, e, 'end');
        ta.dispatchEvent(new Event('input'));
      } else if (ev.key === 'Escape') {
        ta.dataset.escape = '1';
      } else {
        ta.dataset.escape = '';
      }
    });
    parseStatusEl = h('div', { class: 'row-actions', role: 'status' });
    const revertDoc = h('button', { type: 'button', class: 'btn btn-small', text: 'Revert this document', disabled: !docDirty(f) });
    revertDoc.addEventListener('click', async () => {
      if (!(await confirmDialog('Revert document?', `Discard draft edits to ${f} and restore the saved revision’s text?`, 'Revert', { danger: true }))) return;
      const next = Object.assign({}, state.draft.files);
      if (Object.prototype.hasOwnProperty.call(state.saved.files || {}, f)) next[f] = state.saved.files[f]; else delete next[f];
      setDraftFiles(next);
      renderInspector();
      parseDraft();
    });
    wrap.appendChild(section('Native documents',
      note('Authoritative native input. Structured controls edit these documents through the worker, which keeps unedited text unchanged. Tab inserts spaces; press Esc then Tab to leave the editor.'),
      tabs,
      used(f, m) ? null : h('div', { class: 'banner banner-info', role: 'note', text: `${f} is preserved but not used by ${m.label}.` }),
      exists ? null : h('p', { class: 'small muted', text: `${f} is not present in this case; typing here creates it in the draft.` }),
      ta,
      parseStatusEl,
      h('div', { class: 'row-actions' },
        h('button', { type: 'button', class: 'btn btn-small', text: 'Parse now', onclick: () => parseDraft() }),
        revertDoc,
        h('button', { type: 'button', class: 'btn btn-small btn-quiet', text: 'Copy to clipboard', onclick: copyActiveDoc }))));
    updateParseStatus();
    return wrap;
    function used(file, mode) { return docUsedByMode(file, mode); }
  }

  async function copyActiveDoc() {
    const f = state.activeDoc;
    const text = state.draft && state.draft.files[f] !== undefined ? state.draft.files[f] : '';
    try {
      await navigator.clipboard.writeText(text);
      notify('success', `Copied draft ${f} to the clipboard.`);
    } catch (e) {
      notify('error', `Clipboard not available (${e && e.message ? e.message : 'denied'}). Select the text in the native editor and copy manually.`);
    }
  }

  // ---------- Provenance & assets ----------
  function panelProvenance() {
    const c = state.saved;
    const m = (state.boot && state.boot.machine) || {};
    const out = h('div');
    out.appendChild(section('Case identity',
      h('dl', { class: 'kv' },
        h('dt', { text: 'Case ID' }), h('dd', { class: 'mono', text: display(c.id) }),
        h('dt', { text: 'Revision' }), h('dd', { text: display(c.revision) }),
        h('dt', { text: 'Revision ID' }), h('dd', { class: 'mono', text: display(c.revision_id) }),
        h('dt', { text: 'Saved' }), h('dd', { text: fmtTime(c.updated_at) || '—' }),
        h('dt', { text: 'Saved mode' }), h('dd', { text: modeLabel(c.mode) }),
        h('dt', { text: 'Calibration' }), h('dd', { class: 'mono', text: c.calibration_id || 'none' }),
        h('dt', { text: 'Parameter set' }), h('dd', { class: 'mono', text: c.parameter_set_id || 'none' }),
        h('dt', { text: 'Stored on' }), h('dd', { text: `${m.hostname || 'worker'} (${m.location || 'location unknown'})` }),
        h('dt', { text: 'Case store' }), h('dd', { class: 'mono', text: m.store || '—' })),
      note('A case is an editable template. Runs (later phases) keep their own immutable copy of the resolved case.')));

    const assets = Array.isArray(c.assets) ? c.assets : [];
    const assetSec = section(`Assets on the worker (${assets.length})`,
      note('Assets are stored with the case on the worker. Reference an asset from a native document by its native path.'));
    if (assets.length) {
      assetSec.appendChild(h('div', { class: 'table-scroll' }, h('table', { class: 'data' },
        h('thead', null, h('tr', null, h('th', { text: 'Native path' }), h('th', { text: 'Size' }), h('th', { text: 'SHA-256' }))),
        h('tbody', null, assets.map((a) => h('tr', null,
          h('td', { class: 'mono', text: display(a.name) }),
          h('td', { class: 'num', text: typeof a.bytes === 'number' ? fmtBytes(a.bytes) : display(a.bytes) }),
          h('td', { class: 'mono', text: display(a.sha256) })))))));
    }
    assetSec.appendChild(assetUploadForm());
    out.appendChild(assetSec);

    const v = state.validation;
    if (v) {
      out.appendChild(section(`Native data (${validationCurrent() ? 'current draft' : 'from an earlier draft'})`,
        nativeStatus(v.native),
        v.source_identity !== undefined ? rawDetails('Source identity', v.source_identity) : null,
        v.resolved_config !== undefined ? rawDetails('Resolved native configuration', v.resolved_config) : null));
    } else {
      out.appendChild(section('Native data', note('Validate the draft to see resolved native configuration, native status and source identity.')));
    }
    return out;
  }

  function limitValue(re) {
    const lim = (state.boot && state.boot.limits) || {};
    const hits = Object.entries(lim).filter(([k, v]) => re.test(k) && typeof v === 'number');
    return hits;
  }

  function assetUploadForm() {
    const fileInput = h('input', { type: 'file', class: 'input' });
    const nameInput = h('input', { class: 'input mono', type: 'text', autocomplete: 'off', spellcheck: 'false', placeholder: 'source/terrain.tif' });
    const budget = limitValue(/(asset|upload|request|body).*bytes|bytes.*(asset|upload|request|body)/i);
    const info = h('p', { class: 'small muted', text: budget.length ? `Worker budgets: ${budget.map(([k, v]) => `${k} = ${fmtLimit(k, v)}`).join('; ')} (base64 upload adds about one third).` : 'Upload size limits are enforced by the worker; see Service limits.' });
    fileInput.addEventListener('change', () => {
      const f = fileInput.files && fileInput.files[0];
      if (f && !nameInput.value) nameInput.value = `source/${f.name}`;
    });
    const btn = h('button', { type: 'button', class: 'btn btn-small btn-primary', text: 'Upload asset' });
    btn.addEventListener('click', async () => {
      const f = fileInput.files && fileInput.files[0];
      const name = nameInput.value.trim();
      if (!f) { notify('warn', 'Choose a file to upload.'); return; }
      if (!name) { notify('warn', 'Enter the relative native path for the asset.'); return; }
      if (name.startsWith('/') || /(^|\/)\.\.(\/|$)/.test(name)) { notify('warn', 'Use a relative path without “..”.'); return; }
      btn.disabled = true;
      try {
        const data = await fileToBase64(f);
        const gen = state.gen;
        const c = await api('POST', `/api/cases/${enc(state.saved.id)}/assets`, { name, data_base64: data, base_revision: state.saved.revision });
        if (gen !== state.gen) return;
        const dirty = isDirty() || state.pendingJson.size > 0 || state.pendingScalars.size > 0;
        loadCase(c, { keepAnalysis: true, rebaseDraft: dirty });
        notify('success', `Uploaded ${name} (${fmtBytes(f.size)}) as revision ${c.revision}. Documents unchanged${dirty ? '; your unsaved draft is kept' : ''}.`);
      } catch (e) {
        if (e.status === 409) handleConflict(e); else reportError('Asset upload failed', e);
      } finally { btn.disabled = false; }
    });
    return h('div', { class: 'list-card' },
      h('h3', { text: 'Upload asset from this computer' }),
      labeled('File', fileInput),
      labeled('Native relative path on worker', nameInput, { help: 'Kept exactly as entered (relative, not flattened). After upload, reference it in the native editor.' }),
      info,
      h('div', { class: 'row-actions' }, btn));
  }

  function fileToBase64(file) {
    return new Promise((resolve, reject) => {
      const r = new FileReader();
      r.onerror = () => reject(new Error(`Could not read ${file.name}`));
      r.onload = () => {
        const s = String(r.result || '');
        const i = s.indexOf(',');
        resolve(i >= 0 ? s.slice(i + 1) : '');
      };
      r.readAsDataURL(file);
    });
  }

  // ------------------------------------------------------------------
  // Validation area
  // ------------------------------------------------------------------
  function nativeStatus(native) {
    if (!native || typeof native !== 'object') return null;
    const box = h('div', { class: 'native-status' });
    for (const k of ['maple', 'syrup', 'leaf', ...Object.keys(native).filter((x) => !['maple', 'syrup', 'leaf'].includes(x))]) {
      const n = native[k];
      if (!n) continue;
      const st = String(n.status || 'unknown');
      const cls = /^(ok|valid|validated|pass|passed)$/i.test(st) ? 'badge-ok' : /error|invalid|fail|refused/i.test(st) ? 'badge-error' : /pending|unsupported|unavailable|not/i.test(st) ? 'badge-warn' : 'badge-info';
      const b = h('span', { class: `badge ${cls}`, text: `${k.toUpperCase()}: ${st}` });
      const extra = Object.entries(n).filter(([kk]) => kk !== 'status').map(([kk, vv]) => `${kk}: ${display(vv)}`).join('\n');
      if (extra) b.title = extra;
      box.appendChild(b);
    }
    return box;
  }

  function hasPendingNative(v) {
    if (!v || !v.native || typeof v.native !== 'object') return false;
    return Object.values(v.native).some((n) => n && /pending|unsupported|unavailable|not_|skipped/i.test(String(n.status || '')));
  }

  function renderValidation() {
    const body = $('validation-body'); clear(body);
    const badge = $('validation-state');
    badge.className = 'badge'; badge.textContent = '';
    if (!state.saved) { body.appendChild(h('p', { class: 'small muted', text: 'Open a case to validate it.' })); return; }
    const v = state.validation;
    const current = validationCurrent();
    const btn = h('button', { type: 'button', class: 'btn btn-small', text: state.validating ? 'Validating…' : 'Validate draft', disabled: state.validating, onclick: validateDraft });
    if (state.validating) { badge.className = 'badge badge-info'; badge.textContent = 'Validating…'; }
    if (!v) {
      if (!state.validating) { badge.textContent = 'Not validated'; }
      body.appendChild(h('p', { class: 'small muted', text: 'Validation checks the current draft through the worker. It never saves.' }));
      body.appendChild(h('div', { class: 'row-actions' }, btn));
      return;
    }
    const caps = (state.boot && state.boot.capabilities) || {};
    if (!state.validating) {
      if (!current) { badge.className = 'badge badge-warn'; badge.textContent = 'Outdated — draft changed'; }
      else if (v.valid === true && (hasPendingNative(v) || caps.native_validation === false)) { badge.className = 'badge badge-warn'; badge.textContent = 'No errors · native checks pending'; }
      else if (v.valid === true) { badge.className = 'badge badge-ok'; badge.textContent = 'Valid'; }
      else { badge.className = 'badge badge-error'; badge.textContent = 'Not valid'; }
    }
    const findings = Array.isArray(v.findings) ? v.findings : [];
    const counts = { error: 0, warning: 0, info: 0 };
    findings.forEach((f) => { if (f && counts[f.severity] !== undefined) counts[f.severity]++; });
    body.appendChild(h('div', { class: 'row-actions' }, btn,
      h('span', { class: 'small muted', text: `${counts.error} error(s) · ${counts.warning} warning(s) · ${counts.info} info` })));
    const ns = nativeStatus(v.native); if (ns) body.appendChild(ns);
    const list = h('ul', { class: 'finding-list' });
    findings.forEach((f) => {
      if (!f) return;
      const sev = ['error', 'warning', 'info'].includes(f.severity) ? f.severity : 'info';
      const kids = [h('span', { class: 'sev', text: sev }), h('span', { text: f.message || '' }), f.field ? h('span', { class: 'ffield', text: String(f.field) }) : null];
      const item = f.field
        ? h('button', { type: 'button', class: `finding ${sev}`, title: 'Show in native editor' }, kids)
        : h('div', { class: `finding ${sev}` }, kids);
      if (f.field) item.addEventListener('click', () => focusField(String(f.field)));
      list.appendChild(h('li', null, item));
    });
    body.appendChild(list);
    if (!findings.length) body.appendChild(h('p', { class: 'small muted', text: 'No findings reported.' }));
  }

  async function validateDraft() {
    if (!state.saved || state.validating || !(await flushStructuredEdits())) return;
    const gen = state.gen;
    const files = state.draft.files; const mode = state.draft.mode;
    state.validating = true; renderValidation();
    try {
      const r = await api('POST', `/api/cases/${enc(state.saved.id)}/validate`, { files, mode });
      if (gen !== state.gen) return;
      state.validation = r || { valid: false, findings: [] };
      state.validationRef = { files, mode };
      const errs = (Array.isArray(r && r.findings) ? r.findings : []).filter((f) => f && f.severity === 'error').length;
      notify(r && r.valid === true && errs === 0 ? 'success' : 'warn',
        r && r.valid === true ? 'Validation reported no blocking errors (draft not saved).' : `Validation found problems (${errs} error(s)). Draft not saved.`);
    } catch (e) {
      if (gen === state.gen) reportError('Validation request failed', e);
    } finally {
      if (gen === state.gen) state.validating = false;
      renderValidation();
      if (state.activeTab !== 'files') renderInspector();
    }
  }

  function focusField(field) {
    const n = normalizeField(field);
    const tokens = n.path.split('.').filter((t) => t && !/^\d+$/.test(t));
    let file = n.file;
    if (!file) {
      const first = tokens[0] || '';
      if (['soil_layers', 'initial_theta'].includes(first)) file = 'water.yaml';
      else if (['species_catalog', 'population'].includes(first)) file = 'leaf.yaml';
      else {
        file = FILES.find((f) => locateInText(state.draft.files[f] || '', tokens) !== null) || 'case.yaml';
      }
    }
    state.activeDoc = file;
    selectTab('files');
    const ta = $('native-editor');
    if (!ta) return;
    const loc = locateInText(ta.value, tokens);
    ta.focus();
    if (loc) {
      ta.setSelectionRange(loc.start, loc.end);
      const lh = parseFloat(getComputedStyle(ta).lineHeight) || 18;
      ta.scrollTop = Math.max(0, loc.line * lh - ta.clientHeight / 3);
    } else {
      notify('info', `Could not locate “${field}” in ${file}; the key may be missing.`);
    }
  }
  function locateInText(text, tokens) {
    if (!tokens.length) return null;
    const lines = text.split('\n');
    let idx = 0; let found = -1;
    for (const tok of tokens) {
      const esc = tok.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
      const re = new RegExp(`^\\s*(-\\s+)?["']?${esc}["']?\\s*:`);
      let hit = -1;
      for (let i = idx; i < lines.length; i++) if (re.test(lines[i])) { hit = i; break; }
      if (hit < 0) break;
      found = hit; idx = hit + 1;
    }
    if (found < 0) return null;
    let start = 0;
    for (let i = 0; i < found; i++) start += lines[i].length + 1;
    return { start, end: start + lines[found].length, line: found };
  }

  // ------------------------------------------------------------------
  // Preview (map + cross-section)
  // ------------------------------------------------------------------
  async function requestPreview() {
    if (!state.saved || state.previewing || !(await flushStructuredEdits())) return;
    const gen = state.gen;
    const files = state.draft.files; const mode = state.draft.mode;
    state.previewing = true;
    $('btn-preview').disabled = true;
    $('map-empty').textContent = 'Requesting bounded native preview…';
    try {
      const r = await api('POST', `/api/cases/${enc(state.saved.id)}/preview`, { files, mode });
      if (gen !== state.gen) return;
      state.preview = r || { available: false, reason: 'Empty response' };
      state.previewRef = { files, mode };
      const ny = Array.isArray(r && r.elevation_m) ? r.elevation_m.length : 0;
      state.row = ny ? Math.min(Math.max(0, state.row || Math.floor(ny / 2)), ny - 1) : 0;
      if (r && r.available === false) notify('warn', `Preview unavailable: ${r.reason || 'no reason given'}`);
    } catch (e) {
      if (gen === state.gen) reportError('Preview request failed', e);
    } finally {
      if (gen === state.gen) state.previewing = false;
      $('btn-preview').disabled = state.previewing;
      if (gen === state.gen) renderPreview();
    }
  }

  function updatePreviewStale() {
    $('preview-stale').hidden = !(state.preview && !previewCurrent());
  }

  function previewGrid() {
    const p = state.preview;
    if (!p || p.available === false || !Array.isArray(p.elevation_m) || !p.elevation_m.length) return null;
    const E = p.elevation_m;
    const ny = E.length;
    const nx = Array.isArray(E[0]) ? E[0].length : 0;
    if (!nx) return null;
    const stride = typeof p.stride === 'number' && p.stride > 0 ? p.stride : 1;
    const dxs = (typeof p.dx_m === 'number' ? p.dx_m : 1) * stride;
    const dys = (typeof p.dy_m === 'number' ? p.dy_m : 1) * stride;
    const coordsOk = Array.isArray(p.x_m) && p.x_m.length === nx && Array.isArray(p.y_m) && p.y_m.length === ny;
    const xs = coordsOk ? p.x_m : Array.from({ length: nx }, (_, i) => i * dxs);
    const ys = coordsOk ? p.y_m : Array.from({ length: ny }, (_, i) => i * dys);
    const sx = nx > 1 ? (xs[nx - 1] - xs[0]) / (nx - 1) : dxs;
    const sy = ny > 1 ? (ys[ny - 1] - ys[0]) / (ny - 1) : dys;
    let min = Infinity; let max = -Infinity;
    for (const row of E) for (const v of (row || [])) if (typeof v === 'number' && isFinite(v)) { if (v < min) min = v; if (v > max) max = v; }
    return {
      E, nx, ny, xs, ys, sx: sx || dxs || 1, sy: sy || dys || 1, stride, min, max, coordsOk,
      xmin: Math.min(xs[0], xs[nx - 1]) - Math.abs(sx || dxs) / 2,
      xmax: Math.max(xs[0], xs[nx - 1]) + Math.abs(sx || dxs) / 2,
      ymin: Math.min(ys[0], ys[ny - 1]) - Math.abs(sy || dys) / 2,
      ymax: Math.max(ys[0], ys[ny - 1]) + Math.abs(sy || dys) / 2,
    };
  }

  function rampColor(t) {
    if (!isFinite(t)) t = 0;
    t = Math.min(1, Math.max(0, t));
    for (let i = 1; i < COLOR_STOPS.length; i++) {
      const [t1, c1] = COLOR_STOPS[i];
      const [t0, c0] = COLOR_STOPS[i - 1];
      if (t <= t1) {
        const u = (t - t0) / (t1 - t0 || 1);
        return [c0[0] + (c1[0] - c0[0]) * u, c0[1] + (c1[1] - c0[1]) * u, c0[2] + (c1[2] - c0[2]) * u];
      }
    }
    return COLOR_STOPS[COLOR_STOPS.length - 1][1];
  }

  function setupCanvas(cv) {
    const wrap = cv.parentElement;
    const W = Math.max(50, wrap.clientWidth); const H = Math.max(50, wrap.clientHeight);
    const dpr = window.devicePixelRatio || 1;
    cv.width = Math.round(W * dpr); cv.height = Math.round(H * dpr);
    const ctx = cv.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, W, H);
    return { ctx, W, H };
  }

  function plantsShown() {
    const p = state.preview;
    return currentMode().plants !== 'none' && p && Array.isArray(p.plants) ? p.plants.filter((q) => q && typeof q.x_m === 'number' && typeof q.y_m === 'number') : [];
  }

  function renderPreview() {
    if (!state.saved) return;
    const p = state.preview;
    const g = previewGrid();
    const mapEmpty = $('map-empty'); const xsEmpty = $('xs-empty');
    const findings = $('preview-findings'); clear(findings);
    $('legend-plants').textContent = '';
    updatePreviewStale();
    const slider = $('row-slider');
    if (!g) {
      state.mapGeom = null;
      setupCanvas($('map-canvas')); setupCanvas($('xs-canvas'));
      $('map-legend').hidden = true;
      $('map-readout').textContent = '';
      $('preview-label').textContent = '';
      slider.disabled = true; slider.max = '0'; $('row-output').textContent = '';
      $('xs-note').textContent = '';
      if (state.previewing) mapEmpty.textContent = 'Requesting bounded native preview…';
      else if (!p) mapEmpty.textContent = 'No preview yet. Choose Preview to request a bounded native preview of the current draft. Nothing is simulated.';
      else if (p.available === false) mapEmpty.textContent = `Preview unavailable: ${p.reason || 'no reason given by the worker'}`;
      else mapEmpty.textContent = 'Preview response contained no elevation grid.';
      xsEmpty.textContent = p && p.available === false ? 'No cross-section without a preview.' : 'Cross-section appears after a preview.';
      if (p && Array.isArray(p.findings)) appendPreviewFindings(findings, p.findings);
      return;
    }
    mapEmpty.textContent = ''; xsEmpty.textContent = '';
    $('preview-label').textContent = `${p.label ? `${p.label} · ` : ''}${g.nx}×${g.ny} preview cells${g.stride > 1 ? ` (stride ${g.stride})` : ''}${typeof p.nx === 'number' && typeof p.ny === 'number' ? ` of native ${p.nx}×${p.ny}` : ''}`;
    if (!g.coordsOk) findings.appendChild(h('li', { class: 'small field-error', text: 'Preview coordinate arrays did not match the grid shape; axes use dx/dy × stride from the origin instead.' }));
    slider.disabled = false;
    slider.max = String(g.ny - 1);
    if (state.row > g.ny - 1) state.row = g.ny - 1;
    slider.value = String(state.row);
    drawMap(g);
    drawXS(g);
    if (Array.isArray(p.findings)) appendPreviewFindings(findings, p.findings);
  }
  function appendPreviewFindings(list, arr) {
    arr.forEach((f) => {
      if (!f) return;
      const sev = ['error', 'warning', 'info'].includes(f.severity) ? f.severity : 'info';
      list.appendChild(h('li', null, h('div', { class: `finding ${sev}` },
        h('span', { class: 'sev', text: sev }), h('span', { text: typeof f === 'string' ? f : (f.message || JSON.stringify(f)) }),
        f.field ? h('span', { class: 'ffield', text: String(f.field) }) : null)));
    });
  }

  function niceTicks(a, b, n) {
    const span = b - a;
    if (!(span > 0)) return [a];
    const raw = span / n;
    const mag = Math.pow(10, Math.floor(Math.log10(raw)));
    const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => span / s <= n) || mag * 10;
    const out = [];
    for (let v = Math.ceil(a / step) * step; v <= b + step * 1e-9; v += step) out.push(Number(v.toPrecision(12)));
    return out;
  }

  function drawMap(g) {
    const cv = $('map-canvas');
    const { ctx, W, H } = setupCanvas(cv);
    const ml = 58; const mr = 14; const mt = 12; const mb = 36;
    const wx = g.xmax - g.xmin; const wy = g.ymax - g.ymin;
    const scale = Math.min((W - ml - mr) / wx, (H - mt - mb) / wy);
    if (!(scale > 0) || !isFinite(scale)) return;
    const pw = wx * scale; const ph = wy * scale;
    const ox = ml + (W - ml - mr - pw) / 2; const oy = mt + (H - mt - mb - ph) / 2;
    state.mapGeom = { g, ox, oy, scale, pw, ph };
    // Raster (row 0 = south → bottom of image). Image column order follows x ascending.
    const off = document.createElement('canvas');
    off.width = g.nx; off.height = g.ny;
    const octx = off.getContext('2d');
    const img = octx.createImageData(g.nx, g.ny);
    const span = g.max - g.min;
    const xAsc = g.xs[g.nx - 1] >= g.xs[0]; const yAsc = g.ys[g.ny - 1] >= g.ys[0];
    const L = [-1, 1, 1.4]; const ln = Math.hypot(...L);
    for (let r = 0; r < g.ny; r++) {
      const row = g.E[r] || [];
      const ir = yAsc ? g.ny - 1 - r : r;
      for (let c = 0; c < g.nx; c++) {
        const ic = xAsc ? c : g.nx - 1 - c;
        const o = (ir * g.nx + ic) * 4;
        const v = row[c];
        if (typeof v !== 'number' || !isFinite(v)) { img.data[o + 3] = 0; continue; }
        const t = span > 0 ? (v - g.min) / span : 0.5;
        const col = rampColor(t);
        // simple hillshade from the north-west for legibility only
        const zl = num(row[c - 1], v); const zr = num(row[c + 1], v);
        const zd = num((g.E[r - 1] || [])[c], v); const zu = num((g.E[r + 1] || [])[c], v);
        const dzdx = (zr - zl) / (2 * Math.abs(g.sx)); const dzdy = (zu - zd) / (2 * Math.abs(g.sy));
        const nlen = Math.hypot(dzdx, dzdy, 1);
        const shade = Math.max(0, (-dzdx * L[0] - dzdy * L[1] + L[2]) / (nlen * ln));
        const k = 0.62 + 0.38 * shade;
        img.data[o] = col[0] * k; img.data[o + 1] = col[1] * k; img.data[o + 2] = col[2] * k; img.data[o + 3] = 255;
      }
    }
    octx.putImageData(img, 0, 0);
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(off, ox, oy, pw, ph);
    ctx.strokeStyle = '#8f887a'; ctx.lineWidth = 1;
    ctx.strokeRect(ox + 0.5, oy + 0.5, pw - 1, ph - 1);

    // Axes
    ctx.fillStyle = '#3c4a53'; ctx.font = '11px system-ui, sans-serif';
    ctx.textAlign = 'center'; ctx.textBaseline = 'top';
    for (const t of niceTicks(g.xmin, g.xmax, Math.max(2, Math.floor(pw / 90)))) {
      const px = ox + (t - g.xmin) * scale;
      ctx.fillRect(px, oy + ph, 1, 4);
      ctx.fillText(fmtNum(t), px, oy + ph + 6);
    }
    ctx.fillText('x (m, east →)', ox + pw / 2, oy + ph + 20);
    ctx.textAlign = 'right'; ctx.textBaseline = 'middle';
    for (const t of niceTicks(g.ymin, g.ymax, Math.max(2, Math.floor(ph / 60)))) {
      const py = oy + (g.ymax - t) * scale;
      ctx.fillRect(ox - 4, py, 4, 1);
      ctx.fillText(fmtNum(t), ox - 6, py);
    }
    ctx.save(); ctx.translate(12, oy + ph / 2); ctx.rotate(-Math.PI / 2);
    ctx.textAlign = 'center'; ctx.fillText('y (m, north ↑)', 0, 0); ctx.restore();

    // Plants (only for modes with plants)
    const plants = plantsShown();
    if (plants.length) {
      ctx.save();
      ctx.beginPath(); ctx.rect(ox, oy, pw, ph); ctx.clip();
      ctx.fillStyle = 'rgba(31, 80, 55, 0.35)'; ctx.strokeStyle = 'rgba(20, 52, 36, 0.9)'; ctx.lineWidth = 1;
      for (const q of plants) {
        const px = ox + (q.x_m - g.xmin) * scale; const py = oy + (g.ymax - q.y_m) * scale;
        const a = Math.max(1.5, num(q.semi_major_m, 0) * scale); const b = Math.max(1.5, num(q.semi_minor_m, num(q.semi_major_m, 0)) * scale);
        const rot = (num(q.orientation_deg, 0) - 90) * Math.PI / 180;
        ctx.beginPath(); ctx.ellipse(px, py, a, b, rot, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
      }
      ctx.restore();
      $('legend-plants').textContent = `· ${plants.length} plant${plants.length === 1 ? '' : 's'} (ellipses; orientation clockwise from north)`;
    } else if (currentMode().plants === 'none' && state.preview && Array.isArray(state.preview.plants) && state.preview.plants.length) {
      $('legend-plants').textContent = `· ${state.preview.plants.length} plant entries not shown (${currentMode().label} has no plants)`;
    }

    // Selected row
    const yr = g.ys[state.row];
    if (typeof yr === 'number') {
      const py = oy + (g.ymax - yr) * scale;
      ctx.strokeStyle = 'rgba(29, 116, 115, 0.95)'; ctx.lineWidth = 2; ctx.setLineDash([6, 4]);
      ctx.beginPath(); ctx.moveTo(ox, py); ctx.lineTo(ox + pw, py); ctx.stroke(); ctx.setLineDash([]);
    }
    $('map-legend').hidden = false;
    $('legend-min').textContent = isFinite(g.min) ? `${fmtNum(g.min)} m` : '—';
    $('legend-max').textContent = isFinite(g.max) ? `${fmtNum(g.max)} m` : '—';
    cv.setAttribute('aria-label', `Terrain elevation preview, ${g.nx} by ${g.ny} cells, elevation ${fmtNum(g.min)} to ${fmtNum(g.max)} metres. Arrow up and down select the cross-section row.`);
  }
  function num(v, d) { return typeof v === 'number' && isFinite(v) ? v : d; }

  function drawXS(g) {
    const cv = $('xs-canvas');
    const { ctx, W, H } = setupCanvas(cv);
    const r = state.row;
    const row = g.E[r] || [];
    const pts = [];
    for (let c = 0; c < g.nx; c++) if (typeof row[c] === 'number' && isFinite(row[c])) pts.push([g.xs[c], row[c], c]);
    const yRow = g.ys[r];
    $('row-output').textContent = `${r + 1}/${g.ny} · y = ${fmtNum(yRow)} m`;
    $('row-slider').setAttribute('aria-valuetext', `Row ${r + 1} of ${g.ny}, y ${fmtNum(yRow)} metres`);
    if (pts.length < 1) { $('xs-empty').textContent = 'No finite elevations in this row.'; $('xs-note').textContent = ''; return; }
    const edges = (Array.isArray(state.preview.soil_edges_m) ? state.preview.soil_edges_m : []).filter((e) => typeof e === 'number' && isFinite(e) && e > 0);
    const maxEdge = edges.length ? Math.max(...edges) : 0;
    const plants = plantsShown().filter((q) => Math.abs(q.y_m - yRow) <= Math.abs(g.sy) / 2);
    let zmin = Math.min(...pts.map((p) => p[1])) - maxEdge;
    let zmax = Math.max(...pts.map((p) => p[1]));
    for (const q of plants) {
      const zc = nearestZ(pts, q.x_m);
      if (zc !== null) zmax = Math.max(zmax, zc + num(q.height_m, 0));
    }
    if (!(zmax > zmin)) { zmax += 0.5; zmin -= 0.5; }
    const pad = (zmax - zmin) * 0.08; zmax += pad; zmin -= pad;
    const ml = 58; const mr = 14; const mt = 10; const mb = 34;
    const pw = W - ml - mr; const ph = H - mt - mb;
    const xl = g.xmin; const xr = g.xmax;
    const X = (x) => ml + (x - xl) / (xr - xl) * pw;
    const Z = (z) => mt + (zmax - z) / (zmax - zmin) * ph;
    // ground fill
    ctx.fillStyle = '#d8c9a3';
    ctx.beginPath(); ctx.moveTo(X(pts[0][0]), mt + ph);
    for (const p of pts) ctx.lineTo(X(p[0]), Z(p[1]));
    ctx.lineTo(X(pts[pts.length - 1][0]), mt + ph); ctx.closePath(); ctx.fill();
    // soil edges (depth below surface as reported by the preview)
    ctx.strokeStyle = 'rgba(120, 84, 50, 0.75)'; ctx.lineWidth = 1; ctx.setLineDash([4, 3]);
    for (const e of edges) {
      ctx.beginPath(); pts.forEach((p, i) => { const fn = i ? 'lineTo' : 'moveTo'; ctx[fn](X(p[0]), Z(p[1] - e)); }); ctx.stroke();
    }
    ctx.setLineDash([]);
    // surface line
    ctx.strokeStyle = '#2f5d46'; ctx.lineWidth = 2;
    ctx.beginPath(); pts.forEach((p, i) => { const fn = i ? 'lineTo' : 'moveTo'; ctx[fn](X(p[0]), Z(p[1])); }); ctx.stroke();
    // plants
    for (const q of plants) {
      const zc = nearestZ(pts, q.x_m); if (zc === null) continue;
      const ht = num(q.height_m, 0); const px = X(q.x_m);
      ctx.strokeStyle = '#24493a'; ctx.lineWidth = 1.5;
      ctx.beginPath(); ctx.moveTo(px, Z(zc)); ctx.lineTo(px, Z(zc + ht)); ctx.stroke();
      const half = Math.max(2, num(q.semi_major_m, 0) / (xr - xl) * pw);
      ctx.fillStyle = 'rgba(31, 80, 55, 0.35)';
      ctx.beginPath(); ctx.ellipse(px, Z(zc + ht * 0.7), half, Math.max(2, Math.abs(Z(zc) - Z(zc + ht)) * 0.3), 0, 0, Math.PI * 2); ctx.fill();
    }
    // axes
    ctx.strokeStyle = '#8f887a'; ctx.lineWidth = 1; ctx.strokeRect(ml + 0.5, mt + 0.5, pw - 1, ph - 1);
    ctx.fillStyle = '#3c4a53'; ctx.font = '11px system-ui, sans-serif';
    ctx.textAlign = 'center'; ctx.textBaseline = 'top';
    for (const t of niceTicks(xl, xr, Math.max(2, Math.floor(pw / 90)))) { const px = X(t); ctx.fillRect(px, mt + ph, 1, 4); ctx.fillText(fmtNum(t), px, mt + ph + 6); }
    ctx.fillText('x (m)', ml + pw / 2, mt + ph + 19);
    ctx.textAlign = 'right'; ctx.textBaseline = 'middle';
    for (const t of niceTicks(zmin, zmax, Math.max(2, Math.floor(ph / 40)))) { const py = Z(t); ctx.fillRect(ml - 4, py, 4, 1); ctx.fillText(fmtNum(t), ml - 6, py); }
    ctx.save(); ctx.translate(12, mt + ph / 2); ctx.rotate(-Math.PI / 2); ctx.textAlign = 'center'; ctx.fillText('z (m)', 0, 0); ctx.restore();
    const sxp = pw / (xr - xl); const szp = ph / (zmax - zmin);
    const ve = szp / sxp;
    $('xs-note').textContent = `Row ${r + 1} of ${g.ny} preview rows (row 1 = south) at y = ${fmtNum(yRow)} m. ` +
      `${g.stride > 1 ? `Preview stride ${g.stride}: every ${g.stride}th native cell; an approximation of the resolved inputs. ` : 'Approximation of the resolved native inputs. '}` +
      `Vertical exaggeration ×${fmtNum(ve, 2)}.` +
      (edges.length ? ` Dashed lines: soil edges as reported by the preview, drawn as depth below the surface.` : '') +
      (plants.length ? ` ${plants.length} plant(s) within half a row of this section.` : '');
  }
  function nearestZ(pts, x) {
    let best = null; let bd = Infinity;
    for (const p of pts) { const d = Math.abs(p[0] - x); if (d < bd) { bd = d; best = p[1]; } }
    return best;
  }

  function mapCellAt(ev) {
    const mg = state.mapGeom; if (!mg) return null;
    const rect = $('map-canvas').getBoundingClientRect();
    const mx = ev.clientX - rect.left; const my = ev.clientY - rect.top;
    if (mx < mg.ox || mx > mg.ox + mg.pw || my < mg.oy || my > mg.oy + mg.ph) return null;
    const g = mg.g;
    const x = g.xmin + (mx - mg.ox) / mg.scale;
    const y = g.ymax - (my - mg.oy) / mg.scale;
    const c = Math.min(g.nx - 1, Math.max(0, Math.round((x - g.xs[0]) / g.sx)));
    const r = Math.min(g.ny - 1, Math.max(0, Math.round((y - g.ys[0]) / g.sy)));
    return { x, y, r, c, z: (g.E[r] || [])[c] };
  }

  // ------------------------------------------------------------------
  // Case operations
  // ------------------------------------------------------------------
  async function openCase(id) {
    if (state.saved && state.saved.id === id) return;
    if (!(await guardDiscard())) return;
    const gen = state.gen; const draft = state.draft;
    const before = JSON.stringify(draft ? [draft.name, draft.mode, draft.files, Array.from(state.pendingJson), Array.from(state.pendingScalars)] : null);
    try {
      const c = await api('GET', `/api/cases/${enc(id)}`);
      const current = JSON.stringify(state.draft ? [state.draft.name, state.draft.mode, state.draft.files, Array.from(state.pendingJson), Array.from(state.pendingScalars)] : null);
      if (gen !== state.gen || before !== current) {
        upsertSummary(c); renderLibrary();
        notify('info', 'The requested case was found. Your newer work was kept; select the case again when ready to switch.');
        return;
      }
      loadCase(c);
      requestPreview();
    } catch (e) { reportError('Could not open case', e); }
  }

  function modeSelect(value) {
    const sel = h('select', { class: 'input' }, MODE_ORDER.map((id) => h('option', { value: id, text: modeLabel(id) })));
    sel.value = value || 'maple';
    return sel;
  }

  async function newCase() {
    if (!state.boot) { notify('error', 'Not connected to the worker.'); return; }
    if (!(await guardDiscard())) return;
    const name = h('input', { class: 'input', type: 'text', autocomplete: 'off', maxlength: '200' });
    const mode = modeSelect('maple');
    const c = await openModal({
      title: 'Create case',
      body: h('div', null,
        labeled('Case name', name),
        labeled('Model mode', mode, { help: 'The mode can be changed later; all native documents are kept.' }),
        h('p', { class: 'small muted', text: 'The worker creates the case from its illustrative native input template. Template values are placeholders, not scientific defaults.' })),
      actions: [
        { label: 'Cancel' },
        { label: 'Create', primary: true, run: async () => {
          if (!name.value.trim()) throw new Error('Enter a case name.');
          return api('POST', '/api/cases', { name: name.value.trim(), mode: mode.value });
        } },
      ],
    });
    if (c && typeof c === 'object') {
      loadCase(c);
      state.templateNotice = true;
      renderBanners();
      notify('success', `Created “${c.name}” on ${machineName()}.`);
      requestPreview();
    }
  }

  function machineName() { return (state.boot && state.boot.machine && state.boot.machine.hostname) || 'the worker'; }

  let savePending = false;
  async function saveDraft() {
    if (savePending) return false;
    savePending = true;
    try { return await saveDraftOnce(); } finally { savePending = false; }
  }

  async function saveDraftOnce() {
    if (!state.saved || !(await flushStructuredEdits())) return false;
    if (!isDirty()) return true;
    const gen = state.gen;
    const btn = $('btn-save'); btn.disabled = true;
    try {
      const body = {
        base_revision: state.saved.revision,
        name: state.draft.name,
        mode: state.draft.mode,
        files: state.draft.files,
        parameter_set_id: state.saved.parameter_set_id ?? null,
        calibration_id: state.saved.calibration_id ?? null,
      };
      const c = await api('PUT', `/api/cases/${enc(state.saved.id)}`, body);
      if (gen !== state.gen) return false;
      if (body.files !== state.draft.files || body.name !== state.draft.name || body.mode !== state.draft.mode || state.pendingJson.size || state.pendingScalars.size) {
        loadCase(c, { rebaseDraft: true, keepAnalysis: true });
        notify('info', 'The submitted revision was saved. Your newer edits remain an unsaved draft.');
        return false;
      }
      const keep = { validation: state.validation, validationRef: state.validationRef, preview: state.preview, previewRef: state.previewRef };
      const filesRef = state.draft.files; const modeRef = state.draft.mode;
      loadCase(c, { keepAnalysis: true });
      // Analyses performed on exactly the saved content stay current.
      if (keep.validationRef && keep.validationRef.files === filesRef && keep.validationRef.mode === modeRef && !c.validation) {
        state.validation = keep.validation; state.validationRef = { files: state.draft.files, mode: state.draft.mode };
      } else if (c.validation) {
        state.validation = c.validation; state.validationRef = { files: state.draft.files, mode: state.draft.mode };
      } else { state.validation = keep.validation; state.validationRef = null; }
      if (keep.previewRef && keep.previewRef.files === filesRef && keep.previewRef.mode === modeRef) {
        state.preview = keep.preview; state.previewRef = { files: state.draft.files, mode: state.draft.mode };
      } else { state.preview = keep.preview; state.previewRef = null; }
      state.templateNotice = false;
      renderAll();
      notify('success', `Saved “${c.name}” as revision ${c.revision} on ${machineName()}.`);
      return true;
    } catch (e) {
      if (e.status === 409) handleConflict(e);
      else reportError('Save failed; your draft is kept', e);
      return false;
    } finally {
      updateDirtyUI();
    }
  }

  function handleConflict(e) {
    state.conflict = { message: e.message };
    renderBanners();
    notify('error', 'The case changed on the worker since this draft was loaded (stale revision). Your draft is preserved locally.', { sticky: true });
  }

  async function reloadFromServer() {
    if (!(await confirmDialog('Load worker version?', 'This replaces your local draft with the latest saved revision on the worker. Your draft edits will be lost.', 'Discard draft and load', { danger: true }))) return;
    const gen = state.gen; const files = state.draft.files;
    const pending = JSON.stringify([Array.from(state.pendingJson), Array.from(state.pendingScalars)]);
    try {
      const c = await api('GET', `/api/cases/${enc(state.saved.id)}`);
      if (gen !== state.gen) return;
      if (files !== state.draft.files || pending !== JSON.stringify([Array.from(state.pendingJson), Array.from(state.pendingScalars)])) {
        loadCase(c, { rebaseDraft: true });
        notify('info', 'Worker revision loaded as the new base; edits made during the request were kept.');
      } else {
        state.editEpoch++;
        state.pendingJson.clear(); state.pendingScalars.clear();
        loadCase(c);
      }
      requestPreview();
    } catch (e) { reportError('Could not load case', e); }
  }

  async function saveDraftAsNewCase() {
    if (!(await flushStructuredEdits())) return;
    const draft = state.draft; const base = state.saved;
    const name = h('input', { class: 'input', type: 'text', value: `${draft.name} (draft copy)`, maxlength: '200' });
    const res = await openModal({
      title: 'Save draft as a new case',
      body: h('div', null, labeled('New case name', name),
        h('p', { class: 'small muted', text: 'The worker duplicates the case (keeping its assets), then saves your draft documents into the duplicate. The original case is not changed.' })),
      actions: [
        { label: 'Cancel' },
        { label: 'Save as new case', primary: true, run: async () => {
          if (!name.value.trim()) throw new Error('Enter a name.');
          const dup = await api('POST', `/api/cases/${enc(base.id)}/duplicate`, { name: name.value.trim() });
          return api('PUT', `/api/cases/${enc(dup.id)}`, {
            base_revision: dup.revision, name: name.value.trim(), mode: draft.mode, files: draft.files,
            parameter_set_id: dup.parameter_set_id ?? null, calibration_id: dup.calibration_id ?? null,
          });
        } },
      ],
    });
    if (res && typeof res === 'object') {
      loadCase(res);
      notify('success', `Draft saved as new case “${res.name}”.`);
      refreshBootstrap();
    }
  }

  async function revertDraft() {
    if (!isDirty() && !state.pendingJson.size && !state.pendingScalars.size) return;
    if (!(await confirmDialog('Revert to saved revision?', 'Discard all unsaved edits to this case?', 'Revert', { danger: true }))) return;
    state.editEpoch++;
    state.pendingJson.clear(); state.pendingScalars.clear();
    loadCase(state.saved);
  }

  async function duplicateCase() {
    if (!state.saved) return;
    const dirty = hasLocalEdits();
    const name = h('input', { class: 'input', type: 'text', value: `${state.saved.name} copy`, maxlength: '200' });
    const c = await openModal({
      title: 'Duplicate case',
      body: h('div', null, labeled('Name for the duplicate', name),
        h('p', { class: 'small muted', text: `Creates a new variant from saved revision ${state.saved.revision}, including its assets. Earlier cases are not changed.` }),
        dirty ? h('div', { class: 'banner banner-warn', text: 'You have unsaved edits. They are not included in the duplicate and stay in this draft. Use Save first to include them.' }) : null),
      actions: [
        { label: 'Cancel' },
        { label: 'Duplicate', primary: true, run: async () => api('POST', `/api/cases/${enc(state.saved.id)}/duplicate`, name.value.trim() ? { name: name.value.trim() } : {}) },
      ],
    });
    if (c && typeof c === 'object') {
      if (dirty) {
        upsertSummary(c); renderLibrary();
        notify('success', `Duplicated as “${c.name}”. Your current draft remains open.`);
      } else {
        loadCase(c);
        notify('success', `Opened duplicate “${c.name}”.`);
        requestPreview();
      }
    }
  }

  function exportCase() {
    if (!state.saved) return;
    if (hasLocalEdits()) notify('warn', 'Export contains the saved revision only; unsaved draft edits are not included.');
    const a = h('a', { href: `/api/cases/${enc(state.saved.id)}/export`, download: '' });
    a.hidden = true;
    document.body.appendChild(a);
    a.click();
    setTimeout(() => a.remove(), 0);
    notify('info', `Downloading revision ${state.saved.revision} from ${machineName()} as a ZIP. If the download fails, the browser shows the error.`);
  }

  // A scientific case mutation keeps the page inert until its saved revision
  // is known. This is progress feedback for the already-requested action,
  // with no additional approval step.
  async function caseMutation(title, action) {
    const dlg = h('dialog', { class: 'modal msl-progress', 'aria-label': title },
      h('div', { class: 'modal-head' }, h('h2', { text: title })),
      h('div', { class: 'modal-body' }, h('p', { text: 'Updating the saved case on the worker. Editing resumes when this operation finishes.' })));
    const context = { gen: state.gen, files: state.draft.files, name: state.draft.name, mode: state.draft.mode,
      pending: JSON.stringify([Array.from(state.pendingJson), Array.from(state.pendingScalars)]) };
    const background = Array.from(document.querySelectorAll('.app-header, .app-body')).map(el => [el, el.inert]);
    let busy = true;
    dlg.addEventListener('cancel', e => e.preventDefault());
    // Chromium can force-close a dialog on repeated Escape. Keep both the
    // real background inert state and a close handler until the API resolves.
    dlg.addEventListener('close', () => { if (busy && dlg.isConnected && !dlg.open) dlg.showModal(); });
    document.body.appendChild(dlg);
    background.forEach(([el]) => { el.inert = true; });
    try {
      dlg.showModal();
      const result = await action();
      const pending = JSON.stringify([Array.from(state.pendingJson), Array.from(state.pendingScalars)]);
      if (context.gen === state.gen && (context.files !== state.draft.files || context.name !== state.draft.name || context.mode !== state.draft.mode || context.pending !== pending)) {
        loadCase(result, { rebaseDraft: true });
        notify('warn', 'The native change was saved. Newer local edits were kept from before that change; review them before saving.');
        return null;
      }
      return result;
    } finally {
      busy = false;
      if (dlg.open) dlg.close();
      dlg.remove();
      background.forEach(([el, prior]) => { el.inert = prior; });
    }
  }

  // ---------- Parameter set / calibration actions ----------
  async function ensureSaved(purpose) {
    if (!(await flushStructuredEdits())) return false;
    if (!isDirty()) return true;
    const ok = await confirmDialog('Save draft first?',
      `${purpose} uses the saved case revision. Save your unsaved edits as a new revision now?`, 'Save and continue');
    if (!ok) return false;
    return saveDraft();
  }

  async function applyParameterSet(psId) {
    if (!(await ensureSaved('Attaching a parameter set'))) return;
    const gen = state.gen;
    try {
      const caseId = state.saved.id; const revision = state.saved.revision;
      const c = await caseMutation('Attaching manual parameter set', () => api('POST', `/api/cases/${enc(caseId)}/parameters`, { base_revision: revision, parameter_set_id: psId }));
      if (!c) return;
      if (gen !== state.gen) { upsertSummary(c); renderLibrary(); notify('info', 'Parameter set saved; the currently open case was kept.'); return; }
      loadCase(c);
      notify('success', `Parameter set attached; saved as revision ${c.revision}. Validate to see native status.`);
      validateDraft();
    } catch (e) {
      if (e.status === 409) handleConflict(e); else reportError('Could not attach parameter set', e);
    }
  }

  async function previewCalibration(calId) {
    if (!(await ensureSaved('Calibration preview'))) return;
    const caseId = state.saved.id; const revision = state.saved.revision;
    try {
      const r = await api('POST', `/api/cases/${enc(caseId)}/calibration/preview`, { calibration_id: calId });
      if (!state.saved || state.saved.id !== caseId || state.saved.revision !== revision) return;
      state.calPreview = { caseId, revision, calibrationId: calId, result: r || {} };
      renderInspector();
    } catch (e) { reportError('Calibration preview failed', e); }
  }

  async function applyCalibration(calId, previewHash) {
    const pv = state.calPreview;
    if (!pv || pv.calibrationId !== calId || pv.revision !== state.saved.revision || hasLocalEdits()) {
      notify('warn', 'Preview is out of date; preview again before applying.'); return;
    }
    if (!(await confirmDialog('Apply calibration?', 'The worker applies the previewed changes through the native application path and saves a new case revision.', 'Apply'))) return;
    if (!state.saved || state.saved.id !== pv.caseId || state.saved.revision !== pv.revision || hasLocalEdits()) {
      notify('warn', 'The case changed while confirming. Preview the current revision again.'); return;
    }
    const gen = state.gen; const caseId = state.saved.id; const revision = state.saved.revision;
    try {
      const c = await caseMutation('Applying calibration', () => api('POST', `/api/cases/${enc(caseId)}/calibration/apply`, { base_revision: revision, calibration_id: calId, preview_hash: previewHash }));
      if (!c) return;
      if (gen !== state.gen) { upsertSummary(c); renderLibrary(); notify('info', 'Calibration saved; the currently open case was kept.'); return; }
      loadCase(c);
      state.calPreview = null;
      notify('success', `Calibration applied; saved as revision ${c.revision}.`);
      validateDraft();
    } catch (e) {
      if (e.status === 409) handleConflict(e); else reportError('Calibration apply failed', e);
    }
  }

  // ---------- Calibration library dialog ----------
  async function openCalibrationLibrary() {
    await refreshBootstrap(true);
    const content = h('div');
    const render = () => {
      clear(content);
      const cals = calibrations(); const sets = parameterSets();
      content.appendChild(h('h3', { text: `Calibration records (${cals.length})` }));
      content.appendChild(h('p', { class: 'small muted', text: 'Each registered record is listed separately; records sharing a native label or family are not merged. Imported reports are retained as recorded and are never applied or refitted automatically. Native status distinguishes reports the native application path supports from historical evidence.' }));
      if (cals.length) {
        content.appendChild(h('div', { class: 'table-scroll' }, h('table', { class: 'data' },
          h('thead', null, h('tr', null, ['Name', 'Native family', 'Status', 'Native support', 'Reason', 'ID'].map((t) => h('th', { text: t })))),
          h('tbody', null, cals.map((c) => h('tr', null,
            h('td', { text: display(c.name) }), h('td', { text: display(c.family_id) }), h('td', { text: display(c.status) }),
            h('td', { text: c.native_supported === true ? 'supported' : c.native_supported === false ? 'not supported' : 'unknown' }),
            h('td', { text: c.reason ? display(c.reason) : '' }), h('td', { class: 'mono', text: display(c.id) })))))));
        content.appendChild(rawDetails('All calibration record fields', cals));
      } else content.appendChild(h('p', { class: 'small muted', text: 'No calibration records registered.' }));

      const path = h('input', { class: 'input mono', type: 'text', autocomplete: 'off', spellcheck: 'false', placeholder: '/path/on/worker/report.json' });
      const regPath = h('button', { type: 'button', class: 'btn btn-small', text: 'Register from worker path' });
      regPath.addEventListener('click', async () => {
        if (!path.value.trim()) { notify('warn', 'Enter a server-side path.'); return; }
        regPath.disabled = true;
        try {
          const rec = await api('POST', '/api/calibrations', { path: path.value.trim() });
          notify('success', `Registered calibration record “${rec.name || rec.id}” (status ${rec.status || 'unknown'}).`);
          await refreshBootstrap(); render();
        } catch (e) { reportError('Registration failed', e); } finally { regPath.disabled = false; }
      });
      const rname = h('input', { class: 'input', type: 'text', autocomplete: 'off' });
      const rtext = h('textarea', { class: 'input code-area', rows: 6, spellcheck: 'false', wrap: 'off' });
      const rfile = h('input', { type: 'file', class: 'input', accept: '.json,.yaml,.yml,.txt,.md' });
      rfile.addEventListener('change', async () => {
        const f = rfile.files && rfile.files[0]; if (!f) return;
        try { rtext.value = new TextDecoder('utf-8', { fatal: true, ignoreBOM: true }).decode(await f.arrayBuffer()); if (!rname.value) rname.value = f.name; } catch (e) { notify('error', `Could not read ${f.name}.`); }
      });
      const regText = h('button', { type: 'button', class: 'btn btn-small', text: 'Upload report text' });
      regText.addEventListener('click', async () => {
        if (!rname.value.trim() || !rtext.value) { notify('warn', 'Enter a name and report text.'); return; }
        regText.disabled = true;
        try {
          const rec = await api('POST', '/api/calibrations', { name: rname.value.trim(), report_text: rtext.value });
          notify('success', `Registered calibration record “${rec.name || rec.id}” (status ${rec.status || 'unknown'}).`);
          await refreshBootstrap(); render();
        } catch (e) { reportError('Registration failed', e); } finally { regText.disabled = false; }
      });
      content.appendChild(h('h3', { text: 'Register an existing report' }));
      content.appendChild(h('div', { class: 'field-grid' },
        h('div', { class: 'list-card' },
          labeled(`Server-side path on ${machineName()}`, path, { help: 'Read by the worker from its configured roots. Nothing is uploaded from this computer.' }),
          h('div', { class: 'row-actions' }, regPath)),
        h('div', { class: 'list-card' },
          labeled('Record name', rname),
          labeled('Report file from this computer (optional)', rfile),
          labeled('Report text (uploaded)', rtext),
          h('div', { class: 'row-actions' }, regText))));

      content.appendChild(h('h3', { text: `Manual parameter sets (${sets.length})` }));
      content.appendChild(h('p', { class: 'small muted', text: 'User-prescribed u*it and C values. They carry no measured acceptance or uncertainty.' }));
      if (sets.length) {
        content.appendChild(h('div', { class: 'table-scroll' }, h('table', { class: 'data' },
          h('thead', null, h('tr', null, ['Name', 'C (–)', 'u*it (m/s)', 'Parent calibration', 'ID', ''].map((t) => h('th', { text: t })))),
          h('tbody', null, sets.map((p) => h('tr', null,
            h('td', { text: display(p.name) }), h('td', { class: 'num', text: display(p.coefficient_c) }),
            h('td', { class: 'num', text: display(p.impact_threshold_m_s) }),
            h('td', { class: 'mono', text: p.parent_calibration_id ? display(p.parent_calibration_id) : '—' }),
            h('td', { class: 'mono', text: display(p.id) }),
            h('td', null, h('button', { type: 'button', class: 'btn btn-small', text: 'Prefill new', onclick: async () => { await openParameterSetDialog(p); render(); } }))))))));
      }
      content.appendChild(h('div', { class: 'row-actions' },
        h('button', { type: 'button', class: 'btn btn-small', text: 'New manual parameter set…', onclick: async () => { await openParameterSetDialog(null); render(); } })));
    };
    render();
    await openModal({ title: 'Calibration & parameter library', body: content, wide: true, actions: [{ label: 'Close', primary: true }] });
    renderLibrary();
    if (state.saved) renderInspector();
  }

  // ---------- Import ----------
  function classifyUpload(file, fromDirectory) {
    const rel = (fromDirectory && file.webkitRelativePath) ? file.webkitRelativePath : file.name;
    let parts = rel.split('/').filter((p) => p.length);
    if (fromDirectory && parts.length > 1) parts = parts.slice(1); // drop selected root folder name
    const path = parts.join('/');
    if (parts.some((p) => p === '..' || p === '.')) return { kind: 'excluded', path, reason: 'unsafe path segment' };
    if (parts.length === 1 && FILES.includes(parts[0])) return { kind: 'doc', path, file };
    const bad = parts.find((p) => EXCLUDED_SEGMENTS.has(p.toLowerCase()));
    if (bad) return { kind: 'excluded', path, reason: `${bad}/ is excluded` };
    if (fromDirectory && parts.length > 1 && parts[0] === 'source') return { kind: 'asset', path, file };
    return { kind: 'excluded', path, reason: 'not an authored document or source/ input' };
  }

  async function importCase() {
    if (!state.boot) { notify('error', 'Not connected to the worker.'); return; }
    if (!(await guardDiscard())) return;
    const name = h('input', { class: 'input', type: 'text', autocomplete: 'off', maxlength: '200' });
    const mode = modeSelect('maple');
    const routeName = uid('route');
    const rUpload = h('input', { type: 'radio', name: routeName, value: 'upload', id: uid('r'), checked: true });
    const rServer = h('input', { type: 'radio', name: routeName, value: 'server', id: uid('r') });
    const dir = h('input', { type: 'file', class: 'input', multiple: true });
    dir.setAttribute('webkitdirectory', '');
    const docs = h('input', { type: 'file', class: 'input', multiple: true, accept: '.yaml,.yml' });
    const summary = h('div', { class: 'file-summary', 'aria-live': 'polite' });
    const path = h('input', { class: 'input mono', type: 'text', autocomplete: 'off', spellcheck: 'false', placeholder: '/path/on/worker/case-directory' });
    const uploadBox = h('div');
    const serverBox = h('div', { hidden: true });
    let selection = { docs: new Map(), assets: [], excluded: [] };

    const budgets = limitValue(/bytes/i);
    const recompute = () => {
      selection = { docs: new Map(), assets: [], excluded: [] };
      for (const f of Array.from(dir.files || [])) {
        const c = classifyUpload(f, true);
        if (c.kind === 'doc') selection.docs.set(c.path, f);
        else if (c.kind === 'asset') selection.assets.push(c);
        else selection.excluded.push(c);
      }
      for (const f of Array.from(docs.files || [])) {
        const c = classifyUpload(f, false);
        if (c.kind === 'doc') selection.docs.set(c.path, f); // explicit document choice overrides directory copy
        else selection.excluded.push({ path: f.name, reason: 'document name must be one of the native input files' });
      }
      clear(summary);
      const total = [...selection.docs.values()].reduce((a, f) => a + f.size, 0) + selection.assets.reduce((a, c) => a + c.file.size, 0);
      summary.appendChild(h('p', { class: 'small', text: `Selected for upload: ${selection.docs.size} document(s), ${selection.assets.length} source asset(s), ${fmtBytes(total)} before base64 encoding.` }));
      if (selection.docs.size) summary.appendChild(h('ul', null, [...selection.docs.keys()].map((k) => h('li', { class: 'mono', text: k }))));
      if (selection.assets.length) summary.appendChild(h('ul', null, selection.assets.slice(0, 200).map((c) => h('li', { class: 'mono', text: `${c.path} (${fmtBytes(c.file.size)})` }))));
      if (selection.excluded.length) {
        summary.appendChild(h('p', { class: 'small muted', text: `Excluded ${selection.excluded.length} file(s):` }));
        summary.appendChild(h('ul', null, selection.excluded.slice(0, 100).map((c) => h('li', { class: 'mono muted', text: `${c.path} — ${c.reason}` }))));
        if (selection.excluded.length > 100) summary.appendChild(h('p', { class: 'small muted', text: `…and ${selection.excluded.length - 100} more.` }));
      }
      if (!dir.files.length && !docs.files.length) { clear(summary); summary.appendChild(h('p', { class: 'small muted', text: 'Nothing selected yet.' })); }
    };
    dir.addEventListener('change', () => {
      recompute();
      if (!name.value && dir.files.length) { const root = (dir.files[0].webkitRelativePath || '').split('/')[0]; if (root) name.value = root; }
    });
    docs.addEventListener('change', recompute);
    recompute();
    const toggle = () => { uploadBox.hidden = !rUpload.checked; serverBox.hidden = !rServer.checked; };
    rUpload.addEventListener('change', toggle); rServer.addEventListener('change', toggle);

    uploadBox.appendChild(h('div', null,
      labeled('Case directory (from this computer)', dir, { help: 'Only case.yaml, model.yaml, wind.yaml, water.yaml, leaf.yaml and optional slope.yaml at the top level and files under source/ are uploaded. processed/, outputs/, diagnostics/ and masks/ are excluded. Relative paths are kept.' }),
      labeled('Native documents (optional, from this computer)', docs, { help: 'Choose individual YAML documents; these replace same-named documents from the directory.' }),
      summary,
      h('p', { class: 'small muted', text: budgets.length ? `Worker byte budgets: ${budgets.map(([k, v]) => `${k} = ${fmtLimit(k, v)}`).join('; ')}.` : 'Upload size limits are enforced by the worker (see Service limits).' })));
    serverBox.appendChild(h('div', null,
      labeled(`Server-side path on ${machineName()}`, path, { help: 'Resolved on the worker machine within its configured import roots. Nothing is uploaded from this computer.' })));

    const c = await openModal({
      title: 'Import native case',
      body: h('div', null,
        labeled('Case name', name),
        labeled('Model mode', mode),
        h('div', { class: 'choice-row', role: 'radiogroup', 'aria-label': 'Import source' },
          h('label', { for: rUpload.id }, rUpload, 'Upload from this computer'),
          h('label', { for: rServer.id }, rServer, `Server-side path on ${machineName()}`)),
        uploadBox, serverBox,
        h('p', { class: 'small muted', text: 'Import creates an editable case revision. It is not a running checkpoint and does not resume any simulation.' })),
      actions: [
        { label: 'Cancel' },
        { label: 'Import', primary: true, run: async () => {
          const nm = name.value.trim();
          if (!nm) throw new Error('Enter a case name.');
          if (rServer.checked) {
            if (!path.value.trim()) throw new Error('Enter a server-side path.');
            return api('POST', '/api/import', { name: nm, mode: mode.value, path: path.value.trim() });
          }
          if (!selection.docs.size && !selection.assets.length) throw new Error('Select a case directory or native documents to upload.');
          const files = {};
          for (const [k, f] of selection.docs) files[k] = new TextDecoder('utf-8', { fatal: true, ignoreBOM: true }).decode(await f.arrayBuffer());
          const assets = [];
          for (const a of selection.assets) assets.push({ name: a.path, data_base64: await fileToBase64(a.file) });
          return api('POST', '/api/import', { name: nm, mode: mode.value, files, assets });
        } },
      ],
    });
    if (c && typeof c === 'object') {
      loadCase(c);
      notify('success', `Imported “${c.name}” as an editable case on ${machineName()}. Validate before relying on it.`);
      refreshBootstrap();
      requestPreview();
    }
  }

  // ---------- Help & limits ----------
  function showLimits() {
    const lim = (state.boot && state.boot.limits) || {};
    const entries = Object.entries(lim);
    openModal({
      title: 'Service limits',
      body: h('div', null,
        h('p', { class: 'small muted', text: `Configured on ${machineName()}. These bound requests to the worker (uploads, previews, request time). Run resource limits and launch controls arrive in Phase 3.` }),
        entries.length ? h('table', { class: 'data' },
          h('thead', null, h('tr', null, h('th', { text: 'Setting' }), h('th', { text: 'Value' }))),
          h('tbody', null, entries.map(([k, v]) => h('tr', null, h('td', { class: 'mono', text: k }), h('td', { text: fmtLimit(k, v) })))))
          : h('p', { text: 'The worker reported no limits.' }),
        rawDetails('Capabilities', (state.boot && state.boot.capabilities) || {})),
      actions: [{ label: 'Close', primary: true }],
    });
  }

  function showHelp() {
    const m = (state.boot && state.boot.machine) || {};
    openModal({
      title: 'MSL help',
      wide: true,
      body: h('div', null,
        h('h3', { text: 'Where your files are' }),
        h('p', { text: `This page is served by the MSL worker on ${m.hostname || 'the execution machine'} (${m.platform || 'platform unknown'}, ${m.location || 'location unknown'}). Cases are stored there in ${m.store || 'the worker’s case store'}. Uploads from this computer and server-side imports are separate, explicit actions; Export downloads a ZIP of the saved revision.` }),
        h('h3', { text: 'Connecting' }),
        h('p', { text: 'Local PC: start the worker with the command documented for your MSL installation and open the loopback address it prints. Remote Linux worker: keep it bound to loopback on that machine and forward a port over SSH:' }),
        h('pre', { class: 'code', text: 'ssh -N -L <port>:127.0.0.1:<port> <user>@<host>\nthen open http://127.0.0.1:<port>/' }),
        h('p', { class: 'small muted', text: 'Closing this page or losing the connection does not change files on the worker. Reload to reconnect.' }),
        h('h3', { text: 'Drafts, saving and validation' }),
        h('ul', null,
          h('li', { text: 'Edits are drafts in this page until you Save. Each save creates a new revision; if the case changed on the worker meanwhile, the save is refused and your draft is kept.' }),
          h('li', { text: 'Validate checks the current draft through the worker without saving. Click a finding with a field to jump to it in the native editor.' }),
          h('li', { text: 'Switching mode keeps all authored native documents and re-validates; documents unused by a mode are preserved.' }),
          h('li', { text: 'Preview requests a bounded native preview; no transport is simulated.' })),
        h('h3', { text: 'Reduced wind parameters' }),
        impactOnlyCallout(),
        h('h3', { text: 'Keyboard' }),
        h('ul', null,
          h('li', { text: 'Ctrl/⌘+S — save draft' }),
          h('li', { text: 'Ctrl/⌘+Enter — validate draft' }),
          h('li', { text: 'Arrow keys on inspector tabs switch sections; Arrow up/down on the map selects the cross-section row.' }),
          h('li', { text: 'In the native editor, Tab inserts spaces; press Esc then Tab to move focus on.' })),
        h('h3', { text: 'Scope' }),
        h('p', { text: 'Phase 1 is the case designer. Scheduler, run setup and restart, run monitor and results studio are later phases. Nothing here claims production execution readiness.' })),
      actions: [{ label: 'Close', primary: true }],
    });
  }

  // ------------------------------------------------------------------
  // Bootstrap
  // ------------------------------------------------------------------
  async function refreshBootstrap(silent) {
    try {
      const b = await api('GET', '/api/bootstrap');
      applyBootstrap(b);
      return true;
    } catch (e) {
      if (!silent) reportError('Could not refresh from worker', e);
      return false;
    }
  }
  function applyBootstrap(b) {
    if (!b || typeof b !== 'object') throw new ApiError(0, 'bad_response', 'Bootstrap response is empty.');
    state.boot = b;
    if (typeof b.csrf_token === 'string' && b.csrf_token) state.token = b.csrf_token;
    renderHeader();
    renderLibrary();
  }

  async function start() {
    renderPhases();
    renderAll();
    $('welcome-error').hidden = true;
    $('btn-welcome-retry').hidden = true;
    $('conn-status').className = 'conn conn-pending';
    $('conn-status').textContent = 'Connecting…';
    try {
      const b = await api('GET', '/api/bootstrap');
      applyBootstrap(b);
      setConn(true);
      renderAll();
    } catch (e) {
      setConn(false, 'Not connected');
      const err = $('welcome-error');
      err.textContent = `Could not load the MSL worker bootstrap: ${e.message}${e.code ? ` [${e.code}]` : ''}. Check that the worker is running and that this page was opened from its address.`;
      err.hidden = false;
      $('btn-welcome-retry').hidden = false;
    }
  }

  // ------------------------------------------------------------------
  // Wiring
  // ------------------------------------------------------------------
  function wire() {
    $('btn-new').addEventListener('click', newCase);
    $('btn-import').addEventListener('click', importCase);
    $('btn-welcome-new').addEventListener('click', newCase);
    $('btn-welcome-import').addEventListener('click', importCase);
    $('btn-welcome-retry').addEventListener('click', start);
    $('btn-cal-library').addEventListener('click', openCalibrationLibrary);
    $('btn-limits').addEventListener('click', showLimits);
    $('btn-help').addEventListener('click', showHelp);
    $('btn-save').addEventListener('click', saveDraft);
    $('btn-revert').addEventListener('click', revertDraft);
    $('btn-validate').addEventListener('click', validateDraft);
    $('btn-preview').addEventListener('click', requestPreview);
    $('btn-duplicate').addEventListener('click', duplicateCase);
    $('btn-export').addEventListener('click', exportCase);
    $('case-filter').addEventListener('input', renderLibrary);

    const slider = $('row-slider');
    slider.addEventListener('input', () => {
      state.row = Number(slider.value) || 0;
      const g = previewGrid(); if (g) { drawMap(g); drawXS(g); }
    });
    const map = $('map-canvas');
    map.addEventListener('mousemove', (ev) => {
      const cell = mapCellAt(ev);
      $('map-readout').textContent = cell
        ? `x ${fmtNum(cell.x)} m · y ${fmtNum(cell.y)} m · z ${typeof cell.z === 'number' ? `${fmtNum(cell.z)} m` : 'n/a'} · row ${cell.r + 1}, col ${cell.c + 1}`
        : '';
    });
    map.addEventListener('mouseleave', () => { $('map-readout').textContent = ''; });
    map.addEventListener('click', (ev) => {
      const cell = mapCellAt(ev); if (!cell) return;
      state.row = cell.r; $('row-slider').value = String(cell.r);
      const g = previewGrid(); if (g) { drawMap(g); drawXS(g); }
    });
    map.addEventListener('keydown', (ev) => {
      const g = previewGrid(); if (!g) return;
      if (ev.key === 'ArrowUp' || ev.key === 'ArrowDown') {
        ev.preventDefault();
        state.row = Math.min(g.ny - 1, Math.max(0, state.row + (ev.key === 'ArrowUp' ? 1 : -1)));
        $('row-slider').value = String(state.row);
        drawMap(g); drawXS(g);
      }
    });

    if (typeof ResizeObserver !== 'undefined') {
      let raf = 0;
      const ro = new ResizeObserver(() => {
        cancelAnimationFrame(raf);
        raf = requestAnimationFrame(() => { if (state.saved) { const g = previewGrid(); if (g) { drawMap(g); drawXS(g); } } });
      });
      ro.observe($('map-wrap')); ro.observe($('xs-wrap'));
    }

    document.addEventListener('keydown', (ev) => {
      const mod = ev.ctrlKey || ev.metaKey;
      if (mod && (ev.key === 's' || ev.key === 'S')) {
        if (state.saved) { ev.preventDefault(); if (!document.querySelector('dialog[open]')) saveDraft(); }
      } else if (mod && ev.key === 'Enter') {
        if (state.saved && !document.querySelector('dialog[open]')) { ev.preventDefault(); validateDraft(); }
      }
    });

    window.addEventListener('beforeunload', (ev) => {
      if (hasLocalEdits()) { ev.preventDefault(); ev.returnValue = ''; }
    });
  }

  wire();
  start();
})();
