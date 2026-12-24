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
  const FILES = ['case.yaml', 'model.yaml', 'wind.yaml', 'water.yaml', 'leaf.yaml', 'slope.yaml', 'coupling.yaml'];
  // coupling.yaml is the wrapper-owned MASY controls file: edited only through
  // its controls (no raw YAML text editing), strictly validated by the worker.
  const COUPLING_FILE = 'coupling.yaml';
  const NATIVE_DOC_FILES = FILES.filter((f) => f !== COUPLING_FILE);
  // Optional native regional-slope document (sole top-level key regional_slope).
  const SLOPE_FILE = 'slope.yaml';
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
    { id: 'files', label: 'YAML' },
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
    calRoute: 'existing',  // 'existing' | 'new' (Use existing / Run new calibration)
    calFilter: { engine: '', grain: '' },
    cal: null,             // per-case new-calibration form, kept across tab switches
    calShared: null,       // library-scoped engines/setup/requests/jobs (reset when the library changes)
    calSetupDraft: null,   // unsaved standalone setup entries
    templateNotice: false,
    conflict: null,
    mapGeom: null,
    pendingScalars: new Map(),
    pendingJson: new Map(), // unapplied JSON editor text keyed by file|path (survives re-render)
    meta: null,            // native form metadata (GET /api/metadata) or {available:false}
    previewPrior: null,    // at most one prior successful preview {preview, ref, seed}
    previewFailure: null,  // latest failed preview attempt {message, findings, native, ref, at} (last success is kept)
    soilPresets: null,     // GET /api/starter-soils result {profiles, error?}
    soilPresetChoice: '',
    soilPresetBusy: false,
    showPrior: false,
    yamlEdit: false,       // raw YAML editing is an explicit advanced toggle
    recoverable: [],       // values removed by explicit method changes (bounded, session-only)
    drill: null,           // {file, path, tab}: bounded drill-down view of a deep group
    parsedFiles: null,     // the exact draft.files object state.parsed was parsed from
    previewSeed: undefined,
    previewSeedSource: null,
    saveUi: { phase: 'idle', message: '' }, // explicit Save progress: idle | saving | failed
    scheduleSession: null,
    scheduleDirty: false,
    scheduleSave: null,
    scheduleOpen: false,
    scheduleEpoch: 0,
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
    if (state.boot && state.boot.library) headers['X-MSL-Library'] = state.boot.library.scope;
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
    if (path !== '/api/bootstrap' && path !== '/api/libraries/open' && headers['X-MSL-Library'] &&
        headers['X-MSL-Library'] !== state.boot?.library?.scope)
      throw new ApiError(409, 'library_changed', 'The library changed while this request was in flight. Its response was not applied to your new library.');
    if (!res.ok) {
      const err = data && data.error;
      const apiErr = new ApiError(res.status,
        (err && typeof err.code === 'string') ? err.code : `http_${res.status}`,
        (err && typeof err.message === 'string') ? err.message : `HTTP ${res.status} ${res.statusText || ''}`.trim());
      apiErr.data = data; // full error body (may carry findings); never shown as success
      throw apiErr;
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

  function labeled(labelText, control, { unit, help, path, explain } = {}) {
    const id = control.id || uid('f');
    control.id = id;
    const tip = explain ? helpTip(explain, labelText || path || 'this setting') : null;
    const fld = h('div', { class: 'field' },
      h('div', { class: 'field-label-row' },
        h('label', { class: 'field-label', for: id }, labelText,
          unit ? h('span', { class: 'unit', text: unit }) : null,
          path ? h('span', { class: 'path', text: path }) : null),
        tip ? tip.button : null),
      tip ? tip.pop : null,
      control,
      help ? h('span', { class: 'field-help', text: help }) : null);
    if (tip) tip.bind(fld, control);
    return fld;
  }

  // ------------------------------------------------------------------
  // Parameter explainers (catalog in parameter_help.js)
  // ------------------------------------------------------------------
  // One-sentence physical meaning for file+path; null when neither the
  // curated catalog nor native metadata text describes it (never guessed).
  function explainFor(file, path, field) {
    const cat = window.MSL_PARAMETER_HELP;
    if (!cat || !file || !Array.isArray(path)) return null;
    try { return cat.lookup(file, path, field) || null; } catch (_) { return null; }
  }
  // An info button plus a non-modal popover: shown on hover/keyboard focus of
  // the field, pinned by click/tap/Enter/Space, closed by Escape, a second
  // click, or moving away. Focus is never moved into or trapped by it.
  // One shared controller for every explainer popover: at most one is open;
  // an open popover is moved into a fixed, body-level layer and placed
  // inside the viewport (so table-scroll/overflow containers cannot clip it);
  // it closes on an outside pointer/touch (Safari does not focus a clicked
  // button, so blur alone is not enough), and when its button is removed by
  // a re-render. Global listeners are installed once, never per render.
  const tipCtl = (() => {
    let active = null; // { button, pop, close }
    let installed = false;
    // A modal <dialog> is in the browser top layer and makes the rest of the
    // page inert, so a popover opened from inside it lives in that dialog.
    const ensureLayer = (button) => {
      const host = button.closest('dialog[open]') || document.body;
      let layer = Array.from(host.children).find((x) => x.classList && x.classList.contains('help-layer'));
      if (!layer) { layer = h('div', { class: 'help-layer' }); host.appendChild(layer); }
      return layer;
    };
    const place = () => {
      if (!active) return;
      if (!active.button.isConnected) { close(); return; }
      const r = active.button.getBoundingClientRect();
      const pop = active.pop;
      const vw = document.documentElement.clientWidth || window.innerWidth;
      const vh = document.documentElement.clientHeight || window.innerHeight;
      const m = 8;
      pop.style.maxWidth = `${Math.max(160, Math.min(380, vw - 2 * m))}px`;
      pop.style.left = '0px'; pop.style.top = '0px';
      const pw = pop.offsetWidth; const ph = pop.offsetHeight;
      const left = Math.min(Math.max(m, r.left), Math.max(m, vw - pw - m));
      let top = r.bottom + 4;
      if (top + ph > vh - m && r.top - ph - 4 >= m) top = r.top - ph - 4;
      top = Math.min(Math.max(m, top), Math.max(m, vh - ph - m));
      pop.style.left = `${Math.round(left)}px`; pop.style.top = `${Math.round(top)}px`;
    };
    function close() {
      const a = active; if (!a) return;
      active = null;
      a.close();
    }
    const install = () => {
      if (installed) return;
      installed = true;
      document.addEventListener('pointerdown', (ev) => {
        if (!active) return;
        const t = ev.target;
        if (t && t.nodeType === 1 && (active.button.contains(t) || active.pop.contains(t))) return;
        close();
      }, true);
      window.addEventListener('scroll', place, true);
      window.addEventListener('resize', place);
      // A re-render that removes the owning control closes its popover.
      new MutationObserver(() => { if (active && !active.button.isConnected) close(); })
        .observe(document.body, { childList: true, subtree: true });
    };
    return {
      open(entry) {
        install();
        if (active && active.pop === entry.pop) { place(); return; }
        close();
        active = entry;
        ensureLayer(entry.button).appendChild(entry.pop);
        entry.pop.hidden = false;
        place();
      },
      close,
      isActive(pop) { return !!active && active.pop === pop; },
    };
  })();
  function helpTip(text, labelText) {
    const popId = uid('help');
    const pop = h('span', { class: 'help-pop', id: popId, role: 'tooltip', hidden: true, text });
    const button = h('button', { type: 'button', class: 'help-btn', 'aria-label': `About ${labelText || 'this setting'}`,
      'aria-expanded': 'false', 'aria-controls': popId, 'aria-describedby': popId, text: 'i' });
    let pinned = false;
    let home = null; // where the caller placed the popover (it returns there when closed)
    const restore = () => {
      pinned = false;
      pop.hidden = true; button.setAttribute('aria-expanded', 'false');
      if (home && home.isConnected) home.appendChild(pop); else if (pop.parentNode && !button.isConnected) pop.remove();
    };
    const show = () => {
      if (!tipCtl.isActive(pop)) {
        if (pop.parentNode && pop.parentNode.nodeType === 1 && !pop.parentNode.classList.contains('help-layer')) home = pop.parentNode;
        tipCtl.open({ button, pop, close: restore });
      }
      button.setAttribute('aria-expanded', 'true');
    };
    const hide = () => { if (pinned) return; if (tipCtl.isActive(pop)) tipCtl.close(); else restore(); };
    const forceHide = () => { pinned = false; hide(); };
    button.addEventListener('click', (ev) => { ev.preventDefault(); const next = !pinned; if (next) { show(); pinned = true; } else forceHide(); });
    return {
      button, pop,
      bind(container, control) {
        const targets = [button];
        if (control && control.nodeType === 1) {
          targets.push(control);
          const prev = control.getAttribute('aria-describedby');
          control.setAttribute('aria-describedby', prev ? `${prev} ${popId}` : popId);
        }
        for (const t of targets) {
          t.addEventListener('mouseenter', show);
          t.addEventListener('mouseleave', hide);
          t.addEventListener('focus', show);
          t.addEventListener('blur', hide);
        }
        // Escape closes only the popover (not an enclosing dialog) when it is open.
        container.addEventListener('keydown', (ev) => { if (ev.key === 'Escape' && !pop.hidden) { forceHide(); ev.preventDefault(); ev.stopPropagation(); } });
        container.addEventListener('focusout', (ev) => { if (!container.contains(ev.relatedTarget)) forceHide(); });
      },
    };
  }
  // Standalone explainer for controls not built through labeled() (table
  // headers, summaries, generated forms). Returns null when unknown.
  function helpButtonFor(file, path, field, labelText) {
    const text = explainFor(file, path, field);
    if (!text) return null;
    const tip = helpTip(text, labelText || (Array.isArray(path) ? String(path[path.length - 1]) : ''));
    const wrap = h('span', { class: 'help-wrap' }, tip.button, tip.pop);
    tip.bind(wrap, null);
    return wrap;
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
    if (file === COUPLING_FILE) return !!(m.wind && m.water);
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
  // The latest preview failure applies to the current draft only if it was
  // produced from exactly these submitted files and mode.
  function failureCurrent() {
    const f = state.previewFailure;
    return !!(f && f.ref && state.draft && f.ref.files === state.draft.files && f.ref.mode === state.draft.mode);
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
        state.previewPrior = null; state.previewFailure = null; state.showPrior = false;
      } else {
        // Only analyses that matched the previous (now saved, unchanged) draft stay current.
        const matched = (ref) => !!(ref && oldDraft && ref.files === oldDraft.files && ref.mode === oldDraft.mode);
        if (matched(state.validationRef)) state.validationRef = { files: state.draft.files, mode: state.draft.mode };
        else if (c.validation) { state.validation = c.validation; state.validationRef = { files: state.draft.files, mode: state.draft.mode }; }
        else state.validationRef = null;
        state.previewRef = matched(state.previewRef) ? { files: state.draft.files, mode: state.draft.mode } : null;
        if (state.previewFailure && matched(state.previewFailure.ref)) state.previewFailure = Object.assign({}, state.previewFailure, { ref: { files: state.draft.files, mode: state.draft.mode } });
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
      state.recoverable = [];
      state.drill = null; pageState.clear();
      state.previewPrior = null; state.previewFailure = null; state.showPrior = false;
      if (state.saveUi.phase === 'failed') state.saveUi = { phase: 'idle', message: '' };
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
      state.parsedFiles = files;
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
    const hits = (field) => {
      const n = normalizeField(field);
      if (n.file && n.file !== file) return false;
      return n.path === p || n.path.startsWith(`${p}.`);
    };
    return state.validation.findings.filter((f) => {
      if (!f) return false;
      const fields = [f.field, ...(Array.isArray(f.related_fields) ? f.related_fields : [])].filter((x) => typeof x === 'string' && x);
      return fields.some(hits);
    });
  }
  function inlineFindings(file, path) {
    const list = findingsFor(file, path);
    if (!list.length) return null;
    // Findings from a validation of an earlier draft are labelled outdated,
    // never presented as current errors.
    const stale = !validationCurrent();
    return h('ul', { class: `inline-findings${stale ? ' stale' : ''}` }, list.map((f) =>
      h('li', { class: stale ? 'field-help' : f.severity === 'error' ? 'field-error' : 'field-help',
        text: `${stale ? 'OUTDATED ' : ''}${(f.severity || 'info').toUpperCase()}: ${f.message || ''}${stale ? ' (from an earlier draft; validate again)' : ''}` },
      !stale && typeof f.explanation === 'string' && f.explanation.trim() ? h('span', { class: 'finding-explain', text: ` ${f.explanation}` }) : null)));
  }

  // Structured controls --------------------------------------------
  // Strict decimal syntax shared by every numeric control (no hex, no blanks,
  // no Infinity); the value is never coerced from another type.
  const NUM_RE = /^[-+]?(\d+\.?\d*|\.\d+)([eE][-+]?\d+)?$/;
  function parseStrictNumber(raw, integer) {
    const s = String(raw).trim();
    if (!NUM_RE.test(s)) return { error: 'Not a finite decimal number.' };
    const n = Number(s);
    if (!isFinite(n)) return { error: 'Not a finite number.' };
    if (integer && !Number.isSafeInteger(n)) return { error: 'Must be an exactly representable integer.' };
    return { value: n };
  }
  // Parse a typed value for an explicit kind; never guesses a type.
  function parseTyped(kind, raw) {
    if (kind === 'number') return parseStrictNumber(raw, false);
    if (kind === 'integer') return parseStrictNumber(raw, true);
    if (kind === 'text') return { value: String(raw) };
    if (kind === 'bool') {
      const s = String(raw).trim();
      if (s === 'true') return { value: true };
      if (s === 'false') return { value: false };
      return { error: 'Choose true or false.' };
    }
    if (kind === 'list') return { value: [] };
    if (kind === 'group') return { value: {} };
    return { error: 'Choose a value type.' };
  }
  // Exact decimal-point shift of decimal text by `places` (e.g. metres ->
  // micrometres is +6). Pure string arithmetic: no binary multiplication, so
  // 0.00025 m shows as 250 µm and 250 µm is sent as the number parsed from
  // "0.00025" — the same value YAML would read from that text. Returns null
  // for text that is not a strict finite decimal.
  function shiftDecimal(text, places) {
    const m = /^([-+]?)(\d*)(?:\.(\d*))?(?:[eE]([-+]?\d+))?$/.exec(String(text).trim());
    if (!m || (!m[2] && !m[3])) return null;
    const exp = (m[4] ? parseInt(m[4], 10) : 0) + places;
    let digits = (m[2] || '') + (m[3] || '');
    let point = (m[2] || '').length + exp; // digits before the decimal point
    const lead = digits.length - digits.replace(/^0+/, '').length;
    digits = digits.slice(lead); point -= lead;
    digits = digits.replace(/0+$/, '');
    if (!digits) return '0';
    const sign = m[1] === '-' ? '-' : '';
    let body;
    if (point > 40 || point < -40) body = `${digits[0]}${digits.length > 1 ? `.${digits.slice(1)}` : ''}e${point - 1}`;
    else if (point <= 0) body = `0.${'0'.repeat(-point)}${digits}`;
    else if (point >= digits.length) body = digits + '0'.repeat(point - digits.length);
    else body = `${digits.slice(0, point)}.${digits.slice(point)}`;
    return sign + body;
  }
  // GUI display unit for a native field (from /api/metadata display_units;
  // the native unit is read from the committed snapshot). Only list-row
  // fields such as grain_classes[i].diameter_m are mapped.
  function displayUnitFor(file, path) {
    if (!metaReady() || !Array.isArray(state.meta.display_units) || path.length !== 3 || typeof path[1] !== 'number') return null;
    return state.meta.display_units.find((u) => u && u.file === file && u.path === `${path[0]}[]` && u.field === path[2]
      && Number.isInteger(u.decimal_shift)) || null;
  }
  function displayUnitsFor(file, listPath) {
    if (!metaReady() || !Array.isArray(state.meta.display_units)) return [];
    return state.meta.display_units.filter((u) => u && u.file === file && u.path === `${listPath}[]`);
  }
  // Placeholder for an ABSENT value: its verified effective value, "required",
  // or a caller override. A placeholder is not a value: rendering or focusing
  // the control never publishes it.
  function absentText(field, override) {
    if (override) return override;
    if (!field) return '';
    if (field.required) return 'required';
    // A verified native default is shown as the value it is (placeholder
    // only; never written until the user enters a value).
    if (!field.default_unavailable && Object.prototype.hasOwnProperty.call(field, 'default') && field.default !== null
      && typeof field.default !== 'object') return display(field.default);
    return '';
  }
  function numField({ file, path, label, unit, integer, help, field, absent }) {
    const v = docValue(file, path);
    const input = h('input', {
      class: 'input', type: 'text', inputmode: integer ? 'numeric' : 'decimal', spellcheck: 'false', autocomplete: 'off',
      value: v === undefined || v === null ? '' : (typeof v === 'object' ? JSON.stringify(v) : String(v)),
      placeholder: v === undefined ? absentText(field, absent) : '',
      disabled: !structuredReady(), 'data-key': `num:${file}|${path.join('.')}`,
    });
    const scalarKey = input.dataset.key;
    if (state.pendingScalars.has(scalarKey)) input.value = state.pendingScalars.get(scalarKey);
    input.addEventListener('input', () => { state.pendingScalars.set(scalarKey, input.value); updateDirtyUI(); });
    const err = h('span', { class: 'field-error', role: 'alert', hidden: true });
    input.addEventListener('change', () => {
      const raw = input.value.trim();
      err.hidden = true; input.classList.remove('invalid');
      // Typing and then clearing an absent field returns it to "not authored".
      if (raw === '' && v === undefined) { state.pendingScalars.delete(scalarKey); updateDirtyUI(); return; }
      if (raw === '') { showErr('Enter a value. To clear it, use the Clear button where offered.'); return; }
      const parsedNum = parseStrictNumber(raw, integer);
      if (parsedNum.error) { showErr(parsedNum.error); return; }
      const n = parsedNum.value;
      const submitted = input.value;
      applyEdits([{ file, path, value: n, expect: v === undefined ? null : v }], `${file} ${path.join('.')}`).then(ok => {
        if (ok && state.pendingScalars.get(scalarKey) === submitted) state.pendingScalars.delete(scalarKey);
      });
    });
    function showErr(m) { err.textContent = m; err.hidden = false; input.classList.add('invalid'); }
    const fld = labeled(label, input, { unit, help, path: `${file} · ${path.join('.')}`, explain: explainFor(file, path, field) });
    fld.appendChild(err);
    const inl = inlineFindings(file, path); if (inl) fld.appendChild(inl);
    return fld;
  }
  function textField({ file, path, label, help, field, absent }) {
    const v = docValue(file, path);
    const input = h('input', {
      class: 'input', type: 'text', spellcheck: 'false', autocomplete: 'off',
      value: v === undefined || v === null ? '' : (typeof v === 'object' ? JSON.stringify(v) : String(v)),
      placeholder: v === undefined ? absentText(field, absent) : '',
      disabled: !structuredReady(), 'data-key': `text:${file}|${path.join('.')}`,
    });
    const scalarKey = input.dataset.key;
    if (state.pendingScalars.has(scalarKey)) input.value = state.pendingScalars.get(scalarKey);
    input.addEventListener('input', () => { state.pendingScalars.set(scalarKey, input.value); updateDirtyUI(); });
    input.addEventListener('change', () => {
      const submitted = input.value;
      // Typing and then clearing an absent field leaves it unauthored (no empty string is published).
      if (submitted === '' && v === undefined) { state.pendingScalars.delete(scalarKey); updateDirtyUI(); return; }
      applyEdits([{ file, path, value: submitted, expect: v === undefined ? null : v }], `${file} ${path.join('.')}`).then(ok => {
        if (ok && state.pendingScalars.get(scalarKey) === submitted) state.pendingScalars.delete(scalarKey);
      });
    });
    const fld = labeled(label, input, { help, path: `${file} · ${path.join('.')}`, explain: explainFor(file, path, field) });
    const inl = inlineFindings(file, path); if (inl) fld.appendChild(inl);
    return fld;
  }
  // Three-state boolean: not set (effective value shown when known) /
  // true / false. Absence is never displayed as false.
  function boolSelect({ file, path, value, field, small, ariaLabel }) {
    const dflt = field && !field.default_unavailable && Object.prototype.hasOwnProperty.call(field, 'default') ? field.default : undefined;
    // An absent value shows its verified effective value plainly; choosing it never writes anything.
    const unsetLabel = typeof dflt === 'boolean' ? `${dflt} · not set` : 'not set';
    const sel = h('select', { class: `input${small ? ' input-small' : ''}`, disabled: !structuredReady(), 'data-key': `bool:${file}|${path.join('.')}`, 'aria-label': ariaLabel || path.join('.') },
      h('option', { value: '', text: unsetLabel }),
      h('option', { value: 'true', text: 'true' }),
      h('option', { value: 'false', text: 'false' }),
      value !== undefined && typeof value !== 'boolean' ? h('option', { value: '__current__', text: `${display(value)} (not true/false)` }) : null);
    sel.value = value === undefined ? '' : value === true ? 'true' : value === false ? 'false' : '__current__';
    sel.addEventListener('change', () => {
      if (sel.value === '__current__') return;
      if (sel.value === '') {
        if (value === undefined) return;
        applyEdits([{ file, path, op: 'remove', expect: value }], `remove ${path.join('.')}`);
        return;
      }
      applyEdits([{ file, path, value: sel.value === 'true', expect: value === undefined ? null : value }], `${file} ${path.join('.')}`);
    });
    return sel;
  }
  function boolField({ file, path, label, field, help }) {
    const v = docValue(file, path);
    const sel = boolSelect({ file, path, value: v, field, ariaLabel: label || path.join('.') });
    const fld = labeled(label, sel, { help: help || undefined, path: `${file} · ${path.join('.')}`, explain: explainFor(file, path, field) });
    const inl = inlineFindings(file, path); if (inl) fld.appendChild(inl);
    return fld;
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
    const fld = labeled(label, ta, { help: help || 'Structured JSON view of the native value. All fields, including ones MSL does not recognise, are shown and kept.', path: `${file} · ${path.join('.')}`, explain: explainFor(file, path, null) });
    fld.appendChild(err);
    fld.appendChild(h('div', { class: 'row-actions' }, applyBtn, resetBtn, pendNote));
    const inl = inlineFindings(file, path); if (inl) fld.appendChild(inl);
    return fld;
  }

  // ------------------------------------------------------------------
  // Native-backed form controls
  // ------------------------------------------------------------------
  let metaLoading = null;
  function loadMetadata() {
    // Retryable; a failure is shown as an explicit gap, never replaced by a stale schema.
    if (metaLoading) return metaLoading;
    metaLoading = (async () => {
      try {
        const r = await api('GET', '/api/metadata');
        state.meta = r && typeof r === 'object' ? r : { available: false, reason: 'Empty metadata response' };
      } catch (e) {
        state.meta = { available: false, reason: e.message || String(e) };
      } finally {
        metaLoading = null;
      }
      renderInspector();
    })();
    return metaLoading;
  }
  function metaReady() { return !!(state.meta && state.meta.available); }
  function metaChoice(file, pathKey) {
    if (!metaReady() || !Array.isArray(state.meta.choices)) return null;
    return state.meta.choices.find((c) => c && c.file === file && c.path === pathKey) || null;
  }
  function metaSchema(file, pathKey) {
    if (!metaReady() || !Array.isArray(state.meta.schemas)) return null;
    return state.meta.schemas.find((c) => c && c.file === file && c.path === pathKey) || null;
  }
  function metaGapNote(what) {
    const reason = state.meta ? (state.meta.reason || 'native metadata unavailable') : 'loading native metadata…';
    return h('div', { class: 'row-actions' },
      h('span', { class: 'small field-error', text: `${what}: native choice/schema metadata unavailable (${reason}). Generic controls are shown; native validation still decides.` }),
      state.meta && !state.meta.available ? h('button', { type: 'button', class: 'btn btn-small', text: 'Retry native metadata', disabled: !!metaLoading,
        onclick: () => { state.meta = null; renderInspector(); loadMetadata(); } }) : null);
  }
  function samePath(a, b) { return a.length === b.length && a.every((x, i) => x === b[i]); }
  function pendingUnder(file, path, includeParents = false) {
    const prefix = `${file}|${path.join('.')}`;
    const matches = (key) => key === prefix || key.startsWith(prefix + '.') ||
      (includeParents && (key === `${file}|` || prefix.startsWith(key + '.')));
    for (const k of state.pendingScalars.keys()) if (matches(k.split(':').slice(1).join(':'))) return true;
    for (const k of state.pendingJson.keys()) if (matches(k)) return true;
    return false;
  }
  function remember(file, path, value, why) {
    if (value === undefined) return;
    state.recoverable.unshift({ file, path, value: JSON.parse(JSON.stringify(value)), why, at: new Date().toISOString() });
    state.recoverable.length = Math.min(state.recoverable.length, 20);
  }
  async function restoreRecoverable(i) {
    const r = state.recoverable[i];
    if (!r) return;
    // A deleted list entry is re-inserted (never overwrites the entry now at that index).
    const last = r.path[r.path.length - 1];
    const current = docValue(r.file, r.path);
    let edit = { file: r.file, path: r.path, value: r.value, expect: current === undefined ? null : current };
    if (typeof last === 'number') {
      const list = docValue(r.file, r.path.slice(0, -1));
      const len = Array.isArray(list) ? list.length : 0;
      if (Array.isArray(list) || list === undefined) edit = { file: r.file, path: [...r.path.slice(0, -1), Math.min(last, len)], op: 'insert', value: r.value };
    }
    if (pendingUnder(r.file, edit.op === 'insert' ? r.path.slice(0, -1) : r.path)) {
      notify('warn', 'Apply or clear pending values here before restoring. Your typed values are kept.'); return;
    }
    if (edit.op !== 'insert' && current !== undefined && JSON.stringify(current) !== JSON.stringify(r.value)) {
      if (!(await confirmDialog('Restore the earlier value?',
        `${r.path.join('.')}: replace ${JSON.stringify(current)} with ${JSON.stringify(r.value)}?`, 'Restore value'))) return;
    }
    const action = edit.op === 'insert' ? structural(r.file, r.path.slice(0, -1), [edit], 'restore list entry')
      : applyEdits([edit], `restore ${r.path.join('.')}`);
    action.then((ok) => {
      if (ok) { const at = state.recoverable.indexOf(r); if (at >= 0) state.recoverable.splice(at, 1); renderInspector(); }
    });
  }
  function recoverablePanel() {
    if (!state.recoverable.length) return null;
    return section('Recently removed or replaced values',
      note('Kept on this page only (and in prior saved versions). Restore puts the exact value back into the draft.'),
      h('ul', { class: 'small' }, state.recoverable.map((r, i) => h('li', null,
        h('span', { class: 'mono', text: `${r.file} · ${r.path.join('.')}` }), ` — ${r.why} `,
        h('button', { type: 'button', class: 'btn btn-small btn-quiet', text: 'Restore', onclick: () => restoreRecoverable(i) })))));
  }
  function requiredBadge(field, present) {
    if (!field) return null;
    // Required status stays visible; optional fields carry no default-origin badge.
    if (field.required) return h('span', { class: `badge ${present ? 'badge-info' : 'badge-warn'}`, text: present ? 'required' : 'required · missing' });
    return null;
  }
  function removeButton(file, path, label) {
    const present = docValue(file, path) !== undefined;
    if (!present) return null;
    return h('button', {
      type: 'button', class: 'btn btn-small btn-quiet', text: label || 'Clear', 'aria-label': `${label || 'Clear'} ${path.join('.')}`, disabled: !structuredReady(),
      onclick: () => applyEdits([{ file, path, op: 'remove', expect: docValue(file, path) }], `remove ${path.join('.')}`),
    });
  }
  // `labels` maps native values to presentation labels (the native value is
  // what is stored); `optionNote(value)` adds a restriction note to a choice
  // without hiding or disabling it. An absent value shows its effective value
  // as "<value> · not set"; that option never writes anything.
  function selectField({ file, path, label, choiceKey, help, onPick, allowUnset = true, field, labels, optionNote }) {
    const v = docValue(file, path);
    const meta = metaChoice(file, choiceKey || path.join('.'));
    if (!meta) {
      const f = textField({ file, path, label, help, field });
      f.appendChild(metaGapNote(label));
      return f;
    }
    const sel = h('select', { class: 'input', disabled: !structuredReady(), 'data-key': `sel:${file}|${path.join('.')}` });
    const nameOf = (c) => (labels && labels[c] ? `${labels[c]} — ${c}` : c);
    const hasDefault = field && !field.default_unavailable && Object.prototype.hasOwnProperty.call(field, 'default') && field.default !== null;
    const dflt = hasDefault ? (labels && labels[field.default] ? labels[field.default] : display(field.default)) : null;
    if (v === undefined || allowUnset) {
      sel.appendChild(h('option', { value: '', text: v === undefined
        ? (hasDefault ? `${dflt} · not set` : '— not set —')
        : `— clear${hasDefault ? ` (back to ${dflt})` : ''} —` }));
    }
    for (const c of meta.choices) {
      const extra = optionNote ? optionNote(c) : null;
      sel.appendChild(h('option', { value: c, text: `${nameOf(c)}${extra ? ` (${extra})` : ''}` }));
    }
    if (v !== undefined && !meta.choices.includes(v)) sel.appendChild(h('option', { value: `__current__`, text: `${display(v)} (not a native choice)` }));
    sel.value = v === undefined ? '' : (meta.choices.includes(v) ? v : '__current__');
    sel.addEventListener('change', () => {
      if (sel.value === '__current__') return;
      if (sel.value === '') { applyEdits([{ file, path, op: 'remove', expect: v }], `remove ${path.join('.')}`); return; }
      if (onPick) onPick(sel.value, v); else applyEdits([{ file, path, value: sel.value }], `${file} ${path.join('.')}`);
    });
    const fld = labeled(label, sel, { help, path: `${file} · ${path.join('.')}`, explain: explainFor(file, path, field) });
    const inl = inlineFindings(file, path); if (inl) fld.appendChild(inl);
    return fld;
  }

  function typeKind(t) {
    const s = String(t || '');
    if (/\bbool\b/.test(s)) return 'bool';
    if (/^(int|int \| None|Optional\[int\])$/.test(s)) return 'int';
    if (/\b(float|int)\b/.test(s) && !/(dict|tuple|list|\[)/.test(s.replace(/Optional\[(float|int)\]/, ''))) return 'number';
    if (/^(str|str \| None|Optional\[str\])$/.test(s)) return 'text';
    return 'value';
  }
  function stripOptional(t) {
    return String(t || '').replace(/^Optional\[(.*)\]$/, '$1').replace(/\s*\|\s*None$/, '').replace(/^None\s*\|\s*/, '').trim();
  }
  // Container kind from a native type string: 'list' | 'group' | null.
  function containerKind(t) {
    const s = stripOptional(t);
    if (/^(tuple|list|Sequence|frozenset|set)\b/i.test(s)) return 'list';
    if (/^(dict|Mapping)\b/i.test(s)) return 'group';
    return null;
  }
  // Item kind of a homogeneous native sequence type ('text' | 'number' | 'integer' | 'bool' | null).
  function listItemKind(t) {
    const m = /^(?:tuple|list|Sequence|frozenset|set)\[\s*([A-Za-z_]+)/.exec(stripOptional(t));
    if (!m) return null;
    return { str: 'text', float: 'number', int: 'integer', bool: 'bool' }[m[1]] || null;
  }

  // ------------------------------------------------------------------
  // Pagination and bounded drill-down (no full-list or unbounded DOM)
  // ------------------------------------------------------------------
  const PAGE_SIZE = 25;
  const DEPTH_LIMIT = 4;     // nesting levels rendered inline per view
  const pageState = new Map();
  function pageKey(file, path) { return `${file}|${JSON.stringify(path)}`; }
  function currentPage(file, path, total) {
    const pages = Math.max(1, Math.ceil(total / PAGE_SIZE));
    const p = Math.min(Math.max(0, pageState.get(pageKey(file, path)) || 0), pages - 1);
    return { page: p, pages, start: p * PAGE_SIZE, end: Math.min(total, (p + 1) * PAGE_SIZE) };
  }
  function pendingOutsidePage(file, path, start, end) {
    // Pending typed values on other pages are kept; this only counts them.
    const prefix = `${file}|${path.join('.')}.`;
    let n = 0;
    for (const k of state.pendingScalars.keys()) {
      const body = k.split(':').slice(1).join(':');
      if (!body.startsWith(prefix)) continue;
      const idx = Number(body.slice(prefix.length).split('.')[0]);
      if (Number.isInteger(idx) && (idx < start || idx >= end)) n++;
    }
    return n;
  }
  function pager(file, path, total, noun = 'entries') {
    const { page, pages, start, end } = currentPage(file, path, total);
    if (pages <= 1) return document.createDocumentFragment();
    const go = (p) => { pageState.set(pageKey(file, path), p); renderInspector(); };
    const jump = h('input', { class: 'input input-small', type: 'text', inputmode: 'numeric', placeholder: `go to # (0–${total - 1})`, 'aria-label': `Go to ${noun} index`, autocomplete: 'off' });
    jump.addEventListener('change', () => {
      const r = parseStrictNumber(jump.value, true);
      if (r.error || r.value < 0 || r.value >= total) { jump.classList.add('invalid'); return; }
      go(Math.floor(r.value / PAGE_SIZE));
    });
    const elsewhere = pendingOutsidePage(file, path, start, end);
    return h('div', { class: 'row-actions pager' },
      h('button', { type: 'button', class: 'btn btn-small', text: '‹ Previous', disabled: page === 0, onclick: () => go(page - 1) }),
      h('span', { class: 'small muted', text: `${noun} ${start}–${end - 1} of ${total} · page ${page + 1}/${pages}` }),
      h('button', { type: 'button', class: 'btn btn-small', text: 'Next ›', disabled: page + 1 >= pages, onclick: () => go(page + 1) }),
      jump,
      elsewhere ? h('span', { class: 'badge badge-warn', text: `${elsewhere} unapplied value(s) on other pages (kept)` }) : null);
  }
  // Drill-down: re-root the generic editor at a deep path with a breadcrumb.
  function openDrill(file, path) {
    state.drill = { file, path: [...path], tab: state.activeTab };
    renderInspector();
    const body = $('inspector-body'); if (body) body.scrollTop = 0;
  }
  function drillButton(file, path, label) {
    const v = docValue(file, path);
    const size = Array.isArray(v) ? `list (${v.length})` : v && typeof v === 'object' ? `group (${Object.keys(v).length} fields)` : display(v);
    return h('div', { class: 'field' }, h('div', { class: 'field-label', text: label }),
      h('div', { class: 'row-actions' }, h('span', { class: 'small muted', text: size }),
        h('button', { type: 'button', class: 'btn btn-small', text: 'Open this group', onclick: () => openDrill(file, path) })));
  }
  function drillPanel() {
    const d = state.drill;
    const crumbs = [h('button', { type: 'button', class: 'btn btn-small btn-quiet', text: `← Return to ${(TABS.find((t) => t.id === d.tab) || {}).label || 'form'}`, onclick: () => { state.drill = null; renderInspector(); } }),
      h('span', { class: 'mono small', text: d.file })];
    d.path.forEach((seg, i) => {
      const sub = d.path.slice(0, i + 1);
      crumbs.push(h('span', { class: 'small muted', text: ' › ' }));
      crumbs.push(i === d.path.length - 1 ? h('strong', { class: 'mono small', text: String(seg) })
        : h('button', { type: 'button', class: 'btn btn-small btn-quiet mono', text: String(seg), onclick: () => openDrill(d.file, sub) }));
    });
    const v = docValue(d.file, d.path);
    return h('div', null,
      h('nav', { class: 'breadcrumb row-actions', 'aria-label': 'Nested field location' }, crumbs),
      v === undefined ? note('This field no longer exists in the draft.') : valueEditor({ file: d.file, path: d.path, label: String(d.path[d.path.length - 1]), depth: 0, open: true }));
  }

  // One field from a native dataclass description.
  function schemaField(file, path, field, choiceFor) {
    const p = [...path, field.name];
    const v = docValue(file, p);
    const label = field.name;
    const badge = requiredBadge(field, v !== undefined);
    const tipFor = () => helpButtonFor(file, p, field, label);
    let ctl;
    const choiceKey = choiceFor ? choiceFor(field.name) : null;
    if (choiceKey && metaChoice(file, choiceKey)) ctl = selectField({ file, path: p, label, choiceKey, field });
    else if (field.schema && !field.repeated) {
      ctl = h('details', { class: 'subform', open: v !== undefined },
        h('summary', null, label, ' ', badge || ''), tipFor(),
        v === undefined
          ? h('div', null, h('p', { class: 'small muted', text: 'Not set.' }),
            h('button', { type: 'button', class: 'btn btn-small', text: `Add ${label}`, onclick: () => applyEdits([{ file, path: p, value: {} }], `add ${label}`) }))
          : objectForm({ file, path: p, schema: field.schema, choiceFor: (n) => choiceFor ? choiceFor(`${field.name}.${n}`) : null }),
        removeButton(file, p, `Remove ${label}`));
      return ctl;
    } else if (field.schema && field.repeated) {
      return h('div', { class: 'field' }, h('div', { class: 'field-label-row' }, h('div', { class: 'field-label', text: label }), tipFor()), badge, listTable({ file, path: p, schema: field.schema }));
    } else {
      const kind = typeKind(field.type);
      const unit = field.dimension ? String(field.dimension) : (/_m$/.test(field.name) ? 'm' : undefined);
      const cont = containerKind(field.type);
      if (kind === 'bool') ctl = boolField({ file, path: p, label, field });
      else if (kind === 'int') ctl = numField({ file, path: p, label, integer: true, unit, field });
      else if (kind === 'number') ctl = numField({ file, path: p, label, unit, field });
      else if (kind === 'text') ctl = textField({ file, path: p, label, field });
      else if (v === undefined && cont) {
        // Unset native list/group: create the native container type, never a string.
        ctl = h('div', { class: 'field' }, h('div', { class: 'field-label-row' }, h('div', { class: 'field-label', text: label }), tipFor()),
          h('div', { class: 'row-actions' }, h('span', { class: 'small muted', text: 'Not set.' }),
            h('button', { type: 'button', class: 'btn btn-small', disabled: !structuredReady(), text: cont === 'list' ? 'Create empty list' : 'Create group',
              onclick: () => applyEdits([{ file, path: p, value: cont === 'list' ? [] : {}, expect: null }], `create ${label}`) })));
      } else if (Array.isArray(v)) {
        ctl = h('div', { class: 'field' }, h('div', { class: 'field-label-row' }, h('div', { class: 'field-label', text: label }), tipFor()), listEditor({ file, path: p, itemKind: listItemKind(field.type), depth: 1 }));
      } else if (v === undefined) {
        // Native type not mapped to one control: explicit type choice, no coercion.
        ctl = h('div', { class: 'field' }, h('div', { class: 'field-label-row' }, h('div', { class: 'field-label', text: label }), tipFor()),
          h('span', { class: 'small muted', text: 'Not set. The native type does not map to a single control; choose the value type explicitly.' }),
          addValueRow(file, p));
      } else ctl = valueEditor({ file, path: p, label, depth: 1 });
    }
    const wrap = h('div', { class: 'schema-field' }, ctl, h('div', { class: 'row-actions' }, badge, field.required ? null : removeButton(file, p),
      h('span', { class: 'small muted mono', text: field.type })));
    return wrap;
  }

  function objectForm({ file, path, schema, choiceFor, skip }) {
    const v = docValue(file, path);
    const out = h('div', { class: 'object-form' });
    const known = new Set();
    for (const field of (schema && schema.fields) || []) {
      known.add(field.name);
      if (skip && skip.has(field.name)) continue;
      out.appendChild(schemaField(file, path, field, choiceFor));
    }
    if (schema && schema.truncated) out.appendChild(h('p', { class: 'small field-error', text: 'Native schema description was truncated at the metadata field budget.' }));
    if (v && typeof v === 'object' && !Array.isArray(v)) {
      const extra = Object.keys(v).filter((k) => !known.has(k) && !(skip && skip.has(k)));
      if (extra.length) {
        out.appendChild(h('div', { class: 'banner banner-info', role: 'note' },
          h('p', { text: `Not described by the native ${schema ? schema.type : ''} adapter (${extra.length}); preserved and editable here, validated natively:` }),
          extra.map((k) => valueEditor({ file, path: [...path, k], label: k, depth: 1 }))));
      }
    }
    return out;
  }

  // Generic recursive editor for advanced/unknown structures. Inline depth is
  // bounded per view; deeper groups open as a drill-down with a breadcrumb.
  function valueEditor({ file, path, label, depth = 0, group = false, open = false }) {
    const v = docValue(file, path);
    if (group && (v === undefined || v === null)) {
      return h('details', { class: 'subform', open: true }, h('summary', { text: `${label} (not set)` }),
        v === undefined ? h('button', { type: 'button', class: 'btn btn-small', disabled: !structuredReady(), text: `Create ${label}`,
          onclick: () => applyEdits([{ file, path, value: {}, expect: null }], `create ${label}`) }) : addFieldRow(file, path));
    }
    if (v && typeof v === 'object' && depth > DEPTH_LIMIT) return drillButton(file, path, label);
    if (typeof v === 'number') return numField({ file, path, label });
    if (typeof v === 'boolean') return boolField({ file, path, label });
    if (typeof v === 'string') return textField({ file, path, label });
    if (v === null || v === undefined) {
      // Present-null or absent: explicit type choice, never a guessed type.
      return h('div', { class: 'field' }, h('div', { class: 'field-label' }, label, h('span', { class: 'path', text: `${file} · ${path.join('.')}` })),
        h('span', { class: 'small muted', text: v === null ? 'Currently null. Replace with a typed value:' : 'Not set. Choose a value type:' }),
        addValueRow(file, path, v === null ? null : undefined),
        inlineFindings(file, path));
    }
    if (Array.isArray(v)) {
      if (v.length && v.every((x) => x && typeof x === 'object' && !Array.isArray(x))) return h('div', { class: 'field' }, h('div', { class: 'field-label', text: label }), listTable({ file, path, schema: null, depth }));
      return h('div', { class: 'field' }, h('div', { class: 'field-label', text: label }), listEditor({ file, path, depth }));
    }
    const keys = Object.keys(v);
    const box = h('details', { class: 'subform', open: open || depth < 2 }, h('summary', { text: `${label} (${keys.length} field${keys.length === 1 ? '' : 's'})` }));
    const { start, end } = currentPage(file, path, keys.length);
    box.appendChild(pager(file, path, keys.length, 'fields'));
    for (const k of keys.slice(start, end)) {
      box.appendChild(h('div', { class: 'row-actions generic-field' },
        valueEditor({ file, path: [...path, k], label: k, depth: depth + 1 }),
        h('button', { type: 'button', class: 'btn btn-small btn-quiet', text: 'Remove', 'aria-label': `Remove ${k}`, disabled: !structuredReady(),
          onclick: () => removeWithRecovery(file, [...path, k], `removed field ${k}`) })));
    }
    box.appendChild(addFieldRow(file, path));
    return box;
  }
  function removeWithRecovery(file, path, why) {
    const cur = docValue(file, path);
    if (cur === undefined) return Promise.resolve(false);
    if (pendingUnder(file, path)) { notify('warn', 'Apply or clear pending typed values inside this field first. Your typed values are kept.'); return Promise.resolve(false); }
    remember(file, path, cur, why);
    return applyEdits([{ file, path, op: 'remove', expect: cur }], `remove ${path.join('.')}`).then((ok) => { renderInspector(); return ok; });
  }

  // Typed value entry with an explicit kind (number/integer/text/true-false/list/group).
  // `fixed` (an explicitly typed native list/field): no type chooser; only
  // entries of that kind can be entered.
  function typedValueInputs(defaultKind, { fixed = false, ariaLabel } = {}) {
    const k0 = defaultKind || 'number';
    if (fixed) {
      const boolOnly = k0 === 'bool';
      const input = boolOnly
        ? h('select', { class: 'input input-small', 'aria-label': ariaLabel || 'true or false' }, h('option', { value: '', text: 'choose…' }), h('option', { value: 'true', text: 'true' }), h('option', { value: 'false', text: 'false' }))
        : h('input', { class: 'input input-small', type: 'text', autocomplete: 'off', spellcheck: 'false', 'aria-label': ariaLabel || 'Value',
          inputmode: k0 === 'number' || k0 === 'integer' ? 'decimal' : 'text',
          placeholder: k0 === 'integer' ? 'integer' : k0 === 'number' ? 'number, e.g. 0.25' : 'value' });
      return { nodes: [input], input, read() { return parseTyped(k0, input.value); }, reset() { input.value = ''; } };
    }
    const kinds = [['number', 'number'], ['integer', 'integer'], ['text', 'text'], ['bool', 'true/false'], ['list', 'empty list'], ['group', 'empty group']];
    const kind = h('select', { class: 'input input-small', 'aria-label': 'Value type' }, kinds.map(([k, l]) => h('option', { value: k, text: l })));
    kind.value = k0;
    const val = h('input', { class: 'input input-small', type: 'text', placeholder: 'value', autocomplete: 'off', 'aria-label': 'Value' });
    const boolSel = h('select', { class: 'input input-small', 'aria-label': 'true or false' }, h('option', { value: '', text: 'choose…' }), h('option', { value: 'true', text: 'true' }), h('option', { value: 'false', text: 'false' }));
    const sync = () => {
      val.hidden = ['bool', 'list', 'group'].includes(kind.value);
      boolSel.hidden = kind.value !== 'bool';
      val.inputMode = kind.value === 'number' || kind.value === 'integer' ? 'decimal' : 'text';
    };
    kind.addEventListener('change', sync); sync();
    return {
      nodes: [kind, val, boolSel],
      read() { return parseTyped(kind.value, kind.value === 'bool' ? boolSel.value : val.value); },
      reset() { val.value = ''; boolSel.value = ''; },
    };
  }
  function addValueRow(file, path, expected) {
    const t = typedValueInputs();
    const btn = h('button', { type: 'button', class: 'btn btn-small', text: 'Set value', disabled: !structuredReady() });
    btn.addEventListener('click', () => {
      const r = t.read();
      if (r.error) { notify('warn', r.error); return; }
      applyEdits([{ file, path, value: r.value, expect: expected === undefined ? null : expected }], `set ${path.join('.')}`);
    });
    return h('div', { class: 'row-actions add-field' }, ...t.nodes, btn);
  }

  function addFieldRow(file, path) {
    const name = h('input', { class: 'input input-small', type: 'text', placeholder: 'new field name', autocomplete: 'off', 'aria-label': 'New field name' });
    const t = typedValueInputs();
    const add = h('button', { type: 'button', class: 'btn btn-small', text: 'Add field', disabled: !structuredReady() });
    add.addEventListener('click', () => {
      const n = name.value.trim();
      if (!n) { notify('warn', 'Enter a field name.'); return; }
      if (docValue(file, [...path, n]) !== undefined) { notify('warn', `${n} already exists.`); return; }
      const r = t.read();
      if (r.error) { notify('warn', r.error); return; }
      applyEdits([{ file, path: [...path, n], value: r.value }], `add ${n}`);
    });
    return h('div', { class: 'row-actions add-field' }, name, ...t.nodes, add);
  }

  // Typed, paginated list editor for scalar, string, boolean, nested and mixed
  // lists. Each item keeps its own type; appends use an explicit type (default
  // from the native item type or the list's homogeneous items), never coercion.
  // entryLabel(i, list) names each row for screen readers and sighted users;
  // entryNote(i, list) adds a derived, read-only note (e.g. layer thickness).
  function listEditor({ file, path, itemKind = null, depth = 0, entryLabel = null, entryNote = null }) {
    const v = docValue(file, path);
    const list = Array.isArray(v) ? v : [];
    const box = h('div', { class: 'scalar-list' });
    if (v !== undefined && !Array.isArray(v)) {
      // The malformed stored value is kept until this explicit action, which
      // remembers it on the page (earlier saved versions also keep it).
      const startBtn = h('button', { type: 'button', class: 'btn btn-small', text: 'Replace with an empty list…', disabled: !structuredReady(),
        onclick: async () => {
          const ok = await confirmDialog('Start a new list?', `${path.join('.')} currently holds ${JSON.stringify(v)}, which is not a list. Replace it with an empty list in this draft? The current value stays restorable on this page (Recently removed or replaced values) and in earlier saved versions.`, 'Replace with empty list');
          if (!ok) return;
          if (JSON.stringify(docValue(file, path)) !== JSON.stringify(v)) { notify('warn', 'The value changed while confirming; nothing was replaced.'); return; }
          remember(file, path, v, 'replaced by an empty list');
          const done = await applyEdits([{ file, path, value: [], expect: v }], `start ${path.join('.')} list`);
          if (done) renderInspector();
        } });
      box.appendChild(h('p', { class: 'small field-error', text: `Current value is not a list (${JSON.stringify(v)}); it is kept as stored and native validation decides. To author a list, replace it explicitly:` }));
      box.appendChild(h('div', { class: 'row-actions' }, startBtn));
      return box;
    }
    const { start, end } = currentPage(file, path, list.length);
    box.appendChild(pager(file, path, list.length));
    // An explicitly typed native list (e.g. depth_edges_m: float entries)
    // offers only entries of that type; a wrongly typed imported entry is
    // kept and shown with an explicit repair control, never coerced.
    const typed = ['number', 'integer', 'text', 'bool'].includes(itemKind);
    const matchesKind = (x) => (itemKind === 'number' ? typeof x === 'number'
      : itemKind === 'integer' ? typeof x === 'number' && Number.isInteger(x)
        : itemKind === 'text' ? typeof x === 'string' : itemKind === 'bool' ? typeof x === 'boolean' : true);
    for (let i = start; i < end; i++) {
      const item = list[i];
      const ip = [...path, i];
      let ctl;
      const rowLabel = entryLabel ? entryLabel(i, list) : '';
      if (typed && !matchesKind(item)) ctl = repairEntry(file, ip, item, itemKind, i);
      else if (typeof item === 'number') ctl = numField({ file, path: ip, label: rowLabel, integer: itemKind === 'integer' });
      else if (typeof item === 'string') ctl = textField({ file, path: ip, label: rowLabel });
      else if (typeof item === 'boolean') ctl = boolSelect({ file, path: ip, value: item, small: true, ariaLabel: `${path.join('.')} ${i}` });
      else if (item === null) ctl = h('div', null, h('span', { class: 'small muted', text: 'null' }), addValueRow(file, ip, null));
      else if (depth + 1 > DEPTH_LIMIT) ctl = drillButton(file, ip, `#${i}`);
      else ctl = valueEditor({ file, path: ip, label: Array.isArray(item) ? `#${i} list (${item.length})` : `#${i}`, depth: depth + 1 });
      const rowNote = entryNote ? entryNote(i, list) : null;
      const what = rowLabel || `entry ${i}`;
      box.appendChild(h('div', { class: 'row-actions list-item', role: 'group', 'aria-label': rowLabel || `${path.join('.')} entry ${i}` },
        h('span', { class: 'small muted', text: `#${i}` }), ctl,
        rowNote ? h('span', { class: 'small muted depth-thickness', text: rowNote }) : null,
        h('button', { type: 'button', class: 'btn btn-small btn-quiet', text: '↑', 'aria-label': `Move ${what} up`, disabled: i === 0,
          onclick: () => structural(file, path, [{ file, path: ip, op: 'move', to: i - 1, expect: item }], 'move entry') }),
        h('button', { type: 'button', class: 'btn btn-small btn-quiet', text: '↓', 'aria-label': `Move ${what} down`, disabled: i === list.length - 1,
          onclick: () => structural(file, path, [{ file, path: ip, op: 'move', to: i + 1, expect: item }], 'move entry') }),
        h('button', { type: 'button', class: 'btn btn-small btn-quiet', text: 'Delete', 'aria-label': `Delete ${what}`,
          onclick: () => structural(file, path, [{ file, path: ip, op: 'remove', expect: item }], 'delete entry').then((ok) => { if (ok) { remember(file, ip, item, `deleted list entry ${i}`); renderInspector(); } }) })));
    }
    const kinds = new Set(list.map((x) => (x === null ? 'null' : Array.isArray(x) ? 'list' : typeof x)));
    const homogeneous = kinds.size === 1 ? [...kinds][0] : null;
    const guess = itemKind || ({ number: 'number', string: 'text', boolean: 'bool', list: 'list', object: 'group' })[homogeneous] || 'number';
    const t = typedValueInputs(guess, { fixed: typed, ariaLabel: `New ${path.join('.')} entry` });
    const appendErr = h('span', { class: 'field-error', role: 'alert', hidden: true });
    const btn = h('button', { type: 'button', class: 'btn btn-small', text: 'Append', disabled: !structuredReady() });
    const doAppend = () => {
      const r = t.read();
      if (r.error) {
        if (typed) { appendErr.textContent = r.error; appendErr.hidden = false; if (t.input) t.input.classList.add('invalid'); } else notify('warn', r.error);
        return;
      }
      appendErr.hidden = true; if (t.input) t.input.classList.remove('invalid');
      structural(file, path, [{ file, path: [...path, list.length], op: 'insert', value: r.value }], 'append entry').then((ok) => { if (ok) { pageState.set(pageKey(file, path), Math.floor(list.length / PAGE_SIZE)); t.reset(); renderInspector(); } });
    };
    btn.addEventListener('click', doAppend);
    if (typed && t.input && t.input.tagName === 'INPUT') t.input.addEventListener('keydown', (ev) => { if (ev.key === 'Enter') { ev.preventDefault(); doAppend(); } });
    const kindWord = { number: 'decimal number', integer: 'integer', text: 'text', bool: 'true/false' }[itemKind];
    box.appendChild(h('div', { class: 'row-actions' }, h('span', { class: 'small muted', text: typed ? `Add a ${kindWord}:` : kinds.size > 1 ? 'Mixed item types; each keeps its own type.' : 'Append:' }), ...t.nodes, btn, appendErr));
    return box;
  }
  // Explicit repair of a list entry whose stored value is not of the native
  // item type: the stored value stays until the user enters a replacement.
  function repairEntry(file, ip, item, itemKind, i) {
    const t = typedValueInputs(itemKind, { fixed: true, ariaLabel: `Replacement for entry ${i}` });
    const err = h('span', { class: 'field-error', role: 'alert', hidden: true });
    const btn = h('button', { type: 'button', class: 'btn btn-small', text: 'Replace entry', disabled: !structuredReady(),
      onclick: () => {
        const r = t.read();
        if (r.error) { err.textContent = r.error; err.hidden = false; return; }
        // In-place replacement guarded by the expected stored value; the
        // imported value stays in earlier saved versions.
        applyEdits([{ file, path: ip, value: r.value, expect: item }], `repair ${ip.join('.')}`);
      } });
    const word = { number: 'a number', integer: 'an integer', text: 'text', bool: 'true/false' }[itemKind];
    return h('div', { class: 'repair-entry' },
      h('span', { class: 'small field-error', text: `Stored value ${item === undefined ? 'undefined' : JSON.stringify(item)} is not ${word}; kept as imported until you replace it (the imported value remains in earlier saved versions).` }),
      h('div', { class: 'row-actions' }, ...t.nodes, btn, err));
  }
  // Back-compatible name used by the soil forms.
  function scalarList(opts) { return listEditor(opts); }

  // Structural list changes are refused while a field inside the list has an
  // unapplied value: indices would move under the pending input.
  let structuralInFlight = false;
  function structural(file, path, edits, description) {
    if (structuralInFlight) return Promise.resolve(false);
    if (pendingUnder(file, path)) {
      notify('warn', 'Apply or clear the pending field edits in this table before adding, deleting or reordering rows. Your typed values are kept.');
      return Promise.resolve(false);
    }
    // Freeze the inspector synchronously: a user cannot type into old row
    // indices during the render/parse round trip. Inert applies to replacement
    // descendants too, including a different inspector tab opened meanwhile.
    structuralInFlight = true;
    const body = $('inspector-body');
    body.inert = true;
    body.setAttribute('aria-busy', 'true');
    return applyEdits(edits, description).finally(() => {
      structuralInFlight = false;
      body.inert = false;
      body.removeAttribute('aria-busy');
    });
  }

  // Editable table for lists of objects; columns from the native schema plus
  // any keys present in the rows (preserved even when unknown to the schema).
  function listTable({ file, path, schema, depth = 0 }) {
    const v = docValue(file, path);
    const rows = Array.isArray(v) ? v : [];
    const { start, end } = currentPage(file, path, rows.length);
    const pageRows = rows.slice(start, end);
    const cols = [];
    for (const f of (schema && schema.fields) || []) if (!f.schema) cols.push({ name: f.name, field: f });
    const nested = ((schema && schema.fields) || []).filter((f) => f.schema);
    // Columns from the schema plus every key present on the CURRENT page, so a
    // key that appears only in a later row is shown when that page is shown.
    for (const r of pageRows) if (r && typeof r === 'object' && !Array.isArray(r)) for (const k of Object.keys(r)) if (!cols.find((c) => c.name === k) && !nested.find((f) => f.name === k)) cols.push({ name: k, field: null });
    const units = path.length === 1 ? displayUnitsFor(file, path[0]) : [];
    const unitOf = (name) => units.find((u) => u.field === name) || null;
    const table = h('table', { class: 'data editable' },
      h('thead', null, h('tr', null, h('th', { text: '#' }), cols.map((c) => { const u = unitOf(c.name); return h('th', { title: c.field ? `${c.field.type}${c.field.required ? ' · required' : ''}${u ? ` · shown in ${u.display_unit}, stored in ${u.native_unit}` : ''}` : 'not in native schema adapter (preserved)' }, c.name, c.field && c.field.required ? ' *' : '', c.field ? '' : ' †', u ? h('span', { class: 'unit', text: ` (${u.display_unit})` }) : null, helpButtonFor(file, [...path, 0, c.name], c.field, c.name)); }), h('th', { text: '' }))),
      h('tbody', null, pageRows.map((row, j) => { const i = start + j; return h('tr', null,
        h('td', { class: 'num', text: String(i) }),
        cols.map((c) => h('td', null, cellInput(file, [...path, i, c.name], row && typeof row === 'object' ? row[c.name] : undefined, c.field, depth))),
        h('td', { class: 'row-actions' },
          h('button', { type: 'button', class: 'btn btn-small btn-quiet', text: '↑', 'aria-label': `Move row ${i} up`, disabled: i === 0,
            onclick: () => structural(file, path, [{ file, path: [...path, i], op: 'move', to: i - 1, expect: row }], 'move row') }),
          h('button', { type: 'button', class: 'btn btn-small btn-quiet', text: '↓', 'aria-label': `Move row ${i} down`, disabled: i === rows.length - 1,
            onclick: () => structural(file, path, [{ file, path: [...path, i], op: 'move', to: i + 1, expect: row }], 'move row') }),
          h('button', { type: 'button', class: 'btn btn-small btn-quiet', text: 'Delete', 'aria-label': `Delete row ${i}`,
            onclick: () => structural(file, path, [{ file, path: [...path, i], op: 'remove', expect: row }], 'delete row').then((ok) => { if (ok) { remember(file, [...path, i], row, `deleted row ${i}`); renderInspector(); } }) }))); })));
    const out = h('div', null, pager(file, path, rows.length, 'rows'), h('div', { class: 'table-scroll' }, table));
    if (cols.some((c) => !c.field) && schema) out.appendChild(h('p', { class: 'small muted', text: '† not described by the native schema adapter; preserved and validated natively.' }));
    if (nested.length) {
      pageRows.forEach((row, j) => {
        const i = start + j;
        out.appendChild(h('details', { class: 'subform' }, h('summary', { text: `Row ${i} nested settings` }),
          nested.map((f) => schemaField(file, [...path, i], f, null))));
      });
    }
    out.appendChild(h('div', { class: 'row-actions' },
      h('button', { type: 'button', class: 'btn btn-small', text: 'Add row', disabled: !structuredReady() || (v !== undefined && !Array.isArray(v)),
        onclick: () => structural(file, path, [{ file, path: [...path, rows.length], op: 'insert', value: {} }], 'add row').then((ok) => { if (ok) { pageState.set(pageKey(file, path), Math.floor(rows.length / PAGE_SIZE)); renderInspector(); } }) }),
      schema && schema.fields && schema.fields.some((f) => f.required) ? h('span', { class: 'small muted', text: 'New rows start empty; * marks native required fields, flagged until entered. No values are invented.' }) : null));
    const inl = inlineFindings(file, path); if (inl) out.appendChild(inl);
    return out;
  }

  function cellInput(file, path, value, field, depth = 0) {
    const du = displayUnitFor(file, path);
    const key = `${du ? `cellunit-${du.display_unit}` : 'cell'}:${file}|${path.join('.')}`;
    return recoverUnitPending(cellInputRaw(file, path, value, field, depth), file, path, key);
  }

  function cellInputRaw(file, path, value, field, depth = 0) {
    // Typed by the native field when known, else by the current value. An
    // absent value of unknown type gets an explicit type choice.
    let kind = field ? typeKind(field.type) : (typeof value === 'number' ? 'number' : typeof value === 'boolean' ? 'bool' : typeof value === 'string' ? 'text' : 'value');
    if (kind === 'value' && typeof value === 'number') kind = 'number';
    if (kind === 'value' && typeof value === 'string') kind = 'text';
    const key = `cell:${file}|${path.join('.')}`;
    const du = displayUnitFor(file, path);
    if (du) return displayUnitCell(file, path, value, field, du);
    if (kind === 'bool') return boolSelect({ file, path, value, field, small: true });
    if (kind === 'value' && value !== undefined && value !== null && typeof value === 'object') {
      if (depth + 2 > DEPTH_LIMIT) return h('button', { type: 'button', class: 'btn btn-small', text: Array.isArray(value) ? `Open list (${value.length})` : 'Open group', onclick: () => openDrill(file, path) });
      return h('details', { class: 'raw' }, h('summary', { text: Array.isArray(value) ? `list (${value.length})` : 'group' }),
        Array.isArray(value) ? listEditor({ file, path, itemKind: field ? listItemKind(field.type) : null, depth: depth + 2 }) : valueEditor({ file, path, label: String(path[path.length - 1]), depth: depth + 2 }));
    }
    if (kind === 'value') {
      const cont = field ? containerKind(field.type) : null;
      if (value === undefined && cont) {
        return h('button', { type: 'button', class: 'btn btn-small', disabled: !structuredReady(), text: cont === 'list' ? 'Create list' : 'Create group',
          onclick: () => applyEdits([{ file, path, value: cont === 'list' ? [] : {}, expect: null }], path.join('.')) });
      }
      return h('details', { class: 'raw' }, h('summary', { text: value === null ? 'null — set…' : 'not set — set…' }), addValueRow(file, path, value === null ? null : undefined));
    }
    const numeric = kind === 'number' || kind === 'int';
    const input = h('input', {
      class: `input input-small${value === undefined && field && field.required ? ' invalid' : ''}`, type: 'text', autocomplete: 'off', spellcheck: 'false',
      inputmode: numeric ? 'decimal' : undefined, 'data-key': key, 'aria-label': path.join('.'),
      value: value === undefined || value === null ? '' : String(value),
      placeholder: value === undefined ? absentText(field) : '',
      disabled: !structuredReady(),
    });
    // Hover text: the column's explainer (the header's "i" button serves keyboard users).
    const cellHelp = explainFor(file, path, field) || '';
    input.title = cellHelp;
    if (state.pendingScalars.has(key)) input.value = state.pendingScalars.get(key);
    input.addEventListener('input', () => { state.pendingScalars.set(key, input.value); updateDirtyUI(); });
    input.addEventListener('change', () => {
      const raw = input.value.trim();
      const submitted = input.value;
      let edit;
      if (raw === '') {
        if (value === undefined) { state.pendingScalars.delete(key); updateDirtyUI(); return; }
        edit = { file, path, op: 'remove', expect: value };
      } else if (numeric) {
        const r = parseStrictNumber(raw, kind === 'int');
        if (r.error) { input.classList.add('invalid'); input.title = kind === 'int' ? 'Enter an integer.' : r.error; return; }
        input.classList.remove('invalid'); input.title = cellHelp;
        edit = { file, path, value: r.value, expect: value === undefined ? null : value };
      } else edit = { file, path, value: submitted, expect: value === undefined ? null : value };
      applyEdits([edit], path.join('.')).then((ok) => { if (ok && state.pendingScalars.get(key) === submitted) { state.pendingScalars.delete(key); updateDirtyUI(); } });
    });
    return input;
  }

  function recoverUnitPending(control, file, path, currentKey) {
    const suffix = `:${file}|${path.join('.')}`;
    const stranded = [...state.pendingScalars].filter(([k]) => k !== currentKey &&
      (k.startsWith('cell:') || k.startsWith('cellunit-')) && k.endsWith(suffix));
    if (!stranded.length) return control;
    return h('span', { class: 'unit-cell' }, control, stranded.map(([k, text]) => h('span', { class: 'small banner-warn' },
      `Pending ${k.startsWith('cellunit-') ? k.slice(9, k.indexOf(':')) : 'native-unit'} text “${text}” from before metadata changed. `,
      h('button', { type: 'button', class: 'btn btn-small', text: 'Discard pending text', onclick: () => {
        state.pendingScalars.delete(k); renderInspector(); updateDirtyUI();
      } }))));
  }

  // A numeric list-row cell shown and entered in a GUI display unit (e.g. a
  // grain diameter in µm) while the document keeps the native unit (m). It
  // uses the ordinary pending/flush/stale-guard path; its pending key differs
  // from the native-unit cell so typed µm text is never read as metres if
  // metadata becomes unavailable. Unedited values are never rewritten.
  function displayUnitCell(file, path, value, field, du) {
    // Exactly one ':' before the file so pendingUnder/pendingOutsidePage
    // (which strip the "kind:" prefix) still see this pending value.
    const key = `cellunit-${du.display_unit}:${file}|${path.join('.')}`;
    const shown = typeof value === 'number' ? shiftDecimal(String(value), du.decimal_shift) : null;
    const input = h('input', {
      class: `input input-small${value === undefined && field && field.required ? ' invalid' : ''}`, type: 'text', autocomplete: 'off', spellcheck: 'false',
      inputmode: 'decimal', 'data-key': key, 'aria-label': `${path.join('.')} in ${du.display_unit} (stored in ${du.native_unit})`,
      value: shown === null ? '' : shown,
      placeholder: value === undefined || value === null ? (field && field.required ? `required (${du.display_unit})` : `not set (${du.display_unit})`) : '',
      disabled: !structuredReady(),
    });
    if (state.pendingScalars.has(key)) input.value = state.pendingScalars.get(key);
    const nativeText = h('span', { class: 'unit-native small muted mono', text: value === undefined ? `stored as ${path[path.length - 1]} (${du.native_unit})` : `= ${String(value)} ${du.native_unit} stored` });
    input.title = `Shown in ${du.display_unit}; case.yaml stores ${path.join('.')} in ${du.native_unit}. ${du.conversion || ''}`.trim();
    input.addEventListener('input', () => { state.pendingScalars.set(key, input.value); updateDirtyUI(); });
    input.addEventListener('change', () => {
      const raw = input.value.trim();
      const submitted = input.value;
      let edit;
      if (raw === '') {
        if (value === undefined || value === null) { state.pendingScalars.delete(key); updateDirtyUI(); return; }
        edit = { file, path, op: 'remove', expect: value };
      } else {
        const r = parseStrictNumber(raw, false);
        const nativeDecimal = r.error ? null : shiftDecimal(raw, -du.decimal_shift);
        const n = nativeDecimal === null ? NaN : Number(nativeDecimal);
        if (r.error || !isFinite(n)) { input.classList.add('invalid'); input.title = r.error || 'Not a finite number.'; return; }
        input.classList.remove('invalid');
        // Re-entering the displayed value is not a change: the document is not re-rendered.
        if (typeof value === 'number' && n === value) { state.pendingScalars.delete(key); updateDirtyUI(); return; }
        edit = { file, path, value: n, expect: value === undefined ? null : value };
      }
      applyEdits([edit], path.join('.')).then((ok) => { if (ok && state.pendingScalars.get(key) === submitted) { state.pendingScalars.delete(key); updateDirtyUI(); } });
    });
    return h('span', { class: 'unit-cell' }, h('span', { class: 'unit-input' }, input, h('span', { class: 'unit small', text: du.display_unit })), nativeText,
      value !== undefined && value !== null && typeof value !== 'number' ? h('span', { class: 'small banner-warn', text: 'Stored value is not a number; enter its replacement in µm.' }) : null);
  }

  // Mapping keyed by grain class (grain_mixture.fractions, inflow fluxes).
  function classMap({ file, path, label, unit }) {
    const v = docValue(file, path);
    const ids = (docValue('case.yaml', ['grain_classes']) || []).map((c) => c && c.class_id).filter((x) => typeof x === 'string');
    const keys = [...ids];
    if (v && typeof v === 'object' && !Array.isArray(v)) for (const k of Object.keys(v)) if (!keys.includes(k)) keys.push(k);
    if (!keys.length) return h('p', { class: 'small muted', text: `${label}: add grain classes first.` });
    const { start, end } = currentPage(file, path, keys.length);
    return h('div', { class: 'field' }, h('div', { class: 'field-label-row' }, h('div', { class: 'field-label' }, label, unit ? h('span', { class: 'unit', text: unit }) : null), helpButtonFor(file, path, null, label)),
      pager(file, path, keys.length, 'classes'),
      h('table', { class: 'data editable' }, h('tbody', null, keys.slice(start, end).map((k) => h('tr', null,
        h('th', { text: k, title: ids.includes(k) ? 'grain class' : 'not a current grain class — native validation will refuse it' }, ids.includes(k) ? '' : ' ⚠'),
        h('td', null, cellInput(file, [...path, k], v && typeof v === 'object' ? v[k] : undefined, { type: 'float', required: true })))))),
      inlineFindings(file, path));
  }

  // Boundary x/y: native string or {kind, inflow_flux_kg_m_s} mapping.
  function boundaryField(axis) {
    const file = 'case.yaml'; const path = ['geometry', `boundary_${axis}`];
    const v = docValue(file, path);
    const isMap = v && typeof v === 'object' && !Array.isArray(v);
    const kind = isMap ? v.kind : v;
    const meta = metaChoice(file, `geometry.boundary_${axis}`);
    const out = h('div', { class: 'subform' }, h('h4', { text: `${axis.toUpperCase()} boundary` }));
    if (!meta) { out.appendChild(valueEditor({ file, path, label: `boundary_${axis}` })); out.appendChild(metaGapNote('Boundary kind')); return out; }
    const sel = h('select', { class: 'input', disabled: !structuredReady(), 'data-key': `sel:${file}|${path.join('.')}` },
      kind === undefined ? h('option', { value: '', text: '— not set —' }) : null,
      meta.choices.map((c) => h('option', { value: c, text: c })),
      kind !== undefined && !meta.choices.includes(kind) ? h('option', { value: '__current__', text: `${display(kind)} (not a native choice)` }) : null);
    sel.value = kind === undefined ? '' : meta.choices.includes(kind) ? kind : '__current__';
    sel.addEventListener('change', async () => {
      const next = sel.value;
      if (!next || next === '__current__') return;
      if (next === 'prescribed') {
        // Mapping form so per-class inflow can be entered; existing mapping keys kept.
        if (isMap) applyEdits([{ file, path: [...path, 'kind'], value: next }], `boundary_${axis}`);
        else applyEdits([{ file, path, value: { kind: next }, expect: v === undefined ? null : v }], `boundary_${axis}`);
        return;
      }
      if (isMap && v.inflow_flux_kg_m_s !== undefined) {
        const ok = await confirmDialog(`Make ${axis} boundary ${next}?`, `A ${next} boundary does not accept inflow fluxes. The current inflow values will be removed from the draft; they remain restorable on this page and in earlier saved versions.`, 'Remove inflow and switch');
        if (!ok) { sel.value = kind; return; }
        remember(file, [...path, 'inflow_flux_kg_m_s'], v.inflow_flux_kg_m_s, `inflow removed when ${axis} boundary became ${next}`);
        applyEdits([{ file, path: [...path, 'inflow_flux_kg_m_s'], op: 'remove', expect: v.inflow_flux_kg_m_s }, { file, path: [...path, 'kind'], value: next }], `boundary_${axis}`);
      } else if (isMap) applyEdits([{ file, path: [...path, 'kind'], value: next }], `boundary_${axis}`);
      else applyEdits([{ file, path, value: next, expect: v === undefined ? null : v }], `boundary_${axis}`);
    });
    out.appendChild(labeled('Kind', sel, { path: `${file} · ${path.join('.')}`, help: isMap ? 'Stored as a mapping.' : 'Stored as a plain value.', explain: explainFor(file, path, null) }));
    if (kind === 'prescribed') {
      if (isMap) out.appendChild(classMap({ file, path: [...path, 'inflow_flux_kg_m_s'], label: 'Inflow flux per grain class (required, ≥ 0)', unit: 'kg/m/s' }));
      else out.appendChild(h('button', { type: 'button', class: 'btn btn-small', text: 'Enter inflow fluxes', onclick: () => applyEdits([{ file, path, value: { kind: 'prescribed' }, expect: v }], `boundary_${axis}`) }));
    }
    if (isMap) {
      const extra = Object.keys(v).filter((k) => k !== 'kind' && k !== 'inflow_flux_kg_m_s');
      extra.forEach((k) => out.appendChild(valueEditor({ file, path: [...path, k], label: `${k} (preserved; not in native boundary adapter)` })));
    }
    const inl = inlineFindings(file, path); if (inl) out.appendChild(inl);
    return out;
  }

  // A base-surface method selector (primary topography or additional base):
  // a method change keeps a structurally native draft (exactly one matching
  // parameter section) and makes the previous section restorable.
  function baseSections() { return metaReady() && state.meta.topography_bases ? state.meta.topography_bases : {}; }
  function basePicker({ path, choiceKey, label }) {
    const file = 'case.yaml';
    const sections = baseSections();
    return selectField({ file, path: [...path, 'base'], label, choiceKey, allowUnset: false, onPick: (next, prev) => {
      const obj = docValue(file, path) || {};
      const edits = [];
      for (const name of Object.keys(sections)) {
        if (name !== next && obj[name] !== undefined) {
          remember(file, [...path, name], obj[name], `section removed when base changed from ${prev} to ${next}`);
          edits.push({ file, path: [...path, name], op: 'remove', expect: obj[name] });
        }
      }
      edits.push({ file, path: [...path, 'base'], value: next });
      if (sections[next] && obj[next] === undefined) edits.push({ file, path: [...path, next], value: {} });
      applyEdits(edits, `${path.join('.')}.base`);
    } });
  }
  function baseParams(path) {
    const file = 'case.yaml';
    const base = docValue(file, [...path, 'base']);
    const sec = baseSections()[base];
    if (!base || base === 'flat') return note('Flat base: no parameter section.');
    if (base === 'imported') return note('Imported base: parameters come from the elevation import below.');
    if (!sec) return metaReady() ? h('p', { class: 'small field-error', text: `No native parameter description for base “${base}”.` }) : metaGapNote('Base parameters');
    return h('div', null, h('p', { class: 'small muted', text: `Parameters of the ${base} surface` }), objectForm({ file, path: [...path, base], schema: sec }));
  }

  function newRealization() {
    const buf = new Uint32Array(1);
    crypto.getRandomValues(buf);
    const seed = buf[0] & 0x7fffffff;
    const old = docValue('case.yaml', ['seed']);
    applyEdits([{ file: 'case.yaml', path: ['seed'], value: seed, expect: old === undefined ? null : old }], 'seed').then((ok) => {
      if (ok) { notify('info', `Case seed changed ${display(old)} → ${seed}. Save to keep it; Preview to see the new realization.`); renderInspector(); }
    });
  }

  function importElevationForm() {
    const file = 'case.yaml'; const path = ['import', 'elevation'];
    const v = docValue(file, path);
    const out = h('div');
    if (v === undefined) {
      out.appendChild(note('No elevation import is authored.'));
      out.appendChild(h('button', { type: 'button', class: 'btn btn-small', text: 'Add elevation import', onclick: () => applyEdits([{ file, path, value: { source: {} } }], 'import.elevation') }));
      return out;
    }
    const assets = (state.saved.assets || []).map((a) => a.name);
    const cur = docValue(file, [...path, 'source', 'path']);
    const sel = h('select', { class: 'input', disabled: !structuredReady(), 'data-key': `sel:${file}|import.elevation.source.path` },
      h('option', { value: '', text: assets.length ? '— choose an uploaded source —' : 'No uploaded sources (upload in Provenance & assets)' }),
      assets.map((a) => h('option', { value: a, text: a })),
      cur && !assets.includes(cur) ? h('option', { value: '__current__', text: `${cur} (not uploaded)` }) : null);
    sel.value = cur ? (assets.includes(cur) ? cur : '__current__') : '';
    sel.addEventListener('change', () => { if (sel.value && sel.value !== '__current__') applyEdits([{ file, path: [...path, 'source', 'path'], value: sel.value }], 'import source'); });
    out.appendChild(labeled('Original source file', sel, { path: `${file} · import.elevation.source.path`, help: 'Generation always reads the original uploaded source and this recipe, never a previous processed result.',
      explain: explainFor(file, [...path, 'source', 'path'], null) }));
    const srcSchema = metaSchema(file, 'import.*.source');
    const choiceFor = (n) => ({ format: 'import.*.source.format', row_order: 'import.*.source.row_order', horizontal_units: 'import.*.source.horizontal_units', value_kind: 'import.*.source.value_kind' })[n] || null;
    if (srcSchema) out.appendChild(objectForm({ file, path: [...path, 'source'], schema: srcSchema, choiceFor, skip: new Set(['path', 'value_units']) }));
    else out.appendChild(metaGapNote('Import source settings'));
    if (srcSchema) {
      const f = srcSchema.fields.find((x) => x.name === 'value_units');
      out.appendChild(h('div', { class: 'schema-field' }, valueUnitsField([...path, 'source'], f, srcSchema.fields.find((x) => x.name === 'value_kind')),
        h('div', { class: 'row-actions' }, requiredBadge(f, docValue(file, [...path, 'source', 'value_units']) !== undefined), removeButton(file, [...path, 'source', 'value_units']))));
    }
    out.appendChild(transformsEditor([...path, 'transforms']));
    out.appendChild(removeButton(file, path, 'Remove elevation import'));
    return out;
  }

  // value_units options depend on the effective value_kind (native kind ->
  // unit table). An incompatible current value is shown, never cleared.
  function valueUnitsField(srcPath, field, kindField) {
    const file = 'case.yaml';
    const p = [...srcPath, 'value_units'];
    const v = docValue(file, p);
    const tables = metaReady() && state.meta.transforms ? state.meta.transforms.value_units_by_kind : null;
    const authoredKind = docValue(file, [...srcPath, 'value_kind']);
    const kind = authoredKind !== undefined ? authoredKind : (kindField && kindField.default);
    const units = tables && typeof kind === 'string' ? tables[kind] : null;
    if (!tables || !Array.isArray(units)) {
      const f = textField({ file, path: p, label: 'value_units' });
      f.appendChild(tables ? h('p', { class: 'small field-error', text: `No native unit table for value kind ${display(kind)}; native validation decides.` }) : metaGapNote('Value units'));
      return f;
    }
    const dfltVal = field && !field.default_unavailable && field.default !== undefined && field.default !== null ? display(field.default) : null;
    const sel = h('select', { class: 'input', disabled: !structuredReady(), 'data-key': `sel:${file}|${p.join('.')}` },
      h('option', { value: '', text: dfltVal ? `${dfltVal} · not set` : '— not set —' }),
      units.map((u) => h('option', { value: u, text: u })),
      v !== undefined && !units.includes(v) ? h('option', { value: '__current__', text: `${display(v)} (not a native ${kind} unit)` }) : null);
    sel.value = v === undefined ? '' : units.includes(v) ? v : '__current__';
    sel.addEventListener('change', () => {
      if (sel.value === '__current__') return;
      if (sel.value === '') { if (v !== undefined) applyEdits([{ file, path: p, op: 'remove', expect: v }], 'value_units'); return; }
      applyEdits([{ file, path: p, value: sel.value, expect: v === undefined ? null : v }], 'value_units');
    });
    const effective = v !== undefined ? v : field && field.default;
    const fld = labeled('value_units', sel, { path: `${file} · ${p.join('.')}`, help: `Units for value kind “${kind}”.`, explain: explainFor(file, p, field) });
    if (effective !== undefined && !units.includes(effective)) {
      fld.appendChild(h('p', { class: 'small field-error', text: `${display(effective)} is not a ${kind} unit. It is kept; choose a ${kind} unit or change value kind.` }));
    }
    const inl = inlineFindings(file, p); if (inl) fld.appendChild(inl);
    return fld;
  }

  function transformsEditor(path) {
    const file = 'case.yaml';
    const reg = metaReady() ? state.meta.transforms : null;
    const steps = docValue(file, path);
    const list = Array.isArray(steps) ? steps : [];
    const out = h('div', { class: 'subform' }, h('h4', { text: 'Transforms (applied in order to the original source)' }));
    if (!reg) { out.appendChild(metaGapNote('Transform steps')); out.appendChild(valueEditor({ file, path, label: 'transforms' })); return out; }
    const { start, end } = currentPage(file, path, list.length);
    out.appendChild(pager(file, path, list.length, 'transforms'));
    list.slice(start, end).forEach((step, j) => {
      const i = start + j;
      const name = step && step.name;
      const spec = reg.steps[name];
      const stepText = window.MSL_PARAMETER_HELP ? window.MSL_PARAMETER_HELP.transformHelp(String(name), undefined, spec) : null;
      const box = h('div', { class: 'list-card' }, h('header', null, h('span', { class: 'title', text: `${i + 1}. ${display(name)}` }),
        stepText ? h('span', { class: 'small muted', text: stepText }) : null,
        h('button', { type: 'button', class: 'btn btn-small btn-quiet', text: '↑', disabled: i === 0, onclick: () => structural(file, path, [{ file, path: [...path, i], op: 'move', to: i - 1, expect: step }], 'move step') }),
        h('button', { type: 'button', class: 'btn btn-small btn-quiet', text: '↓', disabled: i === list.length - 1, onclick: () => structural(file, path, [{ file, path: [...path, i], op: 'move', to: i + 1, expect: step }], 'move step') }),
        h('button', { type: 'button', class: 'btn btn-small btn-quiet', text: 'Delete', onclick: () => structural(file, path, [{ file, path: [...path, i], op: 'remove', expect: step }], 'delete step') })));
      if (!step || typeof step !== 'object' || Array.isArray(step)) {
        box.appendChild(h('p', { class: 'small field-error', text: 'Not a transform mapping; preserved. Native validation decides.' }));
        box.appendChild(valueEditor({ file, path: [...path, i], label: `step ${i}`, depth: 1 }));
      } else if (!spec) {
        box.appendChild(h('p', { class: 'small field-error', text: 'Not a native authorable transform; preserved and editable below.' }));
        box.appendChild(valueEditor({ file, path: [...path, i], label: `step ${i}`, depth: 1 }));
      } else {
        const loc = transformLocations(step);
        for (const k of spec.required) box.appendChild(transformParam(file, [...path, i], k, spec, loc, true));
        for (const k of Object.keys(spec.optional)) box.appendChild(transformParam(file, [...path, i], k, spec, loc, false));
        const known = new Set([...spec.required, ...Object.keys(spec.optional)]);
        const unknownFlat = Object.keys(loc.flat).filter((k) => !known.has(k));
        const unknownNested = loc.nested ? Object.keys(loc.nested).filter((k) => !known.has(k)) : [];
        if (unknownFlat.length || unknownNested.length || loc.badNested) {
          box.appendChild(h('div', { class: 'banner banner-warn', role: 'note' },
            h('p', { text: 'Keys not in the native schema for this transform (preserved; native validation refuses unknown keys):' }),
            unknownFlat.map((k) => valueEditor({ file, path: [...path, i, k], label: `${k} (step level)`, depth: 2 })),
            unknownNested.map((k) => valueEditor({ file, path: [...path, i, 'parameters', k], label: `parameters.${k}`, depth: 2 })),
            loc.badNested ? valueEditor({ file, path: [...path, i, 'parameters'], label: 'parameters (not a mapping)', depth: 2 }) : null));
        }
        box.appendChild(h('p', { class: 'small muted', text: loc.nested
          ? 'Resolved form: values under “parameters” override step-level values (native resolve_transform_step).'
          : 'Authored flat form (native): parameters are stored at step level.' }));
      }
      out.appendChild(box);
    });
    const pick = h('select', { class: 'input input-small', 'aria-label': 'Transform to add' }, Object.keys(reg.steps).map((s) => h('option', { value: s, text: s })));
    out.appendChild(h('div', { class: 'row-actions' }, pick, h('button', { type: 'button', class: 'btn btn-small', text: 'Add step',
      onclick: () => structural(file, path, [{ file, path: [...path, list.length], op: 'insert', value: { name: pick.value } }], 'add transform').then((ok) => {
        if (ok) { pageState.set(pageKey(file, path), Math.floor(list.length / PAGE_SIZE)); renderInspector(); }
      }) }),
      h('span', { class: 'small muted', text: `Automatic (not authorable): ${reg.automatic.join(', ')}` })));
    return out;
  }
  // Flat {name, k: v} and resolved {name, parameters: {k: v}} are both native;
  // parameters keys win. This adapter only reads/writes the recipe.
  function transformLocations(step) {
    const flat = {};
    for (const [k, val] of Object.entries(step)) if (k !== 'name' && k !== 'parameters') flat[k] = val;
    const hasParams = Object.prototype.hasOwnProperty.call(step, 'parameters');
    const nested = hasParams && step.parameters && typeof step.parameters === 'object' && !Array.isArray(step.parameters) ? step.parameters : null;
    if (!nested && hasParams) flat.parameters = step.parameters; // not a mapping: native treats it as an unknown key
    return { flat, nested, badNested: hasParams && !nested };
  }
  function transformParam(file, stepPath, k, spec, loc, required) {
    const inFlat = Object.prototype.hasOwnProperty.call(loc.flat, k);
    const inNested = !!loc.nested && Object.prototype.hasOwnProperty.call(loc.nested, k);
    const v = inNested ? loc.nested[k] : inFlat ? loc.flat[k] : undefined;
    // Write where the effective value lives; new values follow the step's form.
    const target = inNested || (!inFlat && loc.nested) ? [...stepPath, 'parameters', k] : [...stepPath, k];
    const removeAll = () => {
      const edits = [];
      if (inNested) edits.push({ file, path: [...stepPath, 'parameters', k], op: 'remove', expect: loc.nested[k] });
      if (inFlat) edits.push({ file, path: [...stepPath, k], op: 'remove', expect: loc.flat[k] });
      return edits;
    };
    const setTo = (value) => [{ file, path: target, value, expect: v === undefined ? null : v }];
    const choices = spec.choices[k];
    const integer = Array.isArray(spec.integer) && spec.integer.includes(k);
    let ctl;
    if (choices) {
      const opt = spec.optional[k];
      const dflt = required ? '— required —' : opt === undefined || opt === null ? '— not set —' : `${display(opt)} · not set`;
      const sel = h('select', { class: 'input input-small', disabled: !structuredReady(), 'aria-label': k },
        h('option', { value: '', text: dflt }), choices.map((c) => h('option', { value: c, text: c })),
        v !== undefined && !choices.includes(v) ? h('option', { value: '__current__', text: `${display(v)} (not a native choice)` }) : null);
      sel.value = v === undefined ? '' : choices.includes(v) ? v : '__current__';
      sel.addEventListener('change', () => {
        if (sel.value === '__current__') return;
        const edits = sel.value ? setTo(sel.value) : removeAll();
        if (edits.length) applyEdits(edits, k);
      });
      ctl = sel;
    } else {
      const key = `tf:${file}|${[...stepPath, k].join('.')}`;
      const input = h('input', {
        class: `input input-small${v === undefined && required ? ' invalid' : ''}`, type: 'text', autocomplete: 'off', spellcheck: 'false',
        inputmode: 'decimal', 'data-key': key, 'aria-label': k, disabled: !structuredReady(),
        value: v === undefined || v === null ? '' : String(v),
        placeholder: v === undefined ? (required ? 'required' : spec.optional[k] === undefined || spec.optional[k] === null ? '' : display(spec.optional[k])) : v === null ? 'null (unset)' : '',
      });
      if (state.pendingScalars.has(key)) input.value = state.pendingScalars.get(key);
      input.addEventListener('input', () => { state.pendingScalars.set(key, input.value); updateDirtyUI(); });
      input.addEventListener('change', () => {
        const raw = input.value.trim();
        const submitted = input.value;
        let edits;
        if (raw === '') {
          edits = removeAll();
          if (!edits.length) { state.pendingScalars.delete(key); updateDirtyUI(); return; }
        } else {
          const r = parseStrictNumber(raw, integer);
          if (r.error) { input.classList.add('invalid'); input.title = integer ? 'Native validation requires an integer here.' : r.error; return; }
          edits = setTo(r.value);
        }
        applyEdits(edits, k).then((ok) => { if (ok && state.pendingScalars.get(key) === submitted) { state.pendingScalars.delete(key); updateDirtyUI(); } });
      });
      ctl = input;
    }
    const shadow = inFlat && inNested ? h('span', { class: 'small field-error', text: `step-level ${display(loc.flat[k])} is overridden by parameters value ${display(loc.nested[k])}` }) : null;
    const stepName = docValue(file, [...stepPath, 'name']);
    const helpText = window.MSL_PARAMETER_HELP ? window.MSL_PARAMETER_HELP.transformHelp(String(stepName), k, spec) : null;
    const row = h('div', { class: 'row-actions' }, h('span', { class: 'small', text: `${k}${required ? ' *' : ''}${integer ? ' (integer)' : ''}` }), ctl,
      !required && v !== undefined ? h('button', { type: 'button', class: 'btn btn-small btn-quiet', text: 'Clear', 'aria-label': `Clear ${k}`, disabled: !structuredReady(), onclick: () => applyEdits(removeAll(), `remove ${k}`) }) : null,
      shadow);
    if (helpText) {
      const tip = helpTip(helpText, k);
      row.insertBefore(h('span', { class: 'help-wrap' }, tip.button, tip.pop), row.children[1]);
      tip.bind(row, ctl);
    }
    return row;
  }

  // Native topographic-wind update policy.
  function updatePolicyForm() {
    const file = 'model.yaml'; const path = ['topographic_wind', 'update_policy'];
    const mode = docValue(file, [...path, 'mode']);
    const needsCadence = mode === 'commit_cadence' || mode === 'cadence_or_threshold';
    const needsThreshold = mode === 'elevation_threshold' || mode === 'cadence_or_threshold';
    return h('div', { class: 'subform' }, h('h4', { text: 'Topographic wind update policy' }),
      selectField({ file, path: [...path, 'mode'], label: 'Recompute when', choiceKey: 'topographic_wind.update_policy.mode' }),
      needsCadence ? numField({ file, path: [...path, 'recompute_every_n_surface_changes'], label: 'Recompute every N surface changes', integer: true, help: 'Required by this policy (positive integer).' }) : null,
      needsThreshold ? numField({ file, path: [...path, 'max_elevation_change_since_recompute_m'], label: 'Elevation change threshold (Δ elevation since last recompute)', unit: 'm', help: 'Required by this policy (≥ 0).' }) : null,
      !needsCadence && docValue(file, [...path, 'recompute_every_n_surface_changes']) !== undefined ? h('div', { class: 'row-actions' }, h('span', { class: 'small muted', text: 'Cadence value is ignored by this policy.' }), removeButton(file, [...path, 'recompute_every_n_surface_changes'])) : null,
      !needsThreshold && docValue(file, [...path, 'max_elevation_change_since_recompute_m']) !== undefined ? h('div', { class: 'row-actions' }, h('span', { class: 'small muted', text: 'Threshold value is ignored by this policy.' }), removeButton(file, [...path, 'max_elevation_change_since_recompute_m'])) : null,
      h('p', { class: 'small muted', text: 'Runtime-only: this policy acts during wind transport. The terrain preview does not evaluate it.' }));
  }

  // Depth edges: thicknesses are derived only when every edge is a finite
  // number and the edges strictly increase; otherwise nothing is derived.
  function validDepthEdges(edges) {
    return Array.isArray(edges) && edges.length >= 2 && edges.every((e) => typeof e === 'number' && isFinite(e))
      && edges.every((e, i) => i === 0 || e > edges[i - 1]);
  }
  const thick = (a, b) => display(Number((b - a).toPrecision(12)));
  function depthEdgeLabel(i) { return i === 0 ? 'Surface boundary (depth edge 0)' : `Boundary ${i} (bottom of layer ${i})`; }
  function depthEdgeNote(i, edges) {
    if (i === 0 || !validDepthEdges(edges)) return null;
    return `layer ${i} thickness ${thick(edges[i - 1], edges[i])} m`;
  }
  function depthThicknessSummary(edges) {
    if (!Array.isArray(edges) || edges.length < 2) return null;
    if (!validDepthEdges(edges)) return h('p', { class: 'small muted', text: 'Layer thicknesses are shown once every depth edge is a number and the edges strictly increase.' });
    return h('p', { class: 'small muted', text: `Layer thicknesses (m): ${edges.slice(1).map((e, i) => `${i + 1}: ${thick(edges[i], e)}`).join(' · ')}` });
  }
  function soilLayersForm() {
    const file = 'water.yaml';
    const meta = metaReady() ? state.meta.syrup_soil_layers : null;
    const edges = docValue(file, ['soil_layers', 'depth_edges_m']);
    const L = Array.isArray(edges) ? Math.max(0, edges.length - 1) : 0;
    const out = h('div');
    if (!meta) { out.appendChild(metaGapNote('SYRUP soil layer parameters')); out.appendChild(valueEditor({ file, path: ['soil_layers'], label: 'soil_layers' })); return out; }
    out.appendChild(h('p', { class: 'small muted', text: `${L} layer(s) from depth_edges_m. Retention values are per layer (L) or one for all, diffusivity/conductivity per interface (L−1) or one for all; stress, factor and coefficient are single numbers.` }));
    const choices = meta.choices || {};
    const rules = meta.mode_rules || null;
    const selectorParam = rules ? meta.parameters.find((x) => x.name === rules.selector) : null;
    const authoredMode = rules ? docValue(file, ['soil_layers', rules.selector]) : undefined;
    const effMode = authoredMode !== undefined ? authoredMode : selectorParam && selectorParam.default;
    const modeRule = rules && typeof effMode === 'string' ? rules.modes[effMode] || null : null;
    const modeName = `${rules ? rules.selector : 'diffusion_mode'} “${display(effMode)}”`;
    // Status of an absent parameter: required (always or by the selected
    // mode), refused by the selected mode, or optional (no badge; any
    // verified effective value is shown in the control itself).
    const status = (p) => {
      if (p.required) return { kind: 'required', text: 'required · missing' };
      if (modeRule && modeRule.requires.includes(p.name)) return { kind: 'required', text: `required by ${modeName} · missing` };
      if (modeRule && modeRule.refuses.includes(p.name)) return { kind: 'refused', text: `not used with ${modeName} — leave unset` };
      if (rules && !modeRule && Object.values(rules.modes).some((r) => r.requires.includes(p.name) || r.refuses.includes(p.name))) return { kind: 'mode', text: 'depends on the diffusion mode' };
      return { kind: 'optional', text: '' };
    };
    for (const p of meta.parameters) {
      const path = ['soil_layers', p.name];
      const v = docValue(file, path);
      const st = status(p);
      const badge = v !== undefined ? requiredBadge(p, true)
        : st.text ? h('span', { class: `badge ${st.kind === 'required' ? 'badge-warn' : 'badge-info'}`, text: st.text }) : null;
      let ctl;
      if (p.name === 'depth_edges_m') ctl = h('div', { class: 'field' }, h('div', { class: 'field-label-row' }, h('div', { class: 'field-label' }, 'depth_edges_m', h('span', { class: 'unit', text: 'm, from 0, increasing' })), helpButtonFor(file, path, p, 'depth_edges_m')),
        depthThicknessSummary(edges),
        listEditor({ file, path, itemKind: 'number', entryLabel: depthEdgeLabel, entryNote: depthEdgeNote }));
      else if (choices[p.name]) ctl = selectField({ file, path, label: p.name, choiceKey: `soil_layers.${p.name}`, field: p });
      else if (typeof p.default === 'boolean' || typeof v === 'boolean') ctl = boolField({ file, path, label: p.name, field: p });
      else if (typeof p.default === 'string' || typeof v === 'string') ctl = textField({ file, path, label: p.name, field: p });
      else ctl = shapedSoilField(file, path, p, v, L, st.text);
      const present = v !== undefined;
      const conflictNote = present && st.kind === 'refused'
        ? h('p', { class: 'small field-error', text: `${p.name} is authored but ${modeName} refuses it. It is kept; native validation will refuse it. Remove it or change the diffusion mode.` }) : null;
      out.appendChild(h('div', { class: 'schema-field' }, ctl, conflictNote, h('div', { class: 'row-actions' }, badge, p.required ? null : removeButton(file, path))));
    }
    if (meta.diffusion_note) {
      out.appendChild(h('p', { class: 'small muted', text: `Native rule: ${meta.diffusion_note}${rules ? '' : ' (Mode-dependent labels unavailable: see metadata gaps.)'}` }));
    }
    const sl = docValue(file, ['soil_layers']);
    if (sl && typeof sl === 'object') {
      const known = new Set(meta.parameters.map((p) => p.name));
      Object.keys(sl).filter((k) => !known.has(k)).forEach((k) => out.appendChild(valueEditor({ file, path: ['soil_layers', k], label: `${k} (not a native soil_layers parameter)` })));
    }
    return out;
  }

  // A soil parameter whose native shape is known: 'layer' (L), 'interface'
  // (L-1) or 'scalar'. Conversions are offered only where native accepts the
  // resulting shape; collapsing a vector is confirmed and the removed values
  // stay restorable.
  function shapedSoilField(file, path, p, v, L, absent) {
    const shape = p.shape || null;
    const n = shape === 'layer' ? L : shape === 'interface' ? Math.max(0, L - 1) : 0;
    const what = shape === 'layer' ? `one value per layer (${L})` : shape === 'interface' ? `one value per interface between layers (L−1 = ${n})` : 'one number (scalar only)';
    const label = `${p.name}${shape ? ` — ${shape === 'scalar' ? 'scalar' : shape === 'layer' ? 'per layer or one for all' : 'per interface or one for all'}` : ''}`;
    if (Array.isArray(v)) {
      const lenNote = shape && shape !== 'scalar' && v.length !== n ? h('p', { class: 'small field-error', text: `Native expects ${what}; this list has ${v.length}. Kept as entered; native validation decides.` }) : null;
      const scalarNote = shape === 'scalar' ? h('p', { class: 'small field-error', text: 'Native accepts a single number here, not a list. Kept as entered; native validation will refuse it.' }) : null;
      return h('div', { class: 'field' }, h('div', { class: 'field-label-row' }, h('div', { class: 'field-label', text: label }), helpButtonFor(file, path, p, p.name)),
        listEditor({ file, path, itemKind: 'number' }), lenNote, scalarNote,
        h('button', { type: 'button', class: 'btn btn-small btn-quiet', text: 'Use one value for all…', disabled: !v.length || typeof v[0] !== 'number' || !structuredReady(),
          onclick: () => collapseToScalar(file, path, v) }));
    }
    const offerVector = shape && shape !== 'scalar' && typeof v === 'number' && n > 0;
    return h('div', null, numField({ file, path, label, field: p, absent, help: shape ? `Native shape: ${what}.` : 'Native shape not described by the adapter; native validation decides.' }),
      offerVector ? h('button', { type: 'button', class: 'btn btn-small btn-quiet', disabled: !structuredReady(),
        text: shape === 'layer' ? `Enter per-layer values (${n})` : `Enter per-interface values (${n})`,
        onclick: () => applyEdits([{ file, path, value: Array(n).fill(v), expect: v }], p.name) }) : null);
  }
  async function collapseToScalar(file, path, v) {
    if (pendingUnder(file, path)) { notify('warn', 'Apply or clear the pending values in this list first. Your typed values are kept.'); return; }
    const kept = v[0];
    const dropped = v.slice(1);
    const differs = dropped.filter((x) => x !== kept);
    const ok = await confirmDialog(`Use one value for ${path[path.length - 1]}?`,
      `The list [${v.map(display).join(', ')}] will become the single value ${display(kept)}. ` +
      (differs.length ? `${differs.length} differing value(s) will be removed from the draft: ${differs.map(display).join(', ')}. ` : 'All entries are equal; no distinct value is lost. ') +
      'The full list stays restorable on this page (Recently removed) and in earlier saved versions.', 'Replace with one value');
    if (!ok) return;
    remember(file, path, v, `list collapsed to ${display(kept)}`);
    applyEdits([{ file, path, value: kept, expect: v }], path.join('.')).then(() => renderInspector());
  }

  // ------------------------------------------------------------------
  // Saved versions
  // ------------------------------------------------------------------
  async function openVersions(page, target) {
    if (!target && !state.saved) return;
    const caseId = target ? target.caseId : state.saved.id;
    const caseName = target ? target.name : state.saved.name;
    let data;
    try { data = await api('GET', `/api/cases/${enc(caseId)}/revisions/page/${page}`); } catch (e) { reportError('Could not list versions', e); return; }
    const items = Array.isArray(data.items) ? data.items : [];
    const pages = Math.max(1, Math.ceil((data.total || 0) / (data.page_size || 20)));
    await openModal({
      title: `Saved versions — ${caseName}`, wide: true,
      body: (ctx) => h('div', null,
        note('Saved versions are immutable. Open latest edits the current head. An earlier version opens as a new variant case; the original case, its versions and any runs are never rewritten. Nothing is simulated or resumed.'),
        h('div', { class: 'table-scroll' }, h('table', { class: 'data' },
          h('thead', null, h('tr', null, ['Version', 'Saved', 'Name', 'Mode', 'Calibration / set', 'Assets', 'Integrity', ''].map((t) => h('th', { text: t })))),
          h('tbody', null, items.map((it) => {
            const intact = it.integrity === 'ok';
            const integrityText = intact ? 'verified' : ({ digest_mismatch: 'content changed — cannot load', asset_missing: 'source asset missing — cannot load', unreadable: 'unreadable — cannot load' })[it.integrity] || `${display(it.integrity)} — not verified`;
            return h('tr', null,
              h('td', { class: 'num', text: `${it.revision}${it.is_head ? ' (latest)' : ''}` }),
              h('td', { text: fmtTime(it.updated_at) }), h('td', { text: display(it.name) }), h('td', { text: it.mode ? modeLabel(it.mode) : '—' }),
              h('td', { class: 'mono small', text: it.calibration_id ? `cal ${String(it.calibration_id).slice(0, 12)}…` : it.parameter_set_id ? `set ${String(it.parameter_set_id).slice(0, 12)}…` : '—' }),
              h('td', { class: 'num', text: display(it.assets) }),
              h('td', null, h('span', { class: `badge ${intact ? 'badge-info' : 'badge-warn'}`, text: integrityText })),
              h('td', { class: 'row-actions' },
                h('button', { type: 'button', class: 'btn btn-small', text: 'Inspect', disabled: !intact, onclick: () => inspectVersion(caseId, it.revision) }),
                it.is_head ? h('button', { type: 'button', class: 'btn btn-small', text: 'Open latest', disabled: !intact, onclick: async () => { ctx.close(); await openCase(caseId); } })
                  : h('button', { type: 'button', class: 'btn btn-small btn-primary', text: 'Open as new variant', disabled: !intact, onclick: async () => { ctx.close(); await openVariant(caseId, it.revision); } })));
          })))),
        h('div', { class: 'row-actions' },
          h('span', { class: 'small muted', text: `Page ${page + 1} of ${pages} · ${data.total} version(s)` }),
          page > 0 ? h('button', { type: 'button', class: 'btn btn-small', text: 'Newer', onclick: () => { ctx.close(); openVersions(page - 1, target); } }) : null,
          page + 1 < pages ? h('button', { type: 'button', class: 'btn btn-small', text: 'Older', onclick: () => { ctx.close(); openVersions(page + 1, target); } }) : null)),
      actions: [{ label: 'Close' }],
    });
  }
  async function inspectVersion(caseId, revision) {
    let r;
    try { r = await api('GET', `/api/cases/${enc(caseId)}/revisions/${revision}`); } catch (e) { reportError('Could not load version', e); return; }
    const c = r.case || {};
    await openModal({
      title: `Version ${revision}${r.is_head ? ' (latest)' : ''} — read only`, wide: true,
      body: h('div', null,
        h('p', { class: 'small mono', text: `revision_id ${display(c.revision_id)} · parent ${display(c.parent)}` }),
        Object.entries(c.files || {}).map(([f, text]) => h('details', { class: 'raw' }, h('summary', { text: f }), h('pre', { text: String(text) })))),
      actions: [{ label: 'Close' }],
    });
  }
  async function openVariant(caseId, revision) {
    if (!(await guardDiscard())) return;
    try {
      const c = await api('POST', `/api/cases/${enc(caseId)}/revisions/${revision}/variant`, {});
      notify('success', `Opened version ${revision} as new case “${c.name}”. The original case is unchanged.`);
      loadCase(c);
    } catch (e) { reportError('Could not open version as a variant', e); }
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
      if (i === 1) {
        ol.appendChild(h('li', { class: 'phase-item' }, h('button', { class: 'btn btn-quiet', text: '2  Scheduler · authoring', onclick: openScheduler })));
        return;
      }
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
    if (!state.saved) { document.title = 'MSL — Case designer'; updateSaveStatus(false); return; }
    const dirty = isDirty() || state.pendingScalars.size > 0 || state.pendingJson.size > 0;
    $('case-title').textContent = state.draft.name || '(unnamed)';
    $('case-title').title = state.draft.name || '';
    $('case-meta').textContent = `${modeLabel(state.saved.mode)} · revision ${state.saved.revision} · saved ${fmtTime(state.saved.updated_at)}`;
    updateSaveStatus(dirty);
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

  // Save status shown beside both Save buttons (case toolbar and the
  // inspector's always-visible save bar). Saving publishes a new case
  // revision only; it never starts a model run.
  function setSavePhase(phase, message = '') {
    state.saveUi = { phase, message };
    updateDirtyUI();
  }
  function updateSaveStatus(dirty) {
    const bar = $('inspector-savebar');
    if (!state.saved) { if (bar) bar.hidden = true; return; }
    if (bar) bar.hidden = false;
    const phase = state.saveUi.phase;
    const pendingN = state.pendingScalars.size + state.pendingJson.size;
    let text; let cls;
    if (phase === 'saving') { text = 'Saving…'; cls = 'badge-info'; }
    else if (state.conflict && dirty) { text = 'Not saved: the case changed on the worker; your draft is kept'; cls = 'badge-error'; }
    else if (phase === 'failed' && dirty) { text = `Last save failed; draft kept${state.saveUi.message ? ` (${state.saveUi.message})` : ''}`; cls = 'badge-error'; }
    else if (dirty) { text = pendingN ? `Unsaved changes · ${pendingN} field edit${pendingN === 1 ? '' : 's'} not yet applied` : 'Unsaved changes'; cls = 'badge-warn'; }
    else { text = `All changes saved · revision ${state.saved.revision}`; cls = 'badge-ok'; }
    for (const id of ['save-status', 'save-status-inspector']) {
      const el = $(id);
      if (el) { el.textContent = text; el.className = `badge save-status ${cls}`; }
    }
    for (const id of ['btn-save', 'btn-save-inspector']) {
      const b = $(id);
      if (!b) continue;
      b.disabled = !dirty || phase === 'saving';
      b.textContent = phase === 'saving' ? 'Saving…' : 'Save';
      b.setAttribute('aria-busy', phase === 'saving' ? 'true' : 'false');
    }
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
      box.appendChild(h('div', { class: 'banner banner-info', role: 'note' }, h('p', { text: String(state.templateNotice) })));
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
    if (id !== state.activeTab) state.drill = null;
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
    if (state.drill && state.drill.tab === state.activeTab && state.parsed) body.appendChild(drillPanel());
    else body.appendChild(panel());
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
        f === COUPLING_FILE ? ' (MASY controls, not a native document)' : '',
        docDirty(f) ? ' · edited in draft' : '')))));
    // Wind-bearing modes show these controls in the Wind tab.
    if (!m.wind) frag.appendChild(couplingSection());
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
        note('Choices come from the native boundary definition. Prescribed boundaries need an inflow flux for each grain class.'),
        boundaryField('x'),
        boundaryField('y')),
      domainMatchPanel('grid'),
      section('Surface edge policy',
        note('How creep and avalanching treat the outer domain edges.'),
        selectField({ file: f, path: ['geometry', 'surface_edge_policy'], label: 'Surface edge policy', choiceKey: 'geometry.surface_edge_policy',
          field: geometryField('surface_edge_policy') })),
      section('Other geometry settings',
        note('Remaining native geometry fields (including masks where authored) are edited here; unknown fields are preserved.'),
        otherKeys(f, ['geometry'], new Set(['nx', 'ny', 'dx_m', 'dy_m', 'voxel_dz_m', 'boundary_x', 'boundary_y', 'surface_edge_policy'])),
        addFieldRow(f, ['geometry'])),
      recoverablePanel());
  }

  // ---------- LEAF generation-recipe domain vs MAPLE grid ----------
  // leaf.yaml population.domain is the plant generation recipe's grid (LEAF
  // Domain: nx, ny, dx_m, dy_m, origin_x_m, origin_y_m, periodic [x, y]).
  // Native case resolution refuses a recipe domain whose grid, origin or
  // periodic axes differ from MAPLE geometry. MSL never changes it on a grid
  // edit; only the explicit "Match plant layout to grid" action rewrites it.
  function mapleDomainTarget() {
    const g = docValue('case.yaml', ['geometry']);
    if (!g || typeof g !== 'object') return null;
    const kind = (b) => (b && typeof b === 'object' && !Array.isArray(b) ? b.kind : b);
    const ok = (v) => typeof v === 'number' && isFinite(v);
    if (![g.nx, g.ny, g.dx_m, g.dy_m].every(ok)) return null;
    const bx = kind(g.boundary_x); const by = kind(g.boundary_y);
    if (typeof bx !== 'string' || typeof by !== 'string') return null;
    // The MAPLE raster starts at the domain origin (0, 0) in metres.
    return { nx: g.nx, ny: g.ny, dx_m: g.dx_m, dy_m: g.dy_m, origin_x_m: 0, origin_y_m: 0, periodic: [bx === 'periodic', by === 'periodic'] };
  }
  function populationDomainInfo() {
    if (!currentMode().growth || !state.parsed) return null;
    const pop = docValue('leaf.yaml', ['population']);
    if (!pop || typeof pop !== 'object' || Array.isArray(pop)) return null;
    const dom = pop.domain;
    const target = mapleDomainTarget();
    const domIsMap = !!dom && typeof dom === 'object' && !Array.isArray(dom);
    const cur = (k) => {
      if (!domIsMap) return undefined;
      if (k === 'periodic') return dom.periodic === undefined ? [false, false] : dom.periodic; // LEAF: absent = nonperiodic
      if (k === 'dy_m' && dom.dy_m === undefined) return dom.dx_m; // LEAF: dy defaults to dx
      if ((k === 'origin_x_m' || k === 'origin_y_m') && dom[k] === undefined) return 0;
      return dom[k];
    };
    const keys = ['nx', 'ny', 'dx_m', 'dy_m', 'origin_x_m', 'origin_y_m', 'periodic'];
    const rows = keys.map((k) => ({ key: k, recipe: cur(k), grid: target ? target[k] : undefined,
      differs: !target || !domIsMap || JSON.stringify(cur(k)) !== JSON.stringify(target[k]) }));
    return { pop, dom, domIsMap, target, rows, differs: rows.some((r) => r.differs) };
  }
  function domainMatchPanel(where) {
    const info = populationDomainInfo();
    if (!info) return null;
    const fmt = (v) => (v === undefined ? '— not set —' : Array.isArray(v) ? `[${v.map((x) => (x === true ? 'periodic' : x === false ? 'open' : display(x))).join(', ')}]` : display(v));
    const table = h('div', { class: 'table-scroll' }, h('table', { class: 'data domain-compare' },
      h('thead', null, h('tr', null, ['Field', 'Plant recipe (leaf.yaml population.domain)', 'MAPLE grid (case.yaml geometry)'].map((t) => h('th', { scope: 'col', text: t })))),
      h('tbody', null, info.rows.map((r) => h('tr', null,
        h('th', { scope: 'row', class: 'mono', text: r.key }),
        h('td', { class: r.differs ? 'diff' : '', text: `${fmt(r.recipe)}${r.differs ? ' (differs)' : ''}` }),
        h('td', { text: fmt(r.grid) }))))));
    const status = !info.target
      ? h('p', { class: 'small field-error', text: 'The MAPLE grid (nx, ny, dx_m, dy_m and both boundary kinds) is not complete or not numeric, so it cannot be copied into the plant recipe yet.' })
      : info.differs
        ? h('p', { class: 'small field-error', role: 'note', text: 'The plant generation recipe’s grid differs from the MAPLE grid. Native validation refuses this until they match.' })
        : h('p', { class: 'small muted', text: 'The plant generation recipe’s grid matches the MAPLE grid.' });
    const btn = h('button', { type: 'button', class: 'btn btn-small', text: 'Match plant layout to grid',
      'data-key': `dom-${where}:${where === 'plants' ? 'leaf.yaml|population.domain' : 'case.yaml|geometry'}`,
      disabled: !structuredReady() || !info.target || !info.differs,
      onclick: matchPlantDomainToGrid });
    return section('Plant layout grid',
      note('Growing-plant modes generate the initial plants on the grid stored in the plant generation recipe (leaf.yaml population.domain). It is not changed when you edit the grid or boundaries here. “Match plant layout to grid” copies only nx, ny, dx, dy, origin (0, 0) and the periodic axes from the MAPLE grid into that recipe.'),
      note('Plants that were already generated or placed are not moved, resized or removed. After changing the grid, regenerate the plant layout (Plants tab › Design plant population…) before using it.'),
      status, table, h('div', { class: 'row-actions' }, btn),
      inlineFindings('leaf.yaml', ['population', 'domain']));
  }
  async function matchPlantDomainToGrid() {
    const file = 'leaf.yaml';
    if (!structuredReady() || pendingUnder(file, ['population', 'domain'])) {
      notify('warn', 'Apply or clear the pending plant-recipe entries first. Your typed values are kept.'); return;
    }
    await editChain;
    const info = populationDomainInfo();
    if (!info || !info.target) { notify('warn', 'The MAPLE grid is incomplete; nothing was changed.'); return; }
    if (!info.differs) { notify('info', 'The plant recipe grid already matches the MAPLE grid.'); return; }
    const base = ['population', 'domain'];
    const edits = [];
    if (!info.domIsMap) {
      // Missing or malformed domain: replace the whole value, guarded by its current value.
      if (info.dom !== undefined) remember(file, base, info.dom, 'replaced by “Match plant layout to grid”');
      edits.push({ file, path: base, value: info.target, expect: info.dom === undefined ? null : info.dom });
    } else {
      const d = info.dom;
      const t = info.target;
      for (const k of ['nx', 'ny', 'dx_m', 'dy_m', 'origin_x_m', 'origin_y_m']) {
        if (JSON.stringify(d[k]) !== JSON.stringify(t[k])) edits.push({ file, path: [...base, k], value: t[k], expect: d[k] === undefined ? null : d[k] });
      }
      const anyPer = t.periodic[0] || t.periodic[1];
      const curPer = d.periodic === undefined ? [false, false] : d.periodic;
      if (JSON.stringify(curPer) !== JSON.stringify(t.periodic)) {
        // Absent periodic already means [false, false] in LEAF; it is written only when needed.
        if (anyPer || d.periodic !== undefined) edits.push({ file, path: [...base, 'periodic'], value: t.periodic, expect: d.periodic === undefined ? null : d.periodic });
        // LEAF's descriptive edges / cell_sampling texts must agree with the
        // declared periodicity; stale copies are removed (restorable), never rewritten by MSL.
        for (const k of ['edges', 'cell_sampling']) {
          if (d[k] !== undefined) { remember(file, [...base, k], d[k], 'removed by “Match plant layout to grid” (periodicity changed)'); edits.push({ file, path: [...base, k], op: 'remove', expect: d[k] }); }
        }
      }
    }
    if (!edits.length) return;
    const ok = await applyEdits(edits, 'match plant layout to grid');
    if (ok) notify('info', 'Plant generation recipe grid now matches the MAPLE grid. Plants already placed were not changed; regenerate the layout before using it, then save to keep the change.');
    renderInspector();
  }

  function geometryField(name) {
    const s = metaSchema('case.yaml', 'geometry');
    return s && Array.isArray(s.fields) ? s.fields.find((x) => x.name === name) || null : null;
  }

  function otherKeys(file, path, skip) {
    const v = docValue(file, path);
    if (!v || typeof v !== 'object' || Array.isArray(v)) return null;
    const keys = Object.keys(v).filter((k) => !skip.has(k));
    if (!keys.length) return h('p', { class: 'small muted', text: 'No other fields.' });
    const pk = [...path, '#other'];
    const { start, end } = currentPage(file, pk, keys.length);
    return h('div', null, pager(file, pk, keys.length, 'fields'),
      keys.slice(start, end).map((k) => h('div', { class: 'row-actions generic-field' },
        valueEditor({ file, path: [...path, k], label: k, depth: 1 }),
        h('button', { type: 'button', class: 'btn btn-small btn-quiet', text: 'Remove', 'aria-label': `Remove ${k}`, disabled: !structuredReady(),
          onclick: () => removeWithRecovery(file, [...path, k], `removed field ${k}`) }))));
  }

  function panelTerrain() {
    const f = 'case.yaml';
    const topoSchema = metaSchema(f, 'topography');
    const pertSchema = metaSchema(f, 'topography.perturbation');
    const compSchema = metaSchema(f, 'topography.additional_bases[]');
    const adds = docValue(f, ['topography', 'additional_bases']);
    const addList = Array.isArray(adds) ? adds : [];
    const addPath = ['topography', 'additional_bases'];
    const addPage = currentPage(f, addPath, addList.length);
    const sections = new Set(Object.keys(baseSections()));
    const topoSkip = new Set(['base', 'perturbation', 'additional_bases', 'nz', ...sections]);
    const base = docValue(f, ['topography', 'base']);
    return h('div', null,
      hardBedForm(),
      aerodynamicSection(),
      section('Base surface',
        note('Base forms and their parameters come from the native topography definitions. Changing the form keeps exactly one matching parameter section; required values are flagged, never invented.'),
        basePicker({ path: ['topography'], choiceKey: 'topography.base', label: 'Base form' }),
        baseParams(['topography'])),
      base === 'imported' ? section('Empirical terrain source', importElevationForm()) : null,
      section('Additional surfaces',
        note('Optional native components summed onto the base.'),
        pager(f, addPath, addList.length, 'components'),
        addList.slice(addPage.start, addPage.end).map((item, j) => { const i = addPage.start + j; return h('div', { class: 'list-card' },
          h('header', null, h('span', { class: 'title', text: `Component ${i + 1}` }),
            h('button', { type: 'button', class: 'btn btn-small btn-quiet', text: 'Delete', onclick: () => structural(f, ['topography', 'additional_bases'], [{ file: f, path: ['topography', 'additional_bases', i], op: 'remove', expect: item }], 'delete component') })),
          basePicker({ path: ['topography', 'additional_bases', i], choiceKey: 'topography.additional_bases[].base', label: 'Form' }),
          baseParams(['topography', 'additional_bases', i])); }),
        h('button', { type: 'button', class: 'btn btn-small', text: 'Add surface component', disabled: !structuredReady() || !compSchema,
          onclick: () => structural(f, addPath, [{ file: f, path: [...addPath, addList.length], op: 'insert', value: {} }], 'add component').then((ok) => {
            if (ok) { pageState.set(pageKey(f, addPath), Math.floor(addList.length / PAGE_SIZE)); renderInspector(); }
          }) })),
      section('Random perturbation',
        pertSchema ? objectForm({ file: f, path: ['topography', 'perturbation'], schema: pertSchema }) : metaGapNote('Perturbation fields')),
      section('Other topography settings',
        topoSchema ? objectForm({ file: f, path: ['topography'], schema: topoSchema, skip: topoSkip }) : metaGapNote('Topography fields')),
      section('Realization',
        numField({ file: f, path: ['seed'], label: 'Case seed', integer: true, help: 'Same inputs and seed reproduce the same native terrain.' }),
        h('div', { class: 'row-actions' },
          h('button', { type: 'button', class: 'btn btn-small', text: 'New random realization', onclick: newRealization, disabled: !structuredReady() }),
          h('span', { class: 'small muted', text: 'Writes a new visible seed into the draft; save to keep it.' }))),
      section('Preview',
        note('Preview runs native terrain generation for the current draft from the original sources and recipe. It does not test wind, water or other runtime-only policies.'),
        h('button', { type: 'button', class: 'btn btn-small', text: 'Preview current draft', onclick: requestPreview }),
        previewComparePanel()),
      recoverablePanel());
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
    void classes;
    const gc = metaSchema(f, 'grain_classes[]');
    const strat = metaSchema(f, 'stratigraphy.layers[]');
    const layers = docValue(f, ['stratigraphy', 'layers']);
    const du = displayUnitsFor(f, 'grain_classes');
    const unitNote = du.length
      ? h('div', { class: 'callout' },
        h('p', null, h('strong', { text: `Grain diameters are shown and entered in ${du[0].display_unit}. ` }),
          `The native case stores ${du.map((u) => u.field).join(', ')} in ${du[0].native_unit} (for example 250 ${du[0].display_unit} is saved as 0.00025 ${du[0].native_unit}). `
          + 'The conversion is an exact decimal shift; values you do not edit are not rewritten. Other columns keep their native units (density in kg/m3).'))
      : (metaReady() ? h('p', { class: 'small field-error', text: 'No native unit mapping for grain diameters is available from this snapshot; diameters are shown in their native unit (see column names).' }) : null);
    return h('div', null,
      section('Grain classes',
        note('Class order and properties are native; * marks constructor-required fields. Adding, deleting or reordering rows never renames a class ID.'),
        unitNote,
        gc ? listTable({ file: f, path: ['grain_classes'], schema: gc }) : h('div', null, metaGapNote('Grain class fields'), listTable({ file: f, path: ['grain_classes'], schema: null }))),
      section('Mixture',
        sumNote,
        classMap({ file: f, path: ['grain_mixture', 'fractions'], label: 'Fraction by grain class' })),
      section('Stratigraphy',
        note('Optional native layers. Each layer has its own per-class fractions.'),
        Array.isArray(layers) ? listTable({ file: f, path: ['stratigraphy', 'layers'], schema: strat }) : h('div', null,
          h('p', { class: 'small muted', text: 'No stratigraphy layers authored.' }),
          h('button', { type: 'button', class: 'btn btn-small', text: 'Add stratigraphy', disabled: !structuredReady(),
            onclick: () => applyEdits([{ file: f, path: ['stratigraphy', 'layers'], value: [] }], 'stratigraphy') })),
        // Per-layer class maps follow the layer table's current page (bounded DOM, all layers reachable).
        Array.isArray(layers) ? (() => {
          const { start, end } = currentPage(f, ['stratigraphy', 'layers'], layers.length);
          const out = [];
          for (let i = start; i < end; i++) out.push(classMap({ file: f, path: ['stratigraphy', 'layers', i, 'fractions'], label: `Layer ${i} fractions` }));
          return out;
        })() : null),
      section('Other sediment settings',
        otherKeys(f, ['grain_mixture'], new Set(['fractions'])),
        h('p', { class: 'small muted', text: 'Other case sections (availability, threshold modifiers, imports) appear in Advanced below.' })),
      section('Advanced case settings',
        note('All other case.yaml sections, edited with generic controls. Fields are preserved even when MSL has no native adapter for them.'),
        otherKeys(f, [], new Set(['run_name', 'seed', 'geometry', 'grain_classes', 'topography', 'grain_mixture', 'vegetation', 'location', 'stratigraphy'])),
        addFieldRow(f, [])),
      recoverablePanel());
  }

  function panelSoil() {
    const f = 'water.yaml';
    const doc = state.parsed ? state.parsed[f] : undefined;
    const empty = state.parsed && (doc === null || doc === undefined || (typeof doc === 'object' && Object.keys(doc).length === 0));
    const edges = docValue(f, ['soil_layers', 'depth_edges_m']);
    const theta = docValue(f, ['initial_theta']);
    return h('div', null,
      empty ? h('div', { class: 'banner banner-warn', role: 'note', text: 'water.yaml is empty. Enter the soil layers and starting water below, or apply a starter soil profile. Validation lists anything still missing.' }) : null,
      soilPresetSection(),
      section('Soil layers',
        Array.isArray(edges) ? h('div', { class: 'derived', text: `Depth edges (m): ${edges.map((e) => display(e)).join(', ')} → ${Math.max(0, edges.length - 1)} layer(s)` }) : null,
        soilLayersForm()),
      section(h('span', null, 'Starting water ', helpButtonFor(f, ['initial_theta'], null, 'Starting water')),
        note('Volumetric water content, one value per layer.'),
        theta === undefined || (Array.isArray(theta) && !theta.length)
          ? h('span', { class: 'badge badge-warn', text: 'required · missing' }) : null,
        scalarList({ file: f, path: ['initial_theta'], itemKind: 'number' })),
      section('Water profile',
        note('The authoring adapter supports the layered_subsurface profile; other water.yaml keys are kept and checked by native validation.'),
        textField({ file: f, path: ['profile'], label: 'profile', absent: 'layered_subsurface' }),
        otherKeys(f, [], new Set(['soil_layers', 'initial_theta', 'profile']))),
      recoverablePanel());
  }

  // Optional starter soil profile (draft-only replacement of water.yaml
  // soil_layers / initial_theta / profile by the worker; never saves or runs).
  function soilPresetSection() {
    const sp = state.soilPresets;
    if (!sp) { loadSoilPresets(); return null; }
    if (sp.error) {
      return section('Starter soil profile',
        h('div', { class: 'row-actions' },
          h('span', { class: 'small field-error', text: `Starter soil profiles could not be listed: ${sp.error}` }),
          h('button', { type: 'button', class: 'btn btn-small', text: 'Retry', onclick: () => { state.soilPresets = null; renderInspector(); } })));
    }
    if (!sp.profiles.length) return null;
    const pick = h('select', { class: 'input input-small', 'aria-label': 'Starter soil profile' },
      h('option', { value: '', text: 'choose a profile…' }),
      sp.profiles.map((p) => h('option', { value: p.id, text: p.label || p.id })));
    if (state.soilPresetChoice) pick.value = state.soilPresetChoice;
    const apply = h('button', { type: 'button', class: 'btn btn-small', text: 'Apply to draft…', disabled: !structuredReady() || !pick.value || state.soilPresetBusy });
    pick.addEventListener('change', () => { state.soilPresetChoice = pick.value; apply.disabled = !structuredReady() || !pick.value || state.soilPresetBusy; });
    apply.addEventListener('click', () => applySoilPreset(pick.value));
    return section('Starter soil profile',
      note('Optional: replace the soil layers, starting water and profile in this draft with a starter profile. Other documents and settings are not changed; nothing is saved or run.'),
      h('div', { class: 'row-actions' }, pick, apply, state.soilPresetBusy ? h('span', { class: 'small muted', text: 'Applying…' }) : null));
  }
  let soilPresetsLoading = false;
  async function loadSoilPresets() {
    if (soilPresetsLoading) return;
    soilPresetsLoading = true;
    try {
      const r = await api('GET', '/api/starter-soils');
      const profiles = r && Array.isArray(r.profiles) ? r.profiles.filter((p) => p && typeof p.id === 'string') : [];
      state.soilPresets = { profiles };
    } catch (e) {
      state.soilPresets = { profiles: [], error: e.message || String(e) };
    } finally {
      soilPresetsLoading = false;
    }
    if (state.activeTab === 'soil') renderInspector();
  }
  async function applySoilPreset(id) {
    if (!state.saved || !id || state.soilPresetBusy) return;
    const prof = (state.soilPresets && state.soilPresets.profiles || []).find((p) => p.id === id);
    if (!prof) return;
    // Respect pending field buffers, in-flight structural edits and the generator/library guards.
    if (pendingUnder('water.yaml', ['soil_layers']) || pendingUnder('water.yaml', ['initial_theta']) || pendingUnder('water.yaml', ['profile'])) {
      notify('warn', 'Apply or clear the pending soil or starting-water entries first. Your typed values are kept.'); return;
    }
    if (structuralInFlight || state.parsing) { notify('warn', 'Wait for the current edit to finish.'); return; }
    if (document.querySelector('dialog[open]')) { notify('warn', 'Close the open dialog (plant designer, calibration or library) before replacing soil values.'); return; }
    await editChain;
    // Everything the request is based on; any change before the response
    // arrives discards the response (never rebased onto a newer draft).
    const snapshot = () => ({
      gen: state.gen, caseId: state.saved && state.saved.id, revision: state.saved && state.saved.revision,
      scope: state.boot && state.boot.library ? state.boot.library.scope : null,
      files: state.draft && state.draft.files, mode: state.draft && state.draft.mode, epoch: state.editEpoch,
      pending: JSON.stringify([Array.from(state.pendingJson), Array.from(state.pendingScalars)]),
    });
    const same = (a, b) => Object.keys(a).every((k) => a[k] === b[k]);
    if (state.parsedFiles !== state.draft.files) { notify('warn', 'The draft is still being read; try again in a moment.'); return; }
    const before = snapshot();
    const cur = state.parsed && state.parsed['water.yaml'];
    const existing = ['soil_layers', 'initial_theta', 'profile'].filter((k) => cur && typeof cur === 'object' && cur[k] !== undefined);
    if (existing.length) {
      const ok = await confirmDialog(`Replace soil values with ${prof.label || prof.id}?`,
        `This replaces ${existing.join(', ')} in water.yaml of this draft with the ${prof.label || prof.id} starter profile. Other documents and water.yaml settings are kept. Nothing is saved; the replaced values stay restorable on this page (Recently removed or replaced values) and in earlier saved versions.`,
        'Replace soil values');
      if (!ok) return;
      if (!same(before, snapshot())) { notify('warn', 'The case or draft changed while confirming. Nothing was replaced; apply the profile again.'); return; }
    }
    const baseFiles = before.files;
    state.soilPresetBusy = true; renderInspector();
    try {
      const r = await api('POST', '/api/editor/soil-preset', { files: baseFiles, preset: id });
      if (!same(before, snapshot())) {
        if (before.gen === state.gen) notify('warn', 'The case, library or draft changed while the soil profile was being prepared. Your current draft was kept unchanged; apply the profile again.');
        return;
      }
      if (!r || typeof r.files !== 'object' || r.files === null || typeof r.files['water.yaml'] !== 'string') throw new ApiError(0, 'bad_response', 'Soil profile response has no water.yaml.');
      // Only water.yaml may change; any other differing document means the response is not the agreed contract.
      const otherChanged = Object.entries(r.files).some(([k, v]) => k !== 'water.yaml' && typeof v === 'string' && v !== baseFiles[k]);
      if (otherChanged) throw new ApiError(0, 'bad_response', 'Soil profile response changed documents other than water.yaml; nothing was applied.');
      for (const k of existing) remember('water.yaml', [k], cur[k], `replaced by the ${prof.label || prof.id} starter profile`);
      setDraftFiles(Object.assign({}, baseFiles, { 'water.yaml': r.files['water.yaml'] }));
      await parseDraft();
      notify('info', `${prof.label || prof.id} soil profile applied to the draft. Review it, then save to keep it.`);
    } catch (e) {
      if (before.gen === state.gen) reportError('Could not apply the starter soil profile (draft unchanged)', e);
    } finally {
      state.soilPresetBusy = false;
      if (before.gen === state.gen) renderInspector();
    }
  }

  function panelPlants() {
    const m = currentMode();
    const f = 'case.yaml';
    const plants = docValue(f, ['vegetation', 'plants']);
    const out = h('div', null,
      section('Generate a plant layout',
        note('Choose a native species catalog, cover, canopy diameter and overlap; preview and regenerate before explicitly using the layout. No growth is advanced.'),
        h('button', { type: 'button', class: 'btn btn-primary', text: 'Design plant population…', onclick: designPlants }),
        note('Edge buffer: available in the designer when this worker’s native LEAF supports it.')),
      section(`Plants — ${m.plants}`,
        note(m.plants === 'prescribed'
          ? 'Prescribed plants are present; growth is disabled. The native vegetation treatment applies; MSL defines no burial, damage or mortality law.'
          : 'Growing plants: LEAF population inputs and species traits are configured in leaf.yaml. Native case vegetation imports use vegetation.leaf; avoid authoring two competing populations.'),
        selectField({ file: f, path: ['vegetation', 'source'], label: 'Vegetation source', choiceKey: 'vegetation.source' }),
        Array.isArray(plants) || docValue(f, ['vegetation', 'source']) === 'objects'
          ? listTable({ file: f, path: ['vegetation', 'plants'], schema: metaSchema(f, 'vegetation.plants[]') }) : null,
        otherKeys(f, ['vegetation'], new Set(['source', 'plants']))));
    if (m.growth) {
      const lf = 'leaf.yaml';
      const doc = state.parsed ? state.parsed[lf] : undefined;
      const empty = state.parsed && (doc === null || doc === undefined || (typeof doc === 'object' && Object.keys(doc).length === 0));
      const dm = domainMatchPanel('plants'); if (dm) out.appendChild(dm);
      out.appendChild(section('Growth inputs',
        empty ? h('div', { class: 'banner banner-warn', role: 'note', text: 'Species and population inputs are empty. Author native values; MSL does not invent them.' }) : null,
        note('Native biological inputs. The population designer above generates initial plants; growth is not advanced here. Additional fields stay accessible through controls.'),
        valueEditor({ file: lf, path: ['species_catalog'], label: 'Species catalogue', group: true }),
        valueEditor({ file: lf, path: ['population'], label: 'Population', group: true })));
    }
    const rec = recoverablePanel(); if (rec) out.appendChild(rec);
    return out;
  }

  // ---------- Wind parameters / calibration ----------
  function calibrations() { return (state.boot && Array.isArray(state.boot.calibrations)) ? state.boot.calibrations : []; }
  function parameterSets() { return (state.boot && Array.isArray(state.boot.parameter_sets)) ? state.boot.parameter_sets : []; }
  function calLabel(c) { return `${c.name || '(unnamed)'} · ${c.status || 'status unknown'} · ${c.id}`; }

  // Reduced activation policies. Choices and the effective production default
  // come ONLY from native metadata/capabilities; nothing is remembered here.
  const ACTIVATION_LABELS = {
    block_initiation_continuation: 'Block initiation / continuation',
    impact_only: 'Impact-only (stateless)',
  };
  const ACTIVATION_HELP = {
    block_initiation_continuation: 'At the start of each authored wind block every cell is classified once and frozen for that block. A continuing cell (positive realized wind transport in the most recent accepted numerical interval, or airborne sediment over it) sources strictly above u*it (impact threshold, continuation). An inactive cell must ALSO be strictly above its current native bulk fluid threshold u*ft, which is COMPUTED per cell from the fluid_threshold settings (initiation). C and u*it are unchanged and u*ft never enters the flux. Per-cell activity is retained native restart state; finite-interval recency and the per-block freeze are approximations.',
    impact_only: 'Stateless compatibility/reference rule: a cell sources wherever local shear is strictly above u*it, regardless of the fluid threshold or whether sediment was already moving. No initiation gate and no retained hysteresis.',
  };
  function activationInfo() {
    const caps = (state.boot && state.boot.capabilities) || {};
    const fromCaps = caps.reduced_activation && typeof caps.reduced_activation === 'object' ? caps.reduced_activation : null;
    const fromMeta = metaReady() && state.meta.wind && state.meta.wind.reduced_activation ? state.meta.wind.reduced_activation : null;
    const a = fromMeta || fromCaps;
    if (!a || a.available !== true || !Array.isArray(a.policies) || !a.policies.length) return { available: false, reason: (a && a.reason) || 'native activation-policy metadata unavailable' };
    const dflt = a.production_default_verified === true && a.policies.includes(a.production_default) ? a.production_default : null;
    return Object.assign({}, a, { productionDefault: dflt });
  }
  function activationCallout() {
    const a = activationInfo();
    if (!a.available) {
      return h('div', { class: 'callout' }, h('p', { class: 'field-error', text: `Reduced activation policies: native metadata unavailable (${a.reason}). No default is assumed; native validation decides.` }));
    }
    return h('div', { class: 'callout' },
      h('p', null, h('strong', { text: 'Reduced wind activation. ' }),
        a.productionDefault
          ? `When activation_policy is not set, a reduced block uses ${windLabel(ACTIVATION_LABELS, a.productionDefault)}.`
          : 'The effective policy for an unset activation_policy is not reported by this worker; choose a policy explicitly.'),
      a.policies.map((p) => h('p', { class: 'small', text: `${windLabel(ACTIVATION_LABELS, p)}: ${ACTIVATION_HELP[p] || 'Native policy (no MSL description; see native documentation).'}` })),
      h('p', { class: 'small', text: 'There is no manual u*ft input: MAPLE has no fluid-threshold value override. u*ft is computed from the native fluid_threshold controls (air properties, Shao–Lu coefficients, cohesion, mixture rule, modifiers). C and u*it remain the reduced parameters.' }));
  }
  function activationLabel(p) {
    const has = Object.prototype.hasOwnProperty.call(p, 'activation_policy');
    return has ? windLabel(ACTIVATION_LABELS, p.activation_policy) : `${windLabel(ACTIVATION_LABELS, 'impact_only')} — legacy record without a stored policy`;
  }

  function activationSection() {
    const f = 'model.yaml';
    const a = activationInfo();
    const block = docValue(f, ['reduced_detachment']);
    const sec = section('Reduced activation policy', activationCallout());
    if (!block || typeof block !== 'object' || Array.isArray(block)) {
      sec.appendChild(note('No reduced_detachment block is authored. Attach a manual set or apply a calibration first; the policy applies only to a configured reduced block.'));
      return sec;
    }
    const field = a.available ? { name: 'activation_policy', required: false } : null;
    if (field && a.productionDefault) field.default = a.productionDefault;
    else if (field) field.default_unavailable = true;
    sec.appendChild(selectField({ file: f, path: ['reduced_detachment', 'activation_policy'], label: 'Activation policy',
      choiceKey: 'reduced_detachment.activation_policy', field, labels: ACTIVATION_LABELS,
      help: 'Changing this edits the authored block. A bound manual set whose stored policy differs is unbound on save (kept as parent provenance).' }));
    return sec;
  }

  function fluidThresholdSection() {
    const f = 'model.yaml';
    const schema = metaSchema(f, 'fluid_threshold');
    const choice = (n) => ({ law: 'fluid_threshold.law', bulk_mixture_rule: 'fluid_threshold.bulk_mixture_rule', 'modifiers.moisture_law': 'fluid_threshold.modifiers.moisture_law' })[n] || null;
    return section('Fluid threshold (computed u*ft)',
      note('Native controls of the computed bulk fluid threshold. With block_initiation_continuation it gates initiation of inactive cells; it never enters the reduced flux. There is no direct u*ft value field because MAPLE has none.'),
      schema ? objectForm({ file: f, path: ['fluid_threshold'], schema, choiceFor: choice }) : metaGapNote('Fluid threshold fields'));
  }

  function couplingInfo() {
    const c = state.boot && state.boot.coupling_controls;
    return c && Array.isArray(c.policies) && c.policies.length ? c : null;
  }
  const COUPLING_LABELS = { preserve: 'Preserve soil water', remove_net_erosion: 'Remove water in net-eroded strip' };
  function couplingSection() {
    const c = couplingInfo();
    const m = currentMode();
    const sec = section('MASY wind soil-water boundary policy (coupling.yaml)');
    if (!c) { sec.appendChild(h('p', { class: 'small field-error', text: 'Coupling-control capability not reported by this worker; coupling.yaml is kept unchanged.' })); return sec; }
    const authored = docValue(COUPLING_FILE, [c.key]);
    const supported = (c.remove_net_erosion_modes || []).includes(m.id);
    sec.appendChild(note('MASY control kept separately from the native documents. It never changes water.yaml and never launches a run.'));
    const sel = h('select', { class: 'input', disabled: !structuredReady(), 'data-key': `sel:${COUPLING_FILE}|${c.key}` });
    if (authored === undefined) sel.appendChild(h('option', { value: '', text: `${COUPLING_LABELS[c.default] || c.default} — ${c.default} · not set` }));
    for (const p of c.policies) {
      const off = p !== c.default && !supported && authored !== p;
      sel.appendChild(h('option', { value: p, disabled: off, text: `${COUPLING_LABELS[p] || p} — ${p}${p !== c.default && !supported ? ' (not supported in this mode)' : ''}` }));
    }
    sel.value = authored === undefined ? '' : String(authored);
    sel.addEventListener('change', () => {
      if (!sel.value) return;
      applyEdits([{ file: COUPLING_FILE, path: ['schema'], value: c.schema }, { file: COUPLING_FILE, path: [c.key], value: sel.value }],
        `${COUPLING_FILE} ${c.key}`);
    });
    sec.appendChild(labeled('wind_soil_water_policy', sel, { path: `${COUPLING_FILE} · ${c.key}`, explain: explainFor(COUPLING_FILE, [c.key], null) }));
    const ex = c.explanations || {};
    c.policies.forEach((p) => sec.appendChild(h('p', { class: 'small', text: `${p}: ${ex[p] || ''}` })));
    sec.appendChild(h('div', { class: `banner ${authored === 'remove_net_erosion' && !supported ? 'banner-error' : 'banner-info'}`, role: 'note' },
      h('p', { text: c.limits || '' }),
      authored === 'remove_net_erosion' && !supported
        ? h('p', { text: `This case is ${m.label}; remove_net_erosion is not supported here. The authored value is kept; choose preserve or a compatible mode explicitly.` }) : null));
    sec.appendChild(note('Only the explicit run-latest-* input preparation consumes this wrapper file. Existing runs and older source profiles keep their original settings.'));
    sec.appendChild(h('details', { class: 'raw' }, h('summary', { text: 'View coupling.yaml' }),
      h('pre', { text: state.draft.files[COUPLING_FILE] || `# No coupling.yaml; the policy is ${c.default}.` })));
    const inl = inlineFindings(COUPLING_FILE, [c.key]); if (inl) sec.appendChild(inl);
    return sec;
  }

  // Presentation labels only. The stored value is always the native
  // identifier (shown beside each label); choices come from native metadata.
  const PROCESS_LABELS = {
    detachment_transport_deposition: 'Reduced (detachment–transport–deposition)',
    coupled_saltation: 'Coupled saltation',
  };
  const ENTRAINMENT_LABELS = {
    prescribed: 'Prescribed lift-off rates',
    aerodynamic: 'Aerodynamic law',
    reduced: 'Reduced C/u*it law',
  };
  const ENTRAINMENT_HELP = {
    prescribed: 'Sediment lift-off rates are specified directly in the case inputs. This is not manual C/u*it entry.',
    aerodynamic: 'Lift-off is computed by the native aerodynamic (threshold-driven launch-rate) law from its own parameters.',
    reduced: 'Lift-off follows the reduced C/u*it law. C and u*it come from a saved calibration or a manual parameter set (Reduced-wind parameter source below).',
  };
  function windLabel(map, v) { return v === undefined || v === null ? '—' : map[v] ? `${map[v]} (${v})` : String(v); }
  function windSchemaField(section, name) {
    const s = metaSchema('model.yaml', section);
    return s && Array.isArray(s.fields) ? s.fields.find((x) => x.name === name) || null : null;
  }
  function windSelectionSection() {
    const f = 'model.yaml';
    const w = metaReady() && state.meta.wind && typeof state.meta.wind === 'object' ? state.meta.wind : null;
    const defaults = (w && w.defaults) || {};
    // The resolver default (what applies to an absent key) wins over the dataclass default.
    const fieldFor = (section, key) => {
      const sf = windSchemaField(section, 'mode');
      if (Object.prototype.hasOwnProperty.call(defaults, key)) return Object.assign({}, sf || { name: 'mode' }, { default: defaults[key], required: false });
      return sf;
    };
    const pmField = fieldFor('aeolian_process_mode', 'aeolian_process_mode.mode');
    const dsField = fieldFor('detachment_source', 'detachment_source.mode');
    const pmAuthored = docValue(f, ['aeolian_process_mode', 'mode']);
    const dsAuthored = docValue(f, ['detachment_source', 'mode']);
    const pmEff = pmAuthored !== undefined ? pmAuthored : pmField ? pmField.default : undefined;
    const dsEff = dsAuthored !== undefined ? dsAuthored : dsField ? dsField.default : undefined;
    const rules = w && Array.isArray(w.rules) ? w.rules : [];
    const lawRule = rules.find((r) => r && r.when && r.when.path === 'detachment_source.mode' && r.requires && r.requires.path === 'aeolian_process_mode.mode') || null;
    const entrainmentNote = (c) => (lawRule && c === lawRule.when.value && pmEff !== undefined && pmEff !== lawRule.requires.value
      ? `refused with ${PROCESS_LABELS[pmEff] || pmEff}` : null);
    const processNote = (c) => (lawRule && dsEff === lawRule.when.value && c !== lawRule.requires.value
      ? `refuses the current ${ENTRAINMENT_LABELS[dsEff] || dsEff}` : null);
    const tag = (authored) => (authored === undefined ? ' (not set)' : '');
    const lawActive = lawRule ? dsEff === lawRule.when.value && pmEff === lawRule.requires.value : null;
    const conflict = lawRule && dsEff === lawRule.when.value && pmEff !== undefined && pmEff !== lawRule.requires.value;
    const flags = w && w.process_mode_flags && typeof pmEff === 'string' ? w.process_mode_flags[pmEff] : null;
    const onOff = (b) => (b === true ? 'on' : b === false ? 'off' : display(b));
    const sec = section('Native wind model selection',
      note('Choose physics independently of parameter source. Attaching a manual set changes only reduced_detachment; it does not switch these selections. MSL never changes them for you.'),
      selectField({ file: f, path: ['aeolian_process_mode', 'mode'], label: 'Wind transport pathway (process mode)', choiceKey: 'aeolian_process_mode.mode',
        field: pmField, labels: PROCESS_LABELS, optionNote: processNote,
        help: 'Which aeolian transport pathway runs. The label is a display name; the native identifier shown after it is what the case stores.' }),
      flags ? h('p', { class: 'small muted', text: `Native resolved flags for ${windLabel(PROCESS_LABELS, pmEff)}: impact response ${display(flags.impact_response)} · rebound ${onOff(flags.rebound)} · splash ${onOff(flags.splash)} · wind–grain feedback ${onOff(flags.wind_grain_feedback)} · coupled iteration ${onOff(flags.coupled_iteration)}.` }) : null,
      selectField({ file: f, path: ['detachment_source', 'mode'], label: 'Bed entrainment law', choiceKey: 'detachment_source.mode',
        field: dsField, labels: ENTRAINMENT_LABELS, optionNote: entrainmentNote,
        help: 'The rule that decides how much new sediment is lifted off the bed (native key detachment_source.mode).' }),
      typeof dsEff === 'string' && ENTRAINMENT_HELP[dsEff] ? h('p', { class: 'small', text: `${windLabel(ENTRAINMENT_LABELS, dsEff)}: ${ENTRAINMENT_HELP[dsEff]}` }) : null,
      h('div', { class: 'callout' },
        h('p', null, h('strong', { text: 'How the two settings combine. ' }),
          'The Reduced transport pathway (detachment_transport_deposition) permits several bed entrainment laws: prescribed lift-off rates, the aerodynamic law or the reduced C/u*it law. Choosing the Reduced pathway does not by itself select the C/u*it law.'),
        h('p', { text: lawRule
          ? `The C/u*it model runs only when BOTH the process mode is ${windLabel(PROCESS_LABELS, lawRule.requires.value)} AND the bed entrainment law is ${windLabel(ENTRAINMENT_LABELS, lawRule.when.value)}, with ${lawRule.also}. Native validation refuses the reduced law with any other process mode; coupled saltation keeps its own native requirements.`
          : 'The native cross-field rule for the reduced law is not available from this metadata; native validation decides.' }),
        h('p', { class: 'small', text: `Effective now: ${windLabel(PROCESS_LABELS, pmEff)}${tag(pmAuthored)} · ${windLabel(ENTRAINMENT_LABELS, dsEff)}${tag(dsAuthored)} → C/u*it law ${lawActive === null ? 'status unknown' : lawActive ? 'selected (requires a configured parameter source)' : 'not selected'}.` })),
      conflict ? h('div', { class: 'banner banner-error', role: 'note', text: `${windLabel(ENTRAINMENT_LABELS, dsEff)} is selected with ${windLabel(PROCESS_LABELS, pmEff)}. Native validation refuses this combination. Both values are kept as authored; change one of them explicitly.` }) : null,
      metaReady() && !w ? h('p', { class: 'small field-error', text: 'Native wind flags and rules are unavailable from this worker’s metadata; effective values for unset choices are not shown. Native validation still decides.' }) : null,
      note('Changing a method does not add or alter scientific parameters.'));
    return sec;
  }

  function panelWind() {
    const m = currentMode();
    const caps = (state.boot && state.boot.capabilities) || {};
    const out = h('div');
    if (m.wind && m.water) {
      out.appendChild(h('div', { class: 'banner banner-info', role: 'note' },
        h('p', { text: 'Persistent-water wind profile: wind treats the soil as dry regardless of soil moisture or surface water (temporary approximation; moisture suppression of entrainment is missing). SYRUP water inventories are never reset; they are preserved unless the MASY wind soil-water boundary policy below explicitly selects net-erosion water removal on its qualified profile.' })));
    }
    out.appendChild(windSelectionSection());
    out.appendChild(activationSection());
    out.appendChild(fluidThresholdSection());
    if (m.water || docValue(COUPLING_FILE, ['wind_soil_water_policy']) !== undefined) out.appendChild(couplingSection());
    const tw = metaSchema('model.yaml', 'topographic_wind');
    const twChoice = (n) => ({ model: 'topographic_wind.model', 'filter.kind': 'topographic_wind.filter.kind', 'spectral.low_wavenumber_policy': 'topographic_wind.spectral.low_wavenumber_policy' })[n] || null;
    out.appendChild(section('Topographic wind',
      tw ? objectForm({ file: 'model.yaml', path: ['topographic_wind'], schema: tw, choiceFor: twChoice, skip: new Set(['update_policy']) }) : metaGapNote('Topographic wind fields'),
      updatePolicyForm()));
    out.appendChild(windForcingSection());
    out.appendChild(section('Advanced model settings',
      note('Other model.yaml sections with generic controls; unknown fields are preserved and validated natively. Reduced-wind parameters are edited only through the parameter-source workflow below.'),
      otherKeys('model.yaml', [], new Set(['aeolian_process_mode', 'detachment_source', 'topographic_wind', 'reduced_detachment', 'fluid_threshold'])),
      addFieldRow('model.yaml', [])));
    const linkedPs = state.saved.parameter_set_id ? parameterSets().find((p) => p.id === state.saved.parameter_set_id) : null;
    const linkedCal = state.saved.calibration_id ? calibrations().find((c) => c.id === state.saved.calibration_id) : null;
    out.appendChild(section('Saved parameter provenance',
      h('dl', { class: 'kv' },
        h('dt', { text: 'Calibration' }), h('dd', { text: state.saved.calibration_id ? (linkedCal ? calLabel(linkedCal) : `${state.saved.calibration_id} (record not in library list)`) : 'none' }),
        h('dt', { text: 'Recorded manual set' }), h('dd', { text: state.saved.parameter_set_id ? (linkedPs ? `${linkedPs.name} · ${linkedPs.id}` : `${state.saved.parameter_set_id} (record not in library list)`) : 'none' })),
      linkedPs ? savedParameterBindingNote() : null,
      linkedPs ? paramValuesTable(linkedPs, 'Stored manual record (user-prescribed)') : null));

    const choiceName = uid('src');
    const choices = [
      ['calibration', 'Saved calibration'],
      ['manual', 'Manual parameter set'],
      ['native', 'Native case values'],
    ];
    out.appendChild(section('Reduced-wind parameter source',
      note('Supplies C and u*it for the reduced C/u*it bed entrainment law. This choice only changes which editor is displayed; it never rewrites YAML, selects the reduced law or picks a calibration by itself.'),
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
    return out;
  }

  // Native wind.yaml forcing record (maple/core/parameters/wind_forcing.py):
  // wind_forcing.blocks[] of {shear_velocity_m_s, direction_deg, duration_s};
  // start/end times are derived natively and never entered.
  const WIND_BLOCK_SCHEMA = { type: 'WindBlock', fields: [
    { name: 'shear_velocity_m_s', type: 'float', required: true, dimension: 'm/s' },
    { name: 'direction_deg', type: 'float', required: true, dimension: 'degrees clockwise from north' },
    { name: 'duration_s', type: 'float', required: true, dimension: 's' },
  ] };
  function windForcingSection() {
    const f = 'wind.yaml'; const path = ['wind_forcing', 'blocks'];
    const blocks = docValue(f, path);
    const sec = section(h('span', null, 'Wind forcing blocks (wind.yaml) ', helpButtonFor(f, path, null, 'Wind forcing blocks')),
      note('Ordered constant-wind blocks used as the case’s prescribed regional wind. Start and end times follow from the durations.'));
    if (Array.isArray(blocks)) sec.appendChild(listTable({ file: f, path, schema: WIND_BLOCK_SCHEMA }));
    else if (blocks === undefined) {
      sec.appendChild(h('div', { class: 'row-actions' }, h('span', { class: 'small muted', text: 'No wind blocks in wind.yaml.' }),
        h('button', { type: 'button', class: 'btn btn-small', text: 'Create block list', disabled: !structuredReady(),
          onclick: () => applyEdits([{ file: f, path, value: [], expect: null }], 'wind_forcing.blocks') })));
    } else sec.appendChild(valueEditor({ file: f, path, label: 'blocks (not a list)' }));
    const rest = otherKeys(f, ['wind_forcing'], new Set(['blocks']));
    if (rest && docValue(f, ['wind_forcing']) && Object.keys(docValue(f, ['wind_forcing'])).length > 1) sec.appendChild(rest);
    const top = docValue(f, []);
    if (top && typeof top === 'object' && Object.keys(top).some((k) => k !== 'wind_forcing')) {
      sec.appendChild(note('Other wind.yaml keys (kept; not documented by the native wind-forcing record, which validation decides):'));
      sec.appendChild(otherKeys(f, [], new Set(['wind_forcing'])));
    }
    return sec;
  }

  function savedParameterBindingNote() {
    const caseId = state.saved.id; const revision = state.saved.revision_id;
    const scope = state.boot.library.scope;
    const box = h('p', { class: 'small muted', text: 'Checking the saved manual reference against the native activation default…' });
    api('GET', `/api/cases/${enc(caseId)}/parameter-binding`).then((status) => {
      if (!box.isConnected || !state.saved || state.saved.id !== caseId || state.saved.revision_id !== revision || state.boot.library.scope !== scope) return;
      if (status.revision_id !== revision) { box.textContent = 'The saved revision changed; reload before assessing this reference.'; return; }
      box.className = status.consistent === true ? 'small muted' : 'banner banner-warn';
      box.textContent = status.reason;
    }).catch((err) => {
      if (box.isConnected && state.saved && state.saved.id === caseId && state.saved.revision_id === revision && state.boot.library.scope === scope) {
        box.className = 'banner banner-warn'; box.textContent = `Manual binding is unverified: ${err.message}`;
      }
    });
    return box;
  }

  function paramValuesTable(p, source) {
    const caps = (state.boot && state.boot.capabilities) || {};
    const reducedActive = docValue('model.yaml', ['detachment_source', 'mode']) === 'reduced';
    const used = !reducedActive ? 'stored; inactive until reduced wind is explicitly selected' : caps.manual_parameters ? 'native manual authoring reported available; confirm with validation' : 'pending native manual-parameter support — draft only, cannot pass validation';
    return h('div', { class: 'table-scroll' }, h('table', { class: 'data' },
      h('thead', null, h('tr', null, ['Parameter', 'Value', 'Units', 'Source', 'Native use'].map((t) => h('th', { text: t })))),
      h('tbody', null,
        h('tr', null, h('td', { text: 'u*it — impact threshold friction velocity' }), h('td', { class: 'num', text: display(p.impact_threshold_m_s) }), h('td', { text: 'm/s' }), h('td', { text: source }), h('td', { text: used })),
        h('tr', null, h('td', { text: 'C — reduced transport coefficient' }), h('td', { class: 'num', text: display(p.coefficient_c) }), h('td', { text: 'dimensionless' }), h('td', { text: source }), h('td', { text: used })),
        h('tr', null, h('td', { text: 'Activation policy' }), h('td', { text: activationLabel(p) }), h('td', { text: '—' }), h('td', { text: source }), h('td', { text: used })))));
  }

  function calibrationSection() {
    const wrap = h('div');
    const name = uid('calroute');
    wrap.appendChild(section('Calibration route',
      note('Use an existing calibration from the library, or prepare and explicitly run a new campaign for this case. Neither choice edits the case, selects the reduced law or applies coefficients by itself.'),
      h('div', { class: 'choice-row', role: 'radiogroup', 'aria-label': 'Calibration route' },
        [['existing', 'Use an existing calibration'], ['new', 'Run a new calibration for this case']].map(([v, l]) => {
          const id = uid('cr');
          const r = h('input', { type: 'radio', name, id, value: v, checked: state.calRoute === v });
          r.addEventListener('change', () => { if (r.checked) { state.calRoute = v; renderInspector(); } });
          return h('label', { for: id }, r, l);
        }))));
    wrap.appendChild(state.calRoute === 'new' ? calibrationNewSection() : calibrationExistingSection());
    return wrap;
  }

  // ---------- Calibration summaries (derived by the worker from original reports) ----------
  const CAL_ENGINE_FALLBACK = [
    { id: 'maple_coupled', label: 'MAPLE legacy coupled reference' },
    { id: 'maple_comsalt', label: 'COMSALT — MAPLE native implementation' },
    { id: 'comsalt_matlab', label: 'COMSALT — standalone MATLAB program' },
  ];
  function calEngineList() {
    const s = state.calShared;
    const listed = s && s.engines && Array.isArray(s.engines.engines) ? s.engines.engines : null;
    return listed && listed.length ? listed : CAL_ENGINE_FALLBACK;
  }
  function calEngineLabel(id) {
    if (!id) return 'unknown';
    const e = calEngineList().find((x) => x.id === id) || CAL_ENGINE_FALLBACK.find((x) => x.id === id);
    return e ? `${e.label} (${id})` : String(id);
  }
  function calUnknown(v) { return v === null || v === undefined ? 'unknown' : null; }
  function calGrainsText(grains) {
    if (!Array.isArray(grains)) return 'unknown';
    if (!grains.length) return 'none recorded';
    return grains.map((g) => `${g.class_id ?? '?'}: ${g.diameter_um ?? '?'} µm × ${g.mass_fraction ?? 'fraction unknown'}`).join('; ');
  }
  function calTurbText(t) { return t === true ? 'On' : t === false ? 'Off' : 'unknown'; }
  function calSourcesText(sv) {
    if (!sv || typeof sv !== 'object') return 'unknown';
    return Object.entries(sv).slice(0, 6).map(([k, v]) => {
      if (v && typeof v === 'object') return `${k}@${String(v.head || v.commit || v.version || v.package_sha256 || '?').slice(0, 12)}`;
      return `${k}@${String(v).slice(0, 24)}`;
    }).join(', ');
  }
  function calSummary(c) { return c && c.summary && typeof c.summary === 'object' ? c.summary : { unknown_fields: ['summary'] }; }
  function calMatchesFilter(c, f) {
    const s = calSummary(c);
    if (f.engine === 'unknown' && s.engine_id) return false;
    if (f.engine && f.engine !== 'unknown' && s.engine_id !== f.engine) return false;
    if (f.grain) {
      if (!Array.isArray(s.grains)) return false;
      const n = Number(f.grain);
      return s.grains.some((g) => (f.grain.trim() !== '' && isFinite(n) && g.diameter_um !== null && g.diameter_um !== undefined && Number(g.diameter_um) === n)
        || String(g.diameter_um ?? '').includes(f.grain) || String(g.class_id ?? '').toLowerCase().includes(f.grain.toLowerCase()));
    }
    return true;
  }
  function calSummaryTable(list, { onSelect, selected } = {}) {
    return h('div', { class: 'table-scroll' }, h('table', { class: 'data' },
      h('thead', null, h('tr', null, ['Name', 'Engine / reference model', 'Grains (µm × mass fraction)', 'Turbulence', 'u*it (m/s)', 'C (–)', 'Usable', 'Status', 'Native application', 'Source versions', 'Created', ''].map((t) => h('th', { text: t })))),
      h('tbody', null, list.map((c) => {
        const s = calSummary(c);
        return h('tr', { class: c.id === selected ? 'row-selected' : null },
          h('td', { text: display(c.name) }),
          h('td', { text: s.engine_id ? calEngineLabel(s.engine_id) : 'unknown' }),
          h('td', { class: 'small', text: calGrainsText(s.grains) }),
          h('td', { text: calTurbText(s.turbulence) }),
          h('td', { class: 'num', text: calUnknown(s.impact_threshold_m_s) || String(s.impact_threshold_m_s) }),
          h('td', { class: 'num', text: calUnknown(s.coefficient_c) || String(s.coefficient_c) }),
          h('td', { text: s.usable === true ? 'yes' : s.usable === false ? 'no' : 'unknown' }),
          h('td', { text: display(c.status) }),
          h('td', { text: c.native_supported === true ? 'supported' : c.native_supported === false ? 'not supported (evidence)' : 'unknown' }),
          h('td', { class: 'small mono', text: calSourcesText(s.source_versions) }),
          h('td', { class: 'small', text: s.created_at ? fmtTime(s.created_at) : `unknown (registered ${fmtTime(c.registered_at) || '?'})` }),
          h('td', null, onSelect ? h('button', { type: 'button', class: 'btn btn-small', text: c.id === selected ? 'Selected' : 'Select', disabled: c.id === selected, onclick: () => onSelect(c) }) : null));
      }))));
  }
  function calSummaryDetails(c) {
    const s = calSummary(c);
    const unknown = Array.isArray(s.unknown_fields) ? s.unknown_fields : [];
    return h('div', null,
      h('dl', { class: 'kv' },
        h('dt', { text: 'Engine / reference model' }), h('dd', { text: s.engine_id ? `${calEngineLabel(s.engine_id)}${s.engine_basis ? ` — from ${s.engine_basis}` : ''}` : 'unknown (no engine metadata in the report)' }),
        h('dt', { text: 'Target closure' }), h('dd', { text: 'Reduced C/u*it law (impact threshold u*it, coefficient C)' }),
        h('dt', { text: 'Report schema' }), h('dd', { class: 'mono', text: s.report_schema ? String(s.report_schema) : 'unknown' }),
        h('dt', { text: 'Grains' }), h('dd', { text: calGrainsText(s.grains) }),
        h('dt', { text: 'Turbulence' }), h('dd', { text: calTurbText(s.turbulence) }),
        h('dt', { text: 'Seed' }), h('dd', { text: s.seed === null || s.seed === undefined ? 'unknown' : String(s.seed) }),
        h('dt', { text: 'u*it' }), h('dd', { text: s.impact_threshold_m_s === null || s.impact_threshold_m_s === undefined ? 'unknown' : `${s.impact_threshold_m_s} m/s` }),
        h('dt', { text: 'C' }), h('dd', { text: s.coefficient_c === null || s.coefficient_c === undefined ? 'unknown' : `${s.coefficient_c} (dimensionless)` }),
        h('dt', { text: 'Usable (as reported)' }), h('dd', { text: s.usable === true ? 'yes' : s.usable === false ? 'no' : 'unknown' }),
        h('dt', { text: 'Source versions' }), h('dd', { class: 'mono', text: calSourcesText(s.source_versions) }),
        h('dt', { text: 'Created' }), h('dd', { text: s.created_at ? fmtTime(s.created_at) : 'unknown' }),
        h('dt', { text: 'Registered' }), h('dd', { text: c.registered_at ? fmtTime(c.registered_at) : 'unknown' })),
      unknown.length ? h('p', { class: 'small muted', text: `Not recorded in this report (shown as unknown, never inferred): ${unknown.join(', ')}.` }) : null,
      h('p', { class: 'small muted', text: s.scope || 'Derived display summary. Native preview/apply remains authoritative.' }));
  }

  function calibrationExistingSection() {
    const all = calibrations();
    const f = state.calFilter;
    const engineSel = h('select', { class: 'input', 'data-key': 'cal:filter-engine' }, h('option', { value: '', text: 'All engines / models' }),
      calEngineList().map((e) => h('option', { value: e.id, text: e.label })), h('option', { value: 'unknown', text: 'Unknown (no engine metadata)' }));
    engineSel.value = f.engine;
    engineSel.addEventListener('change', () => { f.engine = engineSel.value; renderInspector(); });
    const grainIn = h('input', { class: 'input', type: 'text', inputmode: 'decimal', autocomplete: 'off', 'data-key': 'cal:filter-grain', value: f.grain, placeholder: 'diameter µm or class' });
    grainIn.addEventListener('change', () => { f.grain = grainIn.value.trim(); renderInspector(); });
    const cals = all.filter((c) => calMatchesFilter(c, f));
    const sel = h('select', { class: 'input' }, h('option', { value: '', text: all.length ? 'Choose a calibration record…' : 'No calibration records registered' }),
      all.map((c) => h('option', { value: c.id, text: calLabel(c) })));
    sel.value = state.selectedCalibration;
    sel.addEventListener('change', () => { state.selectedCalibration = sel.value; renderInspector(); });
    const chosen = all.find((c) => c.id === state.selectedCalibration);
    const sec = section('Saved calibration',
      note('Choosing reduced physics and applying a calibration are distinct. Preview checks the saved case revision through the native compatibility path; Apply creates a new case revision. Matching grain size or engine alone does not establish compatibility.'),
      h('div', { class: 'field-grid' }, labeled('Filter by engine / model', engineSel), labeled('Filter by grain', grainIn, { unit: 'µm', help: 'Matches a recorded diameter (µm) or class name. Records with unknown grains are hidden while this filter is set.' })),
      all.length ? h('p', { class: 'small muted', text: `${cals.length} of ${all.length} records shown.` }) : null,
      cals.length ? calSummaryTable(cals, { selected: state.selectedCalibration, onSelect: (c) => { state.selectedCalibration = c.id; renderInspector(); } }) : null,
      labeled('Calibration record', sel),
      chosen ? calSummaryDetails(chosen) : null,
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

  // ---------- New calibration campaign (authoring; execution is the worker executor's) ----------
  const CAL_ACTIVE = new Set(['queued', 'pending', 'reserved', 'starting', 'running', 'cancelling']);
  const CAL_POLL_MS = 5000;
  const CAL_POLL_MAX = 360; // bounded automatic refresh (~30 min); Refresh continues explicitly
  const calPoll = { timer: null, count: 0 };
  let calJobsHost = null;

  function calShared() {
    const scope = state.boot && state.boot.library ? state.boot.library.scope : null;
    if (!state.calShared || state.calShared.scope !== scope) {
      if (calPoll.timer) { clearTimeout(calPoll.timer); calPoll.timer = null; }
      calPoll.count = 0;
      state.calShared = { scope, engines: null, config: null, check: null, checking: false, requests: null, jobs: null, errors: {}, loading: {} };
      state.calSetupDraft = null;
    }
    return state.calShared;
  }
  function calVisible() { return !!(state.saved && state.activeTab === 'wind' && state.windSource === 'calibration' && state.calRoute === 'new'); }
  function rerenderCalibration() { if (calVisible()) renderInspector(); }
  function calFetch(key, method, path, { force = false, after } = {}) {
    const s = calShared();
    if (s.loading[key] || (!force && (s[key] !== null || s.errors[key]))) return;
    s.loading[key] = true; delete s.errors[key];
    api(method, path).then((r) => { if (state.calShared === s) s[key] = r; })
      .catch((e) => { if (state.calShared === s) s.errors[key] = e; })
      .finally(() => {
        s.loading[key] = false;
        if (state.calShared !== s) return;
        if (after) after(); else rerenderCalibration();
      });
  }
  function calRetry(key, label) {
    const s = calShared(); const e = s.errors[key];
    return h('div', { class: 'banner banner-error', role: 'alert' },
      h('p', { text: `${label} could not be read from the worker: ${e && e.message ? e.message : String(e)}${e && e.code ? ` [${e.code}]` : ''}` }),
      h('div', { class: 'banner-actions' }, h('button', { type: 'button', class: 'btn btn-small', text: 'Retry', onclick: () => { delete s.errors[key]; s[key] = null; rerenderCalibration(); } })));
  }

  function calCase() {
    const s = calShared();
    if (!state.cal || state.cal.caseId !== state.saved.id || state.cal.scope !== s.scope) {
      state.cal = { caseId: state.saved.id, scope: s.scope, defaults: null, defaultsFor: null, error: null, loading: false,
        form: null, prepared: null, preparing: false, prepareError: null, running: false };
    }
    return state.cal;
  }
  function calLoadDefaults(force) {
    const c = calCase(); const rev = state.saved.revision;
    if (c.loading || (!force && c.defaultsFor === rev)) return;
    c.loading = true; c.error = null;
    api('GET', `/api/cases/${enc(c.caseId)}/calibration/defaults`).then((r) => {
      if (state.cal !== c) return;
      c.defaults = r; c.defaultsFor = r && r.source_case ? r.source_case.revision : rev;
    }).catch((e) => { if (state.cal === c) { c.error = e; c.defaultsFor = rev; } })
      .finally(() => {
        if (state.cal !== c) return;
        c.loading = false;
        if (!c.form) c.form = calFormFromDefaults(c.defaults);
        rerenderCalibration();
      });
  }
  function calRowFromCase(r) {
    const s = (v) => (v === null || v === undefined ? '' : String(v));
    return { class_id: s(r.class_id), diameter_um: s(r.diameter_um), particle_density_kg_m3: s(r.particle_density_kg_m3), mass_fraction: s(r.mass_fraction) };
  }
  function calFormFromDefaults(d) {
    return { engine: '', grains: d && Array.isArray(d.grains) ? d.grains.map(calRowFromCase) : [],
      grainsOrigin: d && d.source_case ? `saved case revision ${d.source_case.revision}` : 'entered here (case defaults unavailable)',
      // A NEW form starts at the author's usual request: seed 0 and turbulence
      // On (sent only for an engine with a verified turbulence setting). A
      // loaded historical request overwrites both verbatim (unknown stays unset).
      fields: {}, turbulence: true, seed: '0', startDefaults: true, newForm: true };
  }
  function choiceValue(ch) { return ch && typeof ch === 'object' && 'value' in ch ? ch.value : ch; }
  function choiceLabel(ch) {
    if (ch && typeof ch === 'object' && 'value' in ch) return ch.label ? `${ch.label} (${display(ch.value)})` : display(ch.value);
    return display(ch);
  }
  const sameValue = (a, b) => JSON.stringify(a) === JSON.stringify(b);
  function calRawFor(f, v) {
    if (v === null || v === undefined) return { set: false, value: f.type === 'number_list' || f.type === 'multi_select' ? [] : '' };
    if (f.type === 'number' || f.type === 'integer') return { set: true, value: String(v) };
    if (f.type === 'number_list') return { set: true, value: Array.isArray(v) ? v.map((x) => String(x)) : [] };
    if (f.type === 'multi_select') return { set: true, value: Array.isArray(v) ? v.slice() : [] };
    return { set: true, value: v };
  }
  function calFields(key, engine) {
    const e = calShared().engines; if (!e || !engine) return [];
    let v = e[key];
    if (v && !Array.isArray(v) && typeof v === 'object') v = v[engine];
    return (Array.isArray(v) ? v : []).filter((f) => f && typeof f.name === 'string' && (!Array.isArray(f.engines) || f.engines.includes(engine)));
  }
  function calFieldState(c, engine, group, f) {
    const key = `${engine}|${group}|${f.name}`;
    if (!c.form.fields[key]) {
      const value = c.form.newForm === true && Object.prototype.hasOwnProperty.call(f, 'new_request_default') ? f.new_request_default : f.default;
      c.form.fields[key] = calRawFor(f, value);
    }
    return c.form.fields[key];
  }
  function calEngine(id) { return calEngineList().find((e) => e.id === id) || null; }
  function calTurbulenceApplies(id) { const e = calEngine(id); return id === 'comsalt_matlab' || !!(e && e.turbulence_supported === true); }

  function calibrationNewSection() {
    const s = calShared();
    calFetch('engines', 'GET', '/api/calibration/engines');
    calFetch('requests', 'GET', '/api/calibration/requests');
    const c = calCase();
    calLoadDefaults(false);
    const out = h('div');
    out.appendChild(h('div', { class: 'banner banner-info', role: 'note' },
      h('p', { text: 'Opening this page, checking the installation, saving the setup or preparing a request never launches a calibration. Only the explicit Run button starts work, after confirmation. Calibration settings never edit this case.' })));
    out.appendChild(calEngineSection(s, c));
    if (!c.form) {
      out.appendChild(section('Calibration request', h('p', { class: 'small muted', text: 'Reading grain classes and mixture fractions from the saved case…' })));
    } else {
      out.appendChild(calGrainSection(c));
      if (c.form.engine) {
        out.appendChild(calFieldsSection(c, 'campaign', 'Campaign settings and limits'));
        out.appendChild(calFieldsSection(c, 'reference', 'Reference-model settings'));
        out.appendChild(calPhysicsSection(c));
        if (c.form.engine === 'comsalt_matlab') out.appendChild(calSetupSection());
      }
      out.appendChild(calPrepareSection(c));
    }
    out.appendChild(calRequestsSection(c));
    out.appendChild(calJobsSection());
    return out;
  }

  function calEngineSection(s, c) {
    const sec = section('Calibration engine',
      note('Each engine is a separate, explicitly chosen campaign. One engine’s result is never an exact match for another, and MSL never substitutes one engine for another. Every engine fits the reduced C/u*it closure (u*it impact threshold, C coefficient).'));
    if (s.errors.engines) sec.appendChild(calRetry('engines', 'Engine availability'));
    else if (!s.engines) sec.appendChild(h('p', { class: 'small muted', text: 'Reading engine availability from the worker executor…' }));
    else if (s.engines.available === false) sec.appendChild(h('div', { class: 'banner banner-warn', role: 'note', text: `Calibration executor unavailable: ${s.engines.reason || 'no reason given'}. Existing calibrations remain usable through “Use an existing calibration”.` }));
    const name = uid('eng');
    const list = h('div', { role: 'radiogroup', 'aria-label': 'Calibration engine' });
    for (const e of calEngineList()) {
      const id = uid('eng');
      const r = h('input', { type: 'radio', name, id, value: e.id, checked: !!(c.form && c.form.engine === e.id), disabled: !c.form });
      r.addEventListener('change', () => { if (r.checked && c.form) { c.form.engine = e.id; renderInspector(); } });
      const ready = e.can_run === true;
      list.appendChild(h('div', { class: 'list-card' },
        h('header', null, h('label', { for: id }, r, ' ', h('span', { class: 'title', text: e.label || e.id })),
          h('span', { class: `badge ${ready ? 'badge-ok' : 'badge-warn'}`, text: ready ? 'available' : 'unavailable' }),
          h('span', { class: 'small muted mono', text: e.id })),
        !ready ? h('p', { class: 'small', text: `Reason: ${e.reason || (s.engines ? 'executor gave no reason' : 'availability not yet known')}` }) : null,
        e.source_identity ? h('p', { class: 'small muted mono', text: `Source: ${typeof e.source_identity === 'object' ? calSourcesText(e.source_identity) : String(e.source_identity)}` }) : null));
    }
    sec.appendChild(list);
    if (s.engines && s.engines.worker) sec.appendChild(h('p', { class: 'small muted', text: `Calibration worker: ${s.engines.worker}` }));
    return sec;
  }

  function calGrainSection(c) {
    const d = c.defaults;
    const caseRows = d && Array.isArray(d.grains) ? d.grains : [];
    const byId = new Map(caseRows.map((r) => [r.class_id, r]));
    const rows = c.form.grains;
    const sec = section('Grain classes for this calibration',
      note(`Defaults from ${c.form.grainsOrigin}. Edits here change only the calibration request; they never edit the case. A request whose grains differ from the case may not apply to the unchanged case.`));
    if (c.error) sec.appendChild(h('p', { class: 'field-error', text: `Case defaults unavailable: ${c.error.message}` }));
    if (d && Array.isArray(d.warnings) && d.warnings.length) sec.appendChild(h('div', { class: 'banner banner-warn', role: 'note' }, h('ul', { class: 'small' }, d.warnings.map((w) => h('li', { text: String(w) })))));
    const markOrigin = () => { if (!/^edited/.test(c.form.grainsOrigin)) c.form.grainsOrigin = `edited (started from ${c.form.grainsOrigin})`; };
    const cell = (row, i, k, label) => {
      const el = h('input', { class: 'input', type: 'text', inputmode: k === 'class_id' ? 'text' : 'decimal', autocomplete: 'off', spellcheck: 'false',
        'aria-label': `${label} row ${i + 1}`, 'data-key': `cal:g:${i}:${k}`, value: row[k] });
      el.addEventListener('input', () => { row[k] = el.value; markOrigin(); });
      return h('td', null, el);
    };
    const caseText = (r) => {
      const cr = byId.get(r.class_id.trim());
      if (!cr) return { text: d ? 'not in case' : '—', differs: !!d };
      const fmt = `${cr.diameter_um ?? '?'} µm · ${cr.particle_density_kg_m3 ?? '?'} kg/m³ · ${cr.mass_fraction ?? '?'}`;
      const eq = (a, b) => String(a ?? '').trim() !== '' && Number(a) === Number(b);
      return { text: fmt, differs: !(eq(r.diameter_um, cr.diameter_um) && eq(r.particle_density_kg_m3, cr.particle_density_kg_m3) && eq(r.mass_fraction, cr.mass_fraction)) };
    };
    sec.appendChild(h('div', { class: 'table-scroll' }, h('table', { class: 'data' },
      h('thead', null, h('tr', null, [['Class', 'class_id'], ['Diameter (µm)', 'diameter_um'], ['Particle density (kg/m³)', 'particle_density_kg_m3'], ['Mass fraction (–)', 'mass_fraction'], ['Saved case value'], ['']]
        .map(([t, k]) => h('th', null, t, k ? helpButtonFor('calibration-grain', [k], null, t) : null)))),
      h('tbody', null, rows.map((row, i) => {
        const ct = caseText(row);
        return h('tr', null, cell(row, i, 'class_id', 'Class'), cell(row, i, 'diameter_um', 'Diameter µm'),
          cell(row, i, 'particle_density_kg_m3', 'Particle density'), cell(row, i, 'mass_fraction', 'Mass fraction'),
          h('td', { class: `small ${ct.differs ? 'cal-diff' : 'muted'}`, text: ct.differs ? `${ct.text} — differs` : ct.text }),
          h('td', null,
            h('button', { type: 'button', class: 'btn btn-small btn-quiet', text: '↑', 'aria-label': `Move row ${i + 1} up`, disabled: i === 0, onclick: () => { rows.splice(i - 1, 0, rows.splice(i, 1)[0]); markOrigin(); renderInspector(); } }),
            h('button', { type: 'button', class: 'btn btn-small btn-quiet', text: 'Remove', onclick: () => { rows.splice(i, 1); markOrigin(); renderInspector(); } })));
      })))));
    const fracs = rows.map((r) => parseStrictNumber(r.mass_fraction, false));
    const sumText = fracs.every((f) => !f.error) && fracs.length ? `Mass fractions sum to ${Number(fracs.reduce((a, f) => a + f.value, 0).toPrecision(12))} (as last rendered).` : 'Mass-fraction sum not available until every row has a number.';
    sec.appendChild(h('p', { class: 'small muted', text: sumText }));
    sec.appendChild(h('div', { class: 'row-actions' },
      h('button', { type: 'button', class: 'btn btn-small', text: 'Add grain row', onclick: () => { rows.push({ class_id: '', diameter_um: '', particle_density_kg_m3: '', mass_fraction: '' }); markOrigin(); renderInspector(); } }),
      h('button', { type: 'button', class: 'btn btn-small', text: 'Match current case', disabled: !d || !d.source_case || d.source_case.revision !== state.saved.revision, onclick: async () => {
        if (/^edited/.test(c.form.grainsOrigin) && !(await confirmDialog('Match current case?', 'Replace the calibration grain rows with the saved case’s classes, diameters, densities and fractions? The case itself is unchanged.', 'Match case'))) return;
        const latest = c.defaults;
        if (state.cal !== c || !latest || !state.saved || latest.source_case.revision !== state.saved.revision) { notify('warn', 'Case defaults are being refreshed for the current saved revision; try again.'); return; }
        c.form.grains = latest.grains.map(calRowFromCase);
        c.form.grainsOrigin = `saved case revision ${latest.source_case.revision}`;
        renderInspector();
      } }),
      d && d.source_case && d.source_case.revision !== state.saved.revision ? h('span', { class: 'small muted', text: 'Refreshing case defaults for the new saved revision…' }) : null));
    if (caseRows.some((r) => r.other_case_fields)) {
      sec.appendChild(h('details', { class: 'raw small' }, h('summary', { text: 'Further native grain-class fields in the case (not part of the request row)' }),
        h('pre', { text: JSON.stringify(caseRows.filter((r) => r.other_case_fields).map((r) => ({ class_id: r.class_id, ...r.other_case_fields })), null, 2) })));
    }
    if (d && d.model_summary) {
      const m = d.model_summary;
      sec.appendChild(h('p', { class: 'small muted', text: `Case wind model (authored; absent = native default): process mode ${display(m.aeolian_process_mode)} · bed entrainment ${display(m.detachment_source)} · reduced block ${m.reduced_detachment_authored ? 'authored' : 'not authored'}. ${m.note || ''}` }));
    }
    return sec;
  }

  function calFieldControl(c, group, f) {
    const engine = c.form.engine;
    const st = calFieldState(c, engine, group, f);
    const key = `cal:${engine}|${group}|${f.name}`;
    const choices = Array.isArray(f.choices) ? f.choices : [];
    const hasDefault = f.default !== null && f.default !== undefined;
    const origin = f.origin || 'native';
    const dflt = hasDefault ? `${origin} default ${display(f.default)}` : f.nullable ? `${origin} default: not set` : 'no default — entry required';
    let control;
    if (f.type === 'number' || f.type === 'integer') {
      control = h('input', { class: 'input', type: 'text', inputmode: f.type === 'integer' ? 'numeric' : 'decimal', autocomplete: 'off', spellcheck: 'false', 'data-key': key, value: st.set ? st.value : '', placeholder: f.nullable ? 'not set' : '' });
      control.addEventListener('input', () => { st.value = control.value; st.set = control.value.trim() !== ''; });
    } else if (f.type === 'select') {
      control = h('select', { class: 'input', 'data-key': key }, h('option', { value: '', text: f.nullable ? 'Not set' : 'Choose…' }),
        choices.map((ch, i) => h('option', { value: String(i), text: choiceLabel(ch) })));
      const idx = st.set ? choices.findIndex((ch) => sameValue(choiceValue(ch), st.value)) : -1;
      control.value = idx >= 0 ? String(idx) : '';
      control.addEventListener('change', () => {
        if (control.value === '') st.set = false; else { st.set = true; st.value = choiceValue(choices[Number(control.value)]); }
      });
    } else if (f.type === 'multi_select') {
      if (!Array.isArray(st.value)) st.value = [];
      const boxes = choices.map((ch) => h('input', { type: 'checkbox', checked: st.value.some((x) => sameValue(x, choiceValue(ch))) }));
      boxes.forEach((cb) => cb.addEventListener('change', () => { st.set = true; st.value = choices.filter((_, i) => boxes[i].checked).map(choiceValue); }));
      control = h('div', { class: 'choice-row', role: 'group', 'aria-label': f.label || f.name }, choices.map((ch, i) => h('label', null, boxes[i], choiceLabel(ch))));
    } else {
      control = calNumberList(st, key, f);
    }
    const reset = (hasDefault || f.nullable) ? h('button', { type: 'button', class: 'btn btn-small btn-quiet', text: hasDefault ? `Use ${origin} default` : 'Clear (not set)',
      onclick: () => { Object.assign(st, calRawFor(f, f.default)); renderInspector(); } }) : null;
    return h('div', null, labeled(f.label || f.name, control, { unit: f.units || undefined, help: [f.help, dflt].filter(Boolean).join(' · '), path: `${group}.${f.name}`, explain: explainFor(`calibration:${engine}`, [group, f.name], f) }), reset);
  }
  function calNumberList(st, key, f) {
    if (!Array.isArray(st.value)) st.value = [];
    const values = st.value;
    const body = h('tbody', null, values.map((v, i) => {
      const el = h('input', { class: 'input', type: 'text', inputmode: 'decimal', autocomplete: 'off', 'aria-label': `${f.label || f.name} value ${i + 1}`, 'data-key': `${key}:${i}`, value: v });
      el.addEventListener('input', () => { values[i] = el.value; st.set = true; });
      return h('tr', null, h('td', { class: 'num', text: String(i + 1) }), h('td', null, el),
        h('td', null,
          h('button', { type: 'button', class: 'btn btn-small btn-quiet', text: '↑', 'aria-label': `Move value ${i + 1} up`, disabled: i === 0, onclick: () => { values.splice(i - 1, 0, values.splice(i, 1)[0]); st.set = true; renderInspector(); } }),
          h('button', { type: 'button', class: 'btn btn-small btn-quiet', text: 'Remove', onclick: () => { values.splice(i, 1); st.set = true; renderInspector(); } })));
    }));
    return h('div', null,
      h('div', { class: 'table-scroll' }, h('table', { class: 'data' }, h('thead', null, h('tr', null, ['#', `Value${f.units ? ` (${f.units})` : ''}`, ''].map((t) => h('th', { text: t })))), body)),
      h('button', { type: 'button', class: 'btn btn-small', text: 'Add value', onclick: () => { values.push(''); st.set = true; renderInspector(); } }),
      !values.length ? h('span', { class: 'small muted', text: st.set ? ' Empty list.' : ' Not set.' }) : null);
  }
  function calFieldsSection(c, group, title) {
    const fields = calFields(group === 'campaign' ? 'campaign_fields' : 'reference_fields', c.form.engine);
    const sec = section(title);
    const s = calShared();
    if (!s.engines) { sec.appendChild(h('p', { class: 'small muted', text: 'Field metadata not yet available.' })); return sec; }
    if (!fields.length) {
      sec.appendChild(h('p', { class: 'small muted', text: s.engines.available === false
        ? 'Unavailable: the executor that reports this engine’s native fields is not installed. No fields are invented here.'
        : 'The executor reports no fields of this kind for the selected engine.' }));
      return sec;
    }
    sec.appendChild(note('Fields, choices, units and defaults are reported by the worker executor from the owning native/adapter source. Values are sent exactly as entered; nothing is clamped or rounded.'));
    const groups = new Map();
    for (const f of fields) { const g = f.group || ''; if (!groups.has(g)) groups.set(g, []); groups.get(g).push(f); }
    for (const [g, list] of groups) {
      const box = g ? h('fieldset', { class: 'list-card' }, h('legend', { text: g })) : h('div');
      list.forEach((f) => box.appendChild(calFieldControl(c, group, f)));
      sec.appendChild(box);
    }
    return sec;
  }
  function calPhysicsSection(c) {
    const sec = section('Campaign physics and randomness');
    if (calTurbulenceApplies(c.form.engine)) {
      const name = uid('turb');
      sec.appendChild(h('div', { class: 'choice-row', role: 'radiogroup', 'aria-label': 'Turbulence' },
        h('span', { class: 'field-label', text: 'Turbulence' }),
        [[true, 'On'], [false, 'Off']].map(([v, l]) => {
          const id = uid('turb');
          const r = h('input', { type: 'radio', name, id, checked: c.form.turbulence === v });
          r.addEventListener('change', () => { if (r.checked) { c.form.turbulence = v; c.form.startDefaults = false; renderInspector(); } });
          return h('label', { for: id }, r, l);
        })));
      // Unset only happens for a loaded historical request that recorded no
      // turbulence value: that unknown stays explicit and must be chosen.
      sec.appendChild(h('p', { class: c.form.turbulence === null ? 'field-error' : 'small muted',
        text: c.form.turbulence === null ? 'The loaded request recorded no turbulence value. Choose On or Off; the executor maps the choice to the verified COMSALT setting.'
          : `Request value: Turbulence ${c.form.turbulence ? 'On' : 'Off'}${c.form.startDefaults && c.form.turbulence === true ? ' (starting value for a new request; change it if needed)' : ''}.` }));
    } else {
      sec.appendChild(h('p', { class: 'small muted', text: `${calEngineLabel(c.form.engine)} has no verified turbulence setting; no turbulence value is sent.` }));
    }
    const seed = h('input', { class: 'input', type: 'text', inputmode: 'numeric', autocomplete: 'off', 'data-key': `cal:${c.form.engine}|seed`, value: c.form.seed, placeholder: 'not set' });
    seed.addEventListener('input', () => { c.form.seed = seed.value; });
    sec.appendChild(labeled('Random seed', seed, { explain: 'Seed of the calibration engine’s random generator, recorded with the request so the campaign can be reproduced.', help: c.form.engine === 'comsalt_matlab'
      ? 'Integer MATLAB seed (0 through 4294957294); a new request starts at 0. Recorded with the request; subsequent reference calls use successive seeds.'
      : 'The native standard-flat preset fixes its seed at 0. Leave blank or enter 0; its API has no arbitrary seed override.' }));
    return sec;
  }

  function calRequestBody(c) {
    const f = c.form;
    if (!f.engine) throw new Error('Choose a calibration engine.');
    if (!f.grains.length) throw new Error('Enter at least one grain row.');
    const grains = f.grains.map((r, i) => {
      const cid = r.class_id.trim(); const label = cid || `row ${i + 1}`;
      if (!cid) throw new Error(`Grain row ${i + 1}: enter a class name.`);
      const dia = r.diameter_um.trim();
      if (!NUM_RE.test(dia)) throw new Error(`${label}: diameter must be a decimal number in µm.`);
      const rho = parseStrictNumber(r.particle_density_kg_m3, false); if (rho.error) throw new Error(`${label} density: ${rho.error}`);
      const frac = parseStrictNumber(r.mass_fraction, false); if (frac.error) throw new Error(`${label} mass fraction: ${frac.error}`);
      return { class_id: cid, diameter_um: dia, particle_density_kg_m3: rho.value, mass_fraction: frac.value };
    });
    const read = (group) => {
      const out = {};
      for (const fd of calFields(group === 'campaign' ? 'campaign_fields' : 'reference_fields', f.engine)) {
        const st = calFieldState(c, f.engine, group, fd); const label = fd.label || fd.name;
        if (!st.set) {
          if (fd.nullable) { out[fd.name] = null; continue; }
          if (fd.required === false) continue;
          throw new Error(`${label}: enter a value (no native default).`);
        }
        if (fd.type === 'number' || fd.type === 'integer') {
          const r = parseStrictNumber(st.value, fd.type === 'integer'); if (r.error) throw new Error(`${label}: ${r.error}`);
          out[fd.name] = r.value;
        } else if (fd.type === 'number_list') {
          out[fd.name] = st.value.map((x, i) => { const r = parseStrictNumber(x, false); if (r.error) throw new Error(`${label} value ${i + 1}: ${r.error}`); return r.value; });
        } else if (fd.type === 'multi_select') out[fd.name] = st.value.slice();
        else out[fd.name] = st.value;
      }
      return out;
    };
    let turbulence = null;
    if (calTurbulenceApplies(f.engine)) {
      if (f.turbulence !== true && f.turbulence !== false) throw new Error('Choose Turbulence On or Off.');
      turbulence = f.turbulence;
    }
    let seed = null;
    if (String(f.seed).trim()) { const r = parseStrictNumber(f.seed, true); if (r.error) throw new Error(`Seed: ${r.error}`); seed = r.value; }
    return { base_revision: state.saved.revision, engine: f.engine, grains, campaign: read('campaign'), reference: read('reference'), turbulence, seed };
  }

  function calPrepareSection(c) {
    const sec = section('Save & prepare request (no launch)',
      note('Prepare validates the request on the worker, records it immutably with the saved case revision’s snapshot, and lists exact completed results or running jobs with the same request identity. It never starts a campaign, edits the case or applies coefficients.'));
    if (hasLocalEdits()) sec.appendChild(h('p', { class: 'small muted', text: 'This case has unsaved edits. They will be saved first (new revision); the request uses the saved revision.' }));
    sec.appendChild(h('div', { class: 'row-actions' },
      h('button', { type: 'button', class: 'btn btn-small btn-primary', text: c.preparing ? 'Preparing…' : 'Save & prepare request', disabled: c.preparing || !c.form.engine, onclick: () => calPrepare(c) }),
      !c.form.engine ? h('span', { class: 'small muted', text: 'Choose an engine first.' }) : null));
    if (c.prepareError) sec.appendChild(h('div', { class: 'banner banner-error', role: 'alert', text: c.prepareError }));
    if (c.prepared) sec.appendChild(calPreparedView(c, c.prepared));
    return sec;
  }
  async function calPrepare(c) {
    if (!(await ensureSaved('Preparing a calibration request'))) return;
    if (state.cal !== c || !state.saved || state.saved.id !== c.caseId) return;
    let body;
    try { body = calRequestBody(c); } catch (e) { c.prepareError = e.message; renderInspector(); return; }
    const s = calShared();
    c.preparing = true; c.prepareError = null; renderInspector();
    try {
      const r = await api('POST', `/api/cases/${enc(c.caseId)}/calibration/prepare`, body);
      if (state.cal !== c || state.calShared !== s) return;
      c.prepared = r; s.requests = null;
      notify('info', 'Calibration request prepared and recorded. Nothing was launched.');
    } catch (e) {
      if (state.cal === c) c.prepareError = `Prepare refused: ${e.message}${e.code ? ` [${e.code}]` : ''}`;
    } finally {
      if (state.cal === c) { c.preparing = false; rerenderCalibration(); }
    }
  }
  function calKv(obj) {
    const entries = obj && typeof obj === 'object' ? Object.entries(obj) : [];
    if (!entries.length) return h('p', { class: 'small muted', text: 'none' });
    return h('dl', { class: 'kv' }, entries.map(([k, v]) => [h('dt', { class: 'mono', text: k }), h('dd', { text: v === null ? 'not set (null)' : Array.isArray(v) ? v.map(display).join(', ') : display(v) })]));
  }
  function calPreparedView(c, p) {
    const sc = p.source_case || {};
    const stale = !state.saved || sc.revision_id !== state.saved.revision_id;
    const avail = p.availability || {};
    const m = p.matches || {};
    const completed = Array.isArray(m.completed) ? m.completed : [];
    const active = Array.isArray(m.active) ? m.active : [];
    const diffs = Array.isArray(p.differences) ? p.differences : [];
    const box = h('div', { class: 'list-card' },
      h('header', null, h('span', { class: 'title', text: `Prepared request ${p.id}` }), h('span', { class: 'badge badge-info', text: 'immutable record' })),
      h('p', { class: 'small mono', text: `Request fingerprint: ${display(p.fingerprint)}` }),
      stale ? h('div', { class: 'banner banner-warn', role: 'note', text: `Prepared from saved revision ${display(sc.revision)} of “${display(sc.name)}”. The case has changed since; this request still refers to that recorded snapshot. Prepare again to calibrate the current revision.` }) : null,
      h('dl', { class: 'kv' },
        h('dt', { text: 'Engine' }), h('dd', { text: calEngineLabel(p.engine) }),
        h('dt', { text: 'Source case' }), h('dd', { text: `${display(sc.name)} · revision ${display(sc.revision)} · ${display(sc.revision_id)}` }),
        h('dt', { text: 'Turbulence' }), h('dd', { text: p.turbulence === true ? 'On' : p.turbulence === false ? 'Off' : 'not applicable / not set' }),
        h('dt', { text: 'Seed' }), h('dd', { text: p.seed === null || p.seed === undefined ? 'not set (null)' : String(p.seed) }),
        h('dt', { text: 'Created' }), h('dd', { text: fmtTime(p.created_at) || 'unknown' })),
      h('h4', { text: 'Resolved grains' }),
      Array.isArray(p.grains) ? h('div', { class: 'table-scroll' }, h('table', { class: 'data' },
        h('thead', null, h('tr', null, ['Class', 'Diameter (µm)', 'Density (kg/m³)', 'Mass fraction'].map((t) => h('th', { text: t })))),
        h('tbody', null, p.grains.map((g) => h('tr', null, h('td', { text: display(g.class_id) }), h('td', { class: 'num', text: display(g.diameter_um) }),
          h('td', { class: 'num', text: display(g.particle_density_kg_m3) }), h('td', { class: 'num', text: display(g.mass_fraction) })))))) : h('p', { class: 'small muted', text: 'Not reported.' }),
      h('h4', { text: 'Resolved campaign settings' }), calKv(p.campaign),
      h('h4', { text: 'Resolved reference settings' }), calKv(p.reference),
      p.plan ? h('div', null, h('h4', { text: 'Native plan: effective settings and work limits' }), calKv(p.plan)) : null,
      p.reference_preset ? h('div', null, h('h4', { text: 'Effective native reference values' }),
        calKv(p.reference_preset.hop_and_impact), calKv(p.reference_preset.preload_wind), calKv(p.reference_preset.air_speed_factor)) : null,
      h('div', { class: `banner ${avail.can_run ? 'banner-ok' : 'banner-warn'}`, role: 'status', text: avail.can_run ? 'The executor reports this request can run.' : `Cannot run: ${avail.reason || 'executor gave no reason'}` }),
      Array.isArray(p.warnings) && p.warnings.length ? h('div', { class: 'banner banner-warn', role: 'note' }, h('ul', { class: 'small' }, p.warnings.map((w) => h('li', { text: String(w) })))) : null,
      diffs.length ? h('div', null, h('h4', { text: 'Differences from the saved case' }),
        h('div', { class: 'table-scroll' }, h('table', { class: 'data' },
          h('thead', null, h('tr', null, ['Field', 'Case', 'Request', 'Origin'].map((t) => h('th', { text: t })))),
          h('tbody', null, diffs.map((d) => h('tr', null, h('td', { class: 'mono', text: display(d.field) }), h('td', { text: display(d.case) }), h('td', { text: display(d.request) }), h('td', { class: 'small', text: display(d.origin) }))))))) : h('p', { class: 'small muted', text: 'No grain differences from the saved case reported.' }),
      h('h4', { text: 'Exact matches (same request identity)' }),
      completed.length ? h('ul', { class: 'small' }, completed.map((r) => h('li', null, `Completed: ${display(r.name || r.id)} · status ${display(r.status)} `,
        h('button', { type: 'button', class: 'btn btn-small', text: 'Use existing result', onclick: async () => {
          const scope = state.calShared;
          if (!(await refreshBootstrap(true)) || state.calShared !== scope || state.cal !== c) return;
          if (calibrations().some((x) => x.id === r.id)) state.selectedCalibration = r.id; else { notify('warn', 'That result is not available in this library. Open its job details before selecting it.'); return; }
          state.calRoute = 'existing'; renderInspector();
        } })))) : h('p', { class: 'small muted', text: 'No completed result with this request identity.' }),
      active.length ? h('ul', { class: 'small' }, active.map((j) => h('li', null, `Active job ${display(j.id)} · ${display(j.status)} `,
        h('button', { type: 'button', class: 'btn btn-small', text: 'Open job', onclick: () => calOpenJob(j.id) })))) : h('p', { class: 'small muted', text: 'No running job with this request identity.' }));
    const actions = h('div', { class: 'row-actions' });
    if (!avail.can_run) actions.appendChild(h('span', { class: 'field-error', text: 'Run is disabled for this request.' }));
    else if (completed.length || active.length) actions.appendChild(h('button', { type: 'button', class: 'btn btn-small', text: c.running ? 'Starting…' : 'Run again as a separate attempt…', disabled: c.running, onclick: () => calRun(c, p, true) }));
    else actions.appendChild(h('button', { type: 'button', class: 'btn btn-small btn-primary', text: c.running ? 'Starting…' : 'Run calibration…', disabled: c.running, onclick: () => calRun(c, p, false) }));
    box.appendChild(actions);
    box.appendChild(rawDetails('Full prepared request', p));
    return box;
  }
  async function calRun(c, p, repeat) {
    const s = calShared();
    const worker = (s.engines && s.engines.worker) || machineName();
    const msg = repeat
      ? `A matching completed result or running job already exists. Start a separately recorded repeat attempt of request ${p.id} on ${worker}? The earlier result and jobs are kept.`
      : `Start calibration request ${p.id} (${calEngineLabel(p.engine)}) on ${worker}? This launches computation using the recorded snapshot of revision ${display((p.source_case || {}).revision)}. The case is not edited and no coefficients are applied.`;
    if (!(await confirmDialog(repeat ? 'Run a repeat attempt?' : 'Run calibration?', msg, repeat ? 'Run repeat attempt' : 'Run calibration'))) return;
    if (state.calShared !== s) return;
    c.running = true; rerenderCalibration();
    try {
      const job = await api('POST', `/api/calibration/requests/${enc(p.id)}/run`, { repeat });
      if (state.calShared !== s) return;
      notify('success', `Calibration job ${job && job.id ? job.id : '(no id reported)'} — status ${job && job.status ? job.status : 'unknown'}.`);
      calPoll.count = 0; s.jobs = null;
    } catch (e) {
      reportError('Calibration was not started', e);
    } finally {
      if (state.cal === c) c.running = false;
      rerenderCalibration();
    }
  }

  function calRequestsSection(c) {
    const s = calShared();
    const sec = section('Saved requests for this case',
      note('Prepared requests are immutable records. Load one to restore its settings into the form, or open it to review its matches and run it explicitly.'));
    if (s.errors.requests) { sec.appendChild(calRetry('requests', 'Saved requests')); return sec; }
    if (!s.requests) { sec.appendChild(h('p', { class: 'small muted', text: 'Reading saved requests…' })); return sec; }
    const mine = (Array.isArray(s.requests.requests) ? s.requests.requests : []).filter((r) => r.source_case && r.source_case.id === c.caseId);
    if (!mine.length) { sec.appendChild(h('p', { class: 'small muted', text: 'No saved requests for this case.' })); return sec; }
    sec.appendChild(h('div', { class: 'table-scroll' }, h('table', { class: 'data' },
      h('thead', null, h('tr', null, ['Created', 'Engine', 'Revision', 'Grains', 'Turbulence', 'Fingerprint', ''].map((t) => h('th', { text: t })))),
      h('tbody', null, mine.map((r) => h('tr', null,
        h('td', { class: 'small', text: fmtTime(r.created_at) }), h('td', { text: calEngineLabel(r.engine) }),
        h('td', { class: 'num', text: display(r.source_case.revision) }), h('td', { class: 'small', text: calGrainsText(r.grains) }),
        h('td', { text: r.turbulence === true ? 'On' : r.turbulence === false ? 'Off' : '—' }),
        h('td', { class: 'small mono', text: String(r.fingerprint || '').slice(0, 16) }),
        h('td', null,
          h('button', { type: 'button', class: 'btn btn-small', text: 'Open', onclick: () => calOpenRequest(c, r.id, false) }),
          h('button', { type: 'button', class: 'btn btn-small', text: 'Load into form', onclick: () => calOpenRequest(c, r.id, true) }))))))));
    return sec;
  }
  async function calOpenRequest(c, id, load) {
    if (load && c.form && !(await confirmDialog('Load saved request?', 'Replace the calibration form values with this saved request’s engine, grains, settings, turbulence and seed? The case is unchanged.', 'Load request'))) return;
    const s = calShared();
    try {
      const r = await api('GET', `/api/calibration/requests/${enc(id)}`);
      if (state.cal !== c || state.calShared !== s) return;
      c.prepared = r;
      if (load) {
        const sub = r.submitted || r;
        const form = calFormFromDefaults(null);
        form.engine = sub.engine || '';
        form.grains = (sub.grains || []).map(calRowFromCase);
        form.grainsOrigin = `saved request ${id}`;
        for (const [group, key] of [['campaign', 'campaign_fields'], ['reference', 'reference_fields']]) {
          for (const fd of calFields(key, form.engine)) {
            if (sub[group] && Object.prototype.hasOwnProperty.call(sub[group], fd.name)) form.fields[`${form.engine}|${group}|${fd.name}`] = calRawFor(fd, sub[group][fd.name]);
          }
        }
        form.turbulence = sub.turbulence === true || sub.turbulence === false ? sub.turbulence : null;
        form.seed = sub.seed === null || sub.seed === undefined ? '' : String(sub.seed);
        form.startDefaults = false;
        form.newForm = false;
        c.form = form;
      }
      renderInspector();
    } catch (e) { reportError('Could not open the saved request', e); }
  }

  function calJobsSection() {
    const host = h('div');
    calJobsHost = host;
    calFillJobs(host);
    return section('Calibration jobs on this worker', host);
  }
  function calProgressText(p) {
    if (p === null || p === undefined) return '—';
    if (Array.isArray(p)) {
      if (!p.length) return 'Waiting for the first completed native arm';
      const last = p[p.length - 1];
      return [last.kind || last.phase, last.label, typeof last.index === 'number' ? `call ${last.index + 1}` : '',
        typeof last.wind_m_s === 'number' ? `u* ${last.wind_m_s} m/s` : '', last.message].filter(Boolean).join(' · ') || `${p.length} retained progress entries`;
    }
    if (typeof p === 'number' && isFinite(p)) return `${(100 * p).toFixed(1)}%`;
    if (typeof p === 'object') {
      const parts = [];
      if (p.phase) parts.push(String(p.phase));
      if (typeof p.completed === 'number' && typeof p.total === 'number') parts.push(`${p.completed}/${p.total}`);
      else if (typeof p.fraction === 'number' && isFinite(p.fraction)) parts.push(`${(100 * p.fraction).toFixed(1)}%`);
      if (p.message) parts.push(String(p.message));
      return parts.join(' · ') || '—';
    }
    return String(p);
  }
  function calFillJobs(host) {
    clear(host);
    const s = calShared();
    host.appendChild(h('div', { class: 'row-actions' },
      h('button', { type: 'button', class: 'btn btn-small', text: 'Refresh jobs', onclick: () => { calPoll.count = 0; calFetch('jobs', 'GET', '/api/calibration/jobs', { force: true, after: calJobsRefreshed }); } })));
    calFetch('jobs', 'GET', '/api/calibration/jobs', { after: calJobsRefreshed });
    if (s.errors.jobs) { host.appendChild(calRetry('jobs', 'Calibration jobs')); return; }
    if (!s.jobs) { host.appendChild(h('p', { class: 'small muted', text: 'Reading calibration jobs…' })); return; }
    if (s.jobs.available === false) { host.appendChild(h('p', { class: 'small muted', text: `Job list unavailable: ${s.jobs.reason || 'no executor'}.` })); return; }
    const list = Array.isArray(s.jobs.jobs) ? s.jobs.jobs.filter((j) => j && typeof j === 'object') : [];
    if (!list.length) host.appendChild(h('p', { class: 'small muted', text: 'No calibration jobs recorded on this worker.' }));
    else {
      host.appendChild(h('div', { class: 'table-scroll' }, h('table', { class: 'data' },
        h('thead', null, h('tr', null, ['Job', 'Engine', 'Case', 'Status', 'Progress', 'Reason', 'Request', 'Updated', ''].map((t) => h('th', { text: t })))),
        h('tbody', null, list.map((j) => {
          const cancellable = j.cancellable === true || (j.cancellable === undefined && CAL_ACTIVE.has(j.status));
          return h('tr', null,
            h('td', { class: 'small mono', text: String(j.id || '').slice(0, 16) }), h('td', { class: 'small', text: calEngineLabel(j.engine) }),
            h('td', { class: 'small', text: j.source_case ? `${display(j.source_case.name)} r${display(j.source_case.revision)}` : '—' }),
            h('td', { text: display(j.status) }), h('td', { class: 'small', text: calProgressText(j.progress) }),
            h('td', { class: 'small', text: j.reason || j.error || '' }), h('td', { class: 'small mono', text: String(j.request_id || '').slice(0, 16) }),
            h('td', { class: 'small', text: fmtTime(j.updated_at || j.created_at) }),
            h('td', null,
              h('button', { type: 'button', class: 'btn btn-small', text: 'Details', onclick: () => calOpenJob(j.id) }),
              cancellable ? h('button', { type: 'button', class: 'btn btn-small btn-danger', text: 'Cancel…', onclick: () => calCancelJob(j.id) }) : null));
        })))));
    }
    const active = list.some((j) => CAL_ACTIVE.has(j.status));
    if (active && calPoll.count >= CAL_POLL_MAX) host.appendChild(h('p', { class: 'small muted', text: 'Automatic refresh paused after its bounded number of polls. Use Refresh jobs to continue.' }));
    else if (active) host.appendChild(h('p', { class: 'small muted', text: `Refreshing every ${CAL_POLL_MS / 1000} s while a job is active and this panel is open.` }));
    calSchedulePoll(active);
  }
  function calJobsRefreshed() {
    if (calJobsHost && calJobsHost.isConnected && calVisible()) calFillJobs(calJobsHost);
  }
  function calSchedulePoll(active) {
    if (!active || calPoll.timer || calPoll.count >= CAL_POLL_MAX) return;
    const s = calShared();
    calPoll.timer = setTimeout(() => {
      calPoll.timer = null;
      if (state.calShared !== s || !calVisible() || document.hidden || !calJobsHost || !calJobsHost.isConnected) return;
      calPoll.count++;
      calFetch('jobs', 'GET', '/api/calibration/jobs', { force: true, after: calJobsRefreshed });
    }, CAL_POLL_MS);
  }
  async function calOpenJob(id) {
    const s = calShared();
    const content = h('div', null, h('p', { class: 'small muted', text: 'Reading job status…' }));
    const load = async () => {
      try {
        const j = await api('GET', `/api/calibration/jobs/${enc(id)}`);
        if (state.calShared !== s) return;
        clear(content);
        content.appendChild(h('dl', { class: 'kv' },
          h('dt', { text: 'Job' }), h('dd', { class: 'mono', text: display(j.id) }),
          h('dt', { text: 'Engine' }), h('dd', { text: calEngineLabel(j.engine) }),
          h('dt', { text: 'Status' }), h('dd', { text: display(j.status) }),
          h('dt', { text: 'Progress' }), h('dd', { text: calProgressText(j.progress) }),
          h('dt', { text: 'Reason' }), h('dd', { text: j.reason || j.error || '—' }),
          h('dt', { text: 'Request' }), h('dd', { class: 'mono', text: display(j.request_id) }),
          h('dt', { text: 'Repeat attempt' }), h('dd', { text: j.repeat === true ? 'yes' : j.repeat === false ? 'no' : 'unknown' }),
          h('dt', { text: 'Result' }), h('dd', { class: 'mono', text: j.result_id ? String(j.result_id) : '—' })));
        if (j.request_id) {
          content.appendChild(h('button', { type: 'button', class: 'btn btn-small', text: 'Show original request', onclick: async (ev) => {
            ev.target.disabled = true;
            try { const r = await api('GET', `/api/calibration/requests/${enc(j.request_id)}`); content.appendChild(rawDetails('Original request', r)); }
            catch (e) { content.appendChild(h('p', { class: 'field-error', text: e.message })); }
          } }));
        }
        content.appendChild(rawDetails('All job fields', j));
      } catch (e) {
        clear(content); content.appendChild(h('p', { class: 'field-error', text: `${e.message}${e.code ? ` [${e.code}]` : ''}` }));
      }
    };
    load();
    await openModal({ title: `Calibration job ${id}`, body: content, wide: true, actions: [{ label: 'Refresh', run: async () => { await load(); return false; } }, { label: 'Close', primary: true }] });
  }
  async function calCancelJob(id) {
    if (!(await confirmDialog('Cancel calibration job?', `Ask the worker to cancel job ${id}? Only this job is affected; its evidence and request are kept. An incomplete campaign never becomes a usable result.`, 'Cancel job', { danger: true }))) return;
    const s = calShared();
    try {
      const r = await api('POST', `/api/calibration/jobs/${enc(id)}/cancel`, {});
      if (state.calShared !== s) return;
      notify('info', `Cancel requested for ${id}: status ${r && r.status ? r.status : 'unknown'}.`);
      calPoll.count = 0;
      calFetch('jobs', 'GET', '/api/calibration/jobs', { force: true, after: calJobsRefreshed });
    } catch (e) { reportError('Cancel refused', e); }
  }

  // ---------- Standalone COMSALT setup (worker-side; external program) ----------
  function calSetupSection() {
    const s = calShared();
    calFetch('config', 'GET', '/api/calibration/config');
    const sec = section('Standalone COMSALT setup',
      note('COMSALT and MATLAB stay external to MSL on the calibration worker. MSL stores only these two settings and the derived check results; it never installs, copies or exports program files.'));
    if (s.errors.config) { sec.appendChild(calRetry('config', 'Calibration setup')); return sec; }
    if (!s.config) { sec.appendChild(h('p', { class: 'small muted', text: 'Reading calibration setup…' })); return sec; }
    const cfg = s.config;
    let dr = state.calSetupDraft;
    const dirty = !!(dr && (dr.matlab_command !== (cfg.matlab_command || '') || dr.main_path !== (cfg.main_path || '')));
    if (!dr || (!dirty && dr.base !== cfg.revision)) dr = state.calSetupDraft = { base: cfg.revision, matlab_command: cfg.matlab_command || '', main_path: cfg.main_path || '' };
    const matlab = h('input', { class: 'input mono', type: 'text', autocomplete: 'off', spellcheck: 'false', 'data-key': 'cal:setup:matlab', value: dr.matlab_command, placeholder: 'auto-detect' });
    matlab.addEventListener('input', () => { dr.matlab_command = matlab.value; });
    const main = h('input', { class: 'input mono', type: 'text', autocomplete: 'off', spellcheck: 'false', 'data-key': 'cal:setup:main', value: dr.main_path });
    main.addEventListener('input', () => { dr.main_path = main.value; });
    const browse = (kind, input, key) => async () => {
      const picked = await calBrowseWorker(kind, input.value.trim() || null);
      if (picked) { dr[key] = picked; renderInspector(); }
    };
    sec.appendChild(h('p', { class: 'small', text: `Calibration worker: ${cfg.worker || 'unknown'} · setup revision ${cfg.revision} (${cfg.origin || ''})` }));
    sec.appendChild(labeled('MATLAB command', matlab, { help: 'Leave blank to use the executor’s auto-detection. Browse selects a file on the worker.' }));
    sec.appendChild(h('div', { class: 'row-actions' }, h('button', { type: 'button', class: 'btn btn-small', text: 'Browse MATLAB…', onclick: browse('matlab', matlab, 'matlab_command') })));
    sec.appendChild(labeled('COMSALT main script', main, { help: 'COMSALT_main.m or main.m inside the extracted distribution, outside the MSL checkout. The program folder and version identity are derived by the check.' }));
    sec.appendChild(h('div', { class: 'row-actions' }, h('button', { type: 'button', class: 'btn btn-small', text: 'Browse main.m…', onclick: browse('comsalt_main', main, 'main_path') })));
    const auto = cfg.automatic || {};
    const cands = [...(auto.matlab_candidates || []).map((x) => ['matlab_command', x]), ...(auto.main_candidates || []).map((x) => ['main_path', x])];
    if (cands.length) {
      sec.appendChild(h('div', { class: 'small' }, h('p', { text: 'Auto-detected on the worker:' }),
        h('ul', null, cands.map(([k, x]) => { const p = typeof x === 'string' ? x : (x && x.path) || ''; return h('li', null, h('span', { class: 'mono', text: `${p}${x && x.version ? ` (${x.version})` : ''} ` }),
          h('button', { type: 'button', class: 'btn btn-small btn-quiet', text: k === 'matlab_command' ? 'Use as MATLAB' : 'Use as main', disabled: !p, onclick: () => { dr[k] = p; renderInspector(); } })); }))));
    } else if (auto.reason) sec.appendChild(h('p', { class: 'small muted', text: `Auto-detection: ${auto.reason}` }));
    sec.appendChild(h('div', { class: 'row-actions' },
      h('button', { type: 'button', class: 'btn btn-small btn-primary', text: 'Save setup', disabled: !dirty, onclick: calSaveSetup }),
      h('button', { type: 'button', class: 'btn btn-small', text: s.checking ? 'Checking…' : 'Check again', disabled: s.checking, onclick: calCheckInstall }),
      h('button', { type: 'button', class: 'btn btn-small btn-quiet', text: 'Installation instructions', onclick: calShowInstructions }),
      dirty ? h('span', { class: 'small muted', text: 'Unsaved setup changes; the check uses the saved setup.' }) : null));
    if (s.check) sec.appendChild(calCheckView(s.check));
    else sec.appendChild(h('p', { class: 'small muted', text: 'Not checked in this session. Check again runs only the installation check (no calibration).' }));
    return sec;
  }
  function calCheckView(chk) {
    if (chk.error) return h('div', { class: 'banner banner-error', role: 'alert', text: `Check failed: ${chk.error.message}${chk.error.code ? ` [${chk.error.code}]` : ''}` });
    const r = chk.result || {};
    const ok = r.can_run === true || r.ready === true;
    const items = Array.isArray(r.checks) ? r.checks : [];
    const scalars = Object.entries(r).filter(([k, v]) => !['checks', 'matlab_candidates', 'main_candidates'].includes(k) && (v === null || typeof v !== 'object'));
    return h('div', { class: `banner ${ok ? 'banner-ok' : 'banner-warn'}`, role: 'status' },
      h('p', null, h('strong', { text: ok ? 'Ready for new standalone campaigns. ' : 'Not ready for new standalone campaigns. ' }), ok ? '' : (r.reason || 'The executor gave no reason.')),
      items.length ? h('ul', { class: 'small' }, items.map((it) => h('li', { text: `${it.ok === true ? '✓' : it.ok === false ? '✗' : '?'} ${display(it.name || it.id)}${it.detail || it.reason ? ` — ${it.detail || it.reason}` : ''}` }))) : null,
      h('dl', { class: 'kv' }, scalars.map(([k, v]) => [h('dt', { class: 'mono', text: k }), h('dd', { class: 'mono', text: display(v) })])),
      rawDetails('All check fields', r));
  }
  async function calSaveSetup() {
    const s = calShared(); const dr = state.calSetupDraft;
    if (!dr) return;
    try {
      const r = await api('PUT', '/api/calibration/config', { base_revision: dr.base, matlab_command: dr.matlab_command.trim() || null, main_path: dr.main_path.trim() });
      if (state.calShared !== s) return;
      s.config = r; s.check = null; s.engines = null; state.calSetupDraft = null;
      notify('success', `Calibration setup saved (revision ${r.revision}). Use Check again to verify it.`);
    } catch (e) {
      reportError('Calibration setup was not saved', e);
      if (e.status === 409 && state.calShared === s) notify('warn', 'Your setup entries are kept on this page. Reload the setup (Retry) and save again.');
    }
    rerenderCalibration();
  }
  async function calCheckInstall() {
    const s = calShared();
    s.checking = true; rerenderCalibration();
    try {
      const r = await api('POST', '/api/calibration/config/check', {});
      if (state.calShared === s) { s.check = { result: r }; s.engines = null; }
    } catch (e) { if (state.calShared === s) s.check = { error: e }; }
    finally { if (state.calShared === s) { s.checking = false; rerenderCalibration(); } }
  }
  async function calShowInstructions() {
    const content = h('div', null, h('p', { class: 'small muted', text: 'Reading the setup guide from the MSL worker…' }));
    api('GET', '/api/calibration/setup-instructions').then((r) => {
      clear(content);
      if (!r || !r.available) { content.appendChild(h('p', { class: 'field-error', text: (r && r.reason) || 'Setup guide unavailable.' })); return; }
      content.appendChild(h('p', { class: 'small muted mono', text: r.path }));
      content.appendChild(h('pre', { class: 'setup-guide', text: r.markdown }));
    }).catch((e) => { clear(content); content.appendChild(h('p', { class: 'field-error', text: e.message })); });
    await openModal({ title: 'Standalone COMSALT installation instructions', body: content, wide: true, actions: [{ label: 'Close', primary: true }] });
  }
  function calBrowseWorker(kind, start) {
    return openModal({
      title: kind === 'matlab' ? 'Choose MATLAB on the worker' : 'Choose COMSALT main.m on the worker', wide: true,
      body: (ctx) => {
        const listing = h('div');
        const pathIn = h('input', { class: 'input mono', type: 'text', autocomplete: 'off', spellcheck: 'false', value: start || '' });
        const go = async (path) => {
          ctx.error('');
          clear(listing); listing.appendChild(h('p', { class: 'small muted', text: 'Reading worker directory…' }));
          try {
            const r = await api('POST', '/api/calibration/browse', { path: path || null, kind });
            clear(listing);
            pathIn.value = r.path || '';
            listing.appendChild(h('p', { class: 'small muted', text: `Worker: ${r.worker || 'unknown'} · ${r.path || ''}` }));
            if (r.parent) listing.appendChild(h('button', { type: 'button', class: 'btn btn-small', text: '↑ Parent folder', onclick: () => go(r.parent) }));
            const entries = Array.isArray(r.entries) ? r.entries : [];
            if (!entries.length) listing.appendChild(h('p', { class: 'small muted', text: 'No entries.' }));
            entries.forEach((e) => listing.appendChild(h('div', { class: 'directory-item' },
              e.is_directory
                ? h('button', { type: 'button', class: 'btn btn-small btn-quiet', text: `📁 ${e.name}`, onclick: () => go(e.path) })
                : h('span', { class: `mono ${e.selectable ? '' : 'muted'}`, text: e.name }),
              e.selectable ? h('button', { type: 'button', class: 'btn btn-small btn-primary', text: 'Select', onclick: () => ctx.close(e.path) }) : null)));
          } catch (e) { clear(listing); ctx.error(`${e.message}${e.code ? ` [${e.code}]` : ''}`); }
        };
        setTimeout(() => go(start), 0);
        return h('div', null,
          note('Worker-side navigation only: names and types are listed, file contents are never read here.'),
          h('div', { class: 'row-actions' }, pathIn, h('button', { type: 'button', class: 'btn btn-small', text: 'Go', onclick: () => go(pathIn.value.trim()) })),
          listing);
      },
      actions: [{ label: 'Cancel' }],
    }).then((v) => (typeof v === 'string' ? v : null));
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
            bound ? h('span', { class: 'badge', text: 'recorded on case' }) : null,
            h('span', { class: 'small muted mono', text: p.id })),
          h('p', { class: 'small', text: `C = ${display(p.coefficient_c)} (dimensionless) · u*it = ${display(p.impact_threshold_m_s)} m/s · activation ${activationLabel(p)}${p.parent_calibration_id ? ` · parent calibration ${p.parent_calibration_id}` : ''}` }),
          h('div', { class: 'row-actions' },
            h('button', { type: 'button', class: 'btn btn-small btn-primary', text: bound ? 'Reattach with explicit policy (saves revision)' : 'Attach to case (saves revision)', onclick: () => applyParameterSet(p.id) }),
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
    // Native choices only; defaults to the verified native production default.
    // A prefilled set does not carry its policy over silently.
    const a = activationInfo();
    const policy = h('select', { class: 'input', disabled: !a.available });
    if (a.available) {
      if (!a.productionDefault) policy.appendChild(h('option', { value: '', text: 'Choose explicitly (native production default not verified)' }));
      a.policies.forEach((p) => policy.appendChild(h('option', { value: p, text: `${windLabel(ACTIVATION_LABELS, p)}${p === a.productionDefault ? ' — native production default' : ''}` })));
      policy.value = a.productionDefault || '';
    } else {
      policy.appendChild(h('option', { value: '', text: 'Unavailable — native activation-policy metadata missing' }));
    }
    const el = h('div', null,
      labeled('Name', name),
      h('div', { class: 'field-grid' },
        labeled('C — reduced transport coefficient', c, { unit: 'dimensionless', help: 'Entered text is sent exactly as typed to preserve precision.', explain: explainFor('model.yaml', ['reduced_detachment', 'coefficient_c'], null) }),
        labeled('u*it — impact threshold friction velocity', u, { unit: 'm/s', explain: explainFor('model.yaml', ['reduced_detachment', 'impact_threshold_m_s'], null) })),
      labeled('Activation policy', policy, { explain: explainFor('model.yaml', ['reduced_detachment', 'activation_policy'], null), help: prefill ? `Prefilled from a set with ${activationLabel(prefill)}; this new set uses the policy chosen here.` : 'Stored with the set and written explicitly when it is attached.' }),
      labeled('Parent calibration (optional provenance link)', parent, { help: 'Records where values came from. The new set does not inherit the parent’s acceptance, uncertainty or validity.' }),
      activationCallout());
    return {
      el,
      read() {
        const nv = name.value.trim(); const cv = c.value.trim(); const uv = u.value.trim();
        if (!nv) throw new Error('Enter a name.');
        const numRe = /^[-+]?(\d+\.?\d*|\.\d+)([eE][-+]?\d+)?$/;
        if (!numRe.test(cv)) throw new Error('C must be a decimal number.');
        if (!numRe.test(uv)) throw new Error('u*it must be a decimal number in m/s.');
        if (!a.available) throw new Error('Native activation-policy metadata is unavailable; a manual set cannot be created with an unverified policy.');
        if (!policy.value) throw new Error('Choose an activation policy.');
        const body = { name: nv, coefficient_c: cv, impact_threshold_m_s: uv, activation_policy: policy.value };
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
    if (!NATIVE_DOC_FILES.includes(state.activeDoc)) state.activeDoc = NATIVE_DOC_FILES[0];
    NATIVE_DOC_FILES.forEach((f) => {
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
    ta.readOnly = !state.yamlEdit;
    const editToggle = h('input', { type: 'checkbox', id: uid('yaml-edit'), checked: state.yamlEdit });
    editToggle.addEventListener('change', () => { state.yamlEdit = editToggle.checked; renderInspector(); });
    const toggleRow = h('div', { class: 'check' }, editToggle, h('label', { for: editToggle.id, text: 'Advanced: edit YAML directly' }),
      h('span', { class: 'small muted', text: state.yamlEdit ? ' Raw edits update the forms after parsing; unrecognised settings are kept.' : ' Read-only view, synchronized with the forms.' }));
    ta.addEventListener('input', () => {
      if (!state.yamlEdit) return;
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
    wrap.appendChild(section('YAML view',
      note('The native documents behind the forms. Read-only unless advanced editing is switched on. In edit mode Tab inserts spaces; press Esc then Tab to leave the editor.'),
      toggleRow,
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

  function waterCaseAdmissionView(check, { stale = false } = {}) {
    if (!check || check.status === 'inactive') return null;
    const blocked = check.status === 'blocked';
    const message = blocked ? 'The current SYRUP file-case loader cannot start this water case. Case inputs and MAPLE previews are checked separately.'
      : check.status === 'inputs_checked' ? 'Initial water case-loader checks passed. Full native admission and run qualification are still required.'
      : check.reason || 'Water case-loader checks await valid MAPLE inputs.';
    return h('section', { class: `water-case-admission subform${stale ? ' stale' : ''}` },
      h('h4', { text: `Water case setup${stale ? ' — outdated' : ''}` }),
      h('p', { class: blocked ? 'small field-error' : 'small muted', text: message }),
      blocked ? h('p', { class: 'small muted', text: 'The native header check reports its first refusal. Correct it and validate again to check later requirements; fixed-base eligibility is checked separately.' }) : null,
      blocked && check.reason ? h('p', { class: 'small field-error', text: check.reason }) : null,
      h('ul', { class: 'finding-list' }, (Array.isArray(check.findings) ? check.findings : []).map((f) => h('li', null, findingItem(f, { stale })))));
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
      else if (v.valid === true && v.file_case_admission && v.file_case_admission.status === 'blocked') { badge.className = 'badge badge-warn'; badge.textContent = 'Inputs valid · water setup blocked'; }
      else if (v.valid === true && v.file_case_admission && ['unavailable', 'pending_maple'].includes(v.file_case_admission.status)) { badge.className = 'badge badge-warn'; badge.textContent = 'Inputs valid · water checks pending'; }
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
    const waterCheck = waterCaseAdmissionView(v.file_case_admission, { stale: !current });
    if (waterCheck) body.appendChild(waterCheck);
    if (!current && !state.validating) body.appendChild(h('p', { class: 'small banner-warn', role: 'status', text: 'These findings were reported for an earlier version of the draft and may no longer apply. Validate again to check the current draft.' }));
    // Every blocker is listed (errors first, original order kept within a severity).
    const order = { error: 0, warning: 1, info: 2 };
    const sorted = findings.filter(Boolean).map((f, i) => [f, i]).sort((a, b) =>
      ((order[a[0].severity] ?? 2) - (order[b[0].severity] ?? 2)) || a[1] - b[1]).map(([f]) => f);
    const list = h('ul', { class: 'finding-list' });
    sorted.forEach((f) => list.appendChild(h('li', null, findingItem(f, { stale: !current }))));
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
      const waterBlocked = r && r.file_case_admission && r.file_case_admission.status === 'blocked';
      notify(r && r.valid === true && errs === 0 && !waterBlocked ? 'success' : 'warn',
        r && r.valid === true ? waterBlocked ? 'Case inputs are valid; water case setup is blocked. See the water findings. Draft not saved.' : 'Validation reported no blocking input errors (draft not saved).' : `Validation found problems (${errs} error(s)). Draft not saved.`);
    } catch (e) {
      if (gen === state.gen) reportError('Validation request failed', e);
    } finally {
      if (gen === state.gen) state.validating = false;
      renderValidation();
      if (state.activeTab !== 'files') renderInspector();
    }
  }

  // Dotted native field paths quoted inside a native message (for example
  // "geometry.nx must be > 0" or "wind_forcing.blocks.0.shear_velocity_m_s").
  // Only names whose first segment exists in the given document are used.
  function fieldFromMessage(file, message) {
    if (!file || typeof message !== 'string' || !state.parsed) return '';
    const doc = state.parsed[file];
    if (!doc || typeof doc !== 'object') return '';
    const re = /\b([A-Za-z_][A-Za-z0-9_]*(?:(?:\.[A-Za-z0-9_]+)|(?:\[\d+\]))+)\b/g;
    let m;
    while ((m = re.exec(message))) {
      const cand = m[1].replace(/\[(\d+)\]/g, '.$1');
      if (FILES.some((f) => cand === f || cand.startsWith(`${f}.`))) continue;
      const first = cand.split('.')[0];
      if (Object.prototype.hasOwnProperty.call(doc, first)) return cand;
    }
    return '';
  }
  function focusField(field, message) {
    const n = normalizeField(field);
    // A bare document name (e.g. "case.yaml") names no control; use a dotted
    // field quoted by the native message when one exists in that document.
    if (!n.path && n.file) n.path = fieldFromMessage(n.file, message);
    const tokens = n.path.split('.').filter((t) => t && !/^\d+$/.test(t));
    let file = n.file;
    // The wrapper coupling controls live in the Wind tab, not a raw editor.
    if (file === COUPLING_FILE) { selectTab(currentMode().wind ? 'wind' : 'case'); return; }
    if (!file) {
      const first = tokens[0] || '';
      if (['soil_layers', 'initial_theta'].includes(first)) file = 'water.yaml';
      else if (['species_catalog', 'population'].includes(first)) file = 'leaf.yaml';
      else if (first === 'regional_slope') file = SLOPE_FILE;
      else {
        file = NATIVE_DOC_FILES.find((f) => locateInText(state.draft.files[f] || '', tokens) !== null) || 'case.yaml';
      }
    }
    // Prefer the structured form control; the YAML editor is only a fallback.
    if (focusFormControl(file, n.path)) return;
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
    } else if (!tokens.length) {
      notify('info', `The native message names no specific field of ${file}; opened ${file} in the YAML tab. The native message and details above are the complete reason.`);
    } else {
      notify('info', `Could not locate “${n.path || field}” in ${file}; the key may be missing.`);
    }
  }
  // Tab owning a native field in the structured form; null when the path is
  // empty or not one the structured form shows (the caller then falls back
  // to the YAML editor and the native message, never a guessed tab).
  // case.yaml top-level keys not listed here are shown in Sediment ›
  // Advanced case settings only when they actually exist in the document.
  const CASE_TAB = {
    location: 'case', run_name: 'case',
    geometry: 'grid',
    seed: 'terrain', topography: 'terrain', import: 'terrain', fixed_base: 'terrain',
    vegetation: 'plants',
    grain_classes: 'sediment', grain_mixture: 'sediment', stratigraphy: 'sediment',
  };
  function tabForField(file, dotted) {
    const first = String(dotted || '').split('.')[0];
    if (file === COUPLING_FILE) return 'wind';
    // slope.yaml (regional_slope) is edited under Terrain › Aerodynamic reference & detrending.
    if (file === SLOPE_FILE) return 'terrain';
    if (!first) return null;
    if (file === 'water.yaml') return 'soil';
    if (file === 'leaf.yaml') return 'plants';
    if (file === 'wind.yaml' || file === 'model.yaml') return 'wind';
    if (file !== 'case.yaml') return null;
    if (Object.prototype.hasOwnProperty.call(CASE_TAB, first)) return CASE_TAB[first];
    const doc = state.parsed ? state.parsed['case.yaml'] : null;
    if (doc && typeof doc === 'object' && Object.prototype.hasOwnProperty.call(doc, first)) return 'sediment';
    return null;
  }
  function focusFormControl(file, dotted) {
    if (!structuredReady() || !file) return false;
    const tab = tabForField(file, dotted);
    if (!tab || !visibleTabs().some((t) => t.id === tab)) return false;
    selectTab(tab);
    const body = $('inspector-body');
    const segs = String(dotted || '').split('.').filter(Boolean);
    const els = Array.from(body.querySelectorAll('[data-key]'));
    for (let n = segs.length; n > 0; n--) {
      const want = `${file}|${segs.slice(0, n).join('.')}`;
      const el = els.find((x) => { const k = x.dataset.key || ''; const i = k.indexOf(':'); return k.slice(i + 1) === want; });
      if (el) {
        // Open any collapsed groups around the control, then focus it.
        for (let p = el.parentElement; p && p !== body; p = p.parentElement) if (p.tagName === 'DETAILS') p.open = true;
        el.scrollIntoView({ block: 'center' });
        if (!el.disabled) el.focus({ preventScroll: true });
        const holder = el.closest('.field') || el;
        holder.classList.add('flash-target');
        setTimeout(() => holder.classList.remove('flash-target'), 2000);
        return true;
      }
    }
    // No matching control: the tab is still the right place to look.
    notify('info', `Opened the ${(TABS.find((t) => t.id === tab) || {}).label || tab} tab for ${file} · ${dotted}. If the setting is not shown as a control, use the YAML tab.`);
    return true;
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
    // The seed shown must be the one for these exact submitted files: prefer
    // the seed the native resolver reports; otherwise read it from a parse of
    // exactly these files (never a parse that lags a raw YAML edit).
    let parsedSeed;
    try {
      if (state.parsedFiles !== files) {
        const pr = await api('POST', '/api/editor/parse', { files });
        const d = pr && pr.documents && pr.documents['case.yaml'];
        parsedSeed = d && typeof d === 'object' ? d.seed : undefined;
      } else parsedSeed = docValue('case.yaml', ['seed']);
    } catch (_) { parsedSeed = undefined; }
    const success = (p) => !!(p && p.available !== false && Array.isArray(p.elevation_m) && p.elevation_m.length);
    try {
      const r = await api('POST', `/api/cases/${enc(state.saved.id)}/preview`, { files, mode });
      if (gen !== state.gen) return;
      const result = r || { available: false, reason: 'Empty response' };
      if (success(result)) {
        // Keep exactly one prior successful preview for comparison (immutable copy of its labels).
        if (success(state.preview)) state.previewPrior = Object.freeze({ preview: state.preview, ref: state.previewRef, seed: state.previewSeed, seedSource: state.previewSeedSource, at: state.previewAt });
        state.preview = result;
        state.previewRef = { files, mode };
        const nativeSeed = Object.prototype.hasOwnProperty.call(result, 'seed');
        state.previewSeed = nativeSeed ? result.seed : parsedSeed;
        state.previewSeedSource = nativeSeed ? 'native resolver' : parsedSeed === undefined ? 'unknown' : 'submitted case.yaml';
        state.previewAt = new Date().toISOString();
        state.previewFailure = null; state.showPrior = false;
      } else {
        // The full failure (message, every finding, native status) is kept,
        // bound to the exact submitted files+mode. It never replaces or
        // relabels the last success, which stays visible as older evidence.
        state.previewFailure = previewFailureFrom(result, { files, mode });
        if (!success(state.preview)) { state.preview = null; state.previewRef = null; }
      }
      const shown = state.preview;
      const ny = Array.isArray(shown && shown.elevation_m) ? shown.elevation_m.length : 0;
      state.row = ny ? Math.min(Math.max(0, state.row || Math.floor(ny / 2)), ny - 1) : 0;
      if (!success(result)) notify('warn', `Preview failed: ${state.previewFailure.message}${success(state.preview) ? ' The last successful preview is still shown as older evidence.' : ''}`);
    } catch (e) {
      if (gen === state.gen) {
        // Error responses may still carry findings in their body.
        const body = e && typeof e === 'object' && e.data && typeof e.data === 'object' ? e.data : {};
        const errObj = body.error && typeof body.error === 'object' ? body.error : {};
        state.previewFailure = previewFailureFrom({
          reason: e.message || String(e), code: e.code,
          findings: Array.isArray(body.findings) ? body.findings : Array.isArray(errObj.findings) ? errObj.findings
            : errObj.details && Array.isArray(errObj.details.findings) ? errObj.details.findings : [],
          native: body.native || errObj.native || null,
          native_error: body.native_error || errObj.native_error || errObj.detail || null,
          ...(Object.prototype.hasOwnProperty.call(body, 'fixed_base_admission') ? { fixed_base_admission: body.fixed_base_admission }
            : Object.prototype.hasOwnProperty.call(errObj, 'fixed_base_admission') ? { fixed_base_admission: errObj.fixed_base_admission } : {}),
        }, { files, mode });
        if (!success(state.preview)) { state.preview = null; state.previewRef = null; }
        reportError('Preview request failed', e);
      }
    } finally {
      if (state.activeTab === 'terrain' && gen === state.gen) setTimeout(renderInspector, 0);
      if (gen === state.gen) state.previewing = false;
      $('btn-preview').disabled = state.previewing;
      if (gen === state.gen) renderPreview();
    }
  }

  function previewFailureFrom(result, ref) {
    const r = result && typeof result === 'object' ? result : {};
    const findings = (Array.isArray(r.findings) ? r.findings : []).filter(Boolean);
    const nativeErr = typeof r.native_error === 'string' ? r.native_error
      : r.native_error && typeof r.native_error === 'object' ? (r.native_error.message || JSON.stringify(r.native_error)) : null;
    return Object.freeze({
      message: String(r.reason || r.message || r.error || 'no reason given by the worker'),
      code: r.code || null,
      nativeError: nativeErr,
      findings,
      native: r.native && typeof r.native === 'object' ? r.native : null,
      fileCaseAdmission: r.file_case_admission || null,
      // Native fixed-base admission metadata (record or null) when the worker supplied it.
      ...(Object.prototype.hasOwnProperty.call(r, 'fixed_base_admission') ? { fixedBaseAdmission: r.fixed_base_admission } : {}),
      ref, at: new Date().toISOString(),
    });
  }
  function updatePreviewStale() {
    const el = $('preview-stale');
    // Keep the preview pane's failure box in step with edits (outdated label).
    renderPreviewFailureBox();
    if (state.showPrior && state.previewPrior) { el.hidden = false; el.textContent = 'Prior preview (comparison)'; return; }
    if (state.previewFailure) {
      el.hidden = false;
      el.textContent = failureCurrent() ? (state.preview ? 'Older preview — latest attempt failed' : 'Preview failed')
        : 'Outdated — draft changed since the failed attempt';
      return;
    }
    el.textContent = 'Draft changed';
    el.hidden = !(state.preview && !previewCurrent());
  }
  // Blocking failure box above the preview findings list: native error
  // prominent, every finding listed with guidance and routes to controls.
  function renderPreviewFailureBox() {
    const host = $('preview-failure');
    if (!host) return;
    const f = state.saved && state.draft ? state.previewFailure : null;
    // Re-render only when the failure or its freshness changes, so an alert
    // is not re-announced after every unrelated edit.
    const key = f ? `${f.at}|${failureCurrent()}|${!!state.preview}` : '';
    if (host.dataset.key === key && (f ? host.firstChild : !host.firstChild)) return;
    host.dataset.key = key;
    clear(host);
    host.hidden = !f;
    if (!f) return;
    host.appendChild(previewFailureView(f));
  }
  function previewFailureView(f) {
    const current = failureCurrent();
    // Only findings whose blocking_for names terrain_preview block the
    // terrain preview; other errors (soil, plants, wind, run settings) are
    // counted separately and never presented as terrain blockers.
    const blockList = (x) => (x && Array.isArray(x.blocking_for) ? x.blocking_for.filter((s) => typeof s === 'string') : null);
    const anyBlockInfo = f.findings.some((x) => blockList(x) !== null);
    const terrainBlockers = f.findings.filter((x) => { const b = blockList(x); return b !== null && b.includes('terrain_preview'); });
    const otherErrors = f.findings.filter((x) => x && x.severity === 'error' && !terrainBlockers.includes(x));
    const countText = anyBlockInfo
      ? `${terrainBlockers.length} finding(s) block the terrain preview; ${otherErrors.length} other error(s) concern other checks (for example soil, plants or wind) and do not by themselves block terrain; ${f.findings.length} in total:`
      : `${f.findings.filter((x) => x && x.severity === 'error').length} error finding(s), ${f.findings.length} in total (the worker did not state which of them block the terrain preview):`;
    const box =h('div', { class: `banner ${current ? 'banner-error' : 'banner-warn'} preview-failure`, role: current ? 'alert' : 'status' },
      h('p', null, h('strong', { text: current ? 'Preview failed for the current draft. ' : 'Outdated: this failure was reported for an earlier version of the draft. ' }),
        `Attempted ${fmtTime(f.at)} (${modeLabel(f.ref ? f.ref.mode : '')}).`),
      h('p', { class: 'native-error' }, h('span', { class: 'small muted', text: 'Native message: ' }), h('span', { class: 'mono', text: f.message })),
      f.nativeError && f.nativeError !== f.message ? h('p', { class: 'native-error' }, h('span', { class: 'small muted', text: 'Native detail: ' }), h('span', { class: 'mono', text: f.nativeError })) : null,
      nativeStatus(f.native),
      waterCaseAdmissionView(f.fileCaseAdmission, { stale: !current }),
      f.findings.length
        ? h('div', null, h('p', { class: 'small', text: countText }),
          h('ul', { class: 'finding-list' }, f.findings.map((x) => h('li', null, findingItem(x, { stale: !current })))))
        : h('p', { class: 'small', text: 'The worker reported no field-level findings for this failure; the native message above is the complete reason. Validate the draft for a full list of problems.' }),
      current && state.preview ? h('p', { class: 'small', text: 'The map shows the last successful preview as older evidence; it is not a result for the current draft.' }) : null,
      !current ? h('p', { class: 'small', text: 'Preview again to check the current draft.' }) : null);
    return box;
  }
  // One finding (validation or preview). Preserves the native message and
  // detail; optional explanation, suggestions, related_fields and
  // blocking_for are shown when present. Field routes open the form control.
  function findingItem(f, { stale = false } = {}) {
    if (typeof f === 'string') f = { message: f };
    const sev = ['error', 'warning', 'info'].includes(f.severity) ? f.severity : 'info';
    const strArr = (a) => (Array.isArray(a) ? a.filter((s) => typeof s === 'string' && s.trim()) : []);
    const related = strArr(f.related_fields);
    // A LEAF population-domain mismatch always concerns both the MAPLE grid
    // and the plant recipe, even from a worker that names only leaf.yaml.
    const domainMismatch = isDomainMismatch(f);
    const fields = [...new Set([f.field ? String(f.field) : null, ...related,
      ...(domainMismatch ? ['leaf.yaml.population.domain', 'case.yaml.geometry'] : [])].filter(Boolean))];
    const suggestions = strArr(f.suggestions);
    const blocking = strArr(f.blocking_for);
    const detail = f.detail === undefined || f.detail === null ? null : typeof f.detail === 'string' ? f.detail : JSON.stringify(f.detail);
    return h('div', { class: `finding ${sev}${stale ? ' stale' : ''}` },
      h('span', { class: 'sev', text: stale ? `${sev} · outdated` : sev }),
      h('div', { class: 'finding-body' },
        h('span', { class: 'finding-msg', text: f.message || (detail ? '' : JSON.stringify(f)) }),
        detail ? h('span', { class: 'finding-detail mono', text: detail }) : null,
        typeof f.explanation === 'string' && f.explanation.trim() ? h('span', { class: 'finding-explain', text: f.explanation }) : null,
        suggestions.length ? h('ul', { class: 'finding-suggest' }, suggestions.map((s) => h('li', { text: s }))) : null,
        blocking.length ? h('span', { class: 'small muted', text: `Blocks: ${blocking.map((b) => b === 'water_case_setup' ? 'water case setup' : b).join(', ')}` }) : null,
        domainMismatch && !suggestions.some((s) => /Match plant layout to grid/.test(s))
          ? h('span', { class: 'finding-explain', text: 'Use “Match plant layout to grid” (Grid or Plants tab) to copy the MAPLE grid into the plant generation recipe; plants already placed are not moved and need regeneration.' }) : null,
        fields.length ? h('div', { class: 'finding-routes' }, fields.map((fld) => h('button', {
          type: 'button', class: 'btn btn-small btn-quiet mono', text: `Go to ${fld}`, title: 'Open the related control',
          onclick: () => focusField(fld, f.message) }))) : null));
  }
  function isDomainMismatch(f) {
    if (!f || typeof f !== 'object') return false;
    const msg = typeof f.message === 'string' ? f.message : '';
    const fields = [f.field, ...(Array.isArray(f.related_fields) ? f.related_fields : [])].filter((x) => typeof x === 'string');
    return /population domain/i.test(msg) || fields.some((x) => { const n = normalizeField(x); return n.file === 'leaf.yaml' && /^population\.domain\b/.test(n.path); });
  }
  function shownPreview() {
    return state.showPrior && state.previewPrior ? state.previewPrior.preview : state.preview;
  }
  function previewStats(p) {
    if (!p || !Array.isArray(p.elevation_m)) return null;
    let min = Infinity; let max = -Infinity; let sum = 0; let n = 0;
    for (const row of p.elevation_m) for (const v of (row || [])) if (typeof v === 'number' && isFinite(v)) { min = Math.min(min, v); max = Math.max(max, v); sum += v; n++; }
    return n ? { min, max, mean: sum / n, n } : null;
  }
  function previewComparePanel() {
    const cur = state.preview && state.preview.available !== false ? state.preview : null;
    const prior = state.previewPrior;
    if (!cur && !state.previewFailure) return null;
    const rows = [];
    const line = (label, p, seed, at, status) => {
      const s = previewStats(p);
      rows.push(h('tr', null, h('td', { text: label }), h('td', { text: status }), h('td', { class: 'num', text: seed === undefined ? 'unknown' : display(seed) }),
        h('td', { class: 'num', text: s ? fmtNum(s.min) : '—' }), h('td', { class: 'num', text: s ? fmtNum(s.max) : '—' }), h('td', { class: 'num', text: s ? fmtNum(s.mean) : '—' }), h('td', { text: fmtTime(at) })));
    };
    if (cur) line(state.previewFailure ? 'Last success (older evidence)' : 'Latest success', cur, state.previewSeed, state.previewAt, previewCurrent() ? 'matches draft' : 'draft changed since');
    if (prior) line('Prior success', prior.preview, prior.seed, prior.at, prior.ref && prior.ref.files === state.draft.files && prior.ref.mode === state.draft.mode ? 'matches draft' : 'different inputs');
    // The preview pane's failure box is the live region; this inspector copy is static.
    const failureCopy = state.previewFailure ? previewFailureView(state.previewFailure) : null;
    if (failureCopy) failureCopy.removeAttribute('role');
    return h('div', null,
      failureCopy,
      rows.length ? h('div', { class: 'table-scroll' }, h('table', { class: 'data' },
        h('thead', null, h('tr', null, ['Preview', 'Status', 'Seed', 'Min elev. (m)', 'Max elev. (m)', 'Mean (m)', 'Generated'].map((t) => h('th', { text: t })))),
        h('tbody', null, rows))) : null,
      prior ? h('div', { class: 'row-actions' },
        h('button', { type: 'button', class: 'btn btn-small', text: state.showPrior ? 'Show latest preview' : 'Show prior preview on map', onclick: () => { state.showPrior = !state.showPrior; renderPreview(); renderInspector(); } })) : null,
      cur ? h('details', { class: 'raw small' }, h('summary', { text: 'Native and input provenance' }),
        h('pre', { text: JSON.stringify({ input_identity: cur.input_identity, source_identity: cur.source_identity, native_environment: cur.native_environment }, null, 2) })) : null);
  }

  function previewGrid() {
    const p = shownPreview();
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
    const p = shownPreview();
    return currentMode().plants !== 'none' && p && Array.isArray(p.plants) ? p.plants.filter((q) => q && typeof q.x_m === 'number' && typeof q.y_m === 'number') : [];
  }

  function renderPreview() {
    if (!state.saved) return;
    const p = shownPreview();
    const g = previewGrid();
    const mapEmpty = $('map-empty'); const xsEmpty = $('xs-empty');
    const findings = $('preview-findings'); clear(findings);
    const waterCheck = waterCaseAdmissionView(p && p.file_case_admission, { stale: !previewCurrent() });
    if (waterCheck) findings.appendChild(h('li', null, waterCheck));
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
      else if (!p && state.previewFailure) mapEmpty.textContent = `${failureCurrent() ? 'Preview failed' : 'Earlier preview attempt failed (outdated)'}: ${state.previewFailure.message}. See the findings below.`;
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
    const stale = !previewCurrent();
    arr.forEach((f) => {
      if (!f) return;
      list.appendChild(h('li', null, findingItem(f, { stale })));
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
    const displayPreview = shownPreview();
    const baseRow = Array.isArray(displayPreview.fixed_base_m) ? displayPreview.fixed_base_m[r] || [] : [];
    const basePoints = pts.filter((p) => typeof baseRow[p[2]] === 'number' && isFinite(baseRow[p[2]])).map((p) => [p[0], baseRow[p[2]]]);
    const edges = (Array.isArray(displayPreview.soil_edges_m) ? displayPreview.soil_edges_m : []).filter((e) => typeof e === 'number' && isFinite(e) && e > 0);
    const maxEdge = edges.length ? Math.max(...edges) : 0;
    const plants = plantsShown().filter((q) => Math.abs(q.y_m - yRow) <= Math.abs(g.sy) / 2);
    let zmin = Math.min(...pts.map((p) => p[1])) - maxEdge;
    if (basePoints.length) zmin = Math.min(zmin, ...basePoints.map((p) => p[1]));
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
    if (basePoints.length) {
      ctx.fillStyle = '#a5a7aa'; ctx.beginPath(); ctx.moveTo(X(basePoints[0][0]), mt + ph);
      for (const p of basePoints) ctx.lineTo(X(p[0]), Z(p[1]));
      ctx.lineTo(X(basePoints[basePoints.length - 1][0]), mt + ph); ctx.closePath(); ctx.fill();
      ctx.strokeStyle = '#535962'; ctx.lineWidth = 2;
      ctx.beginPath(); basePoints.forEach((p, i) => ctx[i ? 'lineTo' : 'moveTo'](X(p[0]), Z(p[1]))); ctx.stroke();
    }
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
      (basePoints.length ? ' Grey region: native fixed nonerodible base; sand is above it. No impermeable water boundary is inferred.' : '') +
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
    const p = shownPreview();
    return { x, y, r, c, z: (g.E[r] || [])[c], base: p.fixed_base_m?.[r]?.[c], thickness: p.sediment_thickness_m?.[r]?.[c] };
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
    } catch (e) {
      reportError('Could not open case', e);
      // A damaged latest version must not hide intact earlier versions.
      if (e && (e.code === 'asset_missing' || e.code === 'revision_changed')) {
        const summary = ((state.boot && state.boot.cases) || []).find((x) => x.id === id);
        openVersions(0, { caseId: id, name: summary ? summary.name : id });
      }
    }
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
        h('p', { class: 'small muted', text: 'The new case starts with every supported setting filled in; review and edit any value before saving or running.' })),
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
      // Only a worker-supplied notice is shown (new cases normally carry none).
      state.templateNotice = typeof c.template_notice === 'string' && c.template_notice.trim() ? c.template_notice.trim() : false;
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
    const gen = state.gen;
    if (state.saved) setSavePhase('saving');
    let ok = false;
    try { ok = await saveDraftOnce(); return ok; } finally {
      savePending = false;
      // A failed attempt keeps its 'failed' status until the next save or case switch.
      if (state.saveUi.phase === 'saving' || gen !== state.gen) setSavePhase('idle');
    }
  }

  async function saveDraftOnce() {
    if (!state.saved || !(await flushStructuredEdits())) return false;
    if (!isDirty()) return true;
    const gen = state.gen;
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
      if (state.previewFailure && state.previewFailure.ref && state.previewFailure.ref.files === filesRef && state.previewFailure.ref.mode === modeRef) {
        state.previewFailure = Object.assign({}, state.previewFailure, { ref: { files: state.draft.files, mode: state.draft.mode } });
      }
      state.templateNotice = false;
      renderAll();
      notify('success', `Saved “${c.name}” as revision ${c.revision} on ${machineName()}.`);
      return true;
    } catch (e) {
      if (gen === state.gen) state.saveUi = { phase: 'failed', message: e && e.status === 409 ? 'conflict' : (e && e.code) || '' };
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

  async function exportCase() {
    if (!state.saved) return;
    if (hasLocalEdits()) notify('warn', 'Export contains the saved revision only; unsaved draft edits are not included.');
    try {
      const res = await fetch(`/api/cases/${enc(state.saved.id)}/export`, { cache: 'no-store', headers: { 'X-MSL-Library': state.boot.library.scope } });
      if (!res.ok) throw new Error(`Export refused (HTTP ${res.status}); reload if the library changed.`);
      const url = URL.createObjectURL(await res.blob());
      const a = h('a', { href: url, download: `${state.saved.name}.zip` });
      document.body.appendChild(a); a.click(); a.remove();
      setTimeout(() => URL.revokeObjectURL(url), 10000);
    } catch (e) { reportError('Export failed', e); }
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
    if (soilPresetBlocks() || !(await ensureSaved('Attaching a parameter set'))) return;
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
    if (soilPresetBlocks() || !(await ensureSaved('Calibration preview'))) return;
    const caseId = state.saved.id; const revision = state.saved.revision;
    try {
      const r = await api('POST', `/api/cases/${enc(caseId)}/calibration/preview`, { calibration_id: calId });
      if (!state.saved || state.saved.id !== caseId || state.saved.revision !== revision) return;
      state.calPreview = { caseId, revision, calibrationId: calId, result: r || {} };
      renderInspector();
    } catch (e) { reportError('Calibration preview failed', e); }
  }

  async function applyCalibration(calId, previewHash) {
    if (soilPresetBlocks()) return;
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
    let libSelected = state.selectedCalibration || '';
    const render = () => {
      clear(content);
      const cals = calibrations(); const sets = parameterSets();
      content.appendChild(h('h3', { text: `Calibration records (${cals.length})` }));
      content.appendChild(h('p', { class: 'small muted', text: 'Each registered record is listed separately; records sharing a native label or family are not merged. Imported reports are retained as recorded and are never applied or refitted automatically. Native status distinguishes reports the native application path supports from historical evidence.' }));
      if (cals.length) {
        content.appendChild(h('p', { class: 'small muted', text: 'Engine, grains, turbulence, u*it/C, usability, source versions and dates are derived from each original report’s recorded metadata. Missing historical values are shown as unknown, never inferred from a file name.' }));
        content.appendChild(calSummaryTable(cals, { selected: libSelected, onSelect: (c) => { libSelected = c.id; render(); } }));
        const picked = cals.find((c) => c.id === libSelected);
        if (picked) content.appendChild(h('div', { class: 'list-card' }, h('header', null, h('span', { class: 'title', text: display(picked.name) })), calSummaryDetails(picked), calRecordDetails(picked)));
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
      content.appendChild(h('p', { class: 'small muted', text: 'User-prescribed u*it, C and activation policy. They carry no measured acceptance or uncertainty.' }));
      if (sets.length) {
        content.appendChild(h('div', { class: 'table-scroll' }, h('table', { class: 'data' },
          h('thead', null, h('tr', null, ['Name', 'C (–)', 'u*it (m/s)', 'Activation', 'Parent calibration', 'ID', ''].map((t) => h('th', { text: t })))),
          h('tbody', null, sets.map((p) => h('tr', null,
            h('td', { text: display(p.name) }), h('td', { class: 'num', text: display(p.coefficient_c) }),
            h('td', { class: 'num', text: display(p.impact_threshold_m_s) }),
            h('td', { text: activationLabel(p) }),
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
      // The worker refuses a case without these native documents (files_checked).
      const missingDocs = ['case.yaml', 'model.yaml', 'wind.yaml'].filter((d) => !selection.docs.has(d));
      if ((selection.docs.size || selection.assets.length) && missingDocs.length) {
        summary.appendChild(h('p', { class: 'small field-error', text: `Missing required native document(s) at the folder top level: ${missingDocs.join(', ')}. The worker will refuse this import; MSL does not create or fill missing documents.` }));
      }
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
      labeled('Case folder (from this computer)', dir, { help: 'Choose the case folder itself (for example cases/xxx). Uploaded: case.yaml, model.yaml, wind.yaml, water.yaml, leaf.yaml, optional slope.yaml and optional MASY coupling.yaml at the top level, and every file under source/ with its relative path and exact bytes. processed/, outputs/, diagnostics/ and masks/ are excluded.' }),
      labeled('Native documents (optional, from this computer)', docs, { help: 'Choose individual YAML documents; these replace same-named documents from the folder.' }),
      summary,
      h('p', { class: 'small muted', text: 'A source file referenced by the YAML but not present under source/ is reported as missing when you validate or preview; it is never filled in.' }),
      h('p', { class: 'small muted', text: budgets.length ? `Worker byte budgets: ${budgets.map(([k, v]) => `${k} = ${fmtLimit(k, v)}`).join('; ')}.` : 'Upload size limits are enforced by the worker (see Service limits).' })));
    const roots = state.boot && Array.isArray(state.boot.import_roots) ? state.boot.import_roots : [];
    serverBox.appendChild(h('div', null,
      labeled(`Case folder path on ${machineName()} (worker)`, path, { help: 'Read on the worker machine; nothing is uploaded from this computer. Copied: the top-level native YAML documents and the source/ files they reference (plus a CSV’s companion .metadata.json). The import records the original folder path.' }),
      roots.length
        ? h('div', { class: 'small' }, h('p', { class: 'muted', text: 'Allowed worker import roots (configured with --import-root):' }), h('ul', null, roots.map((r) => h('li', { class: 'mono', text: r }))))
        : h('p', { class: 'small field-error', text: 'This worker has no import roots configured, so worker paths are refused. Upload the folder from this computer, or restart the worker with --import-root <directory>.' })));

    const c = await openModal({
      title: 'Import existing case folder',
      wide: true,
      body: h('div', null,
        h('div', { class: 'callout' },
          h('p', null, h('strong', { text: 'Creates a new case in the library. ' }),
            `Native inputs are copied into the case library on ${machineName()} (YAML documents in a saved revision; source files as hash-addressed assets). The original folder is read only and is not changed or moved. The import does not replace or merge into the case you have open.`),
          h('p', { text: 'Supported: native case folders with case.yaml, model.yaml and wind.yaml at the top level (water.yaml, leaf.yaml and slope.yaml optional, plus the optional MASY coupling.yaml controls, which must match masy.coupling_controls.v1 exactly) and inputs under source/. Not every historical case layout is compatible, and no format migration is performed. The worker reports missing required documents, invalid or duplicate-key YAML, YAML aliases, unsafe or out-of-folder paths, missing referenced source files and over-budget sizes; it does not claim success for those.' }),
          h('p', { class: 'small', text: 'Imported inputs are editable case settings. Import does not load simulation state, resume a checkpoint or start a run. Validate the imported case before relying on it.' })),
        labeled('Case name', name),
        labeled('Model mode', mode),
        h('div', { class: 'choice-row', role: 'radiogroup', 'aria-label': 'Import source' },
          h('label', { for: rUpload.id }, rUpload, 'Upload a folder from this computer'),
          h('label', { for: rServer.id }, rServer, `Folder on the worker (${machineName()})`)),
        uploadBox, serverBox),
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
          h('li', { text: 'Edits are drafts in this page until you Save. Save is in the case toolbar and in the bar at the top of the inspector; both show whether there are unsaved changes, a save in progress or a confirmed saved revision. Each save creates a new revision and never starts a simulation; if the case changed on the worker meanwhile, the save is refused and your draft is kept.' }),
          h('li', { text: 'Every setting has an “i” button (or hover/keyboard focus) that explains what it means physically. An empty field shows its effective value in grey; nothing is written unless you enter a value. Missing required inputs are labelled “required”.' }),
          h('li', { text: 'Grain diameters are shown and entered in µm; the case file keeps them in metres.' }),
          h('li', { text: 'Import existing case folder copies a native case folder (from this computer or an allowed worker path) into the library as a new case; the original folder is not changed.' }),
          h('li', { text: 'Validate checks the current draft through the worker without saving. Click a finding with a field to jump to it in the native editor.' }),
          h('li', { text: 'Switching mode keeps all authored native documents and re-validates; documents unused by a mode are preserved.' }),
          h('li', { text: 'Preview requests a bounded native preview; no transport is simulated.' })),
        h('h3', { text: 'Reduced wind parameters' }),
        activationCallout(),
        h('h3', { text: 'MASY wind soil-water boundary policy' }),
        h('p', { text: 'coupling.yaml (masy.coupling_controls.v1) is MASY input metadata edited with its Wind-tab controls. Absent means preserve. remove_net_erosion is limited to bare MAPLE–SYRUP on the separately qualified resident Dense CUDA shallow wind-water-wind profile; it never changes water.yaml or launches a run.' }),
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
  // Worker-side libraries and component selection
  // ------------------------------------------------------------------
  async function chooseLibrary() {
    if (!state.boot) return;
    if (state.scheduleDirty) { reportError('Library change', new Error('Save or discard the retained Scheduler draft before switching libraries.')); return; }
    const path = h('input', { class: 'input', value: state.boot.library.path, 'aria-label': 'Library directory on worker' });
    const create = h('input', { type: 'checkbox' });
    const copy = h('input', { type: 'checkbox', disabled: !state.saved });
    const dirs = h('div'); let browsing = 0;
    async function browse(where, page = 0) {
      const serial = ++browsing;
      try {
        const r = await api('POST', '/api/libraries/browse', { path: where, page });
        if (serial !== browsing || !dirs.isConnected) return;
        clear(dirs);
        dirs.appendChild(note(r.path));
        if (r.parent) dirs.appendChild(h('button', { class: 'btn btn-small', text: 'Parent directory', onclick: () => { path.value = r.parent; browse(r.parent); } }));
        r.items.forEach((d) => dirs.appendChild(h('button', { type: 'button', class: 'btn btn-small directory-item', text: d.name + (d.library ? ' · MSL library' : '/'), onclick: () => { path.value = d.path; browse(d.path); } })));
        if (page) dirs.appendChild(h('button', { class: 'btn btn-small', text: 'Previous folders', onclick: () => browse(where, page - 1) }));
        if (r.has_more) dirs.appendChild(h('button', { class: 'btn btn-small', text: 'More folders', onclick: () => browse(where, page + 1) }));
      } catch (e) { if (serial === browsing) { clear(dirs); dirs.appendChild(note(e.message)); } }
    }
    const result = await openModal({ title: 'Choose a library directory', wide: true,
      body: h('div', null, note(`Directories belong to ${machineName()}, the execution worker. A remote laptop folder is not a worker directory. Cases and schedules are versioned in library.sqlite3 with source assets; opening another library preserves the original.`),
        note(`Allowed roots: ${state.boot.library.roots.join(', ')}. Additional roots can be configured with --library-root.`),
        h('div', { class: 'row-actions' }, state.boot.library.roots.map((r) => h('button', { class: 'btn btn-small', text: r, onclick: () => { path.value = r; browse(r); } }))),
        labeled('Directory on worker', path), h('button', { class: 'btn btn-small', text: 'Browse this directory', onclick: () => browse(path.value) }), dirs,
        h('label', null, create, ' Create if this directory is new or empty'),
        h('label', null, copy, ' Copy the current saved case, source assets and provenance into the chosen library')),
      actions: [{ label: 'Cancel' }, { label: 'Open library', primary: true, run: async () => {
        if (copy.checked) { if (!(await ensureSaved('Copying a case'))) return false; }
        else if (!(await guardDiscard())) return false;
        return api('POST', '/api/libraries/open', { path: path.value, create: create.checked,
          ...(copy.checked ? { copy_case_id: state.saved.id, base_revision: state.saved.revision } : {}) });
      } }],
    });
    if (!result || typeof result !== 'object') return;
    state.scheduleEpoch++; state.scheduleSession = null; state.scheduleDirty = false;
    state.gen++; state.saved = null; state.draft = null; state.meta = null; state.preview = null; state.previewPrior = null;
    state.validation = null; state.parsed = null; state.pendingScalars.clear(); state.pendingJson.clear();
    applyBootstrap(result.bootstrap); renderAll(); loadMetadata();
    if (result.case) { loadCase(result.case); requestPreview(); }
    notify('success', `Library opened: ${result.bootstrap.library.path}. Original library preserved.`);
  }

  async function importComponents() {
    if (!state.saved || !(await ensureSaved('Importing case components'))) return;
    const target = state.saved;
    const choices = state.boot.cases || [];
    const donor = h('select', { class: 'input', 'aria-label': 'Source case' }, choices.map((c) => h('option', { value: c.id, text: `${c.name} · ${modeLabel(c.mode)}` })));
    const revision = h('input', { class: 'input', type: 'number', min: 1, step: 1, 'aria-label': 'Source revision' });
    const checks = Object.fromEntries(['landscape', 'soil', 'plants', 'wind_blocks', 'schedule'].map((k) => [k, h('input', { type: 'checkbox', 'aria-label': `Import ${k}` })]));
    const seed = h('select', { class: 'input', 'aria-label': 'Landscape seed policy' },
      h('option', { value: '', text: 'Choose if seeds differ…' }), h('option', { value: 'target', text: 'Keep target seed; regenerate the imported recipe' }), h('option', { value: 'donor', text: 'Use source global seed (also affects other stochastic inputs)' }));
    const windStrategy = choiceControl(['replace', 'append', 'insert'], 'Wind block strategy');
    const windAt = h('input', { class: 'input', type: 'number', min: 0, step: 1, value: 0, 'aria-label': 'Wind block insertion index' });
    const scheduleStrategy = choiceControl(['replace', 'append', 'insert'], 'Schedule event strategy');
    const scheduleAt = h('input', { class: 'input', type: 'number', min: 0, step: 1, value: 0, 'aria-label': 'Schedule event insertion index' });
    windAt.disabled = true; scheduleAt.disabled = true;
    windStrategy.addEventListener('change', () => { windAt.disabled = windStrategy.value !== 'insert'; });
    scheduleStrategy.addEventListener('change', () => { scheduleAt.disabled = scheduleStrategy.value !== 'insert'; });
    const blocks = h('div'); const selected = new Set(); let source = null; let serial = 0; let plan = null; let signature = null;
    const result = h('div');
    function showBlocks(page = 0) {
      clear(blocks); if (!source) return;
      const list = source.blocks; const start = page * 40;
      blocks.appendChild(note(`Source has ${list.length} wind blocks. Select the blocks to import; insertion indices are zero-based.`));
      blocks.appendChild(h('button', { class: 'btn btn-small', text: 'Select all blocks', onclick: () => { list.forEach((_, i) => selected.add(i)); showBlocks(page); } }));
      blocks.appendChild(h('button', { class: 'btn btn-small', text: 'Clear selection', onclick: () => { selected.clear(); showBlocks(page); } }));
      list.slice(start, start + 40).forEach((v, j) => { const i = start + j; const cb = h('input', { type: 'checkbox', checked: selected.has(i), onchange: () => cb.checked ? selected.add(i) : selected.delete(i) }); blocks.appendChild(h('label', { class: 'directory-item' }, cb, `Block ${i + 1}: ${JSON.stringify(v)}`)); });
      if (page) blocks.appendChild(h('button', { class: 'btn btn-small', text: 'Previous blocks', onclick: () => showBlocks(page - 1) }));
      if (start + 40 < list.length) blocks.appendChild(h('button', { class: 'btn btn-small', text: 'More blocks', onclick: () => showBlocks(page + 1) }));
    }
    async function readSource() {
      const ticket = ++serial; source = null; plan = null; clear(result); clear(blocks);
      try {
        const c = await api('GET', `/api/cases/${enc(donor.value)}/revisions/${enc(revision.value)}`);
        const parsed = await api('POST', '/api/editor/parse', { files: c.case.files });
        if (ticket !== serial) return;
        source = { blocks: (parsed.documents['wind.yaml'] || {}).wind_forcing?.blocks || [], case: c.case };
        selected.clear(); source.blocks.forEach((_, i) => selected.add(i)); showBlocks();
      } catch (e) { result.textContent = e.message; }
    }
    function pickDonor() { revision.value = (choices.find((c) => c.id === donor.value) || {}).revision || 1; readSource(); }
    donor.addEventListener('change', pickDonor); revision.addEventListener('change', readSource);
    const getData = () => ({ base_revision: target.revision, donor_case_id: donor.value, donor_revision: Number(revision.value),
      components: Object.keys(checks).filter((k) => checks[k].checked), seed_policy: seed.value || undefined,
      wind_indices: [...selected].sort((a, b) => a - b), wind_strategy: windStrategy.value,
      ...(windStrategy.value === 'insert' ? { wind_insert_index: Number(windAt.value) } : {}),
      schedule_strategy: scheduleStrategy.value, ...(scheduleStrategy.value === 'insert' ? { schedule_insert_index: Number(scheduleAt.value) } : {}) });
    const saved = await openModal({ title: 'Import components from a saved case', wide: true,
      body: () => { setTimeout(pickDonor, 0); return h('div', null,
        note('Selected components replace or extend the current saved case. Unselected inputs and original cases remain saved. Preview the exact selection before applying.'),
        labeled('Source case', donor), labeled('Exact source revision (see Versions in the source case)', revision),
        Object.entries(checks).map(([k, cb]) => h('label', { class: 'directory-item' }, cb, { landscape: 'Landscape, sediment, grid & hard bed', soil: 'Soil & water document', plants: 'Plant inputs & biological catalog', wind_blocks: 'Selected wind blocks', schedule: 'Attached sequential schedule' }[k])),
        labeled('Landscape seed policy', seed), labeled('Wind blocks: replace / append / insert', windStrategy), labeled('Wind insertion index', windAt), blocks,
        labeled('Schedule events: replace / append / insert', scheduleStrategy), labeled('Schedule insertion index', scheduleAt),
        note('For an arbitrary subset of sequential schedule events, use Scheduler → Import events. This case-component action imports the entire attached donor schedule.'), result); },
      actions: [{ label: 'Cancel' }, { label: 'Preview selection', run: async () => {
        const data = getData(); plan = await api('POST', `/api/cases/${enc(target.id)}/components/preview`, data); signature = JSON.stringify(data);
        result.textContent = `Preview: ${plan.components.join(', ')}; changed ${plan.changed_documents.join(', ') || 'case metadata'}; ${plan.assets_added} new source assets. Native draft valid: ${plan.validation.valid}. ${plan.validation.findings.map((f) => f.message).join(' ')}`;
        return false;
      } }, { label: 'Apply and save revision', primary: true, run: async () => {
        if (!plan || signature !== JSON.stringify(getData())) throw new Error('Preview the current selection before applying.');
        return api('POST', `/api/cases/${enc(target.id)}/components/apply`, { preview_id: plan.preview_id });
      } }],
    });
    if (saved && typeof saved === 'object') { loadCase(saved); requestPreview(); notify('success', `Imported components; saved revision ${saved.revision}.`); }
  }

  function choiceControl(values, label) {
    return h('select', { class: 'input', 'aria-label': label }, values.map((v) => h('option', { value: v, text: v })));
  }

  // A starter-soil request in flight bases a draft change on the current
  // files; case-changing actions wait for it instead of racing it.
  function soilPresetBlocks() {
    if (!state.soilPresetBusy) return false;
    notify('warn', 'A starter soil profile is being prepared for this draft. Wait for it to finish first.');
    return true;
  }
  async function designPlants() {
    if (!state.saved || soilPresetBlocks() || !(await ensureSaved('Designing plants'))) return;
    const target = state.saved; const route = `/api/cases/${enc(target.id)}/plants/`;
    const catalogSelect = choiceControl(['', ...target.assets.filter((a) => a.name.toLowerCase().endsWith('.json') && !a.name.endsWith('.metadata.json')).map((a) => a.name)], 'Species catalog source');
    catalogSelect.options[0].textContent = 'Use the existing leaf.yaml or vegetation.leaf catalog';
    const recipe = h('div'); const results = h('div'); let cat = null; let last = null; let prior = null; let lastSignature = null; let catalogUsed = null;
    let busy = false; let failure = null;
    recipe.addEventListener('input', () => drawResults());
    recipe.addEventListener('change', () => drawResults());
    let seed, overlap, speciesRows = [], limits = {}, options = {}, baseConfig = {}, edgeOn = null, edgeDist = null;
    const signature = (cfg) => JSON.stringify({ config: cfg, catalog_hash: cat?.catalog_hash, catalog_asset: catalogUsed });
    function setBusy(value) { busy = value; recipe.inert = value; catalogSelect.disabled = value; loadButton.disabled = value; }
    const number = (v, label, integer = false) => {
      const r = parseStrictNumber(String(v).trim(), integer);
      if (r.error) throw new Error(`${label}: ${r.error}`);
      return r.value;
    };
    function percentNumber(text, label) {
      number(text, label);
      return Number(shiftDecimal(text.trim(), -2));
    }
    const numeric = (label, value) => h('input', { class: 'input', type: 'text', inputmode: 'decimal', value: value === undefined ? '' : value, 'aria-label': label });
    function config() {
      if (!cat || catalogUsed !== catalogSelect.value) throw new Error('Load the selected catalog before generating.');
      const cfg = { ...baseConfig, domain: cat.domain, seed: number(seed.value, 'Seed', true), overlap: overlap.value, species: {}, limits: {} };
      for (const row of speciesRows) if (row.enabled.checked) cfg.species[row.id] = { ...row.original,
        target_cover: percentNumber(row.cover.value, `${row.id} cover`),
        diameter_mean_m: number(row.mean.value, `${row.id} diameter mean`), diameter_std_m: number(row.std.value, `${row.id} diameter deviation`) };
      for (const [k, v] of Object.entries(limits)) cfg.limits[k] = number(v.value, k, true);
      for (const [k, v] of Object.entries(options)) cfg[k] = number(v.value, k, ['cover_subsamples', 'max_iterations'].includes(k));
      // Edge buffer: sent only as the explicit recipe key; native LEAF owns placement.
      delete cfg.edge_buffer;
      if (edgeOn) {
        if (edgeOn.checked) {
          const d = number(edgeDist.value, 'Edge buffer distance');
          if (d < 0) throw new Error('Edge buffer distance must be zero or positive (m).');
          if (cat.edge_buffer_supported !== true) throw new Error('This worker’s native LEAF has no edge-buffer support. Turn Edge buffer off to keep existing full-domain placement.');
          cfg.edge_buffer = { enabled: true, distance_m: d };
        } else if (cat.edge_buffer_supported === true) {
          cfg.edge_buffer = { enabled: false, distance_m: edgeDist.value.trim() ? number(edgeDist.value, 'Edge buffer distance') : 0 };
        }
      }
      return cfg;
    }
    function drawResults(failed) {
      clear(results);
      if (failed) failure = failed;
      if (failure) results.appendChild(h('p', { class: 'banner banner-error', text: `Last generation failed: ${failure}. The last successful layout is retained.` }));
      if (!last) return;
      let current = false; try { current = signature(config()) === lastSignature; } catch (_) { /* incomplete draft */ }
      results.appendChild(note(current ? 'Current successful layout; not yet saved to the case.' : 'Recipe changed: this is the previous success. Generate again before using the changed recipe.'));
      for (const [label, value] of [['Latest success', last], ['Previous success', prior]]) {
        if (!value) continue;
        const canvas = h('canvas', { width: 600, height: 360, class: 'population-canvas', role: 'img', 'aria-label': `${label}: native plant positions over initial world elevation` });
        results.appendChild(h('h3', { text: `${label}: ${value.report.n_plants} plants · seed ${value.report.seed}` }));
        results.appendChild(note(value.report.species.map((s) => `${s.species}: ${(100 * s.measured_union_cover).toPrecision(4)}% union cover; target ${(100 * s.target_cover).toPrecision(4)}%`).join('; ')));
        results.appendChild(canvas); drawPopulation(canvas, value.preview);
      }
      results.appendChild(note(last.anchors));
    }
    async function loadCatalog() {
      if (busy) return false;
      loadError.hidden = true;
      setBusy(true);
      try {
      const selected = catalogSelect.value;
      const response = await api('POST', route + 'catalog', { base_revision: target.revision, ...(selected ? { catalog_asset: selected } : {}) });
      if (catalogSelect.value !== selected) throw new Error('Catalog selection changed; load it again.');
      cat = response; catalogUsed = selected; clear(recipe); speciesRows = []; limits = {}; options = {};
      baseConfig = JSON.parse(JSON.stringify(cat.config || {}));
      seed = numeric('Population seed', baseConfig.seed === undefined ? docValue('case.yaml', ['seed']) : baseConfig.seed);
      overlap = choiceControl(cat.overlap_modes, 'Canopy overlap'); overlap.value = baseConfig.overlap || cat.defaults.overlap;
      recipe.appendChild(note(`Catalog ${cat.catalog_hash}; ${cat.species.join(', ')}. New generation uses the current MAPLE grid and boundaries. Cover is LEAF’s per-species union area over the full domain, within its visible tolerance.`));
      const gx = (...p) => explainFor('leaf-generation', p, null);
      recipe.appendChild(labeled('Population seed (same seed reproduces the layout)', seed, { explain: gx('seed') }));
      recipe.appendChild(labeled('Canopy overlap', overlap, { explain: gx('overlap') }));
      for (const id of cat.species) {
        const original = baseConfig.species?.[id] || {};
        const row = { id, original, enabled: h('input', { type: 'checkbox', checked: !!baseConfig.species?.[id], 'aria-label': `Generate ${id}` }),
          cover: numeric(`${id} target cover percent`, original.target_cover === undefined ? undefined : shiftDecimal(String(original.target_cover), 2)),
          mean: numeric(`${id} canopy diameter mean m`, original.diameter_mean_m), std: numeric(`${id} canopy diameter standard deviation m`, original.diameter_std_m) };
        speciesRows.push(row);
        const include = h('label', null, row.enabled, ` Include ${id}`);
        const includeText = gx('species', id, 'enabled');
        const includeHelp = includeText ? helpTip(includeText, `Include ${id}`) : null;
        const includeWrap = h('div', null, h('div', { class: 'field-label-row' }, include, includeHelp ? includeHelp.button : null), includeHelp ? includeHelp.pop : null);
        if (includeHelp) includeHelp.bind(includeWrap, row.enabled);
        recipe.appendChild(section(id, includeWrap, labeled('Target cover', row.cover, { unit: '%', explain: gx('species', id, 'target_cover') }),
          labeled('Canopy diameter mean', row.mean, { unit: 'm', explain: gx('species', id, 'diameter_mean_m') }),
          labeled('Canopy diameter standard deviation (0 = constant)', row.std, { unit: 'm', explain: gx('species', id, 'diameter_std_m') }),
          note(`Initial-age rule: ${JSON.stringify(original.initial_age_days || cat.age_default)}. Existing explicit rules are preserved; without a rule, ages are drawn uniformly between 0 and the species life expectancy.`)));
      }
      const budgets = section('Generation limits and measurement settings', note('Worker limits are engineering budgets. They are visible and configurable at worker startup; changing these fields does not change already saved layouts.'));
      for (const [k, value] of Object.entries(cat.limits)) {
        limits[k] = numeric(k, baseConfig.limits?.[k] ?? (k === 'max_plants' ? Math.min(value, cat.gui_max_plants) : value));
        budgets.appendChild(labeled(k, limits[k], { help: k === 'max_plants' ? `Worker maximum ${cat.gui_max_plants}` : undefined,
          explain: gx('limits', k) || `Generation budget “${k}” checked by native LEAF before allocation; LEAF documents no further meaning for it.` }));
      }
      for (const k of ['cover_tolerance', 'cover_subsamples', 'max_iterations']) {
        options[k] = numeric(k, baseConfig[k] ?? cat.defaults[k]); budgets.appendChild(labeled(k, options[k], { explain: gx(k) }));
      }
      recipe.appendChild(budgets);
      const ebSupported = cat.edge_buffer_supported === true;
      const eb = baseConfig.edge_buffer && typeof baseConfig.edge_buffer === 'object' ? baseConfig.edge_buffer : null;
      const ebOnSaved = !!(eb && eb.enabled === true);
      edgeOn = h('input', { type: 'checkbox', checked: ebOnSaved, disabled: !ebSupported && !ebOnSaved, 'aria-label': 'Edge buffer enabled' });
      edgeDist = numeric('Edge buffer distance m', eb && eb.distance_m !== undefined && eb.distance_m !== null ? eb.distance_m : '');
      const syncEdge = () => { edgeDist.disabled = !edgeOn.checked || !ebSupported; };
      edgeOn.addEventListener('change', syncEdge); syncEdge();
      const edgeText = gx('edge_buffer', 'enabled');
      const edgeTip = edgeText ? helpTip(edgeText, 'Edge buffer') : null;
      const edgeWrap = h('div', null, h('div', { class: 'field-label-row' }, h('label', null, edgeOn, ' Keep whole crowns inside a buffer from the domain edges'), edgeTip ? edgeTip.button : null), edgeTip ? edgeTip.pop : null);
      if (edgeTip) edgeTip.bind(edgeWrap, edgeOn);
      recipe.appendChild(section('Edge buffer',
        edgeWrap,
        labeled('Buffer distance', edgeDist, { unit: 'm', explain: gx('edge_buffer', 'distance_m'), help: 'Each plant’s entire crown lies at least this far inside every non-periodic boundary. 0 = the whole crown inside the boundary. Periodic axes keep their wrapping. Cover is still measured over the full domain.' }),
        note(ebSupported
          ? 'Off keeps the existing native full-domain placement. Placement is performed by native LEAF; MSL adds no placement law.'
          : 'Native LEAF on this worker does not provide edge-buffer placement. Off (existing full-domain placement) is the only available choice; MSL never places plants itself.'),
        !ebSupported && ebOnSaved ? h('p', { class: 'banner banner-error', text: 'The saved recipe enables an edge buffer that this worker cannot honour. Generation is refused until you turn it off or native support is available.' }) : null));
      drawResults(); return false;
      } finally { setBusy(false); }
    }
    async function generate(random = false) {
      if (busy) return false;
      if (random && seed) { const a = new Uint32Array(1); crypto.getRandomValues(a); seed.value = a[0] & 0x7fffffff; }
      const cfg = config(); const sig = signature(cfg); setBusy(true);
      try {
        const value = await api('POST', route + 'generate', { base_revision: target.revision, config: cfg, ...(catalogUsed ? { catalog_asset: catalogUsed } : {}) });
        prior = last; last = value; lastSignature = sig; failure = null; drawResults();
      } catch (e) { drawResults(e.message); throw e; }
      finally { setBusy(false); }
      return false;
    }
    const replace = h('input', { type: 'checkbox', 'aria-label': 'Replace current vegetation with generated plants' });
    const loadError = h('p', { class: 'banner banner-error', role: 'alert', hidden: true });
    const loadButton = h('button', { class: 'btn btn-small', text: 'Load selected catalog', onclick: () => loadCatalog().catch((e) => { loadError.textContent = e.message; loadError.hidden = false; }) });
    const saved = await openModal({ title: 'Design a native plant population', wide: true,
      body: h('div', null, note('Saved case sources stay unchanged until Use plants and save. Upload a native species JSON catalog in Provenance & assets if no catalog is configured.'),
        labeled('Species catalog source', catalogSelect, { explain: explainFor('leaf-generation', ['catalog'], null) }), loadButton, loadError,
        recipe, results, h('label', null, replace, ' Replace current vegetation with this chosen native layout; the original remains in earlier revisions.')),
      actions: [{ label: 'Close' }, { label: 'Generate / regenerate', run: () => generate(false) }, { label: 'New seed and generate', run: () => generate(true) },
        { label: 'Use plants and save', primary: true, run: async () => {
          if (busy || !last || lastSignature !== signature(config())) throw new Error('Generate the current recipe and catalog before using its layout.');
          if (!replace.checked) throw new Error('Choose explicitly to replace the current vegetation.');
          return api('POST', route + 'apply', { generation_id: last.generation_id, replace_existing: true });
        } }],
    });
    if (saved && typeof saved === 'object') { loadCase(saved); requestPreview(); notify('success', `Selected generated plants; saved revision ${saved.revision}.`); }
  }

  function drawPopulation(canvas, preview) {
    const ctx = canvas.getContext('2d'); const W = canvas.width, H = canvas.height;
    const grid = preview.elevation_m; const flat = grid.flat(); const lo = Math.min(...flat), hi = Math.max(...flat);
    const ny = grid.length, nx = grid[0].length;
    grid.forEach((row, y) => row.forEach((v, x) => { const rgb = rampColor((v - lo) / (hi - lo || 1)); ctx.fillStyle = `rgb(${rgb.join(',')})`; ctx.fillRect(x * W / nx, H - (y + 1) * H / ny, W / nx + 1, H / ny + 1); }));
    const sx = W / (preview.nx * preview.dx_m), sy = H / (preview.ny * preview.dy_m);
    ctx.strokeStyle = '#112f26'; ctx.fillStyle = '#34744788';
    for (const p of preview.plants) { ctx.beginPath(); ctx.ellipse(p.x_m * sx, H - p.y_m * sy, Math.max(1, p.radius_m * sx), Math.max(1, p.radius_m * sy), 0, 0, 2 * Math.PI); ctx.fill(); ctx.stroke(); }
  }

  async function openScheduler() {
    if (!state.boot || state.scheduleOpen) return;
    state.scheduleOpen = true;
    const epoch = ++state.scheduleEpoch;
    try {
    const s = state.scheduleSession || { saved: null, draft: { schema: 'masy.dense_schedule.v1', events: [] }, name: '', head: null, raw: new Map(), page: 0 };
    state.scheduleSession = s;
    const clone = (v) => JSON.parse(JSON.stringify(v));
    const selector = choiceControl([], 'Saved schedule');
    const title = h('input', { class: 'input', value: s.name, 'aria-label': 'Schedule name' });
    const status = h('p', { role: 'status', 'aria-live': 'polite' }); const events = h('div'); const findings = h('div'); const history = h('div');
    const jsonView = h('pre', { class: 'code' });
    const caseNote = note('');
    function bindingText() { return state.saved ? `Current case: ${state.saved.name}. Attached: ${state.saved.schedule_binding ? `${state.saved.schedule_binding.name} · revision ${state.saved.schedule_binding.schedule_revision}` : 'none'}. Attachment stores an exact saved schedule version; it does not replace wind.yaml or qualify execution.` : 'Open a case to attach a saved schedule.'; }
    caseNote.textContent = bindingText();
    const errorNote = h('p', { class: 'banner banner-error', role: 'alert', hidden: true });
    function problem(label, error) { errorNote.textContent = `${label}: ${error.message}${error.code ? ` [${error.code}]` : ''}`; errorNote.hidden = false; }
    let saving = false; let moving = false;
    async function exclusive(read) {
      if (saving || moving) throw new Error('Wait for the current schedule operation.');
      moving = true;
      const body = document.querySelector('dialog[data-workspace="scheduler"] .modal-body');
      if (body) body.inert = true;
      try { return await read(); }
      finally { if (body) body.inert = false; moving = false; update(); }
    }
    function dirty() { return !s.saved ? !!s.name || s.draft.events.length > 0 : s.name !== s.saved.name || JSON.stringify(s.draft) !== JSON.stringify(s.saved.document) || s.raw.size > 0; }
    function update() {
      if (epoch !== state.scheduleEpoch) return;
      state.scheduleDirty = dirty();
      status.textContent = saving ? 'Saving schedule…' : dirty() ? `Unsaved schedule changes${s.raw.size ? ' · finish invalid number entries before saving' : ''}` : s.saved ? `Saved revision ${s.saved.revision} · ${s.saved.validation.valid ? 'valid sequential schedule' : 'incomplete draft'}` : 'New schedule; enter a name and events';
      jsonView.textContent = JSON.stringify(s.draft, null, 2);
    }
    title.addEventListener('input', () => { s.name = title.value; update(); });
    async function list() {
      const r = await api('GET', '/api/schedules'); if (epoch !== state.scheduleEpoch) return; state.boot.schedules = r.schedules;
      clear(selector); selector.appendChild(h('option', { value: '', text: 'Choose a saved schedule…' }));
      r.schedules.forEach((v) => selector.appendChild(h('option', { value: v.id, text: `${v.name || '(damaged record)'} · r${v.revision || '?'} · ${v.event_count ?? '?'} events`, disabled: v.integrity !== 'ok' })));
      if (s.saved) selector.value = s.saved.schedule_id;
    }
    function load(value, head = value.revision) {
      if (epoch !== state.scheduleEpoch) return;
      s.saved = value; s.draft = clone(value.document); s.name = value.name; s.head = head; s.page = 0; s.raw.clear(); title.value = s.name;
      selector.value = value.schedule_id; renderEvents(); showValidation(value.validation); update();
    }
    function showValidation(v) {
      clear(findings); findings.appendChild(note(v.valid ? `Validated by DenseSchedule. Hash ${v.schedule_sha256}.` : `Draft incomplete: ${(v.findings || []).map((f) => f.message).join(' ')}`));
      if (v.mode_findings?.length) findings.appendChild(note(v.mode_findings.map((f) => f.message).join(' ')));
    }
    function requireFinished() { if (s.raw.size) throw new Error('Finish the highlighted number entries before moving, importing or saving.'); }
    function change(mutator) {
      try { if (saving || moving) throw new Error('Wait for the current schedule operation.'); requireFinished(); mutator(); renderEvents(); update(); clear(findings); }
      catch (e) { problem('Schedule edit refused', e); }
    }
    function inputNumber(owner, field, label, key, helpPath) {
      const input = h('input', { class: 'input input-small', type: 'text', inputmode: 'decimal', 'aria-label': label, value: s.raw.has(key) ? s.raw.get(key) : owner[field] ?? '' });
      if (s.raw.has(key)) input.classList.add('invalid');
      input.addEventListener('input', () => {
        const text = input.value.trim(); const r = text === '' ? { value: null } : parseStrictNumber(text, false);
        if (!r.error && text !== '' && (Object.is(r.value, -0) || (/^[+-]?\d+$/.test(text) && BigInt(text) !== BigInt(r.value))))
          r.error = 'Enter a number that round-trips exactly; negative zero and inexact integers are refused.';
        if (r.error) { s.raw.set(key, input.value); input.classList.add('invalid'); input.title = r.error; }
        else { s.raw.delete(key); input.classList.remove('invalid'); input.title = ''; owner[field] = r.value; }
        update(); clear(findings);
      });
      return labeled(label, input, { explain: helpPath ? explainFor('schedule', helpPath, null) : null });
    }
    function renderEvents() {
      clear(events); const count = s.draft.events.length; s.page = Math.max(0, Math.min(s.page, Math.floor(Math.max(0, count - 1) / 20)));
      events.appendChild(note(`${count} ordered events. Wind and water never overlap. A recession guard is a failure limit, not an event duration; settlement and physical recession determine realized time. No growth/daily periods or absolute calendar forcing are encoded by this schema.`));
      const navigation = h('div', { class: 'row-actions' });
      if (s.page) navigation.appendChild(h('button', { class: 'btn btn-small', text: 'Previous events', onclick: () => { s.page--; renderEvents(); } }));
      if ((s.page + 1) * 20 < count) navigation.appendChild(h('button', { class: 'btn btn-small', text: 'More events', onclick: () => { s.page++; renderEvents(); } }));
      events.appendChild(navigation);
      s.draft.events.slice(s.page * 20, (s.page + 1) * 20).forEach((event, j) => {
        const i = s.page * 20 + j;
        const card = section(`Event ${i + 1}: ${event.kind}`,
          h('div', { class: 'row-actions' },
            h('button', { class: 'btn btn-small', text: 'Move up', disabled: i === 0, onclick: () => change(() => { [s.draft.events[i - 1], s.draft.events[i]] = [s.draft.events[i], s.draft.events[i - 1]]; }) }),
            h('button', { class: 'btn btn-small', text: 'Move down', disabled: i === count - 1, onclick: () => change(() => { [s.draft.events[i + 1], s.draft.events[i]] = [s.draft.events[i], s.draft.events[i + 1]]; }) }),
            h('button', { class: 'btn btn-small', text: 'Delete event', onclick: () => change(() => s.draft.events.splice(i, 1)) })));
        if (event.kind === 'wind') for (const [field, label] of [['duration_s', 'Wind duration (s)'], ['shear_velocity_m_s', 'Friction velocity u* (m/s)'], ['direction_deg_cw_from_north', 'Direction clockwise from north (degrees)']]) card.appendChild(inputNumber(event, field, `Event ${i + 1}: ${label}`, `${i}.${field}`, ['wind', field]));
        else {
          card.appendChild(inputNumber(event, 'recession_guard_s', `Event ${i + 1}: Recession guard after rainfall (s)`, `${i}.guard`, ['rain', 'recession_guard_s']));
          const intervals = event.intervals || (event.intervals = []);
          const intervalPage = eventPage.get(event) || 0; const start = intervalPage * 20;
          intervals.slice(start, start + 20).forEach((row, n) => {
            const k = start + n;
            card.appendChild(h('div', { class: 'list-card' }, h('strong', { text: `Rain interval ${k + 1}` }),
              inputNumber(row, 'duration_s', `Event ${i + 1} interval ${k + 1}: Duration (s)`, `${i}.${k}.duration`, ['rain', 'intervals', 0, 'duration_s']),
              inputNumber(row, 'intensity_mm_h', `Event ${i + 1} interval ${k + 1}: Rainfall intensity (mm/h)`, `${i}.${k}.intensity`, ['rain', 'intervals', 0, 'intensity_mm_h']),
              h('button', { class: 'btn btn-small', text: 'Delete interval', onclick: () => change(() => { intervals.splice(k, 1); eventPage.set(event, Math.max(0, Math.min(intervalPage, Math.floor(Math.max(0, intervals.length - 1) / 20)))); }) })));
          });
          if (intervalPage) card.appendChild(h('button', { class: 'btn btn-small', text: 'Previous rain intervals', onclick: () => { eventPage.set(event, intervalPage - 1); renderEvents(); } }));
          if (start + 20 < intervals.length) card.appendChild(h('button', { class: 'btn btn-small', text: 'More rain intervals', onclick: () => { eventPage.set(event, intervalPage + 1); renderEvents(); } }));
          card.appendChild(h('button', { class: 'btn btn-small', text: 'Add rain interval', onclick: () => change(() => { intervals.push({ duration_s: null, intensity_mm_h: null }); eventPage.set(event, Math.floor((intervals.length - 1) / 20)); }) }));
        }
        events.appendChild(card);
      });
    }
    const eventPage = new WeakMap();
    async function save() {
      if (saving || moving) return false; requireFinished();
      const sent = clone(s.draft), name = s.name; saving = true; update();
      const body = document.querySelector('dialog[data-workspace="scheduler"] .modal-body');
      if (body) body.inert = true;
      try {
        const result = s.saved ? await api('PUT', `/api/schedules/${enc(s.saved.schedule_id)}`, { base_revision: s.head, loaded_revision: s.saved.revision, name, schedule: sent })
          : await api('POST', '/api/schedules', { name, schedule: sent });
        if (epoch !== state.scheduleEpoch) return false;
        if (JSON.stringify(s.draft) === JSON.stringify(sent) && s.name === name && !s.raw.size) load(result);
        else { s.saved = result; s.head = result.revision; }
        clear(history); await list(); notify('success', `Saved schedule revision ${result.revision}.`);
      } finally { if (body) body.inert = false; saving = false; update(); }
      return false;
    }
    state.scheduleSave = async () => { try { return await save(); } catch (e) { problem('Save schedule', e); return false; } };
    const jsonFile = h('input', { type: 'file', accept: '.json,application/json', 'aria-label': 'Import sequential schedule JSON' });
    jsonFile.addEventListener('change', async () => {
      try {
        await exclusive(async () => {
        if (saving || dirty()) throw new Error('Finish saving or discard the current schedule draft before importing another.');
        const file = jsonFile.files[0]; if (!file) return;
        if (file.size > state.boot.limits.max_document_bytes) throw new Error('Schedule JSON exceeds the configured document allowance.');
        const before = s.draft, beforeName = s.name, beforeSaved = s.saved;
        const parsed = await api('POST', '/api/schedules/parse', { text: await file.text() });
        if (epoch !== state.scheduleEpoch || saving || s.draft !== before || s.name !== beforeName || s.saved !== beforeSaved || s.raw.size)
          throw new Error('The schedule changed while JSON was read. Your newer draft was kept; import again.');
        s.saved = null; s.head = null; s.draft = parsed.document; s.name = file.name.replace(/\.json$/i, ''); title.value = s.name; s.page = 0; s.raw.clear(); renderEvents(); update(); showValidation(parsed.validation);
        });
      } catch (e) { problem('Schedule import refused', e); }
    });
    const newButton = h('button', { class: 'btn btn-small', text: 'New schedule', onclick: () => {
      if (saving || dirty()) { problem('New schedule', new Error('Finish saving or discard this schedule draft first.')); return; }
      s.saved = null; s.head = null; s.name = ''; s.draft = { schema: 'masy.dense_schedule.v1', events: [] }; s.raw.clear(); title.value = ''; renderEvents(); update(); clear(findings); clear(history);
    } });
    await list(); renderEvents(); update(); if (s.saved) showValidation(s.saved.validation);
    await openModal({ title: 'Scheduler — sequential schedule authoring', wide: true,
      body: (ctx) => { ctx.dialog.dataset.workspace = 'scheduler'; return h('div', null, note('Design, save and reuse ordered wind/rain schedules. No run is submitted here. Growing-plant daily/interevent scheduling and execution qualification remain later work.'),
        labeled('Saved schedules in the chosen worker library', selector),
        h('div', { class: 'row-actions' }, newButton, h('button', { class: 'btn btn-small', text: 'Open selected schedule', onclick: async () => { try { await exclusive(async () => { if (dirty()) throw new Error('Save or discard this schedule draft first.'); load(await api('GET', `/api/schedules/${enc(selector.value)}`)); clear(history); }); } catch (e) { problem('Open schedule', e); } } }),
          h('button', { class: 'btn btn-small', text: 'Discard unsaved schedule changes', onclick: () => { if (saving || moving) return; if (s.saved) load(s.saved, s.head); else { s.name = ''; s.draft.events = []; s.raw.clear(); title.value = ''; renderEvents(); update(); } } })),
        labeled('Schedule name', title, { explain: explainFor('schedule', ['name'], null) }), status, errorNote,
        h('div', { class: 'row-actions' }, ['wind', 'rain'].map((kind) => h('button', { class: 'btn btn-small', text: `Add ${kind} event`, onclick: () => change(() => {
          if (s.draft.events.length >= state.boot.limits.max_schedule_events) throw new Error('Configured event limit reached.');
          s.draft.events.push(kind === 'wind' ? { kind, duration_s: null, shear_velocity_m_s: null, direction_deg_cw_from_north: null } : { kind, intervals: [], recession_guard_s: null }); s.page = Math.floor((s.draft.events.length - 1) / 20);
        }) }))), events, findings,
        h('button', { class: 'btn btn-small', text: 'Saved schedule versions…', onclick: async () => {
          try {
            if (!s.saved) throw new Error('Save a schedule first.');
            const id = s.saved.schedule_id;
            async function page(n) {
              const r = await api('GET', `/api/schedules/${enc(id)}/revisions/page/${n}`); clear(history);
              history.appendChild(note(`Current head r${r.head_revision}. Loading an older version preserves all saved versions; a later save appends a new head.`));
              r.items.forEach((v) => history.appendChild(h('button', { class: 'btn btn-small directory-item', text: `Load revision ${v.revision} · ${v.name || ''} · ${v.integrity}`, disabled: v.integrity !== 'ok', onclick: async () => {
                try { await exclusive(async () => { if (dirty()) throw new Error('Save or discard this schedule draft first.'); load(await api('GET', `/api/schedules/${enc(id)}/revisions/${v.revision}`), r.head_revision); }); } catch (e) { problem('Load schedule version', e); }
              } })));
              if (n) history.appendChild(h('button', { class: 'btn btn-small', text: 'Newer versions', onclick: () => page(n - 1).catch((e) => problem('Versions', e)) }));
              if ((n + 1) * r.page_size < r.total) history.appendChild(h('button', { class: 'btn btn-small', text: 'Older versions', onclick: () => page(n + 1).catch((e) => problem('Versions', e)) }));
            }
            await page(0);
          } catch (e) { problem('Schedule versions', e); }
        } }), history,
        h('button', { class: 'btn btn-small', text: 'Import events from another schedule…', onclick: async () => {
          try { await exclusive(async () => { if (dirty() || !s.saved || s.head !== s.saved.revision) throw new Error('Save this schedule as the current head before importing events.'); const imported = await importScheduleEvents(s.saved); if (imported) { load(imported); await list(); } }); } catch (e) { problem('Event import', e); }
        } }),
        labeled('Import native sequential JSON / msl_schedule.json', jsonFile),
        h('details', null, h('summary', { text: 'View schedule JSON (read only)' }), jsonView),
        h('button', { class: 'btn btn-small', text: 'Download saved schedule JSON', onclick: () => {
          if (!s.saved) return; const url = URL.createObjectURL(new Blob([JSON.stringify(s.saved.document, null, 2)], { type: 'application/json' }));
          const a = h('a', { href: url, download: 'msl_schedule.json' }); document.body.appendChild(a); a.click(); a.remove(); setTimeout(() => URL.revokeObjectURL(url), 10000);
        } }), caseNote); },
      actions: [{ label: 'Close (keep draft on this page)' }, { label: 'Validate schedule', run: async () => { requireFinished(); showValidation(await api('POST', '/api/schedules/preview', { schedule: s.draft, ...(state.draft ? { mode: state.draft.mode } : {}) })); return false; } },
        { label: 'Save schedule', primary: true, run: save }, { label: 'Attach saved version to current case', run: async () => {
          if (dirty() || !s.saved) throw new Error('Save the schedule before attaching it.');
          if (!state.saved || !(await ensureSaved('Attaching a schedule'))) return false;
          const r = await api('POST', `/api/cases/${enc(state.saved.id)}/schedule`, { base_revision: state.saved.revision, schedule_id: s.saved.schedule_id, schedule_revision: s.saved.revision });
          loadCase(r.case); caseNote.textContent = bindingText(); notify('success', 'Attached the saved schedule version; no job launched.'); return false;
        } }, { label: 'Detach case schedule', run: async () => {
          if (!state.saved || !state.saved.schedule_binding) throw new Error('The current case has no attached schedule.');
          if (!(await ensureSaved('Detaching the schedule'))) return false;
          const result = await api('POST', `/api/cases/${enc(state.saved.id)}/schedule/detach`, { base_revision: state.saved.revision });
          loadCase(result); caseNote.textContent = bindingText(); return false;
        } }],
    });
    update();
    } catch (e) { reportError('Scheduler unavailable; retained draft kept', e); }
    finally { state.scheduleSave = null; state.scheduleOpen = false; }
  }

  async function importScheduleEvents(target) {
    const r = await api('GET', '/api/schedules');
    const donor = choiceControl(r.schedules.filter((v) => v.integrity === 'ok').map((v) => v.id), 'Source schedule');
    [...donor.options].forEach((o) => { const v = r.schedules.find((x) => x.id === o.value); o.textContent = `${v.name} · revision ${v.revision}`; });
    const revision = h('input', { class: 'input', type: 'number', min: 1, step: 1, 'aria-label': 'Source schedule revision' });
    const strategy = choiceControl(['replace', 'append', 'insert'], 'Event import strategy'); const at = h('input', { class: 'input', type: 'number', min: 0, value: 0, 'aria-label': 'Event insertion index' });
    at.disabled = true; strategy.addEventListener('change', () => { at.disabled = strategy.value !== 'insert'; });
    const list = h('div'); const chosen = new Set(); let value = null; let serial = 0;
    function page(n = 0) {
      clear(list); if (!value) return;
      list.appendChild(h('button', { class: 'btn btn-small', text: 'Select all events', onclick: () => { value.document.events.forEach((_, i) => chosen.add(i)); page(n); } }));
      list.appendChild(h('button', { class: 'btn btn-small', text: 'Clear event selection', onclick: () => { chosen.clear(); page(n); } }));
      value.document.events.slice(n * 40, (n + 1) * 40).forEach((event, j) => { const i = n * 40 + j; const cb = h('input', { type: 'checkbox', checked: chosen.has(i), onchange: () => cb.checked ? chosen.add(i) : chosen.delete(i) }); list.appendChild(h('label', { class: 'directory-item' }, cb, `Event ${i + 1}: ${JSON.stringify(event)}`)); });
      if (n) list.appendChild(h('button', { class: 'btn btn-small', text: 'Previous source events', onclick: () => page(n - 1) }));
      if ((n + 1) * 40 < value.document.events.length) list.appendChild(h('button', { class: 'btn btn-small', text: 'More source events', onclick: () => page(n + 1) }));
    }
    async function read() {
      const ticket = ++serial; value = null; chosen.clear(); clear(list);
      try { const v = await api('GET', `/api/schedules/${enc(donor.value)}/revisions/${revision.value}`); if (ticket !== serial) return; value = v; value.document.events.forEach((_, i) => chosen.add(i)); page(); }
      catch (e) { list.textContent = e.message; }
    }
    donor.addEventListener('change', () => { revision.value = r.schedules.find((v) => v.id === donor.value)?.revision || 1; read(); });
    revision.addEventListener('change', read);
    return openModal({ title: 'Import selected schedule events', wide: true,
      body: () => { setTimeout(() => { revision.value = r.schedules.find((v) => v.id === donor.value)?.revision || 1; read(); }, 0); return h('div', null, labeled('Source schedule', donor), labeled('Exact source revision', revision), labeled('Combine selected events', strategy), labeled('Insertion index (zero-based)', at), list,
        note('Saves a new target schedule revision. Source events and all previous versions are retained. Selected events keep their source ordering.')); },
      actions: [{ label: 'Cancel' }, { label: 'Import and save', primary: true, run: async () => {
        if (!value || value.schedule_id !== donor.value || value.revision !== Number(revision.value)) throw new Error('Load the exact source revision first.');
        return api('POST', `/api/schedules/${enc(target.schedule_id)}/import-events`, { base_revision: target.revision, donor_schedule_id: value.schedule_id, donor_revision: value.revision, indices: [...chosen].sort((a, b) => a - b), strategy: strategy.value, ...(strategy.value === 'insert' ? { insert_index: Number(at.value) } : {}) });
      } }],
    });
  }

  function hardBedForm() {
    const file = 'case.yaml'; const path = ['fixed_base']; const base = docValue(file, path);
    const method = base ? (base.planar ? 'planar' : base.elevation_m?.builder || 'unknown') : 'none';
    const selector = choiceControl(['none', 'uniform', 'planar', 'imported'], 'Hard bed form'); selector.value = method;
    // Route target for findings on fixed_base (focusFormControl matches data-key).
    selector.dataset.key = `sel:${file}|fixed_base`;
    selector.disabled = !structuredReady() || !metaSchema(file, 'fixed_base');
    selector.addEventListener('change', async () => {
      const next = selector.value;
      if (base && !(await confirmDialog('Change hard-bed form?', 'The current hard-bed recipe will be kept in page recovery and saved revisions. Enter the new form’s required values before previewing.', 'Change form'))) { selector.value = method; return; }
      if (base) remember(file, path, base, 'previous hard-bed recipe');
      const value = next === 'planar' ? { planar: {}, sediment_input: base?.sediment_input || 'thickness' } : { elevation_m: { builder: next, [next]: next === 'imported' ? { source: { value_kind: 'length' } } : {} }, sediment_input: base?.sediment_input || 'thickness' };
      applyEdits([{ file, path, ...(next === 'none' ? { op: 'remove' } : { value }), expect: base === undefined ? null : base }], 'hard bed form');
    });
    const form = section('Hard bed beneath sediment',
      note('MAPLE’s native fixed, nonerodible base limits sediment erosion. It does not specify impermeable drainage; SYRUP owns water. No coupled thin-soil qualification is implied.'),
      labeled('Form', selector, { explain: explainFor(file, path, null), help: 'none: no hard bed (zero floor). uniform: one constant datum. planar: an inclined plane. imported: an uploaded elevation raster.' }));
    if (base) {
      form.appendChild(selectField({ file, path: [...path, 'sediment_input'], label: 'Topography represents', choiceKey: 'fixed_base.sediment_input' }));
      form.appendChild(note('thickness: topography gives sediment thickness above the base. total_surface: topography gives world elevation; native subtraction refuses a negative thickness. Preview displays world elevation.'));
      if (base.sediment_input === 'thickness') {
        // Display-only arithmetic of the documented native cover baseline; nothing is written.
        const nz = docValue(file, ['topography', 'nz']); const dz = docValue(file, ['geometry', 'voxel_dz_m']);
        const now = typeof nz === 'number' && isFinite(nz) && typeof dz === 'number' && isFinite(dz)
          ? ` In this draft: 0.5 × ${display(nz)} × ${display(dz)} m = ${fmtNum(0.5 * nz * dz)} m.` : ' (nz or voxel dz is not a number in this draft, so it is not computed here.)';
        form.appendChild(note(`Cover baseline: with thickness, the generated cover is 0.5 × topography.nz × geometry.voxel_dz_m (Grid › nz and Voxel dz) plus the authored relief.${now} The hard-bed datum moves only the base and the world surface; it never adds cover. A negative thickness is refused natively (count, minimum and cell are reported), never clipped or shifted.`));
      }
      if (method === 'planar') {
        form.appendChild(objectForm({ file, path: [...path, 'planar'], schema: metaSchema(file, 'fixed_base.planar') }));
        form.appendChild(note('A planar bed that varies along a periodic sediment axis needs the explicit slope.yaml detrending opt-in in “Aerodynamic reference & detrending” below. MSL never opts a case in on its own; native validation names every conflicting field and its current value.'));
      }
      if (method === 'uniform') form.appendChild(numField({ file, path: [...path, 'elevation_m', 'uniform', 'value'], label: 'Hard-bed datum', unit: 'm', required: true }));
      if (method === 'imported') {
        const source = [...path, 'elevation_m', 'imported', 'source'];
        const assets = (state.saved.assets || []).map((a) => a.name);
        const sourceSelect = choiceControl(['', ...assets], 'Hard bed source asset'); sourceSelect.value = docValue(file, [...source, 'path']) || '';
        sourceSelect.addEventListener('change', () => sourceSelect.value && applyEdits([{ file, path: [...source, 'path'], value: sourceSelect.value }], 'hard bed source'));
        form.appendChild(labeled('Uploaded elevation source', sourceSelect, { explain: explainFor(file, [...source, 'path'], null) }));
        const schema = metaSchema(file, 'import.*.source');
        if (schema) form.appendChild(objectForm({ file, path: source, schema, skip: new Set(['path']), choiceFor: (n) => ['format', 'row_order', 'horizontal_units', 'value_kind'].includes(n) ? `import.*.source.${n}` : null }));
        form.appendChild(transformsEditor([...path, 'elevation_m', 'imported', 'transforms']));
        form.appendChild(note('Native fixed-base transform and memory qualification applies; unsupported transforms are refused by preview/validation.'));
      }
    }
    return form;
  }

  // ------------------------------------------------------------------
  // Aerodynamic reference & detrending (optional slope.yaml regional_slope)
  // ------------------------------------------------------------------
  // Native route metadata (GET /api/metadata planar_periodic_ramp). Nothing is
  // inferred when it is missing: the reason is shown and no fallback is offered.
  function planarRampMeta() {
    if (!state.meta) return { available: false, loading: true, reason: 'loading native metadata…' };
    if (!metaReady()) return { available: false, reason: state.meta.reason || 'native metadata unavailable' };
    const m = state.meta.planar_periodic_ramp;
    if (!m || typeof m !== 'object' || Array.isArray(m)) {
      return { available: false, reason: 'This worker’s native metadata does not describe the planar periodic-ramp route (an older MAPLE source or worker).' };
    }
    if (m.available !== true) {
      return { available: false, meta: m, reason: typeof m.reason === 'string' && m.reason.trim() ? m.reason : 'The native source reports the route as unavailable and gave no reason.' };
    }
    return Object.assign({}, m, { available: true });
  }
  // The native required settings as plain {file, path, value} entries, or an
  // error. The list itself comes only from native data; this only refuses
  // entries MSL cannot apply as one plain value, and refuses entries that would
  // touch boundaries, the hard bed or terrain (this action never changes them).
  function planarRampSettings(m) {
    const list = m && Array.isArray(m.required_settings) ? m.required_settings : null;
    if (!list || !list.length) return { error: 'The native metadata lists no required settings, so nothing can be proposed.' };
    const out = [];
    for (const s of list) {
      const ok = s && typeof s === 'object' && NATIVE_DOC_FILES.includes(s.file) && Array.isArray(s.path) && s.path.length > 0
        && s.path.every((p) => typeof p === 'string' && p) && Object.prototype.hasOwnProperty.call(s, 'value')
        && (s.value === null || ['string', 'number', 'boolean'].includes(typeof s.value));
      if (!ok) return { error: `The native metadata contains a required setting MSL cannot apply as one plain value: ${JSON.stringify(s)}. Nothing is proposed.` };
      const dotted = s.path.join('.');
      if (s.file === 'case.yaml' && /^(fixed_base|topography|import|geometry\.boundary_[xy])(\.|$)/.test(dotted)) {
        return { error: `The native metadata asks to change case.yaml · ${dotted}. This action never changes boundaries, the hard bed or terrain, so it is not offered.` };
      }
      out.push({ file: s.file, path: s.path.slice(), value: s.value });
    }
    const keys = out.map((s) => `${s.file}|${s.path.join('.')}`);
    if (new Set(keys).size !== keys.length) return { error: 'The native metadata lists the same setting more than once. Nothing is proposed.' };
    return { settings: out };
  }
  const exactJson = (v) => (v === undefined ? 'not set' : JSON.stringify(v));
  function rampRows(settings) {
    return settings.map((s) => {
      const current = docValue(s.file, s.path);
      return Object.assign({}, s, { current, matches: current === s.value });
    });
  }
  function rampTable(rows, { caption } = {}) {
    return h('div', { class: 'table-scroll' }, h('table', { class: 'data ramp-table' },
      caption ? h('caption', { class: 'small muted', text: caption }) : null,
      h('thead', null, h('tr', null, ['File · setting', 'Current', 'Required (native)', 'Change'].map((t) => h('th', { scope: 'col', text: t })))),
      h('tbody', null, rows.map((r) => h('tr', { class: r.matches ? 'ramp-same' : 'ramp-differs' },
        h('td', { class: 'mono', text: `${r.file} · ${r.path.join('.')}` }),
        h('td', { class: 'mono', text: exactJson(r.current) }),
        h('td', { class: 'mono', text: exactJson(r.value) }),
        h('td', { text: r.matches ? 'already set (unchanged)' : r.current === undefined ? 'added' : 'replaced' }))))));
  }
  // Everything the opt-in is based on; any change aborts it (never rebased).
  function rampSnapshot() {
    return {
      gen: state.gen, caseId: state.saved && state.saved.id, revision: state.saved && state.saved.revision,
      revisionId: state.saved && state.saved.revision_id,
      scope: state.boot && state.boot.library ? state.boot.library.scope : null,
      files: state.draft && state.draft.files, mode: state.draft && state.draft.mode, epoch: state.editEpoch,
      ready: structuredReady() && !!state.draft && state.parsedFiles === state.draft.files,
      pending: JSON.stringify([Array.from(state.pendingJson), Array.from(state.pendingScalars)]),
    };
  }
  const sameRampSnapshot = (a, b) => Object.keys(a).every((k) => a[k] === b[k]);
  let rampBusy = false;
  function rampBlocked(settings) {
    if (!state.saved || !state.draft) return 'Open a case first.';
    if (!structuredReady() || state.parsing || state.parsedFiles !== state.draft.files) return 'The draft is still being read; try again in a moment.';
    if (structuralInFlight) return 'Wait for the current edit to finish.';
    const pend = settings.filter((s) => pendingUnder(s.file, s.path, true));
    if (pend.length) return `Apply or clear the typed values in ${pend.map((s) => `${s.file} · ${s.path.join('.')}`).join(', ')} first. Your typed values are kept.`;
    return null;
  }
  async function usePlanarPeriodicDetrending() {
    if (rampBusy) return;
    const m = planarRampMeta();
    if (!m.available) { notify('warn', `Planar periodic detrending is not offered: ${m.reason}`); return; }
    const parsed = planarRampSettings(m);
    if (parsed.error) { notify('warn', parsed.error); return; }
    const settings = parsed.settings;
    let why = rampBlocked(settings);
    if (why) { notify('warn', why); return; }
    if (document.querySelector('dialog[open]')) { notify('warn', 'Close the open dialog first.'); return; }
    await editChain;
    why = rampBlocked(settings);
    if (why) { notify('warn', why); return; }
    const before = rampSnapshot();
    const rows = rampRows(settings);
    const changes = rows.filter((r) => !r.matches);
    if (!changes.length) { notify('info', 'Every native required setting is already authored with the exact value. Nothing was changed.'); return; }
    const slopeDoc = state.parsed ? state.parsed[SLOPE_FILE] : undefined;
    const creates = changes.some((r) => r.file === SLOPE_FILE) && (slopeDoc === undefined || slopeDoc === null);
    const ok = await openModal({
      title: 'Use planar periodic detrending?',
      wide: true,
      body: h('div', null,
        h('p', { text: `This applies the settings the native MAPLE route lists${m.admission_version !== undefined ? ` (admission version ${display(m.admission_version)})` : ''}, in one guarded change to this draft. Nothing is saved.` }),
        rampTable(rows, { caption: `${changes.length} of ${rows.length} setting(s) change; exact values with their types.` }),
        creates ? h('p', { class: 'small', text: 'slope.yaml does not exist in this draft yet. It will be created with only the slope.yaml keys listed above.' }) : null,
        h('ul', { class: 'small' },
          h('li', { text: 'Other slope.yaml settings (padding, padding method, fit band, wind log profile and unknown keys), terrain, hard bed, boundaries, plants, forcing and every other document are not changed.' }),
          h('li', { text: 'Replaced values stay restorable on this page (Recently removed or replaced values) and in earlier saved versions.' }),
          h('li', { text: 'This does not create a footprint and does not make the case runnable. Native validation and preview decide admission; they check the inputs, not coupled physical or runtime qualification.' }))),
      actions: [
        { label: 'Cancel', value: false },
        { label: `Apply ${changes.length} setting(s)`, primary: true, value: true },
      ],
      initialFocus: '.modal-actions .btn',
    }).then((v) => v === true);
    if (!ok) return;
    if (!sameRampSnapshot(before, rampSnapshot())) { notify('warn', 'The case, library or draft changed while confirming. Nothing was changed; use the action again.'); return; }
    why = rampBlocked(settings);
    if (why) { notify('warn', why); return; }
    rampBusy = true; renderInspector();
    editChain = editChain.then(async () => {
      try {
        if (!sameRampSnapshot(before, rampSnapshot())) { notify('warn', 'The draft changed before the settings could be applied. Nothing was changed; use the action again.'); return false; }
        const edits = changes.map((r) => ({ file: r.file, path: r.path, value: r.value, expect: r.current === undefined ? null : r.current }));
        const baseFiles = before.files;
        const r = await api('POST', '/api/editor/render', { files: baseFiles, edits });
        if (!sameRampSnapshot(before, rampSnapshot())) {
          if (before.gen === state.gen) notify('warn', 'The case, library or draft changed while the settings were being prepared. Your current draft was kept unchanged; use the action again.');
          return false;
        }
        if (!r || typeof r.files !== 'object' || r.files === null) throw new ApiError(0, 'bad_response', 'Render response has no files.');
        const allowed = new Set(changes.map((c) => c.file));
        const changed = {};
        for (const [k, v] of Object.entries(r.files)) {
          if (typeof v !== 'string') continue;
          const old = Object.prototype.hasOwnProperty.call(baseFiles, k) && typeof baseFiles[k] === 'string' ? baseFiles[k] : '';
          if (v === old) continue;
          if (!allowed.has(k)) throw new ApiError(0, 'bad_response', `The render response changed ${k}, which this action does not edit; nothing was applied.`);
          changed[k] = v;
        }
        for (const c of changes) if (c.current !== undefined) remember(c.file, c.path, c.current, 'replaced by “Use planar periodic detrending”');
        setDraftFiles(Object.assign({}, baseFiles, changed));
        await parseDraft();
        const missed = settings.filter((s) => docValue(s.file, s.path) !== s.value);
        if (missed.length) notify('warn', `The draft was updated, but ${missed.map((s) => `${s.file} · ${s.path.join('.')}`).join(', ')} does not read back with the native value. Check the controls and validate.`);
        else notify('info', 'Planar periodic detrending settings applied to the draft. Validate or preview to see the native admission; save to keep them.');
        return true;
      } catch (e) {
        if (before.gen === state.gen) reportError('Could not apply the planar periodic detrending settings (draft unchanged)', e);
        return false;
      } finally {
        rampBusy = false;
        if (before.gen === state.gen) renderInspector();
      }
    });
    return editChain;
  }
  function planarRampBlock() {
    const m = planarRampMeta();
    const box = h('div', { class: 'ramp-action' },
      h('h4', null, 'Planar periodic detrending (explicit opt-in)'));
    if (!m.available) {
      if (m.loading) box.appendChild(h('p', { class: 'small muted', text: 'Loading native metadata…' }));
      else if (!metaReady()) box.appendChild(metaGapNote('Planar periodic detrending'));
      else box.appendChild(h('p', { class: 'small field-error', text: `Not offered by this worker: ${m.reason} No fallback list is used; MSL does not invent required settings.` }));
      return box;
    }
    const parsed = planarRampSettings(m);
    if (parsed.error) { box.appendChild(h('p', { class: 'small field-error', text: parsed.error })); return box; }
    const rows = rampRows(parsed.settings);
    const allSet = rows.every((r) => r.matches);
    box.appendChild(note('For a planar hard bed that varies along a periodic sediment axis. It is never applied automatically, and it is offered only because the native route metadata lists its settings. Existing cases keep their explicit behaviour.'));
    box.appendChild(rampTable(rows, { caption: allSet ? 'Every native required setting is already authored with the exact value.' : `${rows.filter((r) => !r.matches).length} of ${rows.length} setting(s) differ from the native requirement.` }));
    const btn = h('button', { type: 'button', class: 'btn btn-small', text: rampBusy ? 'Applying…' : 'Use planar periodic detrending…',
      'data-key': `act:${SLOPE_FILE}|regional_slope.planar_periodic_ramp`,
      disabled: !structuredReady() || rampBusy || allSet, onclick: usePlanarPeriodicDetrending });
    box.appendChild(h('div', { class: 'row-actions' }, btn,
      h('span', { class: 'small muted', text: 'Shows every old and new value first; one confirmation applies them as one guarded change.' })));
    return box;
  }
  // Native fixed_base_admission records from validation and preview responses.
  function admissionSources() {
    const out = [];
    const has = (o, k) => !!o && typeof o === 'object' && Object.prototype.hasOwnProperty.call(o, k);
    if (has(state.validation, 'fixed_base_admission')) out.push({ label: 'Latest validation', rec: state.validation.fixed_base_admission, current: validationCurrent() });
    if (has(state.preview, 'fixed_base_admission')) out.push({ label: 'Latest successful preview', rec: state.preview.fixed_base_admission, current: previewCurrent() });
    if (has(state.previewFailure, 'fixedBaseAdmission')) out.push({ label: 'Latest failed preview', rec: state.previewFailure.fixedBaseAdmission, current: failureCurrent() });
    return out;
  }
  const ADMISSION_FIELDS = [
    ['route', 'Route'], ['admission_version', 'Admission version'], ['surface_edge_policy', 'Surface redistribution edges'],
    ['aerodynamic_reference', 'Aerodynamic reference'], ['physical_edge_policy', 'Aerodynamic edge policy'],
    ['padding_method', 'Padding method'], ['axis_padding_cells_yx', 'Aerodynamic padding (cells, y and x)'],
    ['reference_fit_input', 'Reference fit input'], ['physical_plane_periodic', 'Physical plane periodic'],
    ['periodic_axes_varied_along', 'Periodic axes the base varies along'],
  ];
  const ADMISSION_TEXTS = [
    ['reference_vs_physical', 'Reference versus physical'], ['sediment_transport', 'Sediment transport'],
    ['surface_redistribution', 'Surface redistribution'], ['wind_edges', 'Wind edges'],
  ];
  function admissionView(src) {
    const head = `${src.label}${src.current ? '' : ' — outdated, the draft changed since'}`;
    const rec = src.rec;
    if (rec === null) return h('p', { class: 'small muted', text: `${head}: no fixed-base admission record was reported.` });
    if (!rec || typeof rec !== 'object' || Array.isArray(rec)) return h('p', { class: 'small field-error', text: `${head}: unreadable admission record ${JSON.stringify(rec)}.` });
    const shown = new Set();
    const dl = h('dl', { class: 'admission-list' });
    for (const [k, label] of ADMISSION_FIELDS) {
      if (!Object.prototype.hasOwnProperty.call(rec, k)) continue;
      shown.add(k);
      dl.appendChild(h('dt', { text: label })); dl.appendChild(h('dd', { class: 'mono', text: display(rec[k]) }));
    }
    let req = null;
    const required = Array.isArray(rec.required_settings) ? rec.required_settings :
      rec.required_settings && typeof rec.required_settings === 'object' ? Object.entries(rec.required_settings) : null;
    if (required) {
      shown.add('required_settings');
      req = h('div', null, h('p', { class: 'small', text: 'Required settings (native):' }),
        h('ul', { class: 'small mono' }, required.map((s) => h('li', { text: Array.isArray(s) ? s.map((x) => display(x)).join(' = ') : display(s) }))));
    }
    const texts = [];
    for (const [k, label] of ADMISSION_TEXTS) {
      if (typeof rec[k] !== 'string' || !rec[k].trim()) continue;
      shown.add(k);
      texts.push(h('p', { class: 'small' }, h('strong', { text: `${label}: ` }), rec[k]));
    }
    const rest = Object.keys(rec).filter((k) => !shown.has(k));
    return h('details', { class: `subform admission${src.current ? '' : ' stale'}` },
      h('summary', { text: `${head}: ${typeof rec.route === 'string' ? rec.route : 'route not stated'}` }),
      dl, req, texts,
      rest.length ? h('details', { class: 'raw small' }, h('summary', { text: `Other native fields (${rest.length})` }),
        h('pre', { text: JSON.stringify(Object.fromEntries(rest.map((k) => [k, rec[k]])), null, 2) })) : null);
  }
  function admissionPanel() {
    const list = admissionSources();
    return h('div', { class: 'admission-panel' },
      h('h4', null, 'Native fixed-base admission'),
      list.length ? list.map(admissionView)
        : h('p', { class: 'small muted', text: 'Validate or preview the draft to see the native admission record (read-only; nothing here needs editing).' }),
      h('p', { class: 'small muted', text: 'Validation and preview check the inputs only. They are not a coupled physical or runtime qualification.' }));
  }
  function paddingNote() {
    const rt = docValue(SLOPE_FILE, ['regional_slope', 'runtime']);
    const isSet = (k) => !!rt && typeof rt === 'object' && !Array.isArray(rt) && rt[k] !== undefined && rt[k] !== null;
    const cells = isSet('aerodynamic_padding_cells'); const metres = isSet('aerodynamic_padding_m');
    if (cells && metres) {
      return h('p', { class: 'small field-error', role: 'note', text: `runtime.aerodynamic_padding_cells (${display(rt.aerodynamic_padding_cells)}) and runtime.aerodynamic_padding_m (${display(rt.aerodynamic_padding_m)}) are both authored. Native validation refuses two owners of the same margin; clear one of them. MSL does not change either.` });
    }
    const margin = metaReady() && state.meta.planar_periodic_ramp ? state.meta.planar_periodic_ramp.default_aerodynamic_margin_m : null;
    const noOverride = typeof margin === 'number' && Number.isFinite(margin)
      ? `No margin is authored: when the runtime route is enabled, native MAPLE uses ${display(margin)} m on every side of both wind axes.`
      : 'No margin is authored; the native runtime default applies. Validate to inspect the resolved padding.';
    const text = cells ? `Margin authored in cells (${display(rt.aerodynamic_padding_cells)} per side).`
      : metres ? `Margin authored in metres (${display(rt.aerodynamic_padding_m)} m per side, converted per axis by rounding up to whole cells).`
        : noOverride;
    return note(`Aerodynamic padding: author metres or cells, not both. ${text} At least one cell is required on both axes with open_support.`);
  }
  function aerodynamicSection() {
    const F = SLOPE_FILE; const root = ['regional_slope'];
    const doc = state.parsed ? state.parsed[F] : undefined;
    const rs = docValue(F, root);
    const schema = metaSchema(F, 'regional_slope');
    const docAbsent = !!state.parsed && (doc === undefined || doc === null);
    const rsMalformed = rs !== undefined && (rs === null || typeof rs !== 'object' || Array.isArray(rs));
    // Native enum choices are published at regional_slope.<group>.<field>.
    const choiceFor = (n) => (metaChoice(F, `regional_slope.${n}`) ? `regional_slope.${n}` : null);
    // Focus target for findings on slope.yaml that name no deeper control.
    const heading = h('h3', { tabindex: '-1', 'data-key': `grp:${F}|regional_slope` }, 'Aerodynamic reference & detrending ', helpButtonFor(F, root, null, 'Aerodynamic reference & detrending'));
    let form;
    if (rsMalformed) {
      form = h('div', null,
        h('p', { class: 'small field-error', text: `regional_slope currently holds ${JSON.stringify(rs)}, which is not a group. It is kept as stored; native validation decides.` }),
        valueEditor({ file: F, path: root, label: 'regional_slope', depth: 0, open: true }));
    } else if (schema) {
      form = objectForm({ file: F, path: root, schema, choiceFor });
    } else {
      form = h('div', null, metaGapNote('Regional-slope fields'), valueEditor({ file: F, path: root, label: 'regional_slope', depth: 0, group: true, open: true }));
    }
    const docIsMap = doc && typeof doc === 'object' && !Array.isArray(doc);
    const extraTop = docIsMap ? Object.keys(doc).filter((k) => k !== 'regional_slope') : [];
    return h('section', { class: 'section aero-section' },
      heading,
      note('These settings control the optional aerodynamic reference. Editing a value creates slope.yaml in this draft when needed; native validation still checks all authored combinations, including disabled settings.'),
      docAbsent ? h('p', { class: 'small muted', text: 'This draft has no slope.yaml.' }) : null,
      h('details', { class: 'subform aero-explain' },
        h('summary', { text: 'What aerodynamic detrending does and does not do' }),
        h('ul', { class: 'small' },
          h('li', { text: 'flat_reference_residual: the wind subtracts one frozen reference plane, fitted once at compile time to the initial world surface (bed plus sediment), and computes the wind on the residual. The aerodynamic regional slope is zero and there is no regional speed correction; it is a residual-only approximation, not a qualified regional wind model.' }),
          h('li', { text: 'The physical bed, sediment cover and world surface stay exactly as authored. Creep, avalanching, flow separation and outputs see the real slope.' }),
          h('li', { text: 'On a periodic sediment axis, airborne hops wrap horizontally with the existing empirical, height-insensitive hop routing. This is not a tilted-plane trajectory law, and the physical ramp itself is not periodic.' }),
          h('li', { text: 'Separate boundary owners: closed surface-redistribution edges (case.yaml geometry.surface_edge_policy), open aerodynamic support edges (runtime.physical_edge_policy: open_support) and SYRUP water outlets, which this file does not define or change.' }),
          h('li', { text: 'Native constraints still apply. Native validation decides admission and reports each conflicting field with its current value.' }))),
      planarRampBlock(),
      admissionPanel(),
      paddingNote(),
      form,
      extraTop.length ? h('div', { class: 'banner banner-info', role: 'note' },
        h('p', { text: `Other top-level slope.yaml keys (${extraTop.length}); kept and editable here, validated natively:` }),
        otherKeys(F, [], new Set(['regional_slope']))) : null);
  }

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
    if ((state.saved || state.scheduleDirty) && state.boot && state.boot.library && b.library && state.boot.library.scope !== b.library.scope)
      throw new ApiError(409, 'library_changed', 'The worker library changed. Your draft remains on this page; reload before continuing.');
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
      loadMetadata();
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
    $('btn-library-location').addEventListener('click', chooseLibrary);
    $('btn-components').addEventListener('click', importComponents);
    $('btn-help').addEventListener('click', showHelp);
    $('btn-save').addEventListener('click', saveDraft);
    // Same save path (focus flush, pending-edit refusal, revision conflict guard).
    $('btn-save-inspector').addEventListener('click', saveDraft);
    $('btn-revert').addEventListener('click', revertDraft);
    $('btn-validate').addEventListener('click', validateDraft);
    $('btn-preview').addEventListener('click', requestPreview);
    $('btn-duplicate').addEventListener('click', duplicateCase);
    $('btn-versions').addEventListener('click', () => openVersions(0));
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
        ? `x ${fmtNum(cell.x)} m · y ${fmtNum(cell.y)} m · z ${typeof cell.z === 'number' ? `${fmtNum(cell.z)} m` : 'n/a'}${typeof cell.base === 'number' ? ` · base ${fmtNum(cell.base)} m · sediment ${fmtNum(cell.thickness)} m` : ''} · row ${cell.r + 1}, col ${cell.c + 1}`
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
        ev.preventDefault();
        if (state.scheduleSave && document.querySelector('dialog[open]:last-of-type')?.dataset.workspace === 'scheduler') state.scheduleSave().catch((e) => reportError('Save schedule', e));
        else if (state.saved && !document.querySelector('dialog[open]')) saveDraft();
      } else if (mod && ev.key === 'Enter') {
        if (state.saved && !document.querySelector('dialog[open]')) { ev.preventDefault(); validateDraft(); }
      }
    });

    window.addEventListener('beforeunload', (ev) => {
      if (hasLocalEdits() || state.scheduleDirty) { ev.preventDefault(); ev.returnValue = ''; }
    });
  }

  wire();
  start();
})();
