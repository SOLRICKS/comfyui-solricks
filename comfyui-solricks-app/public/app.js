// SPDX-License-Identifier: MIT
//
// Copyright (c) 2026 SOLRICKS
//

import { escapeHTML } from './html.js';
import { reportFailure } from './diagnostics.js';
import { setupTools } from './tools.js';
import { observeSocket, livePanel, stopPreview } from './live.js';
import { translatePage } from './locale.js';
import { LocalCompiler, localUpload, post, request } from './studio-client.js';
import { setupStudioFeatures } from './studio-features.js';
import { patchHTML, setText, setMessage } from './dom.js';
import { missingEnabledMedia, setMediaEnabled } from './workflow-fields.js';
import { restoreSeedValues } from './seeds.js';
import { createSessionStore, defaults } from './session-state.js';
import { submissionPlan, editsForVariant } from './submission.js';
import { createFieldRenderer } from './field-controls.js';
import { createScheduler } from './scheduler.js';
import { renderWorkflowForm, errorMarkup } from './workflow-form.js';
import { renderPreviewPanel, activeStates } from './preview-panel.js';

let tools;
const root = document.querySelector('#app');
const scheduler = createScheduler({hidden: () => document.hidden});
document.addEventListener('visibilitychange', scheduler.visibilityChanged);
const svg = {
  video: '<rect x="3" y="5" width="13" height="14" rx="2"/><path d="m16 9 5-3v12l-5-3"/>',
  image: '<rect x="3" y="3" width="18" height="18" rx="2"/><circle cx="8.5" cy="8.5" r="1.5"/><path d="m21 15-5-5L5 21"/>',
  motion: '<path d="M3 12h4l3-7 4 14 3-7h4"/>',
  reference: '<rect x="4" y="4" width="12" height="12" rx="2"/><path d="M8 20h10a2 2 0 0 0 2-2V8M8 12l2-2 2 2"/>',
  layers: '<path d="m12 3 9 5-9 5-9-5 9-5Zm-9 9 9 5 9-5m-18 4 9 5 9-5"/>',
  crop: '<path d="M8 3H5a2 2 0 0 0-2 2v3m13-5h3a2 2 0 0 1 2 2v3M3 16v3a2 2 0 0 0 2 2h3m13-5v3a2 2 0 0 1-2 2h-3"/><path d="m9 15 6-6m-5 0h5v5"/>',
  compare: '<rect x="3" y="4" width="18" height="16" rx="2"/><path d="M12 4v16M7 8v8m10-8v8"/>',
  sliders: '<path d="M4 7h16M4 17h16M8 4v6m8 4v6"/>',
  arrow: '<path d="m9 18 6-6-6-6"/>',
  reset: '<path d="M3 11a9 9 0 1 1 2.7 7M3 5v6h6"/>',
  sparkle: '<path d="M12 2 14.7 9.3 22 12l-7.3 2.7L12 22l-2.7-7.3L2 12l7.3-2.7L12 2Z"/>',
  chip: '<rect x="5" y="5" width="14" height="14" rx="2"/><path d="M9 2v3m6-3v3M9 19v3m6-3v3M2 9h3m-3 6h3m14-6h3m-3 6h3m-12-4h2v2h-2z"/>',
  upload: '<path d="M12 16V4m-5 5 5-5 5 5M4 16v4h16v-4"/>',
  download: '<path d="M12 4v11m-5-5 5 5 5-5M4 16v4h16v-4"/>',
  audio: '<path d="M3 11v2m4-5v8m5-12v16m5-12v8m4-5v2"/>',
  vram: '<rect x="3" y="7" width="18" height="10" rx="2"/><path d="M7 10v4m5-4v4m5-4v4m-9 3v2m4-2v2m4-2v2"/>',
  thermometer: '<path d="M9 14.5V6a3 3 0 0 1 6 0v8.5a5 5 0 1 1-6 0Z"/><path d="M12 11v6"/>',
  monitor: '<rect x="3" y="4" width="18" height="13" rx="2"/><path d="M8 21h8m-4-4v4"/>',
  tune: '<path d="M3 6h18M3 12h18M3 18h18M7 4v4m10 2v4m-7 2v4"/>',
  star: '<path d="m12 3 2.8 5.7 6.2.9-4.5 4.4 1.1 6.2-5.6-2.9-5.6 2.9 1.1-6.2L3 9.6l6.2-.9L12 3Z"/>',
  queue: '<path d="M9 6h11M9 12h11M9 18h11M4 6h.01M4 12h.01M4 18h.01"/>',
  trash: '<path d="M4 7h16M10 11v6m4-6v6M9 7V4h6v3M6 7l1 13h10l1-13"/>',
  close: '<path d="m6 6 12 12M18 6 6 18"/>',
  terminal: '<path d="m5 7 5 5-5 5m8 0h6"/>',
  menu: '<path d="M4 6h16M4 12h16M4 18h16"/>',
  file: '<path d="M13 3H6a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V10zM13 3v7h7"/>'
};
const icons = {'h3-text': 'video', 'h3-image': 'image', 'h3-reference': 'reference', 'h3-motion': 'motion', 'z-image': 'image', krea: 'sparkle', 'visual-ai': 'layers', 'h3-upscale': 'crop', compare: 'compare'};
const icon = (key, klass = '') => '<svg class="icon ' + escapeHTML(klass) + '" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.65" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">' + (Object.hasOwn(svg, key) ? svg[key] : svg.file) + '</svg>';
const sleep = ms => new Promise(resolve => setTimeout(resolve, ms));
const modeLabels = {'Text to video': 'T2V', 'Image to video': 'I2V', 'Reference to video': 'R2V', 'Video to video': 'V2V', 'First / last frame': 'FLF', 'Motion transfer': 'Motion', 'Text to image': 'T2I', 'Image to image': 'I2I'};
function matchModel(value, options) {
  if (!Array.isArray(options) || options.includes(value) || typeof value !== 'string') return value;
  const normalize = name => String(name).replaceAll('\\', '/');
  const exact = options.filter(name => typeof name === 'string' && normalize(name) === normalize(value));
  if (exact.length === 1) return exact[0];

  const basename = name => normalize(name).split('/').at(-1);
  const same = options.filter(name => typeof name === 'string' && basename(name) === basename(value));
  return same.length === 1 ? same[0] : value;
}
let config, compiler, current, features, sessionStore;
const clientId = crypto.randomUUID();
const inventory = {definitions: null, pending: null};
const connection = {
  health: {state: 'connecting'},
  socket: null,
  terminal: null,
  consoleReading: false,
  monitoring: null,
  monitoringReading: false
};
const view = {workflowSearch: '', mobile: false, noticeTimer: null};

function session(workflow = current) {
  return sessionStore.get(workflow);
}

function store() {
  sessionStore.save(current);
}

function archiveDeleted(key) {
  const path = 'output/' + key;
  let changed = false;
  for (const state of sessionStore.sessions.values()) {
    const files = state.job?.archive?.files;
    if (!files?.some(file => file.path === path)) continue;
    state.job.archive.files = files.filter(file => file.path !== path);
    changed = true;
  }
  if (changed) {
    store();
    renderPreview();
  }
}

function inputsOf(classType) {
  const entry = inventory.definitions?.[classType]?.input;
  return {...entry?.required, ...entry?.optional};
}
function optionsFromDefinition(data) {
  if (Array.isArray(data?.[0])) return data[0];
  if (Array.isArray(data?.[1]?.options)) return data[1].options;
  return null;
}

function choices(classType, name) {
  return optionsFromDefinition(inputsOf(classType)[name]) ?? [];
}

function knownChoices(field) {
  if (!field.catalog) return null;
  const [classType, name] = field.catalog;
  return optionsFromDefinition(inputsOf(classType)[name]);
}

function normalizeModelValues() {
  for (const flow of config.workflows) {
    const state = session(flow);
    for (const field of flow.fields.filter(field => field.category)) {
      state.values[field.key] = matchModel(state.values[field.key], knownChoices(field));
    }
  }
}

const renderField = createFieldRenderer({choices, knownChoices});

function form() {
  return renderWorkflowForm({
    workflow: current, state: session(), client: config.client,
    icon, renderField, inputsOf, choices, stackPanel: tools.stackPanel
  });
}

function deviceLabel(device = '') {
  const match = device.trim().match(/^([a-z][\w-]*:\d+)(?:\s+(.*))?$/i);
  if (!match) return device;
  const allocator = match[2]?.match(/(?:^|\s):\s*([^:]+)$/)?.[1].trim();
  return allocator ? match[1] + ' ' + allocator : match[1];
}

function statusMarkup(small = false) {
  let label = 'Connecting';
  if (config.preview) label = 'Interactive preview';
  else if (connection.health.state === 'online') label = small ? deviceLabel(connection.health.device) : 'ComfyUI connected';
  else if (connection.health.state === 'offline') label = 'ComfyUI offline';
  if (small) return '<div class="connection-small ' + connection.health.state + '"><span class="dot"></span><div><strong>' + escapeHTML(label) + '</strong><small>' + escapeHTML(new URL(config.comfy).host) + '</small></div></div>';
  return '<span class="status-pill ' + connection.health.state + '"><span class="dot"></span>' + escapeHTML(label) + '</span>';
}

function renderMonitoring() {
  const entry = connection.health.state === 'online' ? connection.monitoring : null;
  const gib = bytes => (bytes / 1024 ** 3).toFixed(1);
  const hasVram = Number.isFinite(entry?.vramUsedBytes) && entry.vramTotalBytes > 0;
  const hasTemperature = Number.isFinite(entry?.temperatureC);
  const vram = hasVram ? gib(entry.vramUsedBytes) + ' / ' + gib(entry.vramTotalBytes) + ' GiB' : '—';
  const temperature = hasTemperature ? entry.temperatureC + ' °C' : '—';
  const memoryLabel = entry?.memorySource === 'comfyui' ? 'VRAM estimated from ComfyUI memory stats' : 'GPU VRAM used / total';
  const temperatureLabel = hasTemperature ? 'GPU temperature' : 'GPU temperature unavailable';
  return '<div class="metric" title="' + memoryLabel + '">' + icon('vram') + '<span class="metric-label">VRAM</span><strong>' + vram + '</strong></div>'
    + '<div class="metric" title="' + temperatureLabel + '">' + icon('thermometer') + '<span class="metric-label">Temp</span><strong>' + temperature + '</strong></div>';
}

function showMonitoring() {
  const pane = document.querySelector('#monitoring');
  if (pane) patchHTML(pane, renderMonitoring());
}

async function pollMonitoring() {
  if (config.client || connection.monitoringReading || connection.health.state !== 'online' || document.hidden) return;
  connection.monitoringReading = true;
  try {
    connection.monitoring = await request('/studio/monitoring');
  } catch (error) {
    reportFailure('Refresh GPU monitoring', error);
    connection.monitoring = null;
  } finally {
    connection.monitoringReading = false;
  }
  showMonitoring();
}

function showConsole(follow = false) {
  const pane = document.querySelector('#console-output');
  if (!pane) return;
  let text = connection.terminal?.text || 'Waiting for ComfyUI logs…';
  if (config.preview) text = 'Preview mode · no GPU session.';
  else if (connection.health.state === 'offline') text = 'Waiting for ComfyUI connection…';
  else if (connection.terminal?.available === false) text = 'ComfyUI console unavailable.';
  if (pane.textContent === text) return;
  const atBottom = pane.scrollHeight - pane.scrollTop - pane.clientHeight < 14;
  pane.textContent = text;
  if (follow || atBottom) pane.scrollTop = pane.scrollHeight;
}

async function pollConsole() {
  if (config.client || connection.consoleReading || connection.health.state !== 'online' || document.hidden) return;
  if (!root.querySelector('.console-card')?.open) return;
  connection.consoleReading = true;
  try {
    connection.terminal = await request('/studio/console');
    showConsole();
  } catch (error) {
    reportFailure('Refresh ComfyUI console', error);
  } finally {
    connection.consoleReading = false;
  }
}

function preview() {
  return renderPreviewPanel({workflow: current, state: session(), client: config.client, icon});
}

function navigationButton(workflow) {
  const active = workflow.id === current.id;
  const search = [workflow.title, workflow.model, workflow.mode, modeLabels[workflow.mode]].join(' ').toLowerCase();
  const glyph = workflow.icon || icons[workflow.id] || (workflow.output === 'video' ? 'video' : 'image');
  return [
    `<button type="button" data-render-key="${escapeHTML(workflow.id)}" data-workflow="${escapeHTML(workflow.id)}" data-search="${escapeHTML(search)}" class="nav-btn${active ? ' active' : ''}"${active ? ' aria-current="page"' : ''}>`,
    icon(glyph),
    `<span>${escapeHTML(workflow.title)}</span>`,
    '</button>'
  ].join('');
}

function renderNavigation() {
  const families = new Map();
  for (const flow of config.workflows) {
    const family = flow.section === 'tools' ? 'Video & image tools' : flow.family || flow.model || 'Custom workflows';
    if (!families.has(family)) families.set(family, []);
    families.get(family).push(flow);
  }
  return [...families].map(([family, flows]) => {
    const buttons = flows.map(navigationButton).join('');
    return `<section class="nav-group" data-render-key="${escapeHTML(family)}" data-family><div class="nav-label">${escapeHTML(family)}</div>${buttons}</section>`;
  }).join('');
}

function layoutMarkup() {
  const brand = '<div class="brand"><div class="brand-mark"><img src="/solricks-logo.webp" alt="SOLRICKS"></div><small>ComfyUI App</small></div>';
  const consolePane = [
    '<details class="console-card">',
    `<summary id="console-heading">${icon('terminal')}ComfyUI console</summary>`,
    '<pre id="console-output" tabindex="0" aria-labelledby="console-heading"></pre></details>'
  ].join('');
  const workflowTools = config.client ? '' : [
    '<div class="workflow-tools">',
    `<input type="search" id="workflow-search" aria-label="Search workflows" placeholder="Find workflow…" value="${escapeHTML(view.workflowSearch)}">`,
    `<button class="button-secondary" data-tool="workflows" type="button">${icon('upload')}Import workflow</button></div>`
  ].join('');
  const navBottom = config.client ? '' : '<div id="connection-small"></div>' + consolePane;
  const studioActions = config.client ? '' : [
    `<button type="button" class="top-library" data-action="gallery" aria-label="Open Gallery">${icon('image')}<span>Gallery</span></button>`,
    `<button type="button" class="top-library" data-action="jobs" aria-label="Open Job Queue">${icon('queue')}<span>Jobs</span></button>`,
    '<div id="monitoring" class="gpu-monitor" role="group" aria-label="GPU monitoring"></div>'
  ].join('');

  return [
    '<div class="layout"><aside class="sidebar">',
    brand, workflowTools, '<nav class="nav" aria-label="Workflows"></nav>', navBottom,
    '</aside><div class="surface"><header class="topbar"><div class="crumb">',
    `<button class="icon-btn mobile-open" type="button" data-action="mobile" aria-label="Show workflow menu">${icon('menu')}</button>`,
    `<span>${config.client ? 'Client' : 'Studio'}</span>${icon('arrow', 'chev')}<strong></strong></div>`,
    '<div class="top-actions"><div id="toolbar" class="toolbar-group"></div>',
    studioActions,
    '<div id="connection"></div>',
    `<button class="icon-btn" type="button" data-action="refresh" aria-label="Reconnect to ComfyUI" title="Reconnect to ComfyUI">${icon('reset')}</button>`,
    '</div></header><main class="workspace"><div id="context"></div>',
    '<div class="heading"></div><div id="studio-notice" class="studio-notice" role="status" hidden></div>',
    '<div class="studio-grid"><div id="input-pane"></div><div id="preview-pane"></div></div>',
    '<div id="offline"></div></main></div></div>'
  ].join('');
}

function render() {
  if (!root.querySelector('.layout')) patchHTML(root, layoutMarkup());
  root.querySelector('.sidebar').classList.toggle('open', view.mobile);
  patchHTML(root.querySelector('.crumb strong'), escapeHTML(current.title));
  patchHTML(root.querySelector('.nav'), renderNavigation());
  patchHTML(root.querySelector('#toolbar'), tools.toolbar());
  patchHTML(root.querySelector('#context'), tools.contextBar());
  patchHTML(root.querySelector('.heading'), `<div><h1>${escapeHTML(current.title)}</h1><p>${escapeHTML(current.model)}</p></div>`);
  patchHTML(root.querySelector('#connection'), statusMarkup());
  if (!config.client) patchHTML(root.querySelector('#connection-small'), statusMarkup(true));
  patchHTML(root.querySelector('#offline'), offlineMarkup());
  renderForm();
  renderPreview();
  filterWorkflows();
  showMonitoring();
  showConsole();
}
function filterWorkflows() {
  const query = view.workflowSearch.toLowerCase().trim();
  for (const group of root.querySelectorAll('[data-family]')) {
    const buttons = [...group.querySelectorAll('[data-search]')];
    for (const button of buttons) button.hidden = !!query && !button.dataset.search.includes(query);
    group.hidden = buttons.every(button => button.hidden);
  }
}
root.addEventListener('input', event => {
  if (event.target.id !== 'workflow-search') return;
  view.workflowSearch = event.target.value;
  filterWorkflows();
});
function offlineMarkup() {
  return config.preview ? '<div class="offline-strip">Interactive preview · sample model inventory. Rendering and local file operations require the installed app.</div>' : connection.health.state === 'offline' ? '<div class="offline-strip">Start ComfyUI at <span class="nowrap">' + escapeHTML(config.comfy) + '</span> to load your installed models and render locally.</div>' : '';
}
function renderForm() {
  patchHTML(root.querySelector('#input-pane'), form());
}
function renderPreview() {
  patchHTML(root.querySelector('#preview-pane'), preview());
}
function renderLivePreview() {
  const frame = root.querySelector('#preview-pane .preview-frame');
  const job = session().job;
  if (job?.status === 'running' && frame?.querySelector('.live-stage')) {
    patchHTML(frame, livePanel(job, config.client));
  } else {
    renderPreview();
  }
}
function showError(state, error) {
  state.error = error;
  if (state === session()) patchHTML(root.querySelector('#form-error'), errorMarkup(error));
}

async function loadDefinitions(refresh = false) {
  if (!refresh && inventory.definitions) return inventory.definitions;
  if (!refresh && inventory.pending) return inventory.pending;
  inventory.pending = request('/studio/definitions' + (refresh ? '?refresh=1' : '')).then(data => {
    inventory.definitions = data;
    normalizeModelValues();
    return data;
  }).finally(() => { inventory.pending = null; });
  return inventory.pending;
}
let healthPending = null;
let refreshingHealth = false;

async function checkHealth(refresh = false) {
  if (healthPending) {
    if (!refresh || refreshingHealth) return healthPending;
    await healthPending;
    return checkHealth(true);
  }

  refreshingHealth = refresh;
  healthPending = readHealth(refresh);
  try {
    await healthPending;
  } finally {
    healthPending = null;
    refreshingHealth = false;
  }
}

async function readHealth(refresh) {
  if (config.preview) {
    await loadDefinitions(refresh).catch(error => reportFailure('Load model definitions', error));
    connection.health = {state: 'offline'};
    renderForm();
    patchHTML(root.querySelector('#connection'), statusMarkup());
    if (!config.client) patchHTML(root.querySelector('#connection-small'), statusMarkup(true));
    patchHTML(root.querySelector('#offline'), offlineMarkup());
    return;
  }
  const prior = connection.health;
  try {
    const result = await request('/studio/status');
    connection.health = {state: 'online', device: result.device};
    if (refresh || !inventory.definitions) {
      await loadDefinitions(refresh).catch(error => reportFailure('Load model definitions', error));
      renderForm();
    }
    if (!connection.socket || connection.socket.readyState > 1) connectSocket();
  } catch (error) {
    reportFailure('Connect to ComfyUI', error);
    connection.health = {state: 'offline'};
    if (prior.state === 'online') compiler.reset();
    connection.terminal = null;
    connection.monitoring = null;
  }
  if (prior.state !== connection.health.state || prior.device !== connection.health.device || refresh) {
    patchHTML(root.querySelector('#connection'), statusMarkup());
    if (!config.client) patchHTML(root.querySelector('#connection-small'), statusMarkup(true));
    patchHTML(root.querySelector('#offline'), offlineMarkup());
    showConsole();
    void pollConsole();
    showMonitoring();
    void pollMonitoring();
  }
}
function connectSocket() {
  const protocol = location.protocol === 'https:' ? 'wss:' : 'ws:';
  connection.socket = new WebSocket(protocol + '//' + location.host + '/ws?clientId=' + clientId);
  observeSocket(connection.socket, sessionStore.sessions, session, renderLivePreview);
}
function openMedia(workflow, entry, file) {
  if (!workflow || !entry) throw new Error('No compatible input.');
  const state = session(workflow);
  if (state.busy) throw new Error('Wait for this workflow to finish submitting.');
  current = workflow;
  if (!activeStates.has(state.job?.status)) state.job = null;
  selectFiles(state, entry, file);
  render();
}
function selectFiles(state, entry, file) {
  if (!file || !entry) return;
  if (state.media[entry.nodeId]?.url) URL.revokeObjectURL(state.media[entry.nodeId].url);
  state.media[entry.nodeId] = {file, name: file.name, url: URL.createObjectURL(file)};
  setMediaEnabled(current, state.values, entry, true);
  if (current.id === 'compare' && state.job && !activeStates.has(state.job.status)) state.job = null;
  state.error = '';
  store();
  renderForm();
  renderPreview();
}
async function resolveMedia(state, workflow) {
  const result = {};
  for (const entry of workflow.media) {
    const source = state.media[entry.nodeId];
    if (source?.saved) { result[entry.nodeId] = 'saved'; continue; }
    if (source?.reference) { result[entry.nodeId] = source.reference; continue; }
    if (!source?.file) continue;
    const response = source.uploaded || await localUpload(source.file);
    source.uploaded = response;
    result[entry.nodeId] = [response.subfolder, response.name].filter(Boolean).join('/');
  }
  return result;
}
function verifyMedia(state, workflow) {
  const missing = workflow.media.find(entry => entry.required && !state.media[entry.nodeId]);
  if (missing) throw new Error('Choose a file for ' + missing.label + '.');
  if (workflow.id === 'h3-reference' && !workflow.media.some(entry => entry.kind !== 'audio' && state.media[entry.nodeId])) throw new Error('Choose at least one reference image or video.');
  if (missingEnabledMedia(workflow, state.values, state.media)) throw new Error('Choose reference audio or turn off Custom Ref Audio.');
}
let compilerBusy = false;
async function compile(graph) {
  while (compilerBusy) await sleep(150);
  compilerBusy = true;
  try { return await compiler.compile(graph); } finally { compilerBusy = false; }
}
function showNotice(write) {
  const target = document.querySelector('#studio-notice');
  if (!target) return;
  clearTimeout(view.noticeTimer);
  write(target);
  target.hidden = false;
  view.noticeTimer = setTimeout(() => { target.hidden = true; }, 4200);
}

function notify(text) {
  showNotice(target => setText(target, text));
}

function notifyMessage(key, ...args) {
  showNotice(target => setMessage(target, key, ...args));
}

function applyRecipe(recipe, {preserveMedia = false} = {}) {
  const workflow = config.workflows.find(item => item.id === recipe.workflowId);
  if (!workflow) throw new Error('This workflow is unavailable.');
  const state = session(workflow);
  if (state.busy) throw new Error('Wait for this workflow to finish submitting.');
  if (!preserveMedia || current !== workflow) {
    Object.values(state.media).forEach(entry => { if (entry.url) URL.revokeObjectURL(entry.url); });
    state.media = Object.fromEntries(workflow.media.flatMap(entry => {
      const reference = recipe.files?.[entry.nodeId];
      if (!reference) return [];
      return [[entry.nodeId, reference === 'saved' ? {saved: true} : {reference, name: reference.split('/').at(-1)}]];
    }));
  }
  state.values = {...defaults(workflow), ...restoreSeedValues(workflow, structuredClone(recipe.values || {}))};
  state.edits = structuredClone(recipe.edits || {});
  state.stack = structuredClone(recipe.stack || []);
  if (recipe.scene?.id) tools.selectScene(recipe.scene);
  state.inspect = null;
  state.node = '';
  state.variations = 1;
  state.error = '';
  current = workflow;
  store();
  render();
}

async function run({propagate = false, count = null, rows = null, batch = null} = {}) {
  if (config.preview) {
    showError(session(), 'This is a demonstration. Start the installed app to generate with your own ComfyUI.');
    return;
  }
  const workflow = current;
  const state = session();
  if (state.busy) {
    if (propagate) throw new Error('Wait for this workflow to finish submitting.');
    return;
  }
  try {
    verifyMedia(state, workflow);
    if (connection.health.state === 'offline') throw new Error('Start local ComfyUI before running this workflow.');
  } catch (error) {
    showError(state, error.message);
    if (propagate) throw error;
    return;
  }
  const previous = state.job;
  const values = structuredClone(state.values);
  const edits = structuredClone(state.edits);
  const media = {...state.media};
  const stack = structuredClone(state.stack);
  const sceneId = tools.sceneId();
  const seedField = workflow.fields.find(field => field.seed);
  const variations = rows?.length ?? (seedField ? count ?? state.variations : 1);
  if (variations > 1) batch ??= crypto.randomUUID();
  let submitted = 0;
  state.busy = true;
  state.error = '';
  state.job = {status: 'submitting'};
  state.selected = 0;
  renderForm();
  renderPreview();
  try {
    const files = await resolveMedia({media}, workflow);
    const plan = submissionPlan(workflow, values, edits, variations, rows);
    for (const [index, variant] of plan.variants.entries()) {
      const prepared = await post('/studio/prepare', {id: workflow.id, values: variant, files});
      const variantEdits = editsForVariant(workflow, plan.edits, rows?.[index], prepared.promptBindings);
      const result = prepared.prompt ? {output: prepared.prompt, workflow: prepared.prompt} : await compile(prepared.graph);
      const job = await post('/studio/submit', {id: workflow.id, clientId, result, values: prepared.values, edits: variantEdits, files: prepared.activeFiles, sceneId, stack, batch, needsSilence: prepared.needsSilence, seed: prepared.seed});
      stopPreview(submitted ? state.job : previous);
      state.job = {id: job.id, status: 'queued', seed: Object.hasOwn(job,'seed') ? job.seed : prepared.seed, number: job.number, stages: job.stages, batch};
      if (batch) tools.trackBatch(batch);
      submitted++;
      store();
    }
    if (state === session() && submitted > 1) notifyMessage('batchQueued', submitted);
  } catch (error) {
    if (!submitted) state.job = previous;
    state.error = (submitted ? submitted + ' variation(s) queued. ' : '') + error.message;
    if (propagate) throw new Error(state.error);
  } finally {
    state.busy = false;
    if (state === session()) { renderForm(); renderPreview(); }
  }
}
async function inspectWorkflow() {
  const state = session();
  const workflow = current;
  if (state.inspecting) return;
  if (config.preview || connection.health.state === 'offline') {
    showError(state, 'Connect ComfyUI to read the editable node parameters.');
    return;
  }
  state.inspecting = true;
  state.error = '';
  renderForm();
  try {
    const prepared = await post('/studio/prepare', {id: workflow.id, values: state.values, inspect: true});
    const result = prepared.prompt ? {output: prepared.prompt, workflow: prepared.prompt} : await compile(prepared.graph);
    state.inspect = result.output;
  } catch (error) { state.error = error.message; }
  finally {
    state.inspecting = false;
    if (state === session()) renderForm();
  }
}
const polling = new Set();
async function poll() {
  await Promise.allSettled([...sessionStore.sessions].map(async ([id, state]) => {
    const job = state.job;
    const needsTiming = job?.status === 'complete' && !Object.hasOwn(job, 'durationMs');
    const saving = job?.status === 'complete' && job.archive?.status === 'saving';
    if (!job?.id || (!activeStates.has(job.status) && !needsTiming && !saving) || polling.has(id)) return;
    polling.add(id);
    try {
      const update = await request('/studio/jobs/' + encodeURIComponent(job.id) + '?' + new URLSearchParams({workflow: id}));
      if (state.job !== job) return;
      if ((needsTiming || saving) && update.status !== 'complete') {
        job.durationMs ??= null;
        if (saving) job.archive = null;
        store();
        if (state === session()) renderPreview();
        return;
      }
      const change = job.status !== update.status || job.position !== update.position || job.durationMs !== update.durationMs ||
        job.archive?.status !== update.archive?.status || job.archive?.retrying !== update.archive?.retrying;
      Object.assign(job, update);
      if (job.status === 'running') job.started ??= Date.now();
      if (!activeStates.has(job.status)) stopPreview(job);
      if (change && update.status === 'error') showError(state, update.error || 'ComfyUI reported an execution error.');
      if (change && ['complete', 'error', 'cancelled'].includes(update.status)) store();
      if (change && state === session()) renderPreview();
    } catch (error) {
      reportFailure('Refresh job status', error);
    } finally {
      polling.delete(id);
    }
  }));
}
function reset() {
  const state = session();
  Object.values(state.media).forEach(entry => { if (entry.url) URL.revokeObjectURL(entry.url); });
  state.media = {};
  state.values = defaults(current);
  normalizeModelValues();
  state.stack = [];
  state.variations = 1;
  state.edits = {};
  state.node = '';
  state.inspect = null;
  state.error = '';
  store();
  renderForm();
  renderPreview();
}

root.addEventListener('click', event => {
  const button = event.target.closest('button');
  if (!button || !current) return;
  if (button.dataset.tool) { void tools.open(button.dataset.tool); return; }
  if (button.dataset.pick) { void tools.open('assets', {slot: button.dataset.pick}); return; }
  if (button.dataset.removeLora) {
    session().stack.splice(Number(button.dataset.removeLora), 1);
    store();
    renderForm();
    return;
  }
  if (button.dataset.workflow) {
    const selected = config.workflows.find(item => item.id === button.dataset.workflow);
    if (!selected) return;
    current = selected;
    view.mobile = false;
    store();
    render();
    return;
  }
  if (button.dataset.output !== undefined) { session().selected = Number(button.dataset.output); renderPreview(); return; }
  if (button.dataset.jump) {
    const scroller = root.querySelector('.form-content');
    const section = button.dataset.jump === 'inputs' ? scroller.firstElementChild : [...scroller.querySelectorAll('[data-detail]')].find(element => element.dataset.detail === button.dataset.jump);
    if (section?.tagName === 'DETAILS') section.open = true;
    if (section && matchMedia('(max-width:620px)').matches) section.scrollIntoView({block: 'start', behavior: 'smooth'});
    else scroller.scrollTo({top: section?.offsetTop || 0, behavior: 'smooth'});
    return;
  }
  const action = button.dataset.action;
  const state = session();
  if (action === 'refresh') {
    if (!compilerBusy) compiler.reset();
    void checkHealth(true).catch(error => reportFailure('Refresh ComfyUI connection', error));
  }
  if (action === 'mobile') {
    view.mobile = !view.mobile;
    document.querySelector('.sidebar').classList.toggle('open', view.mobile);
  }
  if (action === 'reset') reset();
  if (action === 'inspect') void inspectWorkflow();
  if (action === 'run') void run();
  if (['presets', 'jobs', 'gallery'].includes(action)) void features.open(action);
  if (action === 'saved' || action === 'remove-file') {
    const id = button.dataset.id;
    const entry = current.media.find(item => String(item.nodeId) === id);
    if (!entry) return;
    if (action === 'saved') {
      state.media[id] = {saved: true};
      setMediaEnabled(current, state.values, entry, true);
    } else {
      if (state.media[id]?.url) URL.revokeObjectURL(state.media[id].url);
      delete state.media[id];
      setMediaEnabled(current, state.values, entry, false);
    }
    state.error = '';
    store();
    renderForm();
    renderPreview();
  }
});
root.addEventListener('input', event => {
  const element = event.target;
  const state = session();
  if (element.dataset.loraStrength) {
    state.stack[Number(element.dataset.loraStrength)].strength = element.value === '' ? 0 : element.valueAsNumber;
    sessionStore.schedule(current);
  }
  if (element.dataset.field || element.dataset.native) {
    let value = element.value;
    if (element.type === 'checkbox') value = element.checked;
    else if (element.type === 'number' && value !== '' && !element.hasAttribute('data-seed-control')) value = element.valueAsNumber;
    if (element.dataset.field) state.values[element.dataset.field] = value;
    else {
      state.edits[element.dataset.node] ||= {};
      state.edits[element.dataset.node][element.dataset.native] = value;
    }
    sessionStore.schedule(current);
    if (element.dataset.field === 'exact-size') renderForm();
  }
});
root.addEventListener('change', event => {
  const element = event.target;
  if (element.hasAttribute('data-node-picker')) { session().node = element.value; renderForm(); }
  if (element.id === 'variation-count') { session().variations = Number(element.value); renderForm(); }
  if (element.dataset.file) selectFiles(session(), current.media.find(entry => String(entry.nodeId) === element.dataset.file), element.files[0]);
});
root.addEventListener('toggle', event => {
  if (event.target.matches('.console-card') && event.target.open) void pollConsole();
  if (event.target.dataset.detail && event.target.isConnected) session().details[event.target.dataset.detail] = event.target.open;
}, true);
for (const type of ['dragover', 'dragleave', 'drop']) root.addEventListener(type, event => {
  const box = event.target.closest('[data-drop]');
  if (!box) return;
  event.preventDefault();
  box.classList.toggle('drag', type === 'dragover');
  if (type === 'drop') selectFiles(session(), current.media.find(entry => String(entry.nodeId) === box.dataset.drop), event.dataTransfer.files[0]);
});

try {
  config = await request('/studio/config');
  sessionStore = createSessionStore(config);
  window.addEventListener('pagehide', sessionStore.flush);
  document.addEventListener('visibilitychange', () => {
    if (document.hidden) sessionStore.flush();
  });
  translatePage();
  compiler = new LocalCompiler(config.bridgeOrigin, config.bridgeAccess);
  const preferredWorkflow = config.preview ? config.initialWorkflow : sessionStore.currentId();
  current = config.workflows.find(item => item.id === preferredWorkflow)
    || config.workflows.find(item => item.source === 'native' && item.model === 'MiniMax H3' && item.mode === 'Text to video')
    || config.workflows[0];
  config.workflows.forEach(workflow => session(workflow));
  tools = setupTools({
    icon, config, scheduler, session, workflow: () => current, openMedia, run, notify, notifyMessage, store, render, renderForm,
    snapshotForClient() {
      sessionStore.snapshotForClient(current);
    },
    async draft() {
      const flow = current;
      const state = session();
      const data = structuredClone({workflowId: flow.id, values: state.values, edits: state.edits, stack: state.stack});
      data.files = await resolveMedia({media: {...state.media}}, flow);
      return data;
    },
    applyRecipe, choices, refreshModels: () => loadDefinitions(true),
    async sync() {
      const fresh = await request('/studio/config');
      if (fresh.client !== config.client) return location.reload();
      if (fresh.bridgeOrigin !== config.bridgeOrigin) {
        compiler.reset();
        compiler = new LocalCompiler(fresh.bridgeOrigin, fresh.bridgeAccess);
      }
      Object.assign(config, fresh);
      current = config.workflows.find(item => item.id === current.id) || config.workflows[0];
      for (const workflow of config.workflows) {
        const state = session(workflow);
        state.values = {...defaults(workflow), ...Object.fromEntries(Object.entries(state.values).filter(([key]) => workflow.fields.some(f => f.key === key)))};
        state.inspect = null; state.node = '';
      }
      normalizeModelValues();
      render();
    }
  });
  features = setupStudioFeatures({
    send: item => tools.open('send', {item}),
    icon, scheduler, applyRecipe, notify, archiveDeleted,
    currentRecipe: () => ({workflowId: current.id, values: structuredClone(session().values), stack: structuredClone(session().stack), edits: structuredClone(session().edits)}),
    retry: async recipe => {
      applyRecipe(recipe);
      await run({propagate: true, count: 1});
      notify('Job queued again.');
    }
  });
  render();
  if (config.preview) {
    await checkHealth();
  } else {
    scheduler.schedule('Connect to ComfyUI', () => checkHealth(), {
      interval: 12000, immediate: true, visibleOnly: false
    });
    scheduler.schedule('Refresh job status', poll, {
      interval: 2200, immediate: true, visibleOnly: false
    });
    if (!config.client) {
      scheduler.schedule('Refresh ComfyUI console', pollConsole, {interval: 1800});
      scheduler.schedule('Refresh GPU monitoring', pollMonitoring, {interval: 3000});
    }
    scheduler.schedule('Update live preview', () => {
      if (session().job?.status === 'running') renderLivePreview();
    }, {interval: 1000});
  }
} catch (error) {
  scheduler.stop();
  patchHTML(root, '<div class="empty-app">' + escapeHTML(error.message) + '</div>');
}
