// SPDX-License-Identifier: MIT
//
// Copyright (c) 2026 SOLRICKS
//

import { escapeHTML } from './html.js';
import { setText, setMessage } from './dom.js';
import { createToolDialog } from './tool-dialog.js';
import { readLocalJSON, writeLocalJSON, writeLocal } from './diagnostics.js';
import { request, post } from './studio-client.js';
import { language, messageMarkup, toggleLanguage } from './locale.js';
import { workflows, editWorkflow } from './manager.js';
import { assets, compare, send } from './media.js';
import { prompts, projects, loras, models, statistics } from './library.js';
import { batch, matrix } from './batch.js';

const groups = [
  ['Create', [
    ['projects', 'reference', 'Projects & Scenes', projects],
    ['batch', 'layers', 'Batch Generator', batch],
    ['matrix', 'image', 'Seed Matrix', matrix],
    ['compare', 'compare', 'Before / After', compare]
  ]],
  ['Libraries', [
    ['prompts', 'file', 'Prompt Library', prompts],
    ['assets', 'image', 'Asset Library', assets],
    ['loras', 'layers', 'LoRA Browser', loras],
    ['models', 'chip', 'Model Manager', models]
  ]],
  ['Manage', [
    ['workflows', 'tune', 'Workflow Manager', workflows],
    ['statistics', 'motion', 'Statistics', statistics],
    ['system', 'vram', 'VRAM & power', system],
    ['mode', 'monitor', 'Client Mode', modes]
  ]]
];
const screens = Object.fromEntries(groups.flatMap(([, items]) => items.map(([id, , , fn]) => [id, fn])));
Object.assign(screens, {send, editWorkflow, home});

function home({show, icon}) {
  show('Studio tools', '', groups.map(([title, items]) => `
    <section class="tool-group"><h3>${title}</h3><div class="tool-grid">
      ${items.map(([id, glyph, name]) => `<button data-open="${id}">${icon(glyph)}<span>${name}</span>${icon('arrow')}</button>`).join('')}
    </div></section>`).join(''));
}

async function modes({show, on, config, close, snapshotForClient}) {
  const {client, secured} = config;
  const title = client ? 'Studio Mode' : 'Client Mode';
  show(title, client ? 'Access advanced tools and settings.' : 'Show prompt, media and generation controls. Hide technical panels.',
    `<form id="mode-form" class="stack">
      ${client && secured ? '<label>Studio password<input name="password" type="password" autocomplete="current-password" required></label>' : ''}
      ${!client && !secured ? `<label>Studio password (optional)<input name="password" type="password" minlength="6" autocomplete="new-password"></label>
      <label>Repeat password<input name="confirm" type="password" autocomplete="new-password"></label>
      <small>Setting a password starts new sessions in Client Mode.</small>` : ''}
      <button class="run">${client ? 'Open Studio' : 'Switch to Client Mode'}</button>
    </form>`);
  on('submit', '#mode-form', async (form, event) => {
    const data = Object.fromEntries(new FormData(form));
    if (data.confirm != null && data.password !== data.confirm) throw new Error('Passwords do not match.');
    if (!client) snapshotForClient();
    await post('/studio/mode', {client: !client, password: data.password});
    close();
    location.reload();
  });
}

async function system({show, on, q, signal, scheduler, refreshPower, fail}) {
  show('VRAM & power', '', `<section class="tool-card stack">
      <h3>VRAM Cleanup</h3><p>Unload models and request memory cleanup while ComfyUI is idle.</p>
      <div><button class="button-secondary" id="free">Free VRAM</button></div><small id="freed"></small>
    </section>
    <section class="tool-card stack"><h3>Auto Shutdown</h3>
      <p>Shut down this Windows PC once after all queued jobs have finished and outputs have been saved.</p>
      <div id="power-status"></div>
      <label class="toggle"><input id="confirm-power" type="checkbox"><span>I have saved my work. Shut down after the queue.</span></label>
      <div><button class="button-secondary" id="arm">Enable once</button>
      <button class="button-secondary" id="cancel-power">Cancel shutdown</button></div></section>`);
  async function update(fresh = false) {
    const data = await refreshPower(fresh);
    if (signal.aborted) return;
    let status = data.error;
    if (!status) {
      if (!data.supported) status = 'Available on the local Windows host only.';
      else if (!data.armed) status = 'Off';
      else if (data.remaining == null) status = 'Waiting for the queue';
      else status = `Shutdown in ${data.remaining} s`;
    }
    if (data.supported && data.armed && data.remaining != null && !data.error) {
      setMessage(q('#power-status'), 'shutdown', data.remaining);
    } else if (data.error) {
      setMessage(q('#power-status'), 'legacy', status);
    } else {
      setText(q('#power-status'), status);
    }
    q('#arm').hidden = !data.supported || data.armed;
    q('#arm').disabled = !q('#confirm-power').checked;
    q('#confirm-power').parentElement.hidden = q('#arm').hidden;
    q('#cancel-power').hidden = !data.armed;
  }
  on('click', '#free', async () => {
    await post('/studio/free', {});
    if (!signal.aborted) setText(q('#freed'), 'Memory cleanup requested.');
  });
  on('change', '#confirm-power', el => { q('#arm').disabled = !el.checked; });
  on('click', '#arm, #cancel-power', async el => {
    const arm = el.id === 'arm';
    if (arm && !q('#confirm-power').checked) return;
    await post('/studio/power', {arm, confirm: arm ? 'shutdown-after-queue' : ''});
    if (signal.aborted) return;
    q('#confirm-power').checked = false;
    await update(true);
  });
  await update();
  if (signal.aborted) return;
  scheduler.schedule('Refresh power panel', () => update().catch(fail), {interval: 2000, signal});
}

export function setupTools(ctx) {
  const {config, icon, session, workflow, render, scheduler} = ctx;
  const toolDialog = createToolDialog({config, icon, navigate: name => open(name)});
  const {dialog} = toolDialog;
  let scene = config.client ? null : readLocalJSON('solricks-scene');
  let power = {};
  let powerPending = null;
  let activeTool = null;

  function selectScene(next) {
    if (config.client) return;
    scene = next;
    writeLocalJSON('solricks-scene', next);
  }

  function toolbar() {
    const target = config.client ? 'mode' : 'home';
    const title = config.client ? 'Studio Mode' : 'Studio tools';
    return `<button class="top-library language" data-tool="language" title="English / Türkçe">${language === 'tr' ? 'EN' : 'TR'}</button>
      <button class="top-library tools-launch" data-tool="${target}" title="${title}" aria-label="${title}">
        ${icon(config.client ? 'monitor' : 'tune')}<span>${config.client ? 'Studio' : 'Tools'}</span></button>`;
  }
  function powerText() {
    if (!power.armed) return '';
    if (power.remaining == null) return 'Shutdown after queue';
    return messageMarkup('shutdown', [power.remaining]);
  }
  function contextBar() {
    if (config.client) return '';
    return `<div class="context-bar">${scene ? `<button class="text-button" data-tool="projects">${icon('reference')}<span translate="no">${escapeHTML(scene.project)} / ${escapeHTML(scene.name)}</span></button>` : ''}
      <button class="text-button power-warning" data-tool="system" ${power.armed ? '' : 'hidden'}>${powerText()}</button></div>`;
  }
  async function refreshPower(fresh = false) {
    if (powerPending) {
      if (!fresh) return powerPending;
      await powerPending.catch(() => {});
      return refreshPower();
    }

    powerPending = readPower();
    try {
      return await powerPending;
    } finally {
      powerPending = null;
    }
  }

  async function readPower() {
    power = await request('/studio/power');
    const button = document.querySelector('.power-warning');
    if (button) {
      if (power.armed && power.remaining != null) {
        setMessage(button, 'shutdown', power.remaining);
      } else {
        setText(button, power.armed ? 'Shutdown after queue' : '');
      }
      button.hidden = !power.armed;
    }
    return power;
  }
  function stackPanel(stack) {
    return `<div class="lora-list"><button class="button-secondary" data-tool="loras">${icon('layers')}LoRA Browser</button>
      ${stack.map((item, i) => `<div class="lora-row"><span translate="no" title="${escapeHTML(item.name)}">${escapeHTML(item.name)}</span>
        <input aria-label="LoRA strength" data-lora-strength="${i}" type="number" min="-100" max="100" step=".05" value="${escapeHTML(item.strength)}">
        <button class="icon-btn" aria-label="Remove" data-remove-lora="${i}">${icon('close')}</button></div>`).join('')}</div>`;
  }
  function trackBatch(id) {
    writeLocal('solricks-batch', id);
  }
  function promptField() {
    const prompts = workflow().fields.filter(item => item.group === 'prompt' && ['textarea', 'text'].includes(item.kind));
    return prompts.find(field => !/negative|auto_prompt_request/i.test(field.key + field.label)) || prompts[0];
  }
  function selected() {
    const {job, selected} = session();
    const file = job?.outputs?.[selected] || job?.outputs?.[0];
    if (file) return {...file, name: file.filename, jobId: job.id, workflowId: workflow().id};
  }
  async function open(name, options = {}) {
    if (name === 'language') {
      toggleLanguage();
      render();
      return;
    }
    if (config.client && name !== 'mode') return;
    const screen = screens[name];
    if (!Object.hasOwn(screens, name) || typeof screen !== 'function') return;
    activeTool = name;
    const view = toolDialog.begin(name);
    try {
      await screen({
        ...ctx, ...view, open, options, selectScene, scene, selected, promptField, refreshPower
      });
    } catch (error) {
      view.fail(error);
    }
  }

  if (!config.client && !config.preview) {
    scheduler.schedule('Refresh shutdown status', () => {
      if (dialog.open && activeTool === 'system') return;
      return refreshPower();
    }, {interval: 5000, immediate: true});

    scheduler.schedule('Refresh workflow version', async () => {
      if (document.querySelector('dialog[open]') ||
          document.querySelector('.preview-result video')?.paused === false ||
          document.activeElement?.matches('input,select,textarea') ||
          session().busy) return;

      const {version} = await request('/studio/workflows/version');
      if (version !== config.version) await ctx.sync();
    }, {interval: 5000});
  }
  return {toolbar, contextBar, open, stackPanel, selectScene, sceneId: () => scene?.id, trackBatch};
}
