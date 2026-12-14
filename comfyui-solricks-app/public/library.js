// SPDX-License-Identifier: MIT
//
// Copyright (c) 2026 SOLRICKS
//

import { escapeHTML } from './html.js';
import { patchHTML, setText, setMessage } from './dom.js';
import { messageMarkup } from './locale.js';
import { applyLora } from './workflow-fields.js';
import { reportFailure } from './diagnostics.js';
import { request, post } from './studio-client.js';
import { t } from './locale.js';
import { addAsset } from './media.js';
import { promptCard, sceneTake, loraCard } from './library-views.js';
import { elapsed } from './live.js';

const save = data => post('/studio/workspace', data);
const workspace = () => request('/studio/workspace');

export async function prompts({show, on, q, open, signal, promptField, workflow, session, store, renderForm, notify, close, options}) {
  const {prompts} = await workspace();
  if (signal.aborted) return;
  const selected = prompts.find(item => item.id === options.edit);
  const fields = workflow().fields.filter(field => field.group === 'prompt' && ['textarea', 'text'].includes(field.kind));
  const field = promptField();
  const categories = [...new Set(prompts.map(item => item.category))];
  show('Prompt Library', '', `
    <form class="stack tool-card" id="save-prompt">
      <div class="tool-line">
        <input name="name" type="text" maxlength="120" placeholder="Prompt name" value="${escapeHTML(selected?.name)}" required>
        <input name="category" list="categories" type="text" placeholder="Category" value="${escapeHTML(selected?.category || workflow().model)}">
        <datalist id="categories">${categories.map(cat => `<option value="${escapeHTML(cat)}"></option>`).join('')}</datalist>
      </div>
      <textarea name="text" placeholder="Prompt" required>${escapeHTML(selected?.text ?? session().values[field?.key])}</textarea>
      <div><button class="button-secondary primary">Save prompt</button>
      ${selected ? '<button type="button" class="text-button" data-open="prompts">Cancel</button>' : ''}</div>
    </form>
    <div class="tool-line filter-row"><input type="search" placeholder="Search prompts">
      <select id="category"><option value="">All categories</option>${categories.map(cat => `<option value="${escapeHTML(cat)}" translate="no">${escapeHTML(cat)}</option>`).join('')}</select>
      ${field ? `<select id="prompt-target">${fields.map(f => `<option value="${escapeHTML(f.key)}" ${field.key === f.key ? 'selected' : ''}>${escapeHTML(f.label)}</option>`).join('')}</select>` : ''}
    </div><div id="prompt-list" class="stack"></div>`);
  function list() {
    const category = q('#category').value;
    const search = q('.filter-row input').value.toLowerCase();
    patchHTML(q('#prompt-list'), prompts.filter(item => (!category || item.category === category) &&
      (item.text + ' ' + item.name).toLowerCase().includes(search)).map(item => promptCard(item, Boolean(field))).join('') || '<p class="feature-empty">No matching prompts.</p>');
  }
  list();
  on('input', '.filter-row input,#category', list);
  on('submit', '#save-prompt', async form => {
    await save({section: 'prompts', id: selected?.id, ...Object.fromEntries(new FormData(form))});
    if (!signal.aborted) await open('prompts');
  });
  on('click', '[data-prompt]', async el => {
    const action = el.dataset.prompt;
    const item = prompts.find(p => p.id === el.closest('article').dataset.id);
    if (action === 'edit') return open('prompts', {edit: item.id});
    if (action === 'delete') {
      if (!confirm(t('Remove this prompt?'))) return;
      await save({section: 'prompts', id: item.id, action: 'delete'});
      return open('prompts');
    }
    const key = q('#prompt-target').value;
    const state = session();
    state.values[key] = action === 'append' ? [state.values[key], item.text].filter(Boolean).join('\n') : item.text;
    store();
    renderForm();
    close();
    notify('Prompt loaded.');
  });
}

export async function projects(ctx) {
  const {show, q, on, open, scene, options, selectScene, render, close, signal, applyRecipe} = ctx;
  const results = await Promise.allSettled([workspace(), request('/studio/gallery'), request('/studio/jobs')]);
  if (signal.aborted) return;
  if (results[0].status === 'rejected') throw results[0].reason;
  const {projects, scenes} = results[0].value;
  const gallery = results[1].value?.items || [];
  const jobs = results[2].value?.jobs || [];
  const projectId = options.project || scenes.find(item => item.id === scene?.id)?.project || projects[0]?.id;
  const project = projects.find(item => item.id === projectId);
  const related = scenes.filter(item => item.project === projectId);
  const selected = related.find(item => item.id === (options.scene || scene?.id)) || related[0];
  const takes = jobs.filter(job => selected && job.scene?.id === selected.id);
  function choose(item) {
    selectScene(item && {id: item.id, name: item.name, project: project.name});
    render();
    close();
  }
  show('Projects & Scenes', 'Choose a scene to group future jobs, media and settings.', `
    <div class="tool-line">
      <form id="project-create" class="tool-line grow"><input type="text" name="name" required placeholder="Project name" maxlength="120">
      <button class="button-secondary">New project</button></form>
      ${scene ? `<button class="text-button" id="leave">Leave scene</button>` : ''}
    </div>
    ${!project ? '<p class="feature-empty">Create your first project.</p>' : `
    <div class="project-grid">
      <section class="stack">
        <label>Project<select id="project-select">${projects.map(item => `<option value="${escapeHTML(item.id)}" translate="no" ${item === project ? 'selected' : ''}>${escapeHTML(item.name)}</option>`).join('')}</select></label>
        <form id="scene-create" class="tool-line"><input type="text" name="name" required placeholder="Scene name"><button class="button-secondary">Add scene</button></form>
        ${related.map(item => `<button class="send-item ${selected === item ? 'is-selected' : ''}" data-scene="${escapeHTML(item.id)}"><span translate="no">${escapeHTML(item.name)}</span>${item.id === scene?.id ? '<b>Active</b>' : ''}</button>`).join('')}
      </section>
      <section class="stack">
        ${selected ? `<form id="scene-edit" class="tool-card stack">
          <input type="text" aria-label="Scene name" name="name" value="${escapeHTML(selected.name)}" required>
          <textarea name="notes" placeholder="Scene notes">${escapeHTML(selected.notes)}</textarea>
          <div><button class="button-secondary primary">Save & activate scene</button></div>
        </form>
        <div class="tool-line">
          <button class="button-secondary" id="save-draft">Save draft</button>
          ${selected.draft ? '<button class="button-secondary" id="load-draft">Load draft</button>' : ''}
          <small id="draft-state"></small>
        </div>
        <h3>${messageMarkup('history', [takes.length])}</h3>
        ${takes.map(job => sceneTake(job, gallery)).join('') || '<p class="feature-empty">No jobs in this scene yet.</p>'}` : '<p class="feature-empty">Add your first scene.</p>'}
      </section>
    </div>`}`);
  on('submit', '#project-create', async form => {
    const data = await save({section: 'projects', name: form.elements.name.value});
    return open('projects', {project: data.projects[0].id});
  });
  on('change', '#project-select', el => open('projects', {project: el.value}));
  on('click', '#leave', () => choose(null));
  on('click', '#save-draft', async () => {
    const recipe = await ctx.draft();
    await save({section: 'scenes', id: selected.id, action: 'draft', recipe});
    if (signal.aborted) return;
    selected.draft = recipe;
    if (!q('#load-draft')) {
      const button = document.createElement('button');
      button.id = 'load-draft';
      button.className = 'button-secondary';
      q('#draft-state').before(button);
      setText(button, 'Load draft');
    }
    setText(q('#draft-state'), 'Draft saved.');
  });
  on('click', '#load-draft', () => {
    applyRecipe(selected.draft);
    choose(selected);
  });
  on('click', '[data-scene]', el => open('projects', {project: projectId, scene: el.dataset.scene}));
  on('submit', '#scene-create', async form => {
    const data = await save({section: 'scenes', project: projectId, name: form.elements.name.value});
    if (!signal.aborted) await open('projects', {project: projectId, scene: data.scenes[0].id});
  });
  on('submit', '#scene-edit', async form => {
    const data = await save({section: 'scenes', id: selected.id, project: projectId, ...Object.fromEntries(new FormData(form))});
    if (!signal.aborted) choose(data.scenes.find(item => item.id === selected.id));
  });
  on('click', '[data-send-key]', el => open('send', {item: gallery.find(item => item.key === el.dataset.sendKey)}));
  on('click', '[data-reuse]', async el => {
    const {recipe} = await request('/studio/recipe?' + new URLSearchParams({job: el.dataset.reuse}));
    if (!signal.aborted) {
      applyRecipe(recipe);
      choose(selected);
    }
  });
}

const canonical = name => name.replaceAll('\\', '/').toLowerCase();
export async function loras(ctx) {
  const {workflow, session, choices, icon, show, on, q, open, promptField, signal, store, close, renderForm, notifyMessage, options} = ctx;
  const results = await Promise.allSettled([workspace(), request('/studio/models')]);
  if (results[0].status === 'rejected') throw results[0].reason;
  if (signal.aborted) return;
  const {assets, loras} = results[0].value;
  const inventory = results[1].value?.models?.filter(item => item.type === 'loras') || [];
  const state = session();
  const flow = workflow();
  const slots = flow.fields.filter(field => field.role === 'lora');
  const byName = new Map(inventory.map(item => [canonical(item.name), item]));
  const installed = [...choices('LoraLoaderModelOnly', 'lora_name'), ...choices('LoraLoader', 'lora_name')];
  for (const name of installed.length ? installed : slots.map(slot => state.values[slot.key]).filter(Boolean)) {
    const key = canonical(name);
    byName.set(key, {...byName.get(key), name});
  }
  const entries = [...byName.values()].map(file => {
    const saved = loras.find(item => canonical(item.name) === canonical(file.name));
    const asset = assets.find(item => saved?.thumb && item.id === saved.thumb);
    return {strength: 1, trigger: '', models: '', ...file, ...saved, name: file.name, cover: asset?.url || file.cover};
  });
  const target = options.target || slots[0]?.key || 'stack';
  const selected = entries.find(item => item.name === options.edit);
  if (selected) {
    show('LoRA details', selected.name, `<form id="lora-meta" class="stack">
      <label>Trigger words<input type="text" name="trigger" value="${escapeHTML(selected.trigger)}"></label>
      <label>Compatible models<input type="text" name="models" value="${escapeHTML(selected.models)}" placeholder="MiniMax H3, Z-Image"></label>
      <label>Recommended strength<input type="number" step="any" name="strength" min="-100" max="100" value="${escapeHTML(selected.strength)}" required></label>
      <label>Thumbnail<input type="file" accept="image/*" name="cover"></label>
      <div><button class="button-secondary primary">Save</button> <button type="button" class="text-button" data-open="loras">Back</button></div>
    </form>`);
    on('submit', '#lora-meta', async form => {
      const {cover, ...fields} = Object.fromEntries(new FormData(form));
      const thumb = cover?.size ? (await addAsset(cover, 'LoRA')).id : selected.thumb;
      await save({section: 'loras', ...fields, thumb, name: selected.name, favorite: selected.favorite});
      if (!signal.aborted) await open('loras', {target});
    });
    return;
  }
  const modelNames = [...new Set(entries.flatMap(entry => entry.models.split(',').map(name => name.trim()).filter(Boolean)))];
  show('LoRA Browser', flow.title, `<div class="tool-line">
    <select id="lora-target">${slots.map(slot => `<option value="${escapeHTML(slot.key)}" ${slot.key === target ? 'selected' : ''}>${escapeHTML(slot.label)}</option>`).join('')}
      <option value="stack" ${flow.supportsStack ? '' : 'disabled'} ${target === 'stack' ? 'selected' : ''}>Add to stack</option></select>
    <label class="toggle"><input id="use-trigger" type="checkbox">Append trigger words</label>
    <button class="button-secondary" id="refresh-loras">Refresh</button>
    </div><div class="tool-line filter-row"><input type="search" id="lora-find" placeholder="Search LoRAs">
      <select id="model-filter"><option value="">All models</option>${modelNames.map(name => `<option value="${escapeHTML(name)}" translate="no">${escapeHTML(name)}</option>`).join('')}</select>
      <label class="toggle"><input id="fav-only" type="checkbox">Favorites only</label>
    </div><div class="gallery-grid" id="lora-grid"></div>`);
  let limit = 36;
  function list() {
    const query = q('#lora-find').value.toLowerCase();
    const filter = q('#model-filter').value;
    const visible = entries.filter(item => (item.name + ' ' + item.trigger + ' ' + item.models).toLowerCase().includes(query) &&
      (!filter || item.models.split(',').some(tag => tag.trim() === filter)) && (!q('#fav-only').checked || item.favorite));
    patchHTML(q('#lora-grid'), visible.slice(0, limit).map(item => loraCard(item, icon)).join('') + (visible.length > limit ? '<button id="more-loras" class="button-secondary">Show more</button>' : '') ||
      '<p class="feature-empty">No matching LoRAs.</p>');
  }
  list();
  const entryFor = el => entries.find(item => item.name === el.closest('article').dataset.name);
  on('input', '#lora-find,#model-filter,#fav-only', list);
  on('click', '#more-loras', () => {
    limit += 36;
    list();
  });
  on('click', '#refresh-loras', async () => {
    await ctx.refreshModels();
    await request('/studio/models?refresh=1');
    await open('loras', {target: q('#lora-target').value});
  });
  on('click', '[data-edit]', el => open('loras', {edit: entryFor(el).name, target: q('#lora-target').value}));
  on('click', '[data-fav]', async el => {
    const item = entryFor(el);
    await save({...item, section: 'loras', favorite: !item.favorite});
    item.favorite = !item.favorite;
    if (!signal.aborted) list();
  });
  on('click', '[data-use]', el => {
    const item = entryFor(el);
    const key = q('#lora-target').value;
    if (key === 'stack') {
      if (!flow.supportsStack) throw new Error('Choose a workflow with a model loader.');
      if (state.stack.length >= 12) throw new Error('Choose up to 12 additional LoRAs.');
      state.stack.push({name: item.name, strength: item.strength});
    } else {
      applyLora(flow, state.values, key, item);
    }
    const field = promptField();
    if (item.trigger && q('#use-trigger').checked && field && !state.values[field.key].includes(item.trigger)) {
      state.values[field.key] = [state.values[field.key], item.trigger].filter(Boolean).join(', ');
    }
    state.details.lora = true;
    store();
    renderForm();
    close();
    notifyMessage('loraAdded', item.name);
  });
}

function bytes(n) {
  if (n == null) return '—';
  return n > 1024 ** 3 ? (n / 1024 ** 3).toFixed(2) + ' GiB' : (n / 1024 ** 2).toFixed(1) + ' MiB';
}
export async function models({show, on, options, open, q, signal, refreshModels}) {
  const {models, hasFolder} = await request('/studio/models' + (options.refresh ? '?refresh=1' : ''));
  if (signal.aborted) return;
  const types = [...new Set(models.map(file => file.type))].sort();
  show('Model Manager', hasFolder ? 'Sizes refer to files found on disk.' : 'Set STUDIO_MODELS_DIR to your ComfyUI models folder for file sizes.', `
    <div class="tool-line"><input type="search" placeholder="Search models"><select id="model-type"><option value="">All models</option>
    ${types.map(type => `<option value="${escapeHTML(type)}">${escapeHTML(type)}</option>`).join('')}</select>
    <button class="button-secondary" id="models-refresh">Refresh</button></div>
    <p class="summary"></p><div class="model-list"></div>`);
  function draw() {
    const search = q('input[type=search]').value.toLowerCase();
    const type = q('#model-type').value;
    const visible = models.filter(model => model.name.toLowerCase().includes(search) && (!type || model.type === type));
    setMessage(q('.summary'), 'files', visible.length, bytes(hasFolder ? visible.reduce((n, file) => n + (file.size || 0), 0) : null));
    patchHTML(q('.model-list'), visible.map(file => `<div class="tool-line" data-render-key="${escapeHTML(JSON.stringify([file.type, file.name]))}"><span class="grow" translate="no">${escapeHTML(file.name)}</span>
      <small>${escapeHTML(file.type)}</small><b>${bytes(file.size)}</b></div>`).join(''));
  }
  draw();
  on('input', 'input[type=search],#model-type', draw);
  on('click', '#models-refresh', async () => {
    await refreshModels().catch(error => reportFailure('Refresh model inventory', error));
    await open('models', {refresh: true});
  });
}

export async function statistics({show, signal}) {
  const {days} = await request('/studio/statistics');
  if (signal.aborted) return;
  const sum = key => days.some(row => row[key] != null) ? days.reduce((total, row) => total + (row[key] || 0), 0) : null;
  const time = value => value == null ? '—' : elapsed(value);
  const stats = [['Jobs', sum('jobs') || 0], ['Outputs', sum('outputs') || 0], ['Execution time', time(sum('duration'))], ['GPU busy (est.)', time(sum('gpu'))]];
  show('Statistics', 'Saved Studio jobs. GPU time is estimated from device utilization during sampling intervals. Missing measurements are excluded.', `
    <div class="summary-cards">${stats.map(([title, value]) => `<div class="tool-card"><small>${title}</small><strong>${escapeHTML(value)}</strong></div>`).join('')}</div>
    <div class="stat-table"><table><thead><tr><th>Date</th>${stats.map(([title]) => `<th>${title}</th>`).join('')}</tr></thead>
    <tbody>${days.map(day => `<tr><td>${escapeHTML(day.day)}</td><td>${escapeHTML(day.jobs)}</td><td>${escapeHTML(day.outputs)}</td><td>${time(day.duration)}</td><td>${time(day.gpu)}</td></tr>`).join('')}</tbody></table></div>`);
}
