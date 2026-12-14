// SPDX-License-Identifier: MIT
//
// Copyright (c) 2026 SOLRICKS
//

import { escapeHTML } from './html.js';
import { messageMarkup } from './locale.js';
import { reportFailure } from './diagnostics.js';
import { request, post } from './studio-client.js';

export async function workflows({show, q, on, icon, sync, open, signal, config, refreshModels, options}) {
  const data = await request('/studio/workflows' + (options.refresh ? '?refresh=1' : ''));
  if (signal.aborted) return;
  if (data.version !== config.version) await sync();
  show('Workflow Manager', 'Add ComfyUI JSON files here or copy them into workflows.', `
    <div class="tool-line"><label class="dropzone" id="drop-json">${icon('upload')}<span>Drop JSON here or choose a file</span>
      <input type="file" accept=".json,application/json" multiple hidden></label>
      <button class="button-secondary" id="scan">${icon('reset')}Rescan</button></div>
    <div class="stack workflow-list">
    ${data.entries.map(item => {
      const warnings = [
        ...(item.missingNodes || []).map(node => messageMarkup('missingNode', [node])),
        ...(item.missingModels || []).map(model => messageMarkup('missingModel', [model]))
      ];
      return `<article class="tool-card" data-render-key="${escapeHTML(item.id)}" data-id="${escapeHTML(item.id)}">
        <div class="tool-line"><div class="grow"><strong>${escapeHTML(item.title)}</strong><small>${escapeHTML(item.name)}</small></div>
        ${item.error ? '' : `<button class="button-secondary" data-edit>${icon('sliders')}Edit</button>
        <label class="toggle"><input type="checkbox" data-enable ${item.enabled ? 'checked' : ''} aria-label="${escapeHTML(item.title)}"></label>`}</div>
        ${item.error ? `<p class="warn">${messageMarkup('legacy', [item.error])}</p>` : ''}
        ${!item.error && !item.outputIds.length ? '<p class="warn">Select an output to enable this workflow.</p>' : ''}
        ${warnings.length ? `<details><summary>${messageMarkup('dependencies', [warnings.length])}</summary>
          ${warnings.map(markup => `<small>${markup}</small>`).join('')}</details>` :
          !item.error ? `<small>${item.checked ? 'No missing dependencies detected' : 'Connect ComfyUI to check dependencies.'}</small>` : ''}
      </article>`;
    }).join('')}</div>`);
  async function upload(file, edit = true) {
    if (!file) return;
    if (file.size > 16 * 1024 * 1024) throw new Error('JSON limit is 16 MiB.');
    const graph = JSON.parse(await file.text());
    const result = await post('/studio/workflows/import', {name: file.name, graph});
    await sync();
    if (edit && !signal.aborted) await open('editWorkflow', {id: result.id});
  }
  async function importFiles(files) {
    for (const file of files) await upload(file, false);
    await sync();
    if (!signal.aborted) await open('workflows');
  }
  on('change', '#drop-json input', el => importFiles(el.files));
  on('dragover', '#drop-json', el => el.classList.add('active'));
  on('dragleave', '#drop-json', el => el.classList.remove('active'));
  on('drop', '#drop-json', (el, event) => {
    el.classList.remove('active');
    return importFiles(event.dataTransfer.files);
  });
  on('click', '#scan', async () => {
    await refreshModels().catch(error => reportFailure('Refresh model inventory', error));
    if (!signal.aborted) await open('workflows', {refresh: true});
  });
  on('click', '[data-edit]', el => open('editWorkflow', {id: el.closest('article').dataset.id}));
  on('change', '[data-enable]', async el => {
    el.disabled = true;
    try {
      await post('/studio/workflows', {id: el.closest('article').dataset.id, enabled: el.checked});
      await sync();
    } catch (error) { el.checked = !el.checked; throw error; }
    finally { el.disabled = false; }
  });
}

export async function editWorkflow({show, q, on, options, open, signal, sync, dialog}) {
  const {id} = options;
  const {entries} = await request('/studio/workflows');
  const item = entries.find(entry => entry.id === id);
  if (!item || item.error) throw new Error('Invalid workflow.');
  const info = await request('/studio/workflows/details?id=' + encodeURIComponent(id));
  if (signal.aborted) return;
  const optionsFor = (list, chosen) => list.map(option => {
    const [value, name] = Array.isArray(option) ? option : [option, option];
    return `<option value="${escapeHTML(value)}" ${chosen === value ? 'selected' : ''}>${escapeHTML(name)}</option>`;
  }).join('');
  const field = (name, title) => `<label>${title}<input name="${name}" type="text" maxlength="120" value="${escapeHTML(item[name])}" required></label>`;
  const roles = [['prompt', 'Prompt'], ['model', 'Model'], ['lora', 'LoRA'], ['image', 'Image upload'], ['audio', 'Audio upload'], ['video', 'Video upload']];
  const rows = item.custom ? info.candidates.map(entry => {
    const saved = info.mapping[entry.key];
    const list = [['settings', 'Settings'], ['advanced', 'Advanced'], ['output', 'Output'], ['hidden', 'Hidden']];
    if (typeof entry.value === 'string') list.unshift(...roles);
    if (typeof entry.value === 'number') list.unshift(['seed', 'Seed'], ['strength', 'LoRA strength']);
    const role = saved?.role || entry.role;
    return `<div class="map-row" data-key="${escapeHTML(entry.key)}">
      <div class="grow"><strong>${escapeHTML(entry.node)}</strong><small>${escapeHTML(entry.name)} · ${escapeHTML(entry.target.index)} · ${escapeHTML(String(entry.value).slice(0, 75))}</small></div>
      <input type="text" aria-label="Field label" value="${escapeHTML(saved?.label || entry.label)}">
      <select aria-label="Role">${optionsFor(list, role)}</select>
      <label class="toggle" ${['image', 'audio', 'video'].includes(role) ? '' : 'hidden'}><input type="checkbox" ${saved?.required === false ? '' : 'checked'}>Required</label>
    </div>`;
  }).join('') : '';
  show('Workflow settings', item.name, `<form id="mapping" class="stack">
    <div class="fields">
      ${field('title', 'Menu title') + field('model', 'Model')}
      <label>Category<select name="section">${optionsFor([['video', 'Video generation'], ['image', 'Image generation'], ['tools', 'Video tools'], ['audio', 'Audio']], item.section)}</select></label>
      <label>Icon<select name="icon">${optionsFor([['', 'Default'], 'video', 'image', 'layers', 'crop', 'motion', 'reference', 'compare', 'sparkle', 'chip', 'file'], item.icon)}</select></label>
      <label>Output type<select name="output" ${item.custom ? '' : 'disabled'}>${optionsFor([['image', 'Image'], ['video', 'Video'], ['audio', 'Audio']], item.output)}</select></label>
      <label>Description<input type="text" name="description" value="${escapeHTML(item.description)}"></label>
    </div>
    ${item.custom ? `<details class="tool-card" ${!item.outputIds.length ? 'open' : ''}><summary>${messageMarkup('outputNodes', [item.outputIds.join(', ') || '—'])}</summary>
      <div class="fields">${info.outputs.map(out => `<label class="toggle"><input type="checkbox" name="outputIds" value="${escapeHTML(out.id)}" ${item.outputIds.map(String).includes(out.id) ? 'checked' : ''}>${escapeHTML(out.title)} #${escapeHTML(out.id)}</label>`).join('')}</div></details>
      <div class="tool-line"><h3>Input mapping</h3><input type="search" id="map-search" placeholder="Search fields"></div>
      <div class="mappings">${rows || '<small>No editable fields found.</small>'}</div>` : ''}
    <div class="tool-line sticky-buttons"><label class="toggle"><input type="checkbox" name="enabled" ${item.enabled || !item.outputIds.length ? 'checked' : ''}>Enabled</label>
      <button type="button" data-open="workflows" class="text-button">Back</button><button class="button-secondary primary">Save workflow</button></div>
  </form>`);
  on('input', '#map-search', el => {
    for (const row of dialog.querySelectorAll('.map-row')) {
      row.hidden = !(row.firstElementChild.textContent + ' ' + row.querySelector('input').value).toLowerCase().includes(el.value.toLowerCase());
    }
  });
  on('change', '.map-row select', el => {
    el.nextElementSibling.hidden = !['image', 'audio', 'video'].includes(el.value);
  });
  on('submit', '#mapping', async form => {
    const data = new FormData(form);
    const changes = {id, ...Object.fromEntries(data), enabled: data.has('enabled')};
    if (item.custom) {
      changes.outputIds = data.getAll('outputIds');
      changes.mapping = {};
      for (const row of dialog.querySelectorAll('.map-row')) {
        changes.mapping[row.dataset.key] = {
          label: row.querySelector('input[type=text]').value, role: row.querySelector('select').value,
          required: row.querySelector('input[type=checkbox]').checked
        };
      }
    }
    await post('/studio/workflows', changes);
    await sync();
    if (!signal.aborted) await open('workflows');
  });
}
