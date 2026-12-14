// SPDX-License-Identifier: MIT
//
// Copyright (c) 2026 SOLRICKS
//

import { escapeHTML } from './html.js';
import { patchHTML, setText, setMessage, setButtonBusy } from './dom.js';
import { messageMarkup } from './locale.js';
import { readLocal } from './diagnostics.js';
import { request } from './studio-client.js';
import { thumbnail } from './media.js';
import { parseSeed, seedLimits, seedSeries } from './seeds.js';

function seedsFor(value, base, field) {
  const words = value.trim().split(/[,\s]+/).filter(Boolean);
  if (!words.length) return [base];
  const seeds = words.map(word => parseSeed(word, field));
  return [...new Set(seeds)];
}

export function batchPromptValues(input, split, initial) {
  const original = String(initial ?? '').trim();
  if ((!split || !/[\r\n]/.test(input.trim())) && input.trim() === original) return [null];
  const lines = split ? input.split(/\r?\n/) : [input];
  return lines.map(line => line.trim()).filter(Boolean);
}

export function batch({show, on, q, signal, workflow, session, promptField, run, open, options}) {
  const prompt = promptField();
  const seed = workflow().fields.find(field => field.seed);
  const values = session().values;
  const initialPrompt = prompt ? values[prompt.key] : null;
  const range = seed ? seedLimits(seed) : null;
  let base = range?.min ?? 0;
  if (seed) {
    try {
      base = parseSeed(values[seed.key], seed);
    } catch {
      base = range.min;
    }
  }
  const matrixSeeds = seed ? seedSeries(seed, base, Math.min(4, range.max - base + 1)) : [];
  const defaults = options.matrix ? matrixSeeds.join(', ') : '';
  const available = prompt || seed;
  show(options.matrix ? 'Seed Matrix' : 'Batch Generator', workflow().title,
    `<form id="batch-form" class="stack">
      ${prompt ? `<label>Prompts <textarea name="prompts"${seed ? '' : ' required'}>${escapeHTML(initialPrompt)}</textarea></label>
        <small>Leave the prompt unchanged to keep Advanced prompt edits.</small>
        <label class="toggle"><input type="checkbox" name="split" ${!options.matrix && !String(initialPrompt).includes('\n') ? 'checked' : ''}>One prompt per line</label>` : ''}
      ${seed ? `<label>Seeds<input name="seeds" type="text" value="${defaults}" placeholder="${matrixSeeds.join(', ')}"></label>
        <small>Separate seeds with commas. Leave blank to use current seed settings.</small>` : ''}
      ${available ? `<div class="tool-line"><span class="grow" id="batch-count"></span><button class="button-secondary primary" id="queue-batch">Queue batch</button></div>` :
        '<p class="feature-empty">Choose a workflow with a prompt or seed.</p>'}
      <div><button class="text-button" type="button" data-open="matrix">Previous batches</button></div>
    </form>`);
  if (!available) return;
  function plan() {
    const data = new FormData(q('#batch-form'));
    let prompts = [null];
    if (prompt) {
      const input = data.get('prompts');
      prompts = batchPromptValues(input, data.has('split'), initialPrompt);
    }
    const seeds = seed ? seedsFor(data.get('seeds'), null, seed) : [null];
    if (!prompts.length || prompts.length * seeds.length > 64) throw new Error('Choose between 1 and 64 jobs.');
    return prompts.flatMap(text => seeds.map(value => ({
      ...(prompt && text !== null ? {[prompt.key]: text} : {}),
      ...(seed && value !== null ? {[seed.key]: value, 'random-seed': false} : {})
    })));
  }
  function update() {
    if (q('#queue-batch').dataset.working) return;
    try {
      setMessage(q('#batch-count'), 'jobs', plan().length);
      q('#queue-batch').disabled = false;
    } catch (error) {
      q('#queue-batch').disabled = true;
      setMessage(q('#batch-count'), 'legacy', error.message);
    }
  }
  on('input', '#batch-form', update);
  update();
  on('submit', '#batch-form', async form => {
    const id = crypto.randomUUID();
    const rows = plan();
    const button = form.querySelector('#queue-batch');
    setButtonBusy(button, true);
    setText(button, 'Preparing workflow…');
    try {
      await run({propagate: true, rows, batch: id});
      if (!signal.aborted) await open('matrix', {id});
    } finally {
      setButtonBusy(button, false);
      setText(button, 'Queue batch');
      if (!signal.aborted) update();
    }
  });
}

export async function matrix({show, q, on, open, options, signal, fail, applyRecipe, close, scheduler}) {
  show('Seed Matrix', '', `<div class="tool-line"><select id="batches" aria-label="Previous batches"></select>
    <button class="button-secondary primary" id="matrix-new">New matrix</button></div>
    <div id="matrix-grid" class="gallery-grid"></div>`);
  let current = options.id || readLocal('solricks-batch');
  let items = [];
  let signature;
  let reading = false;
  async function refresh() {
    if (reading || signal.aborted) return;
    reading = true;
    try {
      const {jobs} = await request('/studio/jobs');
      if (signal.aborted) return;
      const groups = [...new Set(jobs.map(job => job.batch).filter(Boolean))];
      if (!groups.includes(current)) current = groups[0];
      const members = jobs.filter(job => current && job.batch === current).reverse();
      const key = JSON.stringify([current, groups, members]);
      if (signature === key) return;
      const gallery = await request('/studio/gallery');
      if (signal.aborted) return;
      signature = key;
      items = gallery.items;
      patchHTML(q('#batches'), groups.map(id => {
        const job = jobs.find(job => job.batch === id);
        return `<option value="${escapeHTML(id)}" ${current === id ? 'selected' : ''}>${escapeHTML(job.model)} · ${new Date(job.createdAt).toLocaleString()} · ${escapeHTML(id.slice(0, 6))}</option>`;
      }).join(''));
      q('#batches').hidden = !groups.length;
      patchHTML(q('#matrix-grid'), members.map(job => {
        const item = items.find(file => file.jobId === job.id);
        return `<article class="gallery-card" data-render-key="${escapeHTML(job.id)}"><div class="asset-thumb">${item ? thumbnail(item, true) : escapeHTML(job.status)}</div>
          <div class="gallery-card-body"><strong>${job.seed != null ? 'Seed ' + escapeHTML(job.seed) : escapeHTML(job.model)}</strong><small>${messageMarkup('legacy', [job.error || job.status])}</small>
          <div><button data-load="${escapeHTML(job.id)}" class="text-button">Reuse settings</button>
          ${item ? `<button class="text-button" data-send-job="${escapeHTML(job.id)}">Send to</button>` : ''}</div></div></article>`;
      }).join('') || '<p class="feature-empty">No batches yet. Create a new matrix to compare seeds.</p>');
    } finally {
      reading = false;
    }
  }
  on('change', '#batches', el => {
    current = el.value;
    return refresh();
  });
  on('click', '#matrix-new', () => open('batch', {matrix: true}));
  on('click', '[data-send-job]', el => open('send', {item: items.find(item => item.jobId === el.dataset.sendJob)}));
  on('click', '[data-load]', async el => {
    const {recipe} = await request('/studio/recipe?' + new URLSearchParams({job: el.dataset.load}));
    if (!signal.aborted) {
      applyRecipe(recipe);
      close();
    }
  });
  await refresh();
  if (!signal.aborted) {
    scheduler.schedule('Refresh seed matrix', () => refresh().catch(fail), {interval: 3500, signal});
  }
}
