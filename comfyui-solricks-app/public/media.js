// SPDX-License-Identifier: MIT
//
// Copyright (c) 2026 SOLRICKS
//

import { escapeHTML } from './html.js';
import { patchHTML, replaceHTML, setText, setMessage, setButtonBusy } from './dom.js';
import { mediaUrl, requireMediaUrl } from './urls.js';
import { post, request } from './studio-client.js';

export function thumbnail(item, controls = false) {
  const url = escapeHTML(mediaUrl(item.url));
  if (item.kind === 'image') return `<img src="${url}" alt="" loading="lazy">`;
  if (item.kind === 'video') return `<video muted playsinline preload="metadata" ${controls ? 'controls' : ''} src="${url}#t=0.1"></video>`;
  return `<audio controls preload="none" src="${url}"></audio>`;
}

export function addAsset(file, category) {
  return request('/studio/assets?' + new URLSearchParams({name: file.name, category}), {method: 'POST', body: file});
}

export async function uploadAssets(files, category, {upload = addAsset, signal, onProgress = () => {}} = {}) {
  const failures = [];
  let uploaded = 0;
  let items;

  for (const [index, file] of files.entries()) {
    if (signal?.aborted) break;
    onProgress(index + 1, files.length);
    try {
      const result = await upload(file, category);
      items = result.assets;
      uploaded++;
    } catch (error) {
      failures.push({name: file.name, message: error.message || String(error)});
    }
  }

  return {uploaded, failures, items};
}

async function mediaFile(item) {
  const response = await fetch(requireMediaUrl(item.url));
  if (!response.ok) throw new Error('Media unavailable.');
  const blob = await response.blob();
  return new File([blob], item.name || item.filename, {type: blob.type});
}

async function lastFrame(item) {
  const url = requireMediaUrl(item.url);
  const video = document.createElement('video');
  video.muted = true;
  video.preload = 'auto';
  function wait(event) {
    return new Promise((resolve, reject) => {
      const controller = new AbortController();
      const done = error => {
        clearTimeout(timer);
        controller.abort();
        if (error) reject(new Error('Could not decode video. Try an MP4 or WebM clip.'));
        else resolve();
      };
      const timer = setTimeout(() => done(true), 20000);
      video.addEventListener(event, () => done(false), {signal: controller.signal});
      video.addEventListener('error', () => done(true), {signal: controller.signal});
    });
  }
  try {
    const loaded = wait('loadeddata');
    video.src = url;
    await loaded;
    if (!Number.isFinite(video.duration) || !video.videoWidth) throw new Error('Could not read video duration.');
    const sought = wait('seeked');
    video.currentTime = Math.max(0, video.duration - 0.001);
    await sought;
    const canvas = document.createElement('canvas');
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    canvas.getContext('2d').drawImage(video, 0, 0);
    const blob = await new Promise(resolve => canvas.toBlob(resolve, 'image/png'));
    if (!blob) throw new Error('Could not capture a frame.');
    return new File([blob], 'last-frame.png', {type: 'image/png'});
  } finally {
    video.removeAttribute('src');
    video.load();
  }
}

async function place(ctx, item, workflow, entry, frame = false) {
  const file = await (frame ? lastFrame(item) : mediaFile(item));
  if (ctx.signal.aborted) return;
  ctx.openMedia(workflow, entry, file);
  ctx.close();
  ctx.notifyMessage('sourceReady', workflow.title, entry.label);
}

export function send(ctx) {
  const {options, selected, config, icon, show, on, open, applyRecipe, session, workflow, run, close, store, renderForm, signal} = ctx;
  const item = options.item || selected();
  if (!item) throw new Error('Media unavailable.');
  const destinations = [];
  for (const flow of config.workflows) {
    for (const entry of flow.media) {
      if (entry.kind === item.kind) destinations.push({flow, entry});
    }
  }
  const hasSeed = config.workflows.find(flow => flow.id === item.workflowId)?.fields.some(field => field.seed);
  const i2v = config.workflows.find(flow => flow.id === 'h3-image');
  const primary = {'h3-image': 'Animate image', 'h3-upscale': 'Upscale video', 'h3-reference': 'Use as reference', compare: 'Compare videos'};
  const action = (id, glyph, title, info = '') => `<button data-send="${escapeHTML(id)}" class="send-item">${icon(glyph)}<span>${escapeHTML(title)}${info ? `<small>${escapeHTML(info)}</small>` : ''}</span>${icon('arrow')}</button>`;
  show('Send to', item.name, `<div class="stack">
    <div class="mini-preview">${thumbnail(item, true)}</div>
    ${item.kind === 'video' && i2v ? action('last', 'image', 'Use last frame', 'Image to Video') : ''}
    ${destinations.map(({flow, entry}, i) => action(i, flow.icon || flow.output, primary[flow.id] || flow.title, entry.label)).join('')}
    ${item.jobId && hasSeed && item.canReuse !== false ? action('vary', 'sparkle', 'Generate variation', 'Queue with a new seed') : ''}
    ${item.kind !== 'audio' ? action('wipe', 'compare', 'Before / After') : ''}
    ${!item.id ? action('asset', 'reference', 'Save to Asset Library') : ''}
  </div>`);
  on('click', '[data-send]', async button => {
    const id = button.dataset.send;
    if (id === 'last') return place(ctx, item, i2v, i2v.media.find(slot => slot.kind === 'image'), true);
    if (id === 'wipe') return open('compare', {item});
    if (id === 'asset') {
      await addAsset(await mediaFile(item), 'Reference');
      return open('assets');
    }
    if (id === 'vary') {
      const {recipe} = await request('/studio/recipe?job=' + encodeURIComponent(item.jobId));
      if (signal.aborted) return;
      const target = config.workflows.find(entry => entry.id === recipe.workflowId);
      if (!target?.fields.some(field => field.seed)) throw new Error('This workflow has no seed control.');
      applyRecipe(recipe);
      session().values['random-seed'] = true;
      store();
      renderForm();
      close();
      await run({count: 1});
      return;
    }
    const {flow, entry} = destinations[Number(id)];
    await place(ctx, item, flow, entry);
  });
}

function assetCard(item, choosingSource) {
  return `<article class="gallery-card" data-render-key="${escapeHTML(item.id)}">
      <div class="asset-thumb">${thumbnail(item, true)}</div><div class="gallery-card-body">
        <strong translate="no" title="${escapeHTML(item.name)}">${escapeHTML(item.name)}</strong><small translate="no">${escapeHTML(item.category)}</small>
        <button data-use="${escapeHTML(item.id)}" class="button-secondary">${choosingSource ? 'Use' : 'Send to'}</button>
      </div></article>`;
}

export async function assets(ctx) {
  const {show, q, on, open, options, workflow, signal, icon} = ctx;
  let {assets:items} = await request('/studio/workspace');
  if (signal.aborted) return;
  const slot = workflow().media.find(entry => String(entry.nodeId) === options.slot);
  function categoryOptions() {
    const categories = [...new Set(items.map(item => item.category))];
    return {
      suggestions: [...new Set(['Character', 'Product', 'Audio', 'Reference', ...categories])]
        .map(value => `<option value="${escapeHTML(value)}"></option>`).join(''),
      filter: '<option value="">All categories</option>' + categories
        .map(value => `<option value="${escapeHTML(value)}" translate="no">${escapeHTML(value)}</option>`).join('')
    };
  }
  const categories = categoryOptions();
  show('Asset Library', slot ? slot.label : 'Keep reusable characters, products, audio and references on this PC.', `
    <form class="tool-line" id="asset-add">
      <input type="text" name="category" placeholder="Category" list="asset-categories" value="Reference" required>
      <datalist id="asset-categories">${categories.suggestions}</datalist>
      <input type="file" multiple required accept="image/*,audio/*,video/*" name="files">
      <button class="button-secondary primary">${icon('upload')}Add files</button>
    </form>
    <div class="tool-line filter-row"><input type="search" placeholder="Search assets"><select>
      ${categories.filter}
    </select></div><div class="gallery-grid" id="asset-grid"></div>`);
  function refresh() {
    const query = q('.filter-row input').value.toLowerCase();
    const category = q('.filter-row select').value;
    const chosen = items.filter(item => (!slot || item.kind === slot.kind) && (!category || item.category === category) && item.name.toLowerCase().includes(query));
    patchHTML(q('#asset-grid'), chosen.map(item => assetCard(item, Boolean(slot))).join('') || '<p class="feature-empty">No matching assets.</p>');
  }
  refresh();
  on('input', '.filter-row input,.filter-row select', refresh);
  on('submit', '#asset-add', async form => {
    const data = new FormData(form);
    const button = form.querySelector('button');
    const files = data.getAll('files');
    const fileInput = form.elements.namedItem('files');
    const categoryInput = form.elements.namedItem('category');
    setButtonBusy(button, true);
    fileInput.disabled = true;
    categoryInput.disabled = true;
    try {
      const result = await uploadAssets(files, data.get('category'), {
        signal, onProgress: (index, total) => setText(button, index + ' / ' + total)
      });
      if (signal.aborted) return;
      if (result.items) {
        items = result.items;
        const categories = categoryOptions();
        const filter = q('.filter-row select');
        const selection = filter.value;
        patchHTML(q('#asset-categories'), categories.suggestions);
        patchHTML(filter, categories.filter);
        filter.value = selection;
        refresh();
      }
      fileInput.value = '';
      if (result.failures.length) {
        const details = result.failures.map(({name, message}) => name + ': ' + message).join('; ');
        setMessage(q('.dialog-error'), 'assetUploadFailures', result.uploaded, files.length, details);
      }
    } finally {
      setButtonBusy(button, false);
      fileInput.disabled = false;
      categoryInput.disabled = false;
      replaceHTML(button, icon('upload') + 'Add files');
    }
  });
  on('click', '[data-use]', el => {
    const item = items.find(file => file.id === el.dataset.use);
    return slot ? place(ctx, item, workflow(), slot) : open('send', {item});
  });
}

const videoExtensions = new Set(['mp4', 'm4v', 'mov', 'webm', 'mkv', 'avi', 'mpg', 'mpeg', 'ogv']);
const imageExtensions = new Set(['png', 'jpg', 'jpeg', 'webp', 'gif', 'avif', 'bmp']);

export function localMediaKind(file) {
  const type = (file.type || '').toLowerCase();
  if (type.startsWith('video/')) return 'video';
  if (type.startsWith('image/')) return 'image';
  if (type.startsWith('audio/')) return null;
  const extension = file.name.split('.').at(-1).toLowerCase();
  if (videoExtensions.has(extension)) return 'video';
  if (imageExtensions.has(extension)) return 'image';
  return null;
}

function comparePicker(items, sources, i, title) {
  return `<label>${title}
    <select data-side="${i}"><option value="">Select file</option>
      ${items.map((item, index) => `<option value="${index}" translate="no" ${sources[i] === item ? 'selected' : ''}>${escapeHTML(item.name)}</option>`).join('')}
    </select><input type="file" data-local="${i}" accept="image/*,video/*,.mkv"></label>`;
}

function comparisonStage(sources) {
  return `<div class="wipe" style="--wipe:50%">
      ${sources.map((item, i) => `<div class="wipe-media side-${i}">${item.kind === 'video' ?
        `<video preload="auto" playsinline muted src="${escapeHTML(mediaUrl(item.url))}"></video>` : `<img alt="" src="${escapeHTML(mediaUrl(item.url))}">`}</div>`).join('')}
      <i></i><input type="range" min="0" max="100" value="50" aria-label="Compare"></div>`;
}

export async function compare({show, on, q, options, signal, fail}) {
  const results = await Promise.allSettled([request('/studio/gallery'), request('/studio/workspace')]);
  if (signal.aborted) return;
  const items = [options.item, ...(results[0].value?.items || []), ...(results[1].value?.assets || [])]
    .filter(item => item && ['video', 'image'].includes(item.kind));
  const sources = [options.item, null];
  const local = new Set();
  show('Before / After', 'Drag the divider to compare images or synchronized videos.', `
    <div class="fields">${comparePicker(items, sources, 0, 'Before')}${comparePicker(items, sources, 1, 'After')}</div>
    <div id="wipe-stage"></div><div id="play-line" class="tool-line" hidden>
      <button class="button-secondary" id="play">Play</button>
      <input type="range" min="0" max="1000" value="0" aria-label="Timeline"></div>`);
  let videos = [];
  let animation;
  const duration = () => Math.min(...videos.map(video => video.duration));
  function pause() {
    cancelAnimationFrame(animation);
    videos.forEach(video => video.pause());
    if (!signal.aborted) setText(q('#play'), 'Play');
  }
  signal.addEventListener('abort', () => {
    pause();
    local.forEach(url => URL.revokeObjectURL(url));
  });
  function update() {
    pause();
    videos = [];
    q('#play-line').hidden = true;
    q('#play-line input').value = 0;
    if (!sources.every(Boolean)) {
      replaceHTML(q('#wipe-stage'), '<p class="feature-empty">Choose two files.</p>');
      return;
    }
    replaceHTML(q('#wipe-stage'), comparisonStage(sources));
    videos = Array.from(q('#wipe-stage').querySelectorAll('video'));
    q('#play-line').hidden = !videos.length;
    videos.forEach(video => video.addEventListener('ended', pause, {signal}));
    for (const media of q('#wipe-stage').querySelectorAll('img,video')) {
      media.addEventListener('error', () => {
        if (!media.isConnected || signal.aborted) return;
        pause();
        fail(new Error(media.tagName === 'VIDEO'
          ? 'Could not decode video. Try an MP4 or WebM clip.'
          : 'Could not decode image.'));
      }, {signal});
    }
  }
  update();
  function setSource(side, source) {
    const previous = sources[side];
    sources[side] = source;
    update();
    if (local.delete(previous?.url)) URL.revokeObjectURL(previous.url);
  }
  on('change', '[data-side]', el => {
    el.nextElementSibling.value = '';
    setSource(el.dataset.side, items[el.value]);
  });
  on('change', '[data-local]', el => {
    const file = el.files[0];
    if (!file) return;
    const kind = localMediaKind(file);
    if (!kind) {
      el.value = '';
      throw new Error('Choose a supported image or video file.');
    }
    const url = URL.createObjectURL(file);
    local.add(url);
    el.previousElementSibling.value = '';
    setSource(el.dataset.local, {kind, url});
  });
  on('input', '.wipe input', el => el.parentElement.style.setProperty('--wipe', el.value + '%'));
  on('input', '#play-line input', el => {
    if (Number.isFinite(duration())) videos.forEach(video => {video.currentTime = duration() * el.value / 1000;});
  });
  function follow() {
    if (signal.aborted || !videos.length) return;
    const time = videos[0].currentTime;
    if (time >= duration() || videos[0].ended) return pause();
    if (videos[1] && Math.abs(videos[1].currentTime - time) > 0.09) videos[1].currentTime = time;
    if (Number.isFinite(duration())) q('#play-line input').value = Math.round(1000 * time / duration());
    animation = requestAnimationFrame(follow);
  }
  on('click', '#play', async button => {
    if (!videos[0].paused) return pause();
    if (videos[0].currentTime >= duration() - 0.02) videos.forEach(video => {video.currentTime = 0;});
    try {
      await Promise.all(videos.map(video => video.play()));
      setText(button, 'Pause');
      follow();
    } catch (error) {pause();fail(error);}
  });
}
