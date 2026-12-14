// SPDX-License-Identifier: MIT
//
// Copyright (c) 2026 SOLRICKS
//

import { escapeHTML } from './html.js';
import { messageMarkup } from './locale.js';
const frames = new WeakMap();
const running = new Map();

export function stopPreview(job) {
  if (!job) return;
  if (frames.has(job)) URL.revokeObjectURL(frames.get(job));
  frames.delete(job);
  running.delete(job.id);
}

export function elapsed(ms) {
  const seconds = Math.max(0, Math.floor(ms / 1000));
  return [Math.floor(seconds / 3600), Math.floor(seconds / 60) % 60, seconds % 60]
    .slice(seconds < 3600 ? 1 : 0).map(n => String(n).padStart(2, '0')).join(':');
}

export function livePanel(job, client) {
  if (!job || job.status !== 'running') return '';
  const frame = frames.get(job);
  const p = job.progress;
  const percent = p?.max > 0 ? Math.min(100, Math.round(100 * p.value / p.max)) : null;
  const elapsedTime = job.started ? elapsed(Date.now() - job.started) : '—';
  const remaining = job.estimate ? elapsed(job.estimate - Date.now()) : '—';
  const stage = !client && job.stage ? job.stage : 'Rendering on your GPU';
  const progress = percent != null ? `style="width:${percent}%"` : 'class="moving"';
  const step = p?.max ? messageMarkup('step', [p.value, p.max]) : '<span>Waiting for progress</span>';

  return `<div class="live-stage">${frame ? `<img alt="Live preview" src="${escapeHTML(frame)}">` :
    '<div class="preview-grid"></div><div class="live-orbit"><i></i></div>'}
    <div class="live-readout"><div class="bar-line"><strong>${messageMarkup('legacy', [stage])}</strong><b>${percent != null ? percent + '%' : 'Running'}</b></div>
    <div class="preview-progress"><i ${progress}></i></div>
    <div class="bar-line">${step}${messageMarkup('timing', [elapsedTime, remaining])}</div></div></div>`;
}

function decodePreview(buffer) {
  if (buffer.byteLength < 10) return;
  const view = new DataView(buffer);
  const event = view.getUint32(0);
  let offset = 8;
  let id;
  if (event === 4) {
    const length = view.getUint32(4);
    if (!length || length > buffer.byteLength - 10) return;
    const meta = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer, 8, length)));
    id = meta.prompt_id;
    offset += length;
  } else if (event !== 1) return;
  const type = view.getUint8(offset) === 0x89 ? 'image/png' : view.getUint8(offset) === 0xff ? 'image/jpeg' : null;
  if (type) return {id, blob: new Blob([buffer.slice(offset)], {type})};
}

export function observeSocket(socket, states, current, redraw) {
  socket.binaryType = 'arraybuffer';
  let activeId = null;
  const match = id => {
    for (const state of states.values()) {
      const job = state.job;
      if (id && job?.id === id && ['running', 'queued', 'waiting'].includes(job.status)) return job;
    }
  };
  socket.addEventListener('message', event => {
    try {
      if (typeof event.data !== 'string') {
        const preview = decodePreview(event.data);
        if (!preview) return;
        const job = match(preview.id || activeId);
        if (!job) return;
        const previous = frames.get(job);
        frames.set(job, URL.createObjectURL(preview.blob));
        if (previous) URL.revokeObjectURL(previous);
        if (current().job === job) redraw();
        return;
      }
      const {type, data} = JSON.parse(event.data);
      if (!data?.prompt_id) return;
      if (['execution_error', 'execution_success', 'execution_interrupted'].includes(type)) {
        if (activeId === data.prompt_id) activeId = null;
        running.delete(data.prompt_id);
        return;
      }
      if (!['execution_start', 'executing', 'progress'].includes(type)) return;
      activeId = data.prompt_id;
      const job = match(activeId);
      if (!job) return;
      const now = Date.now();
      job.status = 'running';
      job.started ??= now;
      if (data.node != null && (type === 'executing' || data.node !== job.node)) {
        job.node = data.node;
        job.stage = job.stages?.[data.node] || '#' + data.node;
        job.progress = null;
        job.estimate = null;
        running.set(job.id, now);
      }
      if (type === 'progress' && Number.isFinite(data.value) && data.max > 0) {
        job.progress = {value: data.value, max: data.max};
        if (data.value > 0 && running.has(job.id)) job.estimate = now + (now - running.get(job.id)) * (data.max - data.value) / data.value;
      }
      if (job === current().job) redraw();
    } catch (error) {
      console.debug('Preview unavailable', error);
    }
  });
}
