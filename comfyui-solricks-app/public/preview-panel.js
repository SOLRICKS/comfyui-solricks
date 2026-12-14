// SPDX-License-Identifier: MIT
//
// Copyright (c) 2026 SOLRICKS
//

import { escapeHTML } from './html.js';
import { messageMarkup } from './locale.js';
import { downloadUrl, mediaUrl } from './urls.js';
import { livePanel } from './live.js';

export const activeStates = new Set(['queued', 'running', 'waiting', 'submitting']);

function executionMarkup(job) {
  if (job?.status !== 'complete') return '';
  const time = Number.isFinite(job.durationMs) ? ' in ' + (job.durationMs / 1000).toFixed(2) + ' seconds' : '';
  return '<span class="execution-time" role="status"><strong>[INFO]</strong> Prompt executed' + time + '</span>';
}
function previewStatus(job) {
  switch (job?.status) {
    case 'queued':
      return job.position ? messageMarkup('queuePosition', [job.position]) : 'Waiting in queue';
    case 'running': return 'Rendering on your GPU';
    case 'waiting': return 'Waiting for ComfyUI';
    case 'submitting': return 'Preparing workflow';
    case 'error': return 'Render failed';
    default: return 'No output yet';
  }
}

function previewDescription(job, workflow) {
  if (job?.status === 'error') return 'ComfyUI returned an error. See workflow inputs for details.';
  if (job?.status === 'complete') return 'ComfyUI finished without a previewable file.';
  if (activeStates.has(job?.status)) {
    if (job.progress) return messageMarkup('currentNode', [job.progress.value, job.progress.max]);
    return 'The output will appear when the job finishes.';
  }
  if (workflow.id === 'compare') return 'Choose two videos to preview sources or render a comparison.';
  return '';
}

function resultMedia(item) {
  const url = escapeHTML(mediaUrl(item.url));
  if (item.kind === 'video') return `<video controls playsinline preload="metadata" src="${url}"></video>`;
  if (item.kind === 'audio') return `<audio controls src="${url}"></audio>`;
  return `<img src="${url}" alt="${escapeHTML(item.filename)}">`;
}

function outputThumbnails(outputs, selected) {
  const buttons = outputs.map((file, index) => {
    const active = index === selected ? 'active' : '';
    return `<button type="button" class="${active}" data-output="${index}" title="${escapeHTML(file.filename)}">${index + 1}</button>`;
  }).join('');
  return `<div class="thumbs" aria-label="Outputs">${buttons}</div>`;
}

function comparisonMedia(sources) {
  const videos = sources.map((source, index) => {
    const url = escapeHTML(mediaUrl(source.url));
    const label = index === 0 ? 'Video A' : 'Video B';
    return `<div><span>${label}</span><video controls playsinline muted src="${url}"></video></div>`;
  });
  return `<div class="source-pair">${videos.join('')}</div>`;
}

function emptyPreview(job, workflow, icon) {
  const glyph = workflow.output === 'video' ? 'video' : 'image';
  const description = previewDescription(job, workflow);
  let progress = '';
  if (activeStates.has(job?.status)) {
    const indicator = job.progress?.max
      ? `style="width:${Math.round(100 * job.progress.value / job.progress.max)}%"`
      : 'class="moving"';
    progress = `<div class="preview-progress"><i ${indicator}></i></div>`;
  }
  return [
    `<div class="empty"><div class="preview-glyph">${icon(glyph)}</div>`,
    `<h3>${previewStatus(job)}</h3>`,
    description ? `<p>${description}</p>` : '',
    progress,
    '</div>'
  ].join('');
}

export function renderPreviewPanel({workflow, state, client, icon}) {
  const job = state.job;
  const available = job?.outputs || [];
  const selected = available[state.selected] || available[0];
  const sources = workflow.media.map(entry => state.media[entry.nodeId]);
  const comparison = workflow.id === 'compare' && !job && sources.length === 2 && sources.every(source => source?.url);
  let content;
  if (job?.status === 'running') {
    content = livePanel(job, client);
  } else if (selected) {
    content = `<div class="preview-result">${resultMedia(selected)}</div>`;
  } else if (comparison) {
    content = comparisonMedia(sources);
  } else {
    content = emptyPreview(job, workflow, icon);
  }
  const detailsText = [selected?.filename, job?.seed != null ? 'Seed ' + job.seed : ''].filter(Boolean).join(' · ');
  const savedPath = job?.archive?.files?.find(file => file.url === selected?.url)?.path;
  let archiveText = savedPath || '';
  if (!archiveText && selected && job?.archive?.status === 'saving') {
    archiveText = job.archive.retrying ? 'Output save will retry' : 'Saving to output…';
  }
  const send = selected && !client ? '<button class="button-secondary" data-tool="send">' + icon('arrow') + 'Send to</button>' : '';
  const download = selected ? send + '<a class="button-secondary" href="' + escapeHTML(downloadUrl(selected.url)) + '" download>' + icon('download') + 'Download</a>' : '';
  const outputType = workflow.output === 'video' ? 'Video' : workflow.output === 'audio' ? 'Audio' : 'Image';
  const filename = detailsText && !client
    ? `<span class="filename" title="${escapeHTML(detailsText)}">${escapeHTML(detailsText)}</span>`
    : '';
  const archivePath = archiveText && !client
    ? `<span class="filename archive-path" title="${escapeHTML(archiveText)}">${escapeHTML(archiveText)}</span>`
    : '';
  const thumbnails = available.length > 1 ? outputThumbnails(available, state.selected) : '';
  const timing = client ? '' : executionMarkup(job);

  return [
    `<section class="panel preview-panel" data-render-key="${escapeHTML(workflow.id)}" aria-label="Result preview">`,
    `<div class="panel-header"><h2>${icon('monitor')}Result preview</h2><span class="output-type">${outputType}</span></div>`,
    `<div class="preview-frame">${content}</div>`,
    (filename || archivePath || download || timing)
      ? `<div class="preview-toolbar"><div class="preview-details">${filename}${archivePath}</div><div class="preview-actions">${download}${timing}</div></div>` : '',
    thumbnails,
    '</section>'
  ].join('');
}
