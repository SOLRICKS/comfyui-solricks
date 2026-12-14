// SPDX-License-Identifier: MIT
//
// Copyright (c) 2026 SOLRICKS
//

import { escapeHTML } from './html.js';
import { messageMarkup } from './locale.js';
import { mediaUrl } from './urls.js';
import { thumbnail } from './media.js';

export function promptCard(item, canUse) {
  return `<article data-render-key="${escapeHTML(item.id)}" data-id="${escapeHTML(item.id)}" class="tool-card stack">
       <div class="tool-line"><strong translate="no">${escapeHTML(item.name)}</strong><small translate="no">${escapeHTML(item.category)}</small></div>
       <p class="prompt-body" translate="no">${escapeHTML(item.text)}</p>
       <div>${canUse ? '<button class="button-secondary" data-prompt="use">Use</button> <button class="text-button" data-prompt="append">Append</button>' : ''}
       <button class="text-button" data-prompt="edit">Edit</button>
       <button class="text-button" data-prompt="delete">Remove</button></div></article>`;
}

export function sceneTake(job, gallery) {
  const outputs = gallery.filter(item => item.jobId === job.id);
  return `<article class="tool-card stack">
    <div class="tool-line"><strong class="grow">${escapeHTML(job.model)}</strong><small>${new Date(job.createdAt).toLocaleString()}</small></div>
    <small>${messageMarkup('jobSeed', [job.status, job.seed ?? '—'])}</small>
    <div class="gallery-grid">${outputs.map(item => `<div><div class="asset-thumb">${thumbnail(item, true)}</div>
      <button class="text-button" data-send-key="${escapeHTML(item.key)}">Send to</button></div>`).join('')}</div>
    <div><button class="button-secondary" data-reuse="${escapeHTML(job.id)}">Reuse settings</button></div></article>`;
}

export function loraCard(item, icon) {
  return `<article class="gallery-card" data-render-key="${escapeHTML(item.name)}" data-name="${escapeHTML(item.name)}">
      <div class="gallery-thumb"><div class="asset-thumb">${item.cover ? `<img src="${escapeHTML(mediaUrl(item.cover))}" loading="lazy" alt="">` : icon('layers')}</div>
      <button class="icon-btn favorite ${item.favorite ? 'active' : ''}" data-fav aria-label="Favorite">${icon('star')}</button></div>
      <div class="gallery-card-body"><strong translate="no" title="${escapeHTML(item.name)}">${escapeHTML(item.name)}</strong>
      <small>${item.models ? `<span translate="no">${escapeHTML(item.models)}</span>` : '<span>Compatibility unknown</span>'} · ${escapeHTML(item.strength)}</small>
      <small class="lora-words" translate="no">${escapeHTML(item.trigger || '—')}</small>
      <div><button data-use class="button-secondary">Use</button> <button data-edit class="text-button">Edit</button></div></div>
    </article>`;
}
