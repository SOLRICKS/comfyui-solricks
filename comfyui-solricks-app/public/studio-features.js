// SPDX-License-Identifier: MIT
//
// Copyright (c) 2026 SOLRICKS
//

import { escapeHTML } from './html.js';
import { downloadUrl, mediaUrl } from './urls.js';
import { formatMessage, messageMarkup } from './locale.js';
import { patchHTML, replaceHTML, setMessage, setButtonBusy } from './dom.js';
import { readLocalJSON, writeLocalJSON, reportFailure } from './diagnostics.js';
import { post, request } from './studio-client.js';

const statusLabels = {
  pending: 'Waiting', waiting: 'Waiting', queued: 'Queued', running: 'Running',
  saved: 'Completed', empty: 'Completed', failed: 'Failed', cancelled: 'Cancelled'
};

function galleryMedia(item, icon) {
  const url = escapeHTML(mediaUrl(item.url));
  if (item.kind === 'image') return `<img loading="lazy" src="${url}" alt="">`;
  if (item.kind === 'video') {
    return `<video preload="metadata" muted playsinline src="${url}#t=0.1" aria-hidden="true"></video>`;
  }
  return `<span class="gallery-placeholder">${icon('audio')}</span>`;
}

export function renderGalleryCard(item, {icon, favorite = false, deleting = false}) {
  const key = escapeHTML(item.key);
  const name = escapeHTML(item.name);
  const favoriteLabel = favorite ? 'Remove favorite' : 'Add to favorites';
  const favoriteClass = favorite ? ' active' : '';
  const reuse = item.canReuse
    ? `<button class="text-button" data-feature="reuse" data-id="${escapeHTML(item.jobId)}">Reuse settings</button>`
    : '';

  return [
    `<article class="gallery-card" data-render-key="${key}"><div class="gallery-thumb">`,
    `<button class="gallery-thumbnail" data-feature="present-item" data-key="${key}" aria-label="Preview ${name}">`,
    `${galleryMedia(item, icon)}<span>${escapeHTML(item.kind)}</span></button>`,
    `<button class="icon-btn favorite${favoriteClass}" data-feature="favorite" data-key="${key}" aria-label="${favoriteLabel}" aria-pressed="${favorite}">`,
    `${icon('star')}</button></div>`,
    `<div class="gallery-card-body"><strong translate="no" title="${name}">${name}</strong>`,
    `<small>${escapeHTML(item.model)} · ${escapeHTML(item.date)}</small><div class="gallery-actions">`,
    `<button class="text-button" data-feature="send" data-key="${key}">Send to</button>`,
    reuse,
    `<a class="text-button" href="${escapeHTML(downloadUrl(item.url))}" download aria-label="Download ${name}">${icon('download')}Download</a>`,
    `<button type="button" class="text-button gallery-delete" data-feature="delete-output" data-key="${key}"${deleting ? ' disabled aria-busy="true"' : ''}>${icon('trash')}Delete</button>`,
    '</div></div></article>'
  ].join('');
}

export function setupStudioFeatures({icon, currentRecipe, applyRecipe, retry, notify, send, scheduler, archiveDeleted}) {
  const panel = document.createElement('dialog');
  panel.className = 'studio-dialog';
  const presentation = document.createElement('dialog');
  presentation.className = 'presentation-dialog';
  document.body.append(panel, presentation);

  const favorites = new Set(readLocalJSON('solricks-favorites', []));
  let presets = readLocalJSON('solricks-presets', []);
  let mode = null;
  let opened = 0;
  let stopRefresh = null;
  let items = [];
  let jobs = [];
  let online = false;
  let galleryLimit = 24;
  let galleryRevision = 0;
  const deleting = new Set();
  let slides = [];
  let slideIndex = 0;
  let requestTicket = null;

  function statusMessage(message, success = false) {
    if (!panel.open) return;
    const status = panel.querySelector('.dialog-error');
    status.classList.toggle('success', success);
    setMessage(status, 'legacy', message);
  }

  function shell(title, intro, body) {
    replaceHTML(panel, '<header class="dialog-head"><div><h2>' + escapeHTML(title) + '</h2><p>' + escapeHTML(intro) + '</p></div><button class="icon-btn" data-feature="close" aria-label="Close panel">' + icon('close') + '</button></header><div role="status" class="dialog-error"></div><div class="dialog-body">' + body + '</div>');
  }

  function options(values, all) {
    return '<option value="">' + all + '</option>' + values.map(value => '<option value="' + escapeHTML(value) + '" translate="no">' + escapeHTML(value) + '</option>').join('');
  }

  function filteredGallery() {
    const kind = panel.querySelector('#gallery-kind').value;
    const model = panel.querySelector('#gallery-model').value;
    const date = panel.querySelector('#gallery-date').value;
    const query = panel.querySelector('#gallery-search').value.trim().toLowerCase();
    const onlyFavorites = panel.querySelector('#gallery-favorites').checked;
    return items.filter(item => (!kind || item.kind === kind) && (!model || item.model === model) &&
      (!date || item.date === date) && (!onlyFavorites || favorites.has(item.key)) &&
      (!query || (item.name + ' ' + item.model + ' ' + item.date).toLowerCase().includes(query)));
  }

  function renderGallery() {
    const selected = filteredGallery();
    const grid = panel.querySelector('.gallery-grid');
    const summary = panel.querySelector('.gallery-count');
    setMessage(summary, 'outputs', selected.length);
    panel.querySelector('[data-feature="present-favorites"]').disabled = !items.some(item => favorites.has(item.key));

    if (!selected.length) {
      const message = items.length ? 'No outputs match these filters.' : 'Completed images and videos will appear here.';
      patchHTML(grid, `<p class="feature-empty">${message}</p>`);
      return;
    }

    const cards = selected.slice(0, galleryLimit).map(item => renderGalleryCard(item, {
      icon, favorite: favorites.has(item.key), deleting: deleting.has(item.key)
    })).join('');
    const more = selected.length > galleryLimit
      ? '<button class="button-secondary gallery-more" data-feature="more">Show more</button>'
      : '';
    patchHTML(grid, cards + more);
  }

  function buildGallery() {
    const models = [...new Set(items.map(item => item.model))].sort();
    const dates = [...new Set(items.map(item => item.date))].sort().reverse();
    shell('Output Gallery', 'Browse locally archived images and videos.',
      '<div class="gallery-controls"><input type="search" id="gallery-search" placeholder="Search outputs" aria-label="Search outputs"><select id="gallery-model" aria-label="Filter by model">' + options(models, 'All models') + '</select><select id="gallery-date" aria-label="Filter by date">' + options(dates, 'All dates') + '</select><select id="gallery-kind" aria-label="Filter by type"><option value="">All media</option><option value="image">Images</option><option value="video">Videos</option><option value="audio">Audio</option></select></div>'
      + '<div class="gallery-filter-row"><label class="toggle"><input type="checkbox" id="gallery-favorites">Favorites only</label><span class="gallery-count"></span><button class="button-secondary" data-feature="present-favorites">' + icon('monitor') + 'Present favorites</button></div><div class="gallery-grid"></div>');
    galleryLimit = 24;
    renderGallery();
  }

  function renderJobs() {
    const list = panel.querySelector('.jobs-list');
    if (!list) return;
    const counter = panel.querySelector('.jobs-count');
    const active = jobs.filter(entry => ['queued', 'running', 'waiting'].includes(entry.status)).length;
    if (online) setMessage(counter, 'activeJobs', active, jobs.length);
    else setMessage(counter, 'offlineJobs', jobs.length);
    patchHTML(list, jobs.length ? jobs.map(item => {
      const id = escapeHTML(item.id);
      const position = item.position ? item.position : null;
      const when = item.createdAt ? new Date(item.createdAt).toLocaleString() : '';
      const seed = item.seed != null ? ' · Seed ' + item.seed : '';
      return '<article class="job-row" data-render-key="' + id + '"><div class="job-summary"><strong>' + escapeHTML(item.model) + '</strong><small>' + escapeHTML([item.workflowId, item.scene?.name, when].filter(Boolean).join(' · ') + seed) + '</small>'
        + (item.error ? '<span class="job-error">' + messageMarkup('legacy', [item.error]) + '</span>' : '')
        + '</div><span class="job-badge ' + escapeHTML(item.status) + '">' + (position ? messageMarkup('jobPosition', [statusLabels[item.status] || item.status, position]) : escapeHTML(statusLabels[item.status] || item.status)) + '</span><div class="job-actions">'
        + (online && item.status === 'queued' ? '<button data-feature="cancel-job" data-id="' + id + '" class="text-button">Cancel</button>' : '')
        + (online && item.status === 'failed' && item.canReuse ? '<button data-feature="retry-job" data-id="' + id + '" class="button-secondary">Retry</button>' : '')
        + '</div></article>';
    }).join('') : '<p class="feature-empty">Studio jobs will appear here after submission.</p>');
  }

  async function refreshJobs() {
    if (mode !== 'jobs' || requestTicket === opened) return;
    const ticket = opened;
    requestTicket = ticket;
    try {
      const data = await request('/studio/jobs');
      if (ticket !== opened || mode !== 'jobs') return;
      jobs = data.jobs;
      online = data.online;
      renderJobs();
    } catch (error) {
      if (ticket === opened) statusMessage(error.message);
    } finally {
      if (requestTicket === ticket) requestTicket = null;
    }
  }

  function renderPresets() {
    const recipe = currentRecipe();
    const matches = presets.filter(preset => preset.recipe.workflowId === recipe.workflowId);
    shell('Presets', 'Save familiar settings for this workflow.',
      '<form id="preset-form" class="preset-form"><input type="text" name="presetName" maxlength="60" required placeholder="Preset name" aria-label="Preset name"><button class="button-secondary" type="submit">Save current settings</button></form>'
      + '<div class="preset-list">' + (matches.map(preset =>
        '<article class="preset-row"><strong>' + escapeHTML(preset.name) + '</strong><button class="button-secondary" data-feature="load-preset" data-id="' + escapeHTML(preset.id) + '">Load</button><button class="text-button" data-feature="delete-preset" data-id="' + escapeHTML(preset.id) + '">Remove</button></article>'
      ).join('') || '<p class="feature-empty">No presets for this workflow yet.</p>') + '</div>');
  }

  function slideMedia(item) {
    const source = escapeHTML(mediaUrl(item.url));
    if (item.kind === 'video') return `<video src="${source}" controls autoplay playsinline></video>`;
    if (item.kind === 'audio') return `<audio src="${source}" controls autoplay></audio>`;
    return `<img src="${source}" alt="${escapeHTML(item.name)}">`;
  }

  function showSlide() {
    const item = slides[slideIndex];
    if (!item) return;

    const previous = slideIndex === 0 ? ' disabled' : '';
    const next = slideIndex === slides.length - 1 ? ' disabled' : '';
    replaceHTML(presentation, [
      `<div class="presentation-stage">${slideMedia(item)}</div>`,
      '<div class="presentation-controls">',
      `<button class="icon-btn" data-feature="slide-prev" aria-label="Previous output"${previous}>${icon('arrow', 'back-arrow')}</button>`,
      `<span>${escapeHTML(item.model)} · ${slideIndex + 1} / ${slides.length}</span>`,
      `<button class="icon-btn" data-feature="slide-next" aria-label="Next output"${next}>${icon('arrow')}</button>`,
      `<button class="icon-btn" data-feature="close-presentation" aria-label="Exit presentation">${icon('close')}</button>`,
      '</div>'
    ].join(''));
  }

  function present(selection, index = 0) {
    if (!selection.length) return;
    slides = selection;
    slideIndex = Math.max(0, index);
    showSlide();
    if (!presentation.open) presentation.showModal();
    if (!document.fullscreenElement && typeof presentation.requestFullscreen === 'function') {
      void presentation.requestFullscreen().catch(error => reportFailure('Enter fullscreen', error));
    }
  }

  function shiftSlide(offset) {
    const next = slideIndex + offset;
    if (next < 0 || next >= slides.length) return;
    slideIndex = next;
    showSlide();
  }

  function closePresentation() {
    presentation.close();
  }

  presentation.addEventListener('close', () => {
    presentation.replaceChildren();
    if (document.fullscreenElement === presentation) {
      void document.exitFullscreen().catch(error => reportFailure('Exit fullscreen', error));
    }
  });
  presentation.addEventListener('click', event => {
    const action = event.target.closest('[data-feature]')?.dataset.feature;
    if (action === 'slide-prev') shiftSlide(-1);
    if (action === 'slide-next') shiftSlide(1);
    if (action === 'close-presentation') closePresentation();
  });
  presentation.addEventListener('keydown', event => {
    if (event.key === 'ArrowLeft' || event.key === 'ArrowRight') {
      event.preventDefault();
      shiftSlide(event.key === 'ArrowLeft' ? -1 : 1);
    }
  });

  panel.addEventListener('close', () => {
    if (panel.open) return;
    stopRefresh?.();
    stopRefresh = null;
    mode = null;
    opened++;
  });
  panel.addEventListener('input', event => {
    if (mode !== 'gallery' || !event.target.matches('.gallery-controls input, .gallery-controls select, #gallery-favorites')) return;
    galleryLimit = 24;
    renderGallery();
  });
  panel.addEventListener('submit', event => {
    if (event.target.id !== 'preset-form') return;
    event.preventDefault();
    const name = String(new FormData(event.target).get('presetName') || '').trim();
    if (!name) return;
    const recipe = currentRecipe();
    const existing = presets.find(preset => preset.recipe.workflowId === recipe.workflowId && preset.name.toLowerCase() === name.toLowerCase());
    const value = {id: existing?.id || crypto.randomUUID(), name, recipe};
    presets = [...presets.filter(preset => preset.id !== value.id), value];
    writeLocalJSON('solricks-presets', presets);
    renderPresets();
    statusMessage('Preset saved.', true);
  });

  async function deleteOutput(key, button) {
    const item = items.find(entry => entry.key === key);
    if (!item || deleting.has(key) || !confirm(formatMessage('deleteArchive', [item.name]))) return;

    deleting.add(key);
    setButtonBusy(button, true);
    let message = '';
    let success = false;
    try {
      await post('/studio/gallery/delete', {key, confirm: 'delete-archive'});
      galleryRevision++;
      items = items.filter(entry => entry.key !== key);
      if (favorites.delete(key)) writeLocalJSON('solricks-favorites', [...favorites]);
      archiveDeleted(key);
      message = 'Archived output deleted.';
      success = true;
    } catch (error) {
      message = error.message;
    } finally {
      deleting.delete(key);
      setButtonBusy(button, false);
      if (mode === 'gallery' && panel.open && panel.querySelector('.gallery-grid')) {
        renderGallery();
        if (message) statusMessage(message, success);
      }
    }
  }

  async function useJob(id, shouldRetry) {
    const {recipe} = await request('/studio/recipe?' + new URLSearchParams({job: id}));
    if (shouldRetry) await retry(recipe);
    else {
      applyRecipe(recipe);
      notify('Output settings loaded.');
    }
    panel.close();
  }

  panel.addEventListener('click', async event => {
    const button = event.target.closest('button[data-feature]');
    if (!button || button.disabled || button.dataset.working) return;
    const {feature:action, id, key} = button.dataset;
    try {
      if (action === 'delete-output') return await deleteOutput(key, button);
      if (action === 'close') panel.close();
      if (action === 'more') { galleryLimit += 24; renderGallery(); }
      if (action === 'favorite') {
        if (!favorites.delete(key)) favorites.add(key);
        writeLocalJSON('solricks-favorites', [...favorites]);
        renderGallery();
      }
      if (action === 'send') {
        panel.close();
        await send(items.find(item => item.key === key));
      }
      if (action === 'present-item') {
        const list = filteredGallery();
        present(list, list.findIndex(item => item.key === key));
      }
      if (action === 'present-favorites') present(items.filter(item => favorites.has(item.key)));
      if (action === 'cancel-job') {
        setButtonBusy(button, true);
        await post('/studio/jobs/cancel', {id});
        await refreshJobs();
      }
      if (action === 'reuse' || action === 'retry-job') {
        setButtonBusy(button, true);
        await useJob(id, action === 'retry-job');
      }
      if (action === 'load-preset') {
        const preset = presets.find(item => item.id === id);
        if (preset) {
          applyRecipe(preset.recipe, {preserveMedia: true});
          notify('Preset loaded.');
          panel.close();
        }
      }
      if (action === 'delete-preset') {
        presets = presets.filter(item => item.id !== id);
        writeLocalJSON('solricks-presets', presets);
        renderPresets();
      }
    } catch (error) {
      statusMessage(error.message);
    } finally {
      if (button.dataset.working) setButtonBusy(button, false);
    }
  });

  return {
    async open(name) {
      opened++;
      const ticket = opened;
      mode = name;
      stopRefresh?.();
      stopRefresh = null;
      if (!panel.open) panel.showModal();
      if (name === 'presets') { renderPresets(); return; }
      if (name === 'jobs') {
        shell('Job Queue', 'Track Studio jobs across all workflows.', '<div class="jobs-count">Loading queue…</div><div class="jobs-list"></div>');
        stopRefresh = scheduler.schedule('Refresh job queue', refreshJobs, {interval: 2500, immediate: true});
        return;
      }
      shell('Output Gallery', 'Browse locally archived images and videos.', '<p class="feature-empty">Loading outputs…</p>');
      try {
        let result;
        let revision;
        do {
          revision = galleryRevision;
          result = await request('/studio/gallery');
          if (ticket !== opened) return;
        } while (revision !== galleryRevision);

        items = result.items;
        buildGallery();
      } catch (error) {
        if (ticket === opened) statusMessage(error.message);
      }
    }
  };
}
