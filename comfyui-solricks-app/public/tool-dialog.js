// SPDX-License-Identifier: MIT
//
// Copyright (c) 2026 SOLRICKS
//

import { escapeHTML } from './html.js';
import { replaceHTML, setMessage, setText } from './dom.js';

const compactScreens = new Set(['home', 'mode', 'system', 'send']);
const preventDefault = new Set(['submit', 'drop', 'dragover']);
const guardedEvents = new Set(['click', 'submit']);

export function createToolDialog({config, icon, navigate}) {
  const dialog = document.createElement('dialog');
  dialog.className = 'studio-dialog tool-dialog';
  document.body.append(dialog);
  let controller;

  function clear() {
    controller?.abort();
    dialog.replaceChildren();
  }

  function close() {
    clear();
    if (dialog.open) dialog.close();
  }

  dialog.addEventListener('close', () => {
    if (!dialog.open) clear();
  });

  dialog.addEventListener('click', event => {
    const button = event.target.closest('button');
    if (button?.hasAttribute('data-dismiss')) close();
    else if (button?.dataset.open) void navigate(button.dataset.open);
  });

  function begin(name) {
    controller?.abort();
    controller = new AbortController();
    const {signal} = controller;
    const q = selector => dialog.querySelector(selector);

    function show(title, intro, markup) {
      if (signal.aborted) return;
      dialog.classList.toggle('compact', compactScreens.has(name));
      const back = name !== 'home' && !config.client
        ? `<button class="icon-btn" data-open="home" aria-label="Studio tools">${icon('arrow', 'back-arrow')}</button>`
        : '';
      replaceHTML(dialog, `<header class="dialog-head">
        ${back}<div><h2>${escapeHTML(title)}</h2>${intro ? `<p>${escapeHTML(intro)}</p>` : ''}</div>
        <button data-dismiss class="icon-btn" aria-label="Close panel">${icon('close')}</button></header>
        <div class="dialog-error" role="alert"></div><div class="dialog-body">${markup}</div>`);
      dialog.scrollTop = 0;
      if (!dialog.open) dialog.showModal();
    }

    function fail(error) {
      if (signal.aborted) return;
      const status = q('.dialog-error');
      if (!status) return;
      setMessage(status, 'legacy', error?.message || error);
      status.scrollIntoView({block: 'nearest'});
    }

    function on(type, selector, handler) {
      if (signal.aborted) return;
      dialog.addEventListener(type, async event => {
        const element = event.target.closest(selector);
        if (!element || signal.aborted) return;
        if (preventDefault.has(type)) event.preventDefault();
        if (element.dataset.working) return;

        const guarded = guardedEvents.has(type) && element.matches('button,form');
        if (guarded) {
          element.dataset.working = '1';
          element.setAttribute('aria-busy', 'true');
        }
        setText(q('.dialog-error'), '');
        try {
          await handler(element, event);
        } catch (error) {
          fail(error);
        } finally {
          if (guarded) {
            delete element.dataset.working;
            element.removeAttribute('aria-busy');
          }
        }
      }, {signal});
    }

    show('Studio', '', '<p class="feature-empty">Loading…</p>');
    return {show, close, q, on, fail, dialog, signal};
  }

  return {dialog, begin, close};
}
