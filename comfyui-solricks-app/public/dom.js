// SPDX-License-Identifier: MIT
//
// Copyright (c) 2026 SOLRICKS
//

import { formatMessage, localizeAttribute, localizedAttributes, localizeText, localizeTree } from './locale.js';

function nodeKey(node) {
  if (node.nodeType !== 1) return null;
  return node.getAttribute('data-render-key') || node.id ||
    (node.localName === 'option' ? node.getAttribute('value') : null) || null;
}

function compatible(node, next) {
  return node.nodeType === next.nodeType && node.nodeName === next.nodeName &&
    node.namespaceURI === next.namespaceURI && nodeKey(node) === nodeKey(next);
}

function patchAttributes(node, next) {
  for (const attr of [...node.attributes]) {
    if (!next.hasAttribute(attr.name)) {
      if (node.dataset?.working && (['data-working', 'aria-busy'].includes(attr.name) ||
          (node.localName === 'button' && attr.name === 'disabled'))) continue;
      node.removeAttribute(attr.name);
    }
  }

  for (const attr of next.attributes) {
    if (localizedAttributes.has(attr.name)) continue;
    if (node.getAttribute(attr.name) !== attr.value) node.setAttribute(attr.name, attr.value);
  }
  for (const attr of next.attributes) {
    if (localizedAttributes.has(attr.name)) localizeAttribute(node, attr.name, attr.value);
  }
}

function patchNode(node, next) {
  if (node.nodeType === 3) {
    localizeText(node, next.data);
    return;
  }
  if (node.nodeType !== 1) {
    if (node.nodeValue !== next.nodeValue) node.nodeValue = next.nodeValue;
    return;
  }
  patchAttributes(node, next);
  const tag = node.localName;
  if (tag === 'input') {
    if (node.type !== 'file' && node.value !== next.value) node.value = next.value;
    if (node.checked !== next.checked) node.checked = next.checked;
    return;
  }
  if (tag === 'textarea') {
    if (node.defaultValue !== next.defaultValue) node.defaultValue = next.defaultValue;
    if (node.value !== next.value) node.value = next.value;
    return;
  }

  patchChildren(node, next);
  if (tag === 'select' && node.value !== next.value) node.value = next.value;
}

function patchChildren(parent, nextParent) {
  const incoming = [...nextParent.childNodes];
  const nextKeys = new Set(incoming.map(nodeKey).filter(key => key !== null));
  for (const node of [...parent.childNodes]) {
    const key = nodeKey(node);
    if (key !== null && !nextKeys.has(key)) node.remove();
  }

  const old = [...parent.childNodes];
  const keyed = new Map(old.filter(node => nodeKey(node) !== null).map(node => [nodeKey(node), node]));
  const used = new Set();
  let cursor = parent.firstChild;

  for (const next of incoming) {
    const key = nodeKey(next);
    let node = key !== null ? keyed.get(key) :
      cursor && compatible(cursor, next) ? cursor : null;
    if (node && (!compatible(node, next) || used.has(node))) node = null;

    if (!node) {
      node = next.cloneNode(true);
      parent.insertBefore(node, cursor);
      localizeTree(node);
    } else {
      if (node !== cursor) parent.insertBefore(node, cursor);
      patchNode(node, next);
    }
    used.add(node);
    cursor = node.nextSibling;
  }

  for (const node of old) {
    if (!used.has(node)) node.remove();
  }
}

function parseHTML(markup) {
  const template = document.createElement('template');
  template.innerHTML = markup;
  return template.content;
}

export function patchHTML(parent, markup) {
  patchChildren(parent, parseHTML(markup));
}

export function replaceHTML(parent, markup) {
  parent.replaceChildren(parseHTML(markup));
  localizeTree(parent);
}

function updateText(element, value) {
  const source = String(value ?? '');
  let node = element.firstChild;
  if (node?.nodeType !== 3 || element.childNodes.length !== 1) {
    node = document.createTextNode(source);
    element.replaceChildren(node);
  }
  localizeText(node, source);
}

export function setButtonBusy(button, busy) {
  if (busy) {
    button.dataset.working = '1';
    button.setAttribute('aria-busy', 'true');
  } else {
    delete button.dataset.working;
    button.removeAttribute('aria-busy');
  }
  button.disabled = busy;
}

export function setText(element, value) {
  element.removeAttribute('data-message');
  element.removeAttribute('data-message-args');
  updateText(element, value);
}

export function setMessage(element, key, ...args) {
  const source = formatMessage(key, args, 'en');
  if (source === null) throw new Error('Unknown message: ' + key);
  element.setAttribute('data-message', key);
  element.setAttribute('data-message-args', JSON.stringify(args));
  updateText(element, source);
}
