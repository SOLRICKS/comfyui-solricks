// SPDX-License-Identifier: MIT
//
// Copyright (c) 2026 SOLRICKS
//

import { escapeHTML } from './html.js';
import { readLocal, writeLocal } from './diagnostics.js';
import { translateLabel, translateLegacy, formatMessage as format } from './messages.js';

export let language = typeof document !== 'undefined' && readLocal('solricks-language') === 'tr' ? 'tr' : 'en';

export function t(value, locale = language) {
  return translateLegacy(value, locale);
}

export function formatMessage(key, args = [], locale = language) {
  return format(key, args, locale);
}

export function messageAttrs(key, args) {
  return `data-message="${escapeHTML(key)}" data-message-args="${escapeHTML(JSON.stringify(args))}"`;
}

export function messageMarkup(key, args) {
  return `<span ${messageAttrs(key, args)}>${escapeHTML(formatMessage(key, args, 'en'))}</span>`;
}

const originals = new WeakMap();
const excluded = 'pre,script,style,[translate=no],.filename';
const excludedText = excluded + ',textarea,option:not([value])';
export const localizedAttributes = new Set(['placeholder', 'aria-label', 'title', 'alt']);

function record(node, key, source, output) {
  let entries = originals.get(node);
  if (output === source) {
    entries?.delete(key);
    return;
  }
  if (!entries) originals.set(node, entries = new Map());
  entries.set(key, {source, output});
}

function sourceValue(node, key, current) {
  const last = originals.get(node)?.get(key);
  return last?.output === current ? last.source : current;
}

function translatedText(source) {
  const text = source.trim();
  return text ? source.replace(text, () => translateLabel(text, language)) : source;
}

function elementMessage(parent) {
  const key = parent?.getAttribute('data-message');
  if (!key) return null;
  let args;
  try {
    args = JSON.parse(parent.getAttribute('data-message-args') || '[]');
  } catch {
    return null;
  }
  return Array.isArray(args) ? formatMessage(key, args) : null;
}

export function localizeText(node, source) {
  const parent = node.parentElement;
  const skip = parent?.closest(excludedText);
  const message = skip ? null : elementMessage(parent);
  const output = skip ? source : message ?? translatedText(source);
  if (message !== null) originals.get(node)?.delete('text');
  else record(node, 'text', source, output);
  if (node.data !== output) node.data = output;
}

export function localizeAttribute(node, name, source) {
  const output = node.closest(excluded) ? source : translatedText(source);
  record(node, name, source, output);
  if (node.getAttribute(name) !== output) node.setAttribute(name, output);
}

export function localizeTree(node) {
  if (node.nodeType === 3) {
    localizeText(node, sourceValue(node, 'text', node.data));
    return;
  }
  if (node.nodeType !== 1 && node.nodeType !== 11) return;
  if (node.nodeType === 1 && node.closest(excluded)) return;
  if (node.nodeType === 1) {
    for (const name of localizedAttributes) {
      const value = node.getAttribute(name);
      if (value !== null) localizeAttribute(node, name, sourceValue(node, name, value));
    }
    if (node.matches('textarea,option:not([value])')) return;
  }
  node.childNodes.forEach(localizeTree);
}

export function toggleLanguage() {
  language = language === 'tr' ? 'en' : 'tr';
  writeLocal('solricks-language', language);
  translatePage();
}

export function translatePage() {
  document.documentElement.lang = language;
  localizeTree(document.body);
}
