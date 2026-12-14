// SPDX-License-Identifier: MIT
//
// Copyright (c) 2026 SOLRICKS
//

import assert from 'node:assert/strict';
import test from 'node:test';
import { createSessionStore } from '../public/session-state.js';
import { renderWorkflowForm } from '../public/workflow-form.js';
import { renderPreviewPanel } from '../public/preview-panel.js';
import { promptCard, loraCard, sceneTake } from '../public/library-views.js';
import { translateLabel, translateLegacy, formatMessage } from '../public/messages.js';
import { escapeHTML } from '../public/html.js';
import { setButtonBusy } from '../public/dom.js';

const flow = {
  id: 'test', output: 'video',
  media: [{nodeId: '10', label: 'Reference audio', kind: 'audio'}],
  fields: [{key: 'seed', group: 'settings', seed: true, value: 42}]
};
const state = {
  values: {seed: 42}, media: {}, stack: [], details: {}, variations: 2,
  job: null, selected: 0, error: '', edits: {}
};
const icon = () => '';
const form = (client, overrides = {}) => renderWorkflowForm({
  workflow: flow, state: {...state, ...overrides}, client, icon,
  renderField: field => `<input data-field="${escapeHTML(field.key)}">`,
  inputsOf: () => ({}), choices: () => [], stackPanel: () => ''
});

test('workflow form preserves generation controls and Client Mode restrictions', () => {
  const studio = form(false);
  assert.match(studio, /data-file="10"/);
  assert.match(studio, /data-pick="10"/);
  assert.match(studio, /data-field="seed"/);
  assert.match(studio, /data-message="variations"/);
  assert.match(studio, /data-action="inspect"/);
  const client = form(true);
  assert.match(client, /data-file="10"/);
  assert.doesNotMatch(client, /data-pick=|data-field="seed"|data-action="inspect"|variation-count/);
  assert.match(client, /data-action="run"/);
});

test('generation and inspection mark only active requests as busy', () => {
  assert.doesNotMatch(form(false), /aria-busy=/);
  const preparing = form(false, {busy: true});
  assert.match(preparing, /data-action="run" disabled aria-busy="true"/);
  assert.match(preparing, /Preparing workflow/);
  const inspecting = form(false, {inspecting: true});
  assert.match(inspecting, /data-action="inspect" disabled aria-busy="true"/);
  assert.doesNotMatch(inspecting, /data-action="run" disabled/);
});

test('busy buttons restore enabled state when the request completes', () => {
  const attributes = new Map();
  const button = {
    disabled: false,
    dataset: {},
    setAttribute: (name, value) => attributes.set(name, value),
    removeAttribute: name => attributes.delete(name)
  };
  setButtonBusy(button, true);
  assert.equal(button.disabled, true);
  assert.equal(button.dataset.working, '1');
  assert.equal(attributes.get('aria-busy'), 'true');

  setButtonBusy(button, false);
  assert.equal(button.disabled, false);
  assert.equal(button.dataset.working, undefined);
  assert.equal(attributes.has('aria-busy'), false);
});

test('advanced node controls preserve manual edits', () => {
  const html = form(false, {
    inspect: {'2': {class_type: 'Sampler', inputs: {seed: 42, other: [1, 0]}}},
    node: '2', edits: {'2': {seed: 12}}
  });
  assert.match(html, /data-node-picker/);
  assert.match(html, /Sampler #2/);
  assert.doesNotMatch(html, /data-field="other"/);
});

test('result preview binds queue position and escapes output details', () => {
  const preview = job => renderPreviewPanel({workflow: flow, state: {...state, job}, client: false, icon});
  assert.match(preview({status: 'queued', position: 2}), /data-message="queuePosition"/);
  const html = preview({status: 'complete', seed: 42, outputs: [{kind: 'video', filename: '<bad>', url: '/view?a=1'}]});
  assert.match(html, /<video controls playsinline/);
  assert.match(html, /&lt;bad&gt;/);
  assert.doesNotMatch(html, /<bad>/);
  assert.match(html, /data-tool="send"/);
  assert.match(html, /download/);
});

test('library views keep identifiers and user content literal', () => {
  const payload = 'x" onclick="bad"><img src=x>';
  const html = promptCard({id: payload, name: payload, category: 'Prompt', text: '12 jobs'}, true);
  assert.match(html, /data-prompt="use"/);
  assert.ok(html.includes(escapeHTML(payload)));
  assert.doesNotMatch(html, /<img| onclick="/);
  assert.match(html, /translate="no">12 jobs/);
  assert.doesNotMatch(promptCard({id: '1'}, false), /data-prompt="use"/);
  assert.match(sceneTake({id: '1', status: 'queued', seed: 42}, []), /data-message="jobSeed"/);
  assert.doesNotMatch(loraCard({name: payload, cover: 'javascript:alert(1)', strength: 1}, icon), /javascript:| onclick="/);
});

test('plain labels are exact; legacy patterns are limited to explicit messages', () => {
  assert.equal(translateLabel('12 jobs', 'tr'), '12 jobs');
  assert.equal(translateLegacy('12 jobs', 'tr'), '12 iş');
  assert.equal(formatMessage('jobs', [12], 'tr'), '12 iş');
  assert.equal(formatMessage('loraAdded', ['12 jobs'], 'tr'), 'LoRA eklendi · 12 jobs');
  assert.equal(formatMessage('queuePosition', [2], 'tr'), 'Sıra 2');
  assert.equal(formatMessage('legacy', ['Enter a whole seed between 0 and 42.'], 'tr'), '0 ile 42 arasında bir tam sayı gir.');
});

test('Client Mode snapshot reports failed writes instead of silently switching', () => {
  const previous = Object.getOwnPropertyDescriptor(globalThis, 'localStorage');
  const data = new Map();
  let failedKey = 'solricks-values';
  Object.defineProperty(globalThis, 'localStorage', {configurable: true, value: {
    getItem: key => data.get(key) ?? null,
    setItem(key, value) {
      if (key === failedKey) throw new Error('storage unavailable');
      data.set(key, value);
    },
    removeItem: key => data.delete(key)
  }});
  try {
    const store = createSessionStore({workflows: [flow]});
    store.get(flow);
    assert.throws(() => store.snapshotForClient(flow), /Could not save Studio settings/);
    assert.equal(data.has('solricks-client-values'), false);
    failedKey = 'solricks-client-values';
    assert.throws(() => store.snapshotForClient(flow), /Could not save Client Mode settings/);
    failedKey = null;
    store.snapshotForClient(flow);
    assert.equal(JSON.parse(data.get('solricks-client-values')).test.seed, 42);
  } finally {
    if (previous) Object.defineProperty(globalThis, 'localStorage', previous);
    else delete globalThis.localStorage;
  }
});
