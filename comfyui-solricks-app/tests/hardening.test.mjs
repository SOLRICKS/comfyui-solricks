// SPDX-License-Identifier: MIT
//
// Copyright (c) 2026 SOLRICKS
//

import assert from 'node:assert/strict';
import test from 'node:test';
import { escapeHTML } from '../public/html.js';
import { createFieldRenderer } from '../public/field-controls.js';
import { thumbnail } from '../public/media.js';
import { livePanel } from '../public/live.js';
import { mediaUrl, downloadUrl } from '../public/urls.js';
import { submissionPlan, editsForVariant } from '../public/submission.js';
import { createSessionStore } from '../public/session-state.js';
import { formatMessage, messageMarkup, localizeText, localizeAttribute, toggleLanguage, language } from '../public/locale.js';

test('HTML escaping preserves literal attribute values and text', () => {
  assert.equal(escapeHTML('a"\'&<>'), 'a&quot;&#39;&amp;&lt;&gt;');
  assert.equal(escapeHTML(null), '');
  assert.equal(escapeHTML(0), '0');
  const payload = 'x" onfocus="alert(1)"><img src=x>';
  const render = createFieldRenderer({choices: () => [], knownChoices: () => null});
  const field = {key: payload, label: payload, kind: 'text'};
  const markup = render(field, payload, payload);
  assert.ok(markup.includes('data-node="' + escapeHTML(payload) + '"'));
  assert.ok(markup.includes('data-native="' + escapeHTML(payload) + '"'));
  assert.ok(markup.includes('value="' + escapeHTML(payload) + '"'));
  assert.ok(!markup.includes('<img'));
  assert.ok(!markup.includes('" onfocus="'));
});

test('media controls reject executable URLs and escape markup', () => {
  for (const url of ['javascript:alert(1)', 'data:text/html,<script>1</script>', 'file:///C:/secret', 'java\nscript:alert(1)']) {
    assert.equal(mediaUrl(url), 'about:blank');
    assert.equal(downloadUrl(url), 'about:blank');
  }
  const url = '/studio/assets?id=x" onerror="y';
  assert.equal(mediaUrl(url), url);
  assert.ok(thumbnail({kind: 'image', url}).includes(escapeHTML(url)));
  assert.ok(!thumbnail({kind: 'image', url}).includes('" onerror="'));
  assert.ok(thumbnail({kind: 'video', url: 'blob:https://example.invalid/id'}, true).includes('controls'));
});

test('live render escapes stage and supplies explicit dynamic messages', () => {
  const markup = livePanel({status: 'running', stage: '<img src=x>', progress: {value: 1, max: 2}}, false);
  assert.ok(markup.includes('&lt;img src=x&gt;'));
  assert.ok(!markup.includes('<img'));
  assert.ok(markup.includes('data-message="step"'));
  assert.ok(markup.includes('Step 1 / 2'));
  assert.ok(markup.includes('50%'));
});

const flow = {id: 'flow', fields: [
  {key: 'seed', seed: true, min: 0, max: 100, value: 42},
  {key: 'random-seed', value: false},
  {key: 'prompt', group: 'prompt', value: 'example'}
], media: []};

test('submission keeps manual overrides and strips only conflicting batch overrides', () => {
  const values = {seed: 97, 'random-seed': false, prompt: 'example'};
  const edits = {node: {seed: 8, noise_seed: 9, text: 'override', prompt: 'override', strength: 0.5}};
  const manual = submissionPlan(flow, values, edits, 1);
  assert.deepEqual(manual.edits, edits);
  const batch = submissionPlan(flow, values, edits, 2, [{seed: 10, prompt: 'A'}, {seed: 11, prompt: 'B'}]);
  assert.deepEqual(batch.edits, {node: {text: 'override', prompt: 'override', strength: 0.5}});
  assert.deepEqual(editsForVariant(flow, batch.edits, {prompt: 'A'}, [
    {id: 'node', name: 'prompt', fieldKey: 'prompt'}
  ]), {node: {text: 'override', strength: 0.5}});
  assert.deepEqual(batch.variants.map(v => v.seed), [10, 11]);
  assert.deepEqual(batch.variants.map(v => v.prompt), ['A', 'B']);
  assert.equal(edits.node.seed, 8);
  assert.equal(values.seed, 97);
  const series = submissionPlan(flow, values, edits, 3);
  assert.deepEqual(series.variants.map(v => v.seed), [97, 98, 99]);
  assert.ok(series.variants.every(v => v['random-seed'] === false));
  assert.equal(series.edits.node.text, 'override');
  assert.ok(!Object.hasOwn(series.edits.node, 'seed'));
  assert.throws(() => submissionPlan(flow, values, edits, 65), /64 jobs/);
});

test('session state keeps Studio, preview and Client Mode storage separate', () => {
  const previous = Object.getOwnPropertyDescriptor(globalThis, 'localStorage');
  const data = new Map();
  Object.defineProperty(globalThis, 'localStorage', {configurable: true, value: {
    getItem: key => data.get(key) ?? null,
    setItem: (key, value) => data.set(key, value),
    removeItem: key => data.delete(key)
  }});
  try {
    const studio = createSessionStore({workflows: [flow]});
    const state = studio.get(flow);
    state.values.seed = 60;
    state.job = {id: 'job'};
    studio.save(flow);
    assert.equal(createSessionStore({workflows: [flow]}).get(flow).values.seed, 60);
    assert.equal(createSessionStore({preview: true}).get(flow).values.seed, 42);
    studio.snapshotForClient(flow);
    const client = createSessionStore({client: true});
    assert.equal(client.get(flow).values.seed, 60);
    assert.equal(client.get(flow).job, null);
    assert.equal(studio.get(flow).job.id, 'job');
    assert.equal(client.currentId(), 'flow');
  } finally {
    if (previous) Object.defineProperty(globalThis, 'localStorage', previous);
    else delete globalThis.localStorage;
  }
});

test('message IDs format dynamic values without depending on English wording', () => {
  assert.equal(formatMessage('step', [2, 8], 'tr'), 'Adım 2 / 8');
  assert.equal(formatMessage('offlineJobs', [3], 'tr'), 'ComfyUI çevrimdışı · 3 yerel iş');
  assert.equal(formatMessage('outputs', [1], 'en'), '1 output');
  assert.equal(formatMessage('missing', [], 'en'), null);
  assert.ok(messageMarkup('jobs', ['"><b>']).includes('&lt;b&gt;'));
});

test('explicit locale updates preserve literal values and restore sources', () => {
  const previousDocument = Object.getOwnPropertyDescriptor(globalThis, 'document');
  const previousStorage = Object.getOwnPropertyDescriptor(globalThis, 'localStorage');
  const original = language;
  Object.defineProperty(globalThis, 'document', {configurable: true, value: {
    documentElement: {}, body: {nodeType: 11, childNodes: []}
  }});
  Object.defineProperty(globalThis, 'localStorage', {configurable: true, value: {setItem() {}}});
  const attrs = new Map();
  const parent = {closest: () => null, getAttribute: k => attrs.get(k) ?? null, setAttribute: (k, v) => attrs.set(k, v)};
  const node = {parentElement: parent, data: 'Waiting in queue'};
  try {
    if (language !== 'tr') toggleLanguage();
    localizeText(node, 'Waiting in queue');
    assert.notEqual(node.data, 'Waiting in queue');
    localizeAttribute(parent, 'placeholder', 'Describe the shot or image');
    assert.equal(attrs.get('placeholder'), 'Sahneyi veya görseli tarif et');
    localizeText(node, 'Rendering on your GPU');
    assert.equal(node.data, 'GPU üzerinde üretiliyor');
    parent.closest = () => parent;
    localizeText(node, 'Rendering on your GPU');
    assert.equal(node.data, 'Rendering on your GPU');
    parent.closest = () => null;
    toggleLanguage();
    localizeText(node, 'Rendering on your GPU');
    assert.equal(node.data, 'Rendering on your GPU');
  } finally {
    if (language !== original) toggleLanguage();
    if (previousDocument) Object.defineProperty(globalThis, 'document', previousDocument);
    else delete globalThis.document;
    if (previousStorage) Object.defineProperty(globalThis, 'localStorage', previousStorage);
    else delete globalThis.localStorage;
  }
});
