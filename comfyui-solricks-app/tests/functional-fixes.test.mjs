// SPDX-License-Identifier: MIT
//
// Copyright (c) 2026 SOLRICKS
//

import assert from 'node:assert/strict';
import test from 'node:test';
import { catalog, prepare } from '../server/workflows.mjs';
import { submissionPlan, editsForVariant } from '../public/submission.js';
import { batchPromptValues } from '../public/batch.js';
import { uploadAssets, localMediaKind } from '../public/media.js';
import { requireMediaUrl } from '../public/urls.js';
import { createSessionStore } from '../public/session-state.js';
import { formatMessage } from '../public/messages.js';

test('bundled prompts resolve to executable node inputs, including nested and aliased widgets', () => {
  for (const workflow of catalog) {
    const {promptBindings} = prepare(workflow.id, {}, {}, {inspect: true});
    for (const field of workflow.fields.filter(field => field.group === 'prompt')) {
      assert.ok(promptBindings.some(binding => binding.fieldKey === field.key),
        workflow.id + ': ' + field.key);
    }
  }
  const z = prepare('z-image', {}, {}, {inspect: true});
  assert.deepEqual(z.promptBindings, [
    {id: '36:26', name: 'text', fieldKey: 'text'},
    {id: '36:27', name: 'text', fieldKey: 'negative'}
  ]);
  assert.deepEqual(prepare('visual-ai', {}, {}, {inspect: true}).promptBindings,
    [{id: '661', name: 'value', fieldKey: 'text'}]);
});

test('batch prompts replace only their bound inputs; seed-only rows preserve advanced text', () => {
  const flow = catalog.find(workflow => workflow.id === 'z-image');
  const {values, promptBindings} = prepare(flow.id, {}, {}, {inspect: true});
  const edits = {
    '36:26': {text: 'advanced positive', strength: 1},
    '36:27': {text: 'advanced negative'},
    '36:99': {prompt: 'unrelated prompt', text: 'other text', value: 'unrelated value'}
  };
  const original = structuredClone(edits);
  const rows = [{noise_seed: 1}, {text: 'new positive'}, {negative: ''}];
  const plan = submissionPlan(flow, values, edits, rows.length, rows);
  assert.deepEqual(editsForVariant(flow, plan.edits, rows[0], promptBindings), original);
  assert.deepEqual(editsForVariant(flow, plan.edits, rows[1], promptBindings), {
    ...original, '36:26': {strength: 1}
  });
  assert.deepEqual(editsForVariant(flow, plan.edits, rows[2], promptBindings), {
    ...original, '36:27': {}
  });
  assert.deepEqual(edits, original);
  assert.deepEqual(plan.edits, original);
  assert.throws(() => editsForVariant(flow, edits, {text: 'new'}, []), /resolve the batch prompt/);
  const visual = catalog.find(workflow => workflow.id === 'visual-ai');
  assert.deepEqual(editsForVariant(visual, {'661': {value: 'old', text: 'keep'}}, {text: 'new'},
    prepare('visual-ai', {}, {}, {inspect: true}).promptBindings), {'661': {text: 'keep'}});
});

test('an unchanged batch prompt keeps Advanced edits, including an empty seed-only prompt', () => {
  assert.deepEqual(batchPromptValues('original', true, 'original'), [null]);
  assert.deepEqual(batchPromptValues('first\nsecond', false, 'first\nsecond'), [null]);
  assert.deepEqual(batchPromptValues('first\nsecond', true, 'first\nsecond'), ['first', 'second']);
  assert.deepEqual(batchPromptValues('new prompt', true, 'original'), ['new prompt']);
  assert.deepEqual(batchPromptValues('', false, ''), [null]);
  assert.deepEqual(batchPromptValues(' ', false, 'original'), []);
});

test('asset uploads retain successful files and continue after a failed file', async () => {
  const files = ['first.png', 'broken.png', 'last.png'].map(name => ({name}));
  const assets = [];
  const progress = [];
  const result = await uploadAssets(files, 'Reference', {
    onProgress: (index, total) => progress.push([index, total]),
    upload: async (file, category) => {
      if (file.name === 'broken.png') throw new Error('File too large.');
      assets.push({name: file.name, category});
      return {assets: [...assets]};
    }
  });
  assert.equal(result.uploaded, 2);
  assert.deepEqual(result.items.map(item => item.name), ['first.png', 'last.png']);
  assert.deepEqual(result.failures, [{name: 'broken.png', message: 'File too large.'}]);
  assert.deepEqual(progress, [[1, 3], [2, 3], [3, 3]]);
  assert.equal(formatMessage('assetUploadFailures', [2, 3, 'broken.png'], 'tr'),
    '3 dosyadan 2 tanesi yüklendi. Başarısız: broken.png');
});

test('asset upload stops starting files after the dialog closes', async () => {
  const controller = new AbortController();
  const result = await uploadAssets([{name: 'one.png'}, {name: 'two.png'}], 'Reference', {
    signal: controller.signal,
    upload: async file => {
      controller.abort();
      return {assets: [file]};
    }
  });
  assert.equal(result.uploaded, 1);
  assert.deepEqual(result.items, [{name: 'one.png'}]);
  assert.deepEqual(result.failures, []);
});

test('local comparison recognizes video extensions when MIME is missing or generic', () => {
  for (const file of [
    {name: 'clip.MKV', type: ''},
    {name: 'clip.mkv', type: 'application/octet-stream'},
    {name: 'clip.mkv', type: 'application/x-matroska'},
    {name: 'clip.mov', type: 'video/quicktime'}
  ]) assert.equal(localMediaKind(file), 'video');
  assert.equal(localMediaKind({name: 'photo.JPG', type: ''}), 'image');
  assert.equal(localMediaKind({name: 'file.txt', type: ''}), null);
  assert.equal(localMediaKind({name: 'sound.mp3', type: 'audio/mpeg'}), null);
});

test('media fetches and frame extraction accept the same URLs as previews', () => {
  for (const url of ['/studio/assets?id=x', 'https://example.com/a.mp4', 'blob:https://example.com/id']) {
    assert.equal(requireMediaUrl(url), url);
  }
  for (const url of [null, '', 'javascript:alert(1)', 'file:///C:/a.mp4', 'about:blank']) {
    assert.throws(() => requireMediaUrl(url), /Media unavailable/);
  }
});

test('session writes are debounced and flush without losing the latest value', async () => {
  const previous = Object.getOwnPropertyDescriptor(globalThis, 'localStorage');
  const data = new Map();
  let writes = 0;
  Object.defineProperty(globalThis, 'localStorage', {configurable: true, value: {
    getItem: key => data.get(key) ?? null,
    setItem: (key, value) => { writes++; data.set(key, value); }
  }});
  const flow = {id: 'test', fields: [{key: 'prompt', value: ''}], media: []};
  let store;
  try {
    store = createSessionStore({}, 15);
    const state = store.get(flow);
    for (const value of ['a', 'ab', 'abc']) {
      state.values.prompt = value;
      store.schedule(flow);
    }
    assert.equal(writes, 0);
    await new Promise(resolve => setTimeout(resolve, 40));
    assert.equal(writes, 5);
    assert.equal(createSessionStore({}).get(flow).values.prompt, 'abc');

    state.values.prompt = 'before navigation';
    store.schedule(flow);
    assert.equal(store.flush(), true);
    assert.equal(writes, 10);
    assert.equal(createSessionStore({}).get(flow).values.prompt, 'before navigation');

    state.values.prompt = 'immediate';
    store.schedule(flow);
    store.save(flow);
    await new Promise(resolve => setTimeout(resolve, 40));
    assert.equal(writes, 15);
    assert.equal(createSessionStore({}).get(flow).values.prompt, 'immediate');
  } finally {
    store?.flush();
    if (previous) Object.defineProperty(globalThis, 'localStorage', previous);
    else delete globalThis.localStorage;
  }
});
