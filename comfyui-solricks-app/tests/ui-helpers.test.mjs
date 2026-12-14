// SPDX-License-Identifier: MIT
//
// Copyright (c) 2026 SOLRICKS
//

import assert from 'node:assert/strict';
import test from 'node:test';
import { downloadUrl } from '../public/urls.js';
import { applyLora, missingEnabledMedia, setMediaEnabled } from '../public/workflow-fields.js';

test('download URLs preserve paths, query parameters and fragments', () => {
  assert.equal(downloadUrl('/view'), '/view?download=1');
  assert.equal(downloadUrl('/view?filename=a%20b.png'), '/view?filename=a%20b.png&download=1');
  assert.equal(downloadUrl('/view?download=0&filename=a.png#part'), '/view?filename=a.png&download=1#part');
  assert.equal(downloadUrl('https://example.invalid/image?x=1#part'), 'https://example.invalid/image?x=1&download=1#part');
  assert.equal(downloadUrl('/view?'), '/view?download=1');
});

test('media settings use the declared toggle, not the node ID', () => {
  const audio = {nodeId:'custom-audio', enableField:'voice-enabled'};
  const flow = {fields:[{key:'voice-enabled'}], media:[audio]};
  const values = {'voice-enabled':false, boolean:false};
  setMediaEnabled(flow, values, audio, true);
  assert.equal(values['voice-enabled'], true);
  assert.equal(values.boolean, false);
  assert.equal(missingEnabledMedia(flow, values, {}), audio);
  assert.equal(missingEnabledMedia(flow, values, {'custom-audio':{saved:true}}), undefined);
  setMediaEnabled(flow, values, audio, false);
  assert.equal(missingEnabledMedia(flow, values, {}), undefined);
});

test('LoRA selection changes only the linked strength and enable fields', () => {
  const flow = {fields:[
    {key:'style', role:'lora', bindings:{strength:'weight',toggle:'enabled'}},
    {key:'other', role:'lora'}
  ]};
  const values = {style:'old',weight:1,enabled:false,other:'old2','unrelated-toggle':false};
  applyLora(flow, values, 'style', {name:'new',strength:0.7});
  assert.deepEqual(values, {style:'new',weight:0.7,enabled:true,other:'old2','unrelated-toggle':false});
  applyLora(flow, values, 'other', {name:'new2',strength:0.2});
  assert.equal(values.weight, 0.7);
  assert.equal(values['unrelated-toggle'], false);
  assert.throws(() => applyLora(flow, values, 'unknown', {}), /Unknown LoRA/);
});

test('translation table keeps both workflow messages and dynamic status intact', async () => {
  const previous = Object.getOwnPropertyDescriptor(globalThis, 'localStorage');
  Object.defineProperty(globalThis, 'localStorage', {configurable:true,value:{getItem:() => null}});
  try {
    const {t} = await import('../public/locale.js');
    for (const text of ['Choose a workflow with a model loader.', 'Choose a workflow with a prompt or seed.']) {
      assert.notEqual(t(text, 'tr'), text);
      assert.equal(t(text, 'en'), text);
      assert.ok(!t(text, 'tr').includes('\n'));
    }
    assert.equal(t('Elapsed 01:00 · Stage ETA 02:00', 'tr'), 'Geçen 01:00 · Aşama için kalan 02:00');
    assert.equal(t('Queue 4 variations', 'tr'), '4 varyasyonu sıraya al');
    assert.equal(t('Check dependencies (2)', 'tr'), 'Bağımlılıkları kontrol et (2)');
  } finally {
    if (previous) Object.defineProperty(globalThis, 'localStorage', previous);
    else delete globalThis.localStorage;
  }
});
