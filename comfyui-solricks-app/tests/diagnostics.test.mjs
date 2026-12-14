// SPDX-License-Identifier: MIT
//
// Copyright (c) 2026 SOLRICKS
//

import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createReporter, readLocal, readLocalJSON, writeLocal, writeLocalJSON } from '../public/diagnostics.js';

test('repeated polling failures are rate-limited per operation', () => {
  let time = 0;
  const warnings = [];
  const report = createReporter({ now: () => time, warn: text => warnings.push(text), intervalMs: 100 });
  const error = new Error('sensitive prompt or path');
  report('Refresh jobs', error);
  report('Refresh jobs', error);
  report('Refresh models', error);
  assert.equal(warnings.length, 2);
  time = 100;
  report('Refresh jobs', error);
  assert.equal(warnings.length, 3);
  assert.ok(warnings.every(text => !text.includes(error.message)));
  report('Cancelled', new DOMException('Cancelled request', 'AbortError'));
  assert.equal(warnings.length, 3);
});

test('local storage failure and malformed JSON retain usable defaults', t => {
  const original = Object.getOwnPropertyDescriptor(globalThis, 'localStorage');
  t.after(() => {
    if (original) Object.defineProperty(globalThis, 'localStorage', original);
    else delete globalThis.localStorage;
  });
  const warnings = [];
  t.mock.method(console, 'warn', (...args) => warnings.push(args));
  const values = new Map();
  Object.defineProperty(globalThis, 'localStorage', {
    configurable: true,
    value: {
      getItem: key => values.get(key) ?? null,
      setItem: (key, value) => values.set(key, value)
    }
  });

  assert.equal(readLocal('missing', 'en'), 'en');
  assert.deepEqual(readLocalJSON('missing', {}), {});
  assert.equal(writeLocalJSON('settings', { model: 'h3' }), true);
  assert.deepEqual(readLocalJSON('settings', {}), { model: 'h3' });
  assert.equal(writeLocal('invalid', '{'), true);
  assert.deepEqual(readLocalJSON('invalid', []), []);

  Object.defineProperty(globalThis, 'localStorage', {
    configurable: true,
    get() { throw new DOMException('Storage unavailable', 'SecurityError'); }
  });
  assert.equal(readLocal('language', 'en'), 'en');
  assert.deepEqual(readLocalJSON('settings', {}), {});
  assert.equal(writeLocal('language', 'tr'), false);
  assert.equal(writeLocalJSON('settings', {}), false);
  assert.ok(warnings.length >= 3);
});
