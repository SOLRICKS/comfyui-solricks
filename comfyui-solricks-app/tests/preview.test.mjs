// SPDX-License-Identifier: MIT
//
// Copyright (c) 2026 SOLRICKS
//

import assert from 'node:assert/strict';
import test from 'node:test';
import { readFile, readdir } from 'node:fs/promises';
import { runInNewContext } from 'node:vm';

test('offline preview embeds the current UI modules and blocks write operations', async () => {
  const root = new URL('../', import.meta.url);
  const html = await readFile(new URL('preview.html', root), 'utf8');
  const map = JSON.parse(html.match(/<script type="importmap">([\s\S]*?)<\/script>/)[1]).imports;
  const files = (await readdir(new URL('public/', root)))
    .filter(file => file.endsWith('.js') && file !== 'uuid.js').sort();
  assert.deepEqual(Object.keys(map), files.map(file => 'preview/' + file));

  const logo = 'data:image/webp;base64,' +
    (await readFile(new URL('public/solricks-logo.webp', root))).toString('base64');
  for (const file of files) {
    const embedded = map['preview/' + file];
    assert.match(embedded, /^data:text\/javascript;base64,/);
    const source = (await readFile(new URL('public/' + file, root), 'utf8')).replaceAll('\r\n', '\n');
    const expected = source.replace(/(['"])\.\/([^'"]+\.js)\1/g,
      (_, quote, name) => quote + 'preview/' + name + quote).replaceAll('/solricks-logo.webp', logo);
    assert.equal(Buffer.from(embedded.split(',')[1], 'base64').toString('utf8'), expected, file);
  }

  assert.match(html, /connect-src 'none'/);
  const scripts = [...html.matchAll(/<script>([\s\S]*?)<\/script>/g)];
  const handler = scripts.find(script => script[1].includes('window.fetch ='));
  const context = {window: {}, URL, Response};
  runInNewContext(handler[1], context);
  const config = await (await context.window.fetch('/studio/config')).json();
  assert.equal(config.preview, true);
  assert.ok(config.workflows.some(flow => flow.id === 'z-image'));
  assert.equal((await context.window.fetch('/studio/gallery/delete', {method: 'POST'})).status, 400);
  assert.equal((await context.window.fetch('/studio/missing')).status, 404);
});
