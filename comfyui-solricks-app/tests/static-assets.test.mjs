// SPDX-License-Identifier: MIT
//
// Copyright (c) 2026 SOLRICKS
//

import assert from 'node:assert/strict';
import test from 'node:test';
import { spawn } from 'node:child_process';
import { mkdtemp, readdir, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';

test('Studio serves every public JavaScript module', {timeout:20000}, async t => {
  const temp = await mkdtemp(join(tmpdir(), 'solricks-assets-'));
  const cwd = fileURLToPath(new URL('../', import.meta.url));
  const child = spawn(process.execPath, ['server/index.mjs'], {
    cwd, env:{...process.env, PORT:'0', STUDIO_HOST:'127.0.0.1', STUDIO_NO_BROWSER:'1', STUDIO_DATA_DIR:temp},
    stdio:['ignore','pipe','pipe']
  });
  t.after(async () => {
    if (child.exitCode === null && child.signalCode === null) {
      const closed = new Promise(resolve => child.once('close', resolve));
      child.kill();
      await closed;
    }
    await rm(temp, {recursive:true, force:true});
  });

  const origin = await new Promise((resolve, reject) => {
    let output = '';
    let errors = '';
    child.stderr.on('data', chunk => { errors += chunk; });
    child.stdout.on('data', chunk => {
      output += chunk;
      const match = output.match(/ComfyUI SOLRICKS App\s+·\s+(http:\/\/127\.0\.0\.1:\d+)/);
      if (match) resolve(match[1]);
    });
    child.on('error', reject);
    child.on('exit', code => reject(new Error('Studio exited (' + code + '): ' + errors)));
  });

  for (const file of await readdir(join(cwd, 'public'))) {
    if (!file.endsWith('.js')) continue;
    const response = await fetch(origin + '/' + file);
    assert.equal(response.status, 200, file);
    assert.match(response.headers.get('content-type'), /javascript/, file);
    assert.ok((await response.text()).length, file);
  }
});
