// SPDX-License-Identifier: MIT
//
// Copyright (c) 2026 SOLRICKS
//

import { reportFailure } from '../public/diagnostics.js';
import { mkdir, readFile, rename, rm, writeFile } from 'node:fs/promises';
import { fileURLToPath } from 'node:url';
import { join, resolve } from 'node:path';
import { randomUUID } from 'node:crypto';

export const dataDir = process.env.STUDIO_DATA_DIR ? resolve(process.env.STUDIO_DATA_DIR) : fileURLToPath(new URL('../studio-data/', import.meta.url));
await mkdir(dataDir, {recursive:true});

export function serialized() {
  let tail = Promise.resolve();
  return task => {
    const next = tail.then(task);
    // Keep the queue usable after a failed write. The caller still receives next's rejection.
    tail = next.catch(error => reportFailure('Persist studio data', error));
    return next;
  };
}

export async function atomicFile(path, data) {
  const temporary = path + '.' + randomUUID() + '.part';
  try {
    await writeFile(temporary, data, {flag:'wx', mode:0o600});
    await rename(temporary, path);
  } finally {
    await rm(temporary, { force: true }).catch(error => reportFailure('Remove temporary storage file', error));
  }
}

export async function store(name, initial) {
  const path = join(dataDir, name + '.json');
  let value;
  try {
    value = JSON.parse(await readFile(path, 'utf8'));
  } catch (error) {
    if (error.code !== 'ENOENT') throw error;
    value = initial;
  }
  const lock = serialized();
  return {
    read: () => value,
    change(edit) {
      return lock(async () => {
        const draft = structuredClone(value);
        const result = await edit(draft);
        await atomicFile(path, JSON.stringify(draft, null, 2));
        value = draft;
        return result;
      });
    }
  };
}

export function label(input, limit = 120, fallback = '') {
  return typeof input === 'string' ? input.trim().slice(0,limit) || fallback : fallback;
}
