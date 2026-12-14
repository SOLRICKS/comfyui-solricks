// SPDX-License-Identifier: MIT
//
// Copyright (c) 2026 SOLRICKS
//

import assert from 'node:assert/strict';
import test from 'node:test';
import { spawn } from 'node:child_process';
import { basename, join } from 'node:path';
import { tmpdir } from 'node:os';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { cp, mkdir, mkdtemp, readFile, rm, symlink, writeFile } from 'node:fs/promises';
import { deleteGalleryOutput } from '../server/gallery.mjs';
import { renderGalleryCard } from '../public/studio-features.js';
import { escapeHTML } from '../public/html.js';
import { formatMessage } from '../public/messages.js';

const types = {png: 'image/png', mp4: 'video/mp4'};
const day = '2026-12-26';
const model = 'Z-Image Turbo';
const filename = '19-50-37_6bed6358_ComfyUI_00021_.png';
const key = [day, model, filename].join('/');

test('gallery deletion removes only the requested archive copy', async t => {
  const temp = await mkdtemp(join(tmpdir(), 'solricks-delete-'));
  t.after(() => rm(temp, {recursive: true, force: true}));
  const archive = join(temp, 'archive');
  const original = join(temp, filename);
  const archived = join(archive, day, model, filename);
  const neighbor = join(archive, day, model, 'other.mp4');
  await mkdir(join(archive, day, model), {recursive: true});
  await writeFile(original, 'original');
  await writeFile(archived, 'archive');
  await writeFile(neighbor, 'neighbor');

  assert.equal(await deleteGalleryOutput(key, types, [], archive), 'deleted');
  await assert.rejects(readFile(archived), {code: 'ENOENT'});
  assert.equal(await readFile(original, 'utf8'), 'original');
  assert.equal(await readFile(neighbor, 'utf8'), 'neighbor');
  assert.equal(await deleteGalleryOutput(key, types, [], archive), 'missing');
});

test('gallery deletion rejects unsafe keys and files that may still be archived', async t => {
  const archive = await mkdtemp(join(tmpdir(), 'solricks-delete-keys-'));
  t.after(() => rm(archive, {recursive: true, force: true}));
  const archived = join(archive, day, model, filename);
  await mkdir(join(archive, day, model), {recursive: true});
  await writeFile(archived, 'archive');
  const records = [{id: '6bed6358-1234-1234-1234-123456789abc', status: 'pending'}];

  for (const unsafe of [
    null, 7, '../outside.png', `${day}/../${filename}`, `${day}/${model}/../${filename}`,
    `${day}/${model}\\..${filename}`, `${day}/${model} /file.png`,
    `${day}/${model}/file.png:stream`, `${day}/${model}/file.constructor`,
    `${day}/${model}/file.txt`, `${day}/${model}/file.png.`
  ]) {
    assert.equal(await deleteGalleryOutput(unsafe, types, [], archive), 'invalid');
  }
  assert.equal(await deleteGalleryOutput(key, types, records, archive), 'pending');
  assert.equal(await readFile(archived, 'utf8'), 'archive');
});

test('gallery deletion refuses a directory junction or symlink outside the archive', async t => {
  const temp = await mkdtemp(join(tmpdir(), 'solricks-delete-link-'));
  t.after(() => rm(temp, {recursive: true, force: true}));
  const archive = join(temp, 'archive');
  const outside = join(temp, 'originals');
  await mkdir(join(archive, day), {recursive: true});
  await mkdir(outside);
  await writeFile(join(outside, filename), 'original');
  await symlink(outside, join(archive, day, model), process.platform === 'win32' ? 'junction' : 'dir');

  assert.equal(await deleteGalleryOutput(key, types, [], archive), 'missing');
  assert.equal(await readFile(join(outside, filename), 'utf8'), 'original');
});

test('gallery card exposes a safe delete action and localized confirmation', () => {
  const item = {key: 'a" onclick="bad"><img src=x>', name: 'file.png', kind: 'image',
    date: day, model, url: '/studio/gallery/media?file=foo'};
  const html = renderGalleryCard(item, {icon: () => '', favorite: true, deleting: true});
  assert.ok(html.includes('data-feature="delete-output" data-key="' + escapeHTML(item.key) + '" disabled aria-busy="true"'));
  assert.doesNotMatch(renderGalleryCard(item, {icon: () => ''}), /aria-busy=/);
  assert.doesNotMatch(html, / onclick="bad"/);
  assert.match(html, />Delete<\/button>/);
  assert.match(formatMessage('deleteArchive', [item.name], 'en'), /original ComfyUI file will be kept/);
  assert.match(formatMessage('deleteArchive', [item.name], 'tr'), /Orijinal ComfyUI dosyası korunacak/);
});

test('gallery delete API requires confirmation, origin and Studio Mode', {timeout: 20000}, async t => {
  const temp = await mkdtemp(join(tmpdir(), 'solricks-gallery-api-'));
  const source = fileURLToPath(new URL('../', import.meta.url));
  const cwd = join(temp, 'app');
  let child;
  t.after(async () => {
    if (child && child.exitCode === null && child.signalCode === null) {
      const closed = new Promise(resolve => child.once('close', resolve));
      child.kill();
      await closed;
    }
    await rm(temp, {recursive: true, force: true});
  });
  await cp(source, cwd, {
    recursive: true,
    filter: path => !['studio-data', 'output', '.archive-jobs', 'preview.html', 'node_modules'].includes(basename(path))
  });
  const archived = join(cwd, 'output', day, model, filename);
  const original = join(temp, filename);
  const archiveFolder = join(cwd, 'server', '.archive-jobs');
  const id = '6bed6358-1234-1234-1234-123456789abc';
  await mkdir(join(cwd, 'output', day, model), {recursive: true});
  await mkdir(archiveFolder, {recursive: true});
  await writeFile(archived, 'archive');
  await writeFile(original, 'original');
  const record = {id, model, status: 'saved', createdAt: Date.now(), completedAt: Date.now(),
    files: [{url: '/studio/media?filename=' + filename, path: 'output/' + key}],
    recipe: {workflowId: 'z-image', seed: 42}};
  const recordPath = join(archiveFolder, id + '.json');
  await writeFile(recordPath, JSON.stringify(record));
  child = spawn(process.execPath, ['server/index.mjs'], {
    cwd, env: {...process.env, PORT: '0', STUDIO_HOST: '127.0.0.1', STUDIO_NO_BROWSER: '1',
      STUDIO_DATA_DIR: join(temp, 'data'), STUDIO_WORKFLOWS_DIR: ''},
    stdio: ['ignore', 'pipe', 'pipe']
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
    child.once('error', reject);
    child.once('exit', code => reject(new Error('Studio exited (' + code + '): ' + errors)));
  });
  const post = (path, data, headers = {}) => fetch(origin + path, {
    method: 'POST', headers: {'Content-Type': 'application/json', Origin: origin, ...headers},
    body: JSON.stringify(data)
  });
  const remove = {key, confirm: 'delete-archive'};
  const gallery = async () => {
    const response = await fetch(origin + '/studio/gallery');
    assert.equal(response.status, 200);
    return (await response.json()).items;
  };

  assert.equal((await gallery())[0].key, key);
  assert.equal((await post('/studio/gallery/delete', {key})).status, 400);
  assert.equal((await post('/studio/gallery/delete', remove, {Origin: 'https://invalid.example'})).status, 403);
  const client = await post('/studio/mode', {client: true});
  assert.equal(client.status, 200);
  const cookie = client.headers.get('set-cookie').split(';')[0];
  assert.equal((await post('/studio/gallery/delete', remove, {Cookie: cookie})).status, 403);
  assert.equal(await readFile(archived, 'utf8'), 'archive');

  const response = await post('/studio/gallery/delete', remove);
  assert.equal(response.status, 200);
  assert.deepEqual(await response.json(), {deleted: true});
  assert.deepEqual(await gallery(), []);
  assert.equal((await fetch(origin + '/studio/gallery/media?' + new URLSearchParams({file: key}))).status, 404);
  assert.equal((await post('/studio/gallery/delete', remove)).status, 404);
  assert.equal(await readFile(original, 'utf8'), 'original');
  assert.deepEqual(JSON.parse(await readFile(recordPath, 'utf8')), record);

  const {createOutputArchive} = await import(pathToFileURL(join(cwd, 'server', 'archive.mjs')).href);
  const archive = await createOutputArchive({});
  assert.deepEqual(await archive.status(id), {status: 'saved', files: []});
  assert.equal(archive.get(id).files.length, 1);
});
