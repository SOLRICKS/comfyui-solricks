// SPDX-License-Identifier: MIT
//
// Copyright (c) 2026 SOLRICKS
//

import { createReadStream } from 'node:fs';
import { readdir, realpath, stat, lstat, unlink } from 'node:fs/promises';
import { basename, extname, join, relative, isAbsolute, resolve } from 'node:path';
import { pipeline } from 'node:stream/promises';
import { outputFolder } from './archive.mjs';

const dateFolder = /^\d{4}-\d{2}-\d{2}$/;
const mediaPath = key => '/studio/gallery/media?' + new URLSearchParams({file:key});
const namesIn = path => readdir(path,{withFileTypes:true}).catch(error => {
  if (error.code === 'ENOENT') return [];
  throw error;
});

export async function galleryItems(records, types) {
  const snapshots = new Map(records.flatMap(record => (record.files || []).map(file => [file.path,record])));
  const items = [];
  for (const day of await namesIn(outputFolder)) {
    if (!day.isDirectory() || !dateFolder.test(day.name)) continue;
    const dayPath = join(outputFolder,day.name);
    for (const model of await namesIn(dayPath)) {
      if (!model.isDirectory()) continue;
      for (const file of await namesIn(join(dayPath,model.name))) {
        const mime = galleryMime(file.name, types);
        if (!file.isFile() || !mime) continue;
        const key = [day.name,model.name,file.name].join('/');
        const record = snapshots.get('output/' + key);
        items.push({
          key, date:day.name, model:model.name, name:file.name, kind:mime.split('/')[0],
          url:mediaPath(key), jobId:record?.id ?? null, canReuse:Boolean(record?.recipe),
          completedAt:record?.completedAt ?? null, scene:record?.recipe?.scene, workflowId:record?.recipe?.workflowId, seed:record?.recipe?.seed, batch:record?.recipe?.batch
        });
      }
    }
  }
  return items.sort((a,b) => b.date.localeCompare(a.date) || b.name.localeCompare(a.name));
}

function galleryMime(name, types) {
  const extension = extname(name).slice(1).toLowerCase();
  return Object.hasOwn(types, extension) ? types[extension] : null;
}

function galleryParts(name, types) {
  if (typeof name !== 'string') return null;
  const parts = name.split('/');
  if (parts.length !== 3 || !dateFolder.test(parts[0]) || !galleryMime(name, types) ||
      parts.some(part => !part || part === '.' || part === '..' || /[\\:\u0000-\u001f]/u.test(part))) return null;
  return parts;
}

async function entryInfo(path) {
  try {
    return await lstat(path);
  } catch (error) {
    if (error.code === 'ENOENT' || error.code === 'ENOTDIR') return null;
    throw error;
  }
}

export async function deleteGalleryOutput(key, types, records, folder = outputFolder) {
  const parts = galleryParts(key, types);
  if (!parts || parts.some(part => /[. ]$/.test(part))) return 'invalid';

  // A partially archived job can still retry copying its outputs.
  const prefix = /^\d{2}-\d{2}-\d{2}_([a-f0-9]{8})_/i.exec(parts[2])?.[1]?.toLowerCase();
  if (prefix && records.some(record => record.status === 'pending' && record.id.slice(0, 8).toLowerCase() === prefix)) {
    return 'pending';
  }

  const folderPath = resolve(folder);
  if (!(await entryInfo(folderPath))?.isDirectory()) return 'missing';
  const root = await realpath(folderPath);
  let path = root;
  for (const [index, part] of parts.entries()) {
    path = join(path, part);
    const info = await entryInfo(path);
    if (!info || (index === parts.length - 1 ? !info.isFile() : !info.isDirectory())) return 'missing';
  }

  // Refuse aliases, symlinks and directory junctions, including paths outside the archive.
  const canonical = await realpath(path).catch(error => {
    if (error.code === 'ENOENT') return null;
    throw error;
  });
  if (!canonical || relative(root, canonical).split(/[\\/]/u).join('/') !== key) return 'missing';

  try {
    await unlink(path);
  } catch (error) {
    if (error.code === 'ENOENT') return 'missing';
    throw error;
  }
  return 'deleted';
}

function byteRange(header,size) {
  if (!header) return null;
  const parts = /^bytes=(\d*)-(\d*)$/.exec(header);
  if (!parts || (!parts[1] && !parts[2]) || size <= 0) return false;
  const start = parts[1] ? Number(parts[1]) : Math.max(0,size-Number(parts[2]));
  const end = parts[1] && parts[2] ? Math.min(size-1,Number(parts[2])) : size-1;
  return Number.isSafeInteger(start) && Number.isSafeInteger(end) && start <= end ? {start,end} : false;
}

export async function serveGalleryMedia(req,res,query,types) {
  const name = query.get('file') || '';
  const parts = galleryParts(name, types);
  if (!parts) return false;
  const mime = galleryMime(name, types);

  const root = await realpath(outputFolder);
  const file = await realpath(join(root,...parts)).catch(error => {
    if (error.code === 'ENOENT') return null;
    throw error;
  });
  if (!file) return false;
  const rel = relative(root,file);
  if (!rel || isAbsolute(rel) || rel.split(/[\\/]/)[0] === '..') return false;

  const info = await stat(file);
  if (!info.isFile()) return false;
  const {size} = info;
  const range = byteRange(req.headers.range,size);
  const headers = {'Content-Type':mime,'Accept-Ranges':'bytes','Cache-Control':'private, max-age=60','X-Content-Type-Options':'nosniff'};

  if (query.has('download')) headers['Content-Disposition'] =
    "attachment; filename*=UTF-8''" + encodeURIComponent(basename(name)).replace(/['()]/g,c => '%' + c.charCodeAt(0).toString(16));
  if (range === false) {
    res.writeHead(416,{...headers,'Content-Range':'bytes */' + size});
    res.end();
    return true;
  }
  headers['Content-Length'] = range ? range.end - range.start + 1 : size;
  if (range) headers['Content-Range'] = 'bytes ' + range.start + '-' + range.end + '/' + size;
  res.writeHead(range ? 206 : 200,headers);
  await pipeline(createReadStream(file,range || undefined),res);
  return true;
}
