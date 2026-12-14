// SPDX-License-Identifier: MIT
//
// Copyright (c) 2026 SOLRICKS
//

import { readdir, stat, readFile } from 'node:fs/promises';
import { fileURLToPath } from 'node:url';
import { join, resolve, dirname, extname, isAbsolute } from 'node:path';
import { createHash } from 'node:crypto';
import { modelCategory, isWeight, choicesOf, canonical, inputSpecs } from './schema.mjs';


const covers = new Map();
let cache;
let reading;

async function isFolder(path) {
  return (await stat(path).catch(() => null))?.isDirectory();
}

async function modelRoots(fromComfy) {
  const explicit = process.env.STUDIO_MODELS_DIR;
  if (explicit) {
    const folders = explicit.split(';').filter(Boolean).map(path => resolve(path.trim()));
    for (const path of folders) if (!await isFolder(path)) throw new Error('Check STUDIO_MODELS_DIR. Model folder unavailable.');
    return [...new Set(folders)];
  }
  const info = await fromComfy('/system_stats').catch(() => ({}));
  const args = info.system?.argv || [];
  const main = args.find(value => isAbsolute(value) && /[\\/]main\.py$/i.test(value));
  const base = args.indexOf('--base-directory');
  const options = [
    base >= 0 && args[base+1] && isAbsolute(args[base+1]) && join(args[base+1],'models'),
    main && join(dirname(main),'models'),
    fileURLToPath(new URL('../../../../models/',import.meta.url))
  ];
  const found=[];
  for(const option of options) if(option && await isFolder(option)) found.push(option);
  return [...new Set(found)];
}

async function sidecar(path, neighbors) {
  const base = path.slice(0,-extname(path).length);
  const extras = {};
  for (const ext of ['.preview.webp','.preview.jpg','.preview.png','.webp','.png','.jpg','.jpeg']) {
    if (!neighbors.has(base+ext)) continue;
    const key = createHash('sha256').update(base+ext).digest('hex');
    covers.set(key,base+ext);
    extras.cover = '/studio/models/cover?id=' + key;
    break;
  }
  for (const ext of ['.json','.civitai.info']) {
    if (!neighbors.has(base+ext)) continue;
    try {
      if ((await stat(base+ext)).size > 2*1024*1024) continue;
      const data = JSON.parse(await readFile(base+ext,'utf8'));
      const words = data.trainedWords || data.triggerWords || data.trigger || data['activation text'];
      if (words) extras.trigger = Array.isArray(words) ? words.join(', ') : String(words);
      if (data.baseModel || data.models) extras.models = String(data.baseModel || data.models);
      if (Number.isFinite(data.strength)) extras.strength = data.strength;
      break;
    } catch { /* Invalid sidecar metadata does not invalidate a model. */ }
  }
  return extras;
}

async function inventory(fromComfy, definitions) {
  const roots = await modelRoots(fromComfy);
  const models = [];
  const known = new Set();
  const key = (type,name) => type + '/' + name.replaceAll('\\','/');
  async function walk(folder, type, prefix) {
    const entries = await readdir(folder,{withFileTypes:true}).catch(() => []);
    const neighbors = new Set(entries.filter(entry => entry.isFile()).map(entry => join(folder,entry.name)));
    for (const item of entries) {
      const path = join(folder,item.name);
      if (item.isDirectory()) await walk(path,type,prefix + item.name + '/');
      if (!item.isFile() || !isWeight(path)) continue;
      const info = await stat(path).catch(() => null);
      if (!info) continue;
      const name = prefix + item.name;
      const extras = type === 'loras' ? await sidecar(path,neighbors) : {};
      if(!known.has(key(type,name))) models.push({type,name,size:info.size,...extras});
      known.add(key(type,name));
    }
  }
  covers.clear();
  for (const root of roots) {
    for (const entry of await readdir(root,{withFileTypes:true})) {
      if (entry.isDirectory()) await walk(join(root,entry.name),entry.name,'');
    }
  }
  const normalizedType=type=>({unet:'diffusion_models',clip:'text_encoders'})[type]||type;
  function record(type,name) {
    if(typeof name!=='string'||!name) return;
    type=normalizedType(type);
    const existing=models.find(model=>normalizedType(model.type)===type&&canonical(model.name)===canonical(name));
    if(existing){existing.registered=true;return;}
    if(!known.has(key(type,name))) {known.add(key(type,name));models.push({type,name,size:null,registered:true});}
  }
  // Newer ComfyUI versions expose every registered model directory, including extra paths.
  // Older versions fall back to loader combo lists without requiring filesystem access.
  const folders=await fromComfy('/models',{signal:AbortSignal.timeout(3000)}).catch(()=>null);
  if(Array.isArray(folders)) {
    const queue=folders.filter(name=>typeof name==='string'&&/^[a-zA-Z0-9_-]+$/.test(name)).slice(0,256);
    await Promise.all(Array.from({length:Math.min(8,queue.length)},async()=>{
      while(queue.length) {
        const type=queue.shift();
        const entries=await fromComfy('/models/'+encodeURIComponent(type),{signal:AbortSignal.timeout(3000)}).catch(()=>null);
        if(Array.isArray(entries)) for(const name of entries) record(type,typeof name==='string'?name:name?.name);
      }
    }));
  }
  for(const [classType,definition] of Object.entries(definitions||{})) {
    for(const [name,spec] of Object.entries(inputSpecs(definition))) {
      const files=choicesOf(spec);
      if(!files) continue;
      for(const file of files) {
        const type=modelCategory(classType,name,file,files);
        if(type && isWeight(file)) record(type,file);
      }
    }
  }
  models.sort((a,b)=>a.type.localeCompare(b.type)||a.name.localeCompare(b.name));
  return {models,hasFolder:roots.length>0};
}

export async function modelList(fromComfy,definitions,refresh) {
  if (!refresh && cache && cache.definitions === definitions && Date.now()-cache.time < 60000) return cache.data;
  reading ??= inventory(fromComfy,definitions).then(data => {
    cache = {time:Date.now(),data,definitions};
    return data;
  }).finally(() => { reading = null; });
  return reading;
}

export async function serveCover(res,id,types) {
  const path = covers.get(id);
  if (!path) throw new Error('Cover unavailable.');
  if ((await stat(path)).size > 25*1024*1024) throw new Error('Cover exceeds 25 MiB.');
  const bytes = await readFile(path);
  res.writeHead(200,{'Content-Type':types[extname(path).slice(1)],'Cache-Control':'private, max-age=120','X-Content-Type-Options':'nosniff'});
  res.end(bytes);
}
