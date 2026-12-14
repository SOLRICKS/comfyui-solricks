// SPDX-License-Identifier: MIT
//
// Copyright (c) 2026 SOLRICKS
//

import { randomUUID } from 'node:crypto';
import { mkdir, rename, rm, stat } from 'node:fs/promises';
import { createWriteStream, createReadStream } from 'node:fs';
import { extname, join } from 'node:path';
import { pipeline } from 'node:stream/promises';
import { Readable } from 'node:stream';
import { checkLength, defaultUploadLimit, limitedChunks } from './http.mjs';
import { dataDir, label, store } from './storage.mjs';

const workspace = await store('workspace',{projects:[],scenes:[],prompts:[],assets:[],loras:[]});
const assetsDir = join(dataDir,'assets');
const time = () => Date.now();

export function sceneFor(id) {
  if (!id) return null;
  const {projects,scenes} = workspace.read();
  const scene = scenes.find(item => item.id === id);
  if (!scene) throw new Error('Scene unavailable. Choose another scene.');
  const project = projects.find(item => item.id === scene.project);
  return {id, name:scene.name, project:project.name};
}

export function workspaceView() {
  const {assets,...data} = workspace.read();
  return {...data, assets:assets.map(({id,kind,name,category,size,createdAt}) =>
    ({id,kind,name,category,size,createdAt,url:'/studio/assets?id=' + id}))};
}

export async function editWorkspace(data) {
  await workspace.change(state => {
    const {section,action,id} = data;
    if (!['projects','scenes','prompts','loras','assets'].includes(section)) throw new Error('Unknown collection.');
    const collection = state[section];
    const index = collection.findIndex(item => item.id === id);
    if (action === 'delete') {
      if (index < 0 || section !== 'prompts') throw new Error('Prompt not found.');
      collection.splice(index,1);
      return;
    }
    if (section === 'scenes' && action === 'draft') {
      if (index < 0 || typeof data.recipe?.workflowId !== 'string') throw new Error('Invalid draft.');
      collection[index].draft = data.recipe;
      return;
    }
    const name = label(data.name,section === 'loras' ? 1024 : 120);
    if (!name) throw new Error('Enter a name.');
    if (section === 'loras') {
      const strength = Number(data.strength);
      if (!Number.isFinite(strength) || Math.abs(strength)>100) throw new Error('Invalid LoRA strength.');
      const thumb = state.assets.find(item => item.id === data.thumb && item.kind === 'image');
      const record = {name,strength,trigger:label(data.trigger,2048),models:label(data.models,500),favorite:data.favorite === true,thumb:thumb?.id};
      const old = collection.find(item => item.name === name);
      if (old) Object.assign(old,record);
      else collection.push({...record,id:randomUUID()});
      return;
    }
    if (id && index < 0) throw new Error('Item not found.');
    const record = collection[index] || {id:randomUUID(),createdAt:time()};
    if (section === 'assets' && !id) throw new Error('Select a file first.');
    if (section === 'scenes') {
      const project = state.projects.find(item => item.id === data.project);
      if (!project) throw new Error('Select a project.');
      record.project = project.id;
      record.notes = label(data.notes,5000);
    }
    if (section === 'prompts') {
      record.text = label(data.text,50000);
      if (!record.text) throw new Error('Enter a prompt.');
    }
    if (['assets','prompts'].includes(section)) record.category = label(data.category,60,'General');
    record.name = name;
    if (!id) collection.unshift(record);
  });
  return workspaceView();
}

export async function saveAsset(req,query,types,max = defaultUploadLimit) {
  const name = label(query.get('name'),220);
  const ext = extname(name).slice(1).toLowerCase();
  if (!Object.hasOwn(types,ext)) throw new Error('Choose a supported image, audio or video file.');
  const id = randomUUID();
  const file = id + '.' + ext;
  const destination = join(assetsDir,file);
  const temp = destination + '.part';
  checkLength(req, max);
  await mkdir(assetsDir,{recursive:true});
  try {
    let size = 0;
    async function* content() {
      for await (const chunk of limitedChunks(req, max)) {
        size += chunk.length;
        yield chunk;
      }
    }
    await pipeline(Readable.from(content(), {objectMode: false}), createWriteStream(temp,{flags:'wx'}));
    if (!size) throw new Error('Empty file.');
    await rename(temp,destination);
    const entry = {id,file,name,size,kind:types[ext].split('/')[0],category:label(query.get('category'),60,'General'),createdAt:time()};
    await workspace.change(state => { state.assets.unshift(entry); });
    return {id,...workspaceView()};
  } catch (error) {
    await rm(destination,{force:true});
    throw error;
  } finally {
    await rm(temp,{force:true});
  }
}

export async function serveAsset(req,res,query,types) {
  const asset = workspace.read().assets.find(item => item.id === query.get('id'));
  if (!asset || !/^[a-f0-9-]{36}\.[a-z0-9]+$/.test(asset.file)) throw new Error('Asset not found.');
  const path = join(assetsDir,asset.file);
  const {size} = await stat(path);
  const range = /^bytes=(\d+)-(\d*)$/.exec(req.headers.range || '');
  const start = range ? Number(range[1]) : 0;
  const end = range?.[2] ? Math.min(size-1,Number(range[2])) : size-1;
  if (start>end) {
    res.writeHead(416,{'Content-Range':'bytes */'+size});
    return res.end();
  }
  const headers = {'Content-Type':types[extname(asset.file).slice(1)],'Content-Length':end-start+1,
    'X-Content-Type-Options':'nosniff','Accept-Ranges':'bytes','Cache-Control':'private, max-age=60'};
  if (range) headers['Content-Range']='bytes '+start+'-'+end+'/'+size;
  res.writeHead(range ? 206 : 200,headers);
  await pipeline(createReadStream(path,{start,end}),res);
}

export function stackLoras(prompt, stack, definitions) {
  if (!Array.isArray(stack) || !stack.length) return;
  if (stack.length > 12) throw new Error('Choose up to 12 additional LoRAs.');
  if (definitions && !definitions.LoraLoaderModelOnly) throw new Error('Install LoraLoaderModelOnly to add a LoRA stack.');
  const sources=Object.entries(prompt).filter(([,node])=>['UNETLoader','CheckpointLoaderSimple','CheckpointLoader','UnetLoaderGGUF','UNETLoaderGGUF'].includes(node.class_type));
  if(sources.length>1) throw new Error('Multiple model loaders are active. Use this workflow’s own LoRA slots or add LoRAs in ComfyUI.');
  const source=sources[0];
  if (!source) throw new Error('Extra LoRAs require a UNETLoader or CheckpointLoader. Use the workflow slots.');
  const refs = [];
  for (const {inputs} of Object.values(prompt)) {
    for (const [key,link] of Object.entries(inputs)) {
      if (Array.isArray(link) && String(link[0]) === source[0] && link[1] === 0) refs.push([inputs,key]);
    }
  }
  if (!refs.length) throw new Error('The model loader has no active MODEL output.');
  let upstream = source[0];
  for (const [index,entry] of stack.entries()) {
    if (!entry.name || typeof entry.name !== 'string' || !Number.isFinite(entry.strength) || Math.abs(entry.strength)>100) throw new Error('Invalid LoRA stack.');
    let id = 'solricks_lora_' + index;
    while (Object.hasOwn(prompt,id)) id += '_';
    prompt[id] = {class_type:'LoraLoaderModelOnly',inputs:{model:[upstream,0],lora_name:entry.name,strength_model:entry.strength}};
    upstream = id;
  }
  for (const [inputs,key] of refs) inputs[key] = [upstream,0];
}
