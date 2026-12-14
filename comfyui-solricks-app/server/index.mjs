// SPDX-License-Identifier: MIT
//
// Copyright (c) 2026 SOLRICKS
//

import { reportFailure } from '../public/diagnostics.js';
import { editWorkspace, workspaceView, saveAsset, serveAsset, sceneFor, stackLoras } from './workspace.mjs';
import { validateModels, validateSeeds, applySeedOverrides, executedSeed, inputSpecs } from './schema.mjs';
import { isSeedName, parseSeed } from '../public/seeds.js';
import { modelList, serveCover } from './models.mjs';
import { mode, changeMode, freeMemory, powerControl } from './controls.mjs';
import { collectGpuTime, statsFor } from './statistics.mjs';
import http from 'node:http';
import { isIPv4 } from 'node:net';
import { readFile } from 'node:fs/promises';
import { Readable } from 'node:stream';
import { pipeline } from 'node:stream/promises';
import { randomBytes, randomUUID } from 'node:crypto';
import { catalog, prepare, registry, tunePrompt, workflowManager } from './workflows.mjs';
import { openStudio } from './browser.mjs';
import { readGpuMonitoring } from './monitoring.mjs';
import { archiveModel, createOutputArchive } from './archive.mjs';
import { galleryItems, serveGalleryMedia, deleteGalleryOutput } from './gallery.mjs';

const comfy = new URL(process.env.COMFYUI_URL || 'http://127.0.0.1:8188');
if (comfy.protocol !== 'http:' || !['127.0.0.1', 'localhost'].includes(comfy.hostname) || comfy.username || comfy.password || comfy.pathname !== '/' || comfy.search) {
  throw new Error('COMFYUI_URL must be a loopback address, for example http://127.0.0.1:8188.');
}
if (comfy.hostname === 'localhost') comfy.hostname = '127.0.0.1';
const port = Number(process.env.PORT || 3000);
const studioHost = process.env.STUDIO_HOST || '127.0.0.1';
const lan = studioHost !== '127.0.0.1';
if (lan && (!isIPv4(studioHost) || !/^(?:10\.|192\.168\.|172\.(?:1[6-9]|2\d|3[01])\.)/.test(studioHost))) {
  throw new Error('STUDIO_HOST must be the private IPv4 address assigned to this PC.');
}
const bridgePort = lan ? Number(process.env.STUDIO_BRIDGE_PORT || (port ? port+1 : 0)) : 0;
const bridgeAccess = lan ? randomBytes(24).toString('hex') : null;
const compilerCookie = 'solricks_compiler';
const hasCompilerAccess = req => !lan || Boolean(req.headers.cookie?.split(';').some(part => part.trim() === compilerCookie + '=' + bridgeAccess));

let bridgeOrigin;
let studioOrigin;
let fallbackAudio;
let definitionsCache;
const studioOrigins = () => lan ? [studioOrigin] : [studioOrigin,studioOrigin.replace('127.0.0.1','localhost')];
const studioHosts = () => studioOrigins().map(origin => new URL(origin).host);
const assetTypes = { 'index.html':'text/html; charset=utf-8', 'uuid.js':'text/javascript; charset=utf-8', 'app.js':'text/javascript; charset=utf-8', 'styles.css':'text/css; charset=utf-8', 'studio-client.js':'text/javascript; charset=utf-8', 'studio-features.js':'text/javascript; charset=utf-8', 'solricks-logo.webp':'image/webp', 'favicon.ico':'image/x-icon' };
for (const file of ['tools','locale','live','media','manager','library','batch','diagnostics','dom','urls','workflow-fields','seeds','html','tool-dialog','session-state','submission','field-controls','scheduler','messages','workflow-form','preview-panel','library-views']) assetTypes[file+'.js']='text/javascript; charset=utf-8';
assetTypes['tools.css']='text/css; charset=utf-8';
const mimeMedia = { png:'image/png', jpg:'image/jpeg', jpeg:'image/jpeg', webp:'image/webp', gif:'image/gif', mp4:'video/mp4', mov:'video/quicktime', webm:'video/webm', m4v:'video/mp4', wav:'audio/wav', mp3:'audio/mpeg', flac:'audio/flac', ogg:'audio/ogg', m4a:'audio/mp4' };
const uuid = /^[0-9a-f-]{36}$/i;

function json(res, payload, status = 200) {
  res.writeHead(status, { 'Content-Type':'application/json; charset=utf-8', 'Cache-Control':'no-store' });
  res.end(JSON.stringify(payload));
}

async function body(req) {
  const parts = [];
  let length = 0;
  for await (const chunk of req) {
    length += chunk.length;
    if (length > 18 * 1024 * 1024) throw new Error('Workflow request is too large.');
    parts.push(chunk);
  }
  return JSON.parse(Buffer.concat(parts).toString('utf8'));
}

async function comfyFetch(path, options = {}) {
  try {
    return await fetch(new URL(path, comfy), { signal: AbortSignal.timeout(20000), redirect:'error', ...options });
  } catch (err) {
    throw new Error('ComfyUI is unavailable at ' + comfy.origin + '. Open your local ComfyUI and retry.', {cause: err});
  }
}

async function fromComfy(path, options) {
  const response = await comfyFetch(path, options);
  const data = await response.json().catch(() => ({}));
  if (!response.ok) {
    const nodes = Object.entries(data.node_errors || {}).flatMap(([id,node]) =>
      (node.errors || []).map(error => '#' + id + ' ' + (node.class_type || '') + ' · ' + (error.details || error.message || 'Invalid input'))
    );
    const message = nodes.join('\n') || [data.error?.message, data.error?.details].filter(Boolean).join(' · ') ||
      (typeof data.error === 'string' ? data.error : null) || 'ComfyUI returned HTTP ' + response.status + '.';
    throw new Error(message);
  }
  return data;
}

function executionDuration(messages) {
  const started = messages.find(([event]) => event === 'execution_start')?.[1]?.timestamp;
  const finished = messages.find(([event]) => event === 'execution_success')?.[1]?.timestamp;
  return Number.isFinite(started) && Number.isFinite(finished) && finished >= started ? finished - started : null;
}

function terminalTail(text) {
  return text
    .replace(/\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)/g,'')
    .replace(/\x1b\[[0-?]*[ -/]*[@-~]/g,'')
    .split(/\r\n|[\r\n]/)
    .filter(line => line.trim())
    .slice(-120)
    .join('\n')
    .slice(-12000);
}

async function consoleOutput() {
  const raw = await comfyFetch('/internal/logs/raw');
  if (raw.ok) {
    const data = await raw.json().catch(error => {
      reportFailure('Decode raw ComfyUI console response', error);
      return null;
    });
    if (Array.isArray(data?.entries)) {
      const text = data.entries.map(entry => typeof entry?.m === 'string' ? entry.m : '').join('');
      return { available:true, text:terminalTail(text) };
    }
  }

  const legacy = await comfyFetch('/internal/logs');
  if (!legacy.ok) return { available:false, text:'' };
  const bodyText = await legacy.text();
  if (!legacy.headers.get('content-type')?.includes('json')) return { available:true, text:terminalTail(bodyText) };
  try {
    const text = JSON.parse(bodyText);
    if (typeof text === 'string') return { available:true, text:terminalTail(text) };
  } catch (error) {
    reportFailure('Decode ComfyUI console response', error);
  }
  return { available:false, text:'' };
}

async function withSilence() {
  if (fallbackAudio) return fallbackAudio;
  const wav = Buffer.alloc(44 + 24000);
  wav.write('RIFF',0);
  wav.writeUInt32LE(wav.length - 8,4);
  wav.write('WAVEfmt ',8);
  wav.writeUInt32LE(16,16);
  wav.writeUInt16LE(1,20);
  wav.writeUInt16LE(1,22);
  wav.writeUInt32LE(24000,24);
  wav.writeUInt32LE(48000,28);
  wav.writeUInt16LE(2,32);
  wav.writeUInt16LE(16,34);
  wav.write('data',36);
  wav.writeUInt32LE(wav.length - 44,40);
  const form = new FormData();
  form.set('image', new Blob([wav],{type:'audio/wav'}),'solricks-studio-silent-reference.wav');
  form.set('type','input');
  const response = await fromComfy('/upload/image',{method:'POST',body:form});
  fallbackAudio = response.name;
  return fallbackAudio;
}

function viewable(outputs, outputIds) {
  const media = [];
  for (const nodeId of outputIds.map(String)) {
    for (const [collection,items] of Object.entries(outputs?.[nodeId] || {})) {
      if (!Array.isArray(items)) continue;
      for (const item of items) {
        if (typeof item?.filename !== 'string') continue;
        const suffix = item.filename.split('.').at(-1).toLowerCase();
        const mime = mimeMedia[suffix];
        if (!mime) continue;
        const file = {filename:item.filename,subfolder:item.subfolder || '',type:item.type === 'temp' ? 'temp' : 'output'};
        const url = '/studio/media?' + new URLSearchParams(file);
        media.push({ ...file, url, kind:mime.split('/')[0], role:collection });
      }
    }
  }
  return [...new Map(media.map(entry => [entry.url,entry])).values()];
}

function retainOutputPaths(prompt, ids) {
  const selected = {};
  const add = id => {
    if (Object.hasOwn(selected,id)) return;
    const node = prompt[id];
    if (['__proto__','constructor','prototype'].includes(id) || !node || typeof node.class_type !== 'string' || !node.inputs) {
      throw new Error('ComfyUI could not compile node ' + id + '. Check that the workflow and its custom nodes open in ComfyUI.');
    }
    selected[id] = node;
    for (const value of Object.values(node.inputs)) {
      if (Array.isArray(value) && value.length === 2 && typeof value[0] === 'string' && Number.isInteger(value[1])) add(value[0]);
    }
  };
  ids.forEach(id => add(String(id)));
  return selected;
}

function applyEdits(prompt, edits = {}, definitions = {}) {
  for (const [nodeId, nodeEdits] of Object.entries(edits)) {
    const inputs = prompt[nodeId]?.inputs;
    if (!inputs) continue;
    for (const [key, newValue] of Object.entries(nodeEdits || {})) {
      if (!Object.hasOwn(inputs,key)) continue;
      if (isSeedName(key) && !Array.isArray(inputs[key])) {
        const spec = inputSpecs(definitions[prompt[nodeId].class_type])[key];
        inputs[key] = parseSeed(newValue, spec?.[1]);
        continue;
      }
      if (!['number','string','boolean'].includes(typeof inputs[key]) || typeof newValue !== typeof inputs[key]) continue;
      if (typeof newValue === 'number' && !Number.isFinite(newValue)) continue;
      inputs[key] = newValue;
    }
  }
}

function mediaRequest({filename,type,subfolder}) {
  const mime = mimeMedia[filename.split('.').at(-1)?.toLowerCase()];
  if (!mime || /[\\/\u0000-\u001f]/u.test(filename) || !['output','temp'].includes(type) || subfolder.split(/[\\/]/).some(part => part === '..' || /[\u0000-\u001f]/u.test(part))) return null;
  return {mime, url:'/view?' + new URLSearchParams({filename,type,subfolder})};
}

const archive = await createOutputArchive({
  loadHistory:async id => (await fromComfy('/history/' + id,{signal:AbortSignal.timeout(5000)}))[id],
  listMedia:viewable,
  openMedia:output => {
    const media = mediaRequest(output);
    if (!media) throw new Error('Invalid output file.');
    return comfyFetch(media.url,{signal:AbortSignal.timeout(10*60*1000)});
  }
});

async function serveMedia(req, res, query) {
  const filename = query.get('filename') || '';
  const media = mediaRequest({filename,type:query.get('type'),subfolder:query.get('subfolder') || ''});
  if (!media) return json(res,{error:'Invalid output file.'},400);
  const {mime,url} = media;
  const upstream = await comfyFetch(url,{headers:req.headers.range ? {Range:req.headers.range} : {}});
  const headers = {'Content-Type':mime,'Cache-Control':'private, max-age=300','Accept-Ranges':'bytes','X-Content-Type-Options':'nosniff'};
  for (const key of ['content-length','content-range']) {
    const value = upstream.headers.get(key);
    if (value) headers[key] = value;
  }
  if (query.has('download')) headers['Content-Disposition'] = "attachment; filename*=UTF-8''" + encodeURIComponent(filename).replace(/['()]/g,character => '%' + character.charCodeAt(0).toString(16));
  res.writeHead(upstream.status,headers);
  if (upstream.body) await pipeline(Readable.fromWeb(upstream.body),res);
  else res.end();
}

const power = powerControl({archive,fromComfy,local:!lan});
setInterval(() => void power.tick(),2000).unref();
collectGpuTime(archive,fromComfy);

async function getDefinitions(refresh) {
  if (refresh || !definitionsCache) definitionsCache = await fromComfy('/object_info');
  return definitionsCache;
}
const clientPaths = new Set(['/studio/config','/studio/status','/studio/prepare','/studio/submit','/studio/media','/studio/upload','/studio/mode']);
const studio = http.createServer(async (req,res) => {
  try {
    if (!studioHosts().includes(req.headers.host)) return json(res,{error:'Open Studio at its local address.'},403);
    const {pathname,searchParams} = new URL(req.url,studioOrigin);
    if (req.method === 'POST' && !studioOrigins().includes(req.headers.origin)) return json(res,{error:'Request must come from Studio.'},403);
    const access = mode(req);
    if (access.client && pathname.startsWith('/studio/') && !clientPaths.has(pathname) && !(req.method === 'GET' && pathname.startsWith('/studio/jobs/'))) {
      return json(res,{error:'Switch to Studio Mode.'},403);
    }
    if (req.method === 'GET') {
      const asset = pathname === '/' ? 'index.html' : pathname.slice(1);
      if (Object.hasOwn(assetTypes,asset)) {
        res.writeHead(200,{'Content-Type':assetTypes[asset],'Cache-Control':'no-cache','X-Content-Type-Options':'nosniff'});
        return res.end(await readFile(new URL('../public/' + asset,import.meta.url)));
      }
      if (pathname === '/studio/config') {
        await getDefinitions(false).catch(()=>null);
        const version = await workflowManager.refresh(definitionsCache);
        return json(res,{workflows:catalog,bridgeOrigin,bridgeAccess,comfy:comfy.origin,version,...access});
      }
      if (pathname === '/studio/workflows') {
        const refresh = searchParams.has('refresh');
        if (refresh || !definitionsCache) await getDefinitions(refresh).catch(() => null);
        await workflowManager.refresh(definitionsCache,refresh);
        return json(res,workflowManager.list());
      }
      if (pathname === '/studio/workflows/version') return json(res,{version:await workflowManager.refresh(definitionsCache)});
      if (pathname === '/studio/workflows/details') return json(res,workflowManager.details(searchParams.get('id')));
      if (pathname === '/studio/workspace') return json(res,workspaceView());
      if (pathname === '/studio/assets') return await serveAsset(req,res,searchParams,mimeMedia);
      if (pathname === '/studio/statistics') return json(res,statsFor(archive.records()));
      if (pathname === '/studio/power') return json(res,power.status());
      if (pathname === '/studio/models') {
        await getDefinitions(searchParams.has('refresh')).catch(() => null);
        return json(res,await modelList(fromComfy,definitionsCache,searchParams.has('refresh')));
      }
      if (pathname === '/studio/models/cover') return await serveCover(res,searchParams.get('id'),mimeMedia);
      if (pathname === '/studio/status') {
        const data = await fromComfy('/system_stats');
        return json(res,{ready:true,device:data.devices?.[0]?.name || 'ComfyUI',version:data.system?.comfyui_version || ''});
      }
      if (pathname === '/studio/monitoring') {
        const data = await fromComfy('/system_stats',{signal:AbortSignal.timeout(2400)});
        return json(res,await readGpuMonitoring(data.devices?.[0]));
      }
      if (pathname === '/studio/console') return json(res,await consoleOutput());
      if (pathname === '/studio/definitions') {
        const defs=await getDefinitions(searchParams.has('refresh'));
        await workflowManager.refresh(defs);
        return json(res,defs);
      }
      if (pathname === '/studio/media') return await serveMedia(req,res,searchParams);
      if (pathname === '/studio/gallery') return json(res,{items:await galleryItems(archive.records(),mimeMedia)});
      if (pathname === '/studio/gallery/media') {
        if (await serveGalleryMedia(req,res,searchParams,mimeMedia)) return;
        return json(res,{error:'Archived media not found.'},404);
      }
      if (pathname === '/studio/jobs') {
        const queue = await fromComfy('/queue',{signal:AbortSignal.timeout(3000)}).catch(() => null);
        const pending = new Map((queue?.queue_pending || []).map((item,index) => [item[1],index+1]));
        const running = new Set((queue?.queue_running || []).map(item => item[1]));
        const jobs = archive.records().sort((a,b) => (b.createdAt ?? b.completedAt ?? 0)-(a.createdAt ?? a.completedAt ?? 0))
          .map(record => ({
            id:record.id, model:record.model, workflowId:record.recipe?.workflowId || null,
            status:record.status === 'pending' ? running.has(record.id) ? 'running' : pending.has(record.id) ? 'queued' : 'waiting' : record.status,
            position:pending.get(record.id) || null, createdAt:record.createdAt ?? record.completedAt ?? null,
            seed:record.recipe?.seed ?? null, scene:record.recipe?.scene, batch:record.recipe?.batch, durationMs:record.durationMs, error:record.error ?? null, canReuse:Boolean(record.recipe)
          }));
        return json(res,{jobs,online:Boolean(queue)});
      }
      if (pathname === '/studio/recipe') {
        const record = archive.get(searchParams.get('job'));
        return record?.recipe ? json(res,{recipe:record.recipe}) : json(res,{error:'Settings are unavailable for this job.'},404);
      }

      if (pathname.startsWith('/studio/jobs/')) {
        const job = pathname.split('/').at(-1);
        const workflow = registry[searchParams.get('workflow')];
        if (!uuid.test(job) || (!archive.get(job) && !workflow?.ui)) return json(res,{error:'Invalid job.'},400);
        if (archive.get(job)?.status === 'cancelled') return json(res,{status:'cancelled',outputs:[],archive:null});
        const history = (await fromComfy('/history/' + job))[job];
        if (history) {
          const messages = Array.isArray(history.status?.messages) ? history.status.messages : [];
          const failure = messages.find(([event]) => event === 'execution_error' || event === 'execution_interrupted');
          const error = failure?.[1];
          const failed = history.status?.status_str === 'error' || Boolean(failure);
          const outputs = viewable(history.outputs,archive.get(job)?.outputIds || workflow.ui.outputIds);
          const description = failure?.[0] === 'execution_interrupted' ? 'Render interrupted.' :
            (error?.node_type ? error.node_type + ' · ' : '') + (error?.exception_message || 'Render failed.');
          const outputArchive = await archive.status(job,history);
          return json(res,{status:failed ? 'error' : 'complete',outputs,error:failed ? description : null,durationMs:failed ? null : executionDuration(messages),archive:outputArchive});
        }
        const queue = await fromComfy('/queue');
        const running = queue.queue_running?.some(item => item[1] === job);
        const pending = queue.queue_pending?.findIndex(item => item[1] === job);
        return json(res,{status:running ? 'running' : pending === -1 ? 'waiting' : 'queued',position:pending >= 0 ? pending + 1 : null});
      }
    }
    if (req.method === 'POST') {
      if (pathname === '/studio/mode') {
        const result = await changeMode(req,res,await body(req));
        if (result.client) power.cancel();
        return json(res,result);
      }
      if (pathname === '/studio/workflows/import') return json(res,await workflowManager.upload(await body(req),definitionsCache));
      if (pathname === '/studio/workflows') return json(res,await workflowManager.update(await body(req),definitionsCache));
      if (pathname === '/studio/workspace') return json(res,await editWorkspace(await body(req)));
      if (pathname === '/studio/assets') return json(res,await saveAsset(req,searchParams,mimeMedia));
      if (pathname === '/studio/gallery/delete') {
        const data = await body(req);
        if (data?.confirm !== 'delete-archive') return json(res, {error: 'Confirm archive deletion.'}, 400);
        try {
          const result = await deleteGalleryOutput(data.key, mimeMedia, archive.records());
          if (result === 'invalid') return json(res, {error: 'Invalid archived output.'}, 400);
          if (result === 'pending') return json(res, {error: 'Wait until the output is saved.'}, 409);
          if (result === 'missing') return json(res, {error: 'Archived media not found.'}, 404);
          return json(res, {deleted: true});
        } catch (error) {
          reportFailure('Delete archived output', error);
          return json(res, {error: 'Could not delete archived output.'}, 500);
        }
      }
      if (pathname === '/studio/free') return json(res,await freeMemory(fromComfy));
      if (pathname === '/studio/power') {
        const data = await body(req);
        if (!data.arm) return json(res,power.cancel());
        if (data.confirm !== 'shutdown-after-queue') throw new Error('Confirm auto shutdown.');
        return json(res,await power.arm());
      }
    }
    if (req.method === 'POST' && pathname === '/studio/upload') {
      if (!req.headers['content-type']?.startsWith('multipart/form-data;')) return json(res,{error:'Choose a file to upload.'},400);
      const headers = {'Content-Type':req.headers['content-type']};
      if (req.headers['content-length']) headers['Content-Length'] = req.headers['content-length'];
      return json(res,await fromComfy('/upload/image',{method:'POST',headers,body:Readable.toWeb(req),duplex:'half',signal:AbortSignal.timeout(5*60*1000)}));
    }
    if (req.method === 'POST' && pathname === '/studio/prepare') {
      const { id, values, files, inspect } = await body(req);
      const defs=await getDefinitions(false).catch(()=>undefined);
      return json(res,prepare(id,values,files,{inspect:inspect === true,definitions:defs}));
    }
    if (req.method === 'POST' && pathname === '/studio/jobs/cancel') {
      const {id} = await body(req);
      if (!uuid.test(id || '') || archive.get(id)?.status !== 'pending') return json(res,{error:'Only queued Studio jobs can be cancelled.'},409);
      const isQueued = queue => queue.queue_pending?.some(item => item[1] === id);
      const isRunning = queue => queue.queue_running?.some(item => item[1] === id);
      if (!isQueued(await fromComfy('/queue'))) return json(res,{error:'This job has already started or finished.'},409);
      await fromComfy('/queue',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({delete:[id]})});
      const after = await fromComfy('/queue');
      if (isQueued(after) || isRunning(after) || (await fromComfy('/history/' + id))[id] || !await archive.cancel(id)) {
        return json(res,{error:'This job started before it could be removed.'},409);
      }
      return json(res,{status:'cancelled'});
    }
    if (req.method === 'POST' && pathname === '/studio/submit') {
      const {id,clientId,result,values,edits,needsSilence,files,sceneId,batch,stack} = await body(req);
      const entry = registry[id];
      if (!entry?.ui || !uuid.test(clientId || '') || !result?.output || !result.workflow) return json(res,{error:'Invalid workflow submission.'},400);
      const outputIds = id === 'visual-ai' && !values?.value ? [65] : entry.ui.outputIds;
      const defs=await getDefinitions(false);
      const expected=prepare(id,values,files,{inspect:true,definitions:defs});
      const prompt = tunePrompt(id,retainOutputPaths(result.output,outputIds),values || {});
      // Frontend widgets may silently replace unknown filenames while loading a graph.
      // Restore mapped selections before native validation; never pick a different weight.
      validateModels(prompt,defs,expected.modelOverrides);
      const scene = sceneFor(sceneId);
      // Restore compiled widget values first; explicitly edited node inputs keep precedence.
      applySeedOverrides(prompt,defs,expected.seedOverrides);
      applyEdits(prompt,edits,defs);
      validateSeeds(prompt,defs);
      stackLoras(prompt,stack,defs);
      validateModels(prompt,defs);
      if (needsSilence && ['h3-text','h3-image'].includes(id) && prompt['67']) prompt['67'].inputs.audio = await withSilence();
      const job = await fromComfy('/prompt',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({client_id:clientId,prompt,extra_data:{extra_pnginfo:{workflow:result.workflow}}})});
      const primarySeed = entry.ui.fields.find(field => field.seed)?.key;
      const effectiveSeed = executedSeed(prompt, expected, primarySeed);
      const recipe = {
        workflowId:id, scene, stack:stack || [], batch:uuid.test(batch || '') ? batch : null,
        values:expected.values, edits:edits || {}, files:files || {}, seed:effectiveSeed
      };
      await archive.track(job.prompt_id,archiveModel(entry.ui,prompt),outputIds,recipe);
      power.add(job.prompt_id);
      const stages = Object.fromEntries(Object.entries(prompt).map(([key,node]) => [key,node._meta?.title || node.class_type]));
      return json(res,{id:job.prompt_id,number:job.number,stages,seed:effectiveSeed});
    }
    json(res,{error:'Not found.'},404);
  } catch (error) {
    if (res.headersSent) return res.destroy();
    json(res,{error:error.message},400);
  }
});

function upstreamHeaders(req, acceptedOrigins) {
  const headers = {...req.headers, host:comfy.host};
  if (headers.cookie) {
    headers.cookie = headers.cookie.split(';').filter(value=>!value.trim().startsWith('solricks_')).join(';');
    if (!headers.cookie) delete headers.cookie;
  }
  if (acceptedOrigins.includes(headers.origin)) headers.origin = comfy.origin;
  if (headers.referer && acceptedOrigins.some(origin => headers.referer.startsWith(origin + '/'))) headers.referer = comfy.origin + '/';
  return headers;
}

const bridge = http.createServer(async (req,res) => {
  const target = new URL(req.url,bridgeOrigin);
  if (req.headers.host !== new URL(bridgeOrigin).host || target.origin !== bridgeOrigin) return json(res,{error:'Local connection required.'},403);
  if (req.method !== 'GET' && (lan || req.headers.origin !== bridgeOrigin)) return json(res,{error:'Local connection required.'},403);

  const bootstrap = lan && target.pathname === '/' && target.searchParams.get('studioCompiler') === bridgeAccess;
  if (!bootstrap && !hasCompilerAccess(req)) return json(res,{error:'Open the compiler from Studio.'},403);
  target.searchParams.delete('studioCompiler');

  if (target.pathname === '/_solricks/uuid.js') {
    const source = await readFile(new URL('../public/uuid.js',import.meta.url),'utf8');
    res.writeHead(200,{'Content-Type':'text/javascript; charset=utf-8','Cache-Control':'no-store'});
    return res.end(source);
  }
  if (target.pathname === '/_solricks/compiler.js') {
    const source = await readFile(new URL('./compiler.js', import.meta.url),'utf8');
    res.writeHead(200,{'Content-Type':'text/javascript; charset=utf-8','Cache-Control':'no-store'});
    return res.end(source.replace('/* STUDIO_ORIGINS */ []',JSON.stringify(studioOrigins())));
  }
  if (['/api/extensions','/extensions'].includes(target.pathname)) {
    try {
      const extensions = await fromComfy(target.pathname);
      return json(res,[...extensions,'/_solricks/compiler.js']);
    } catch (error) { return json(res,{error:error.message},502); }
  }

  const proxyHeaders = upstreamHeaders(req,[bridgeOrigin]);
  const compilerPage = target.pathname === '/';
  if (lan) delete proxyHeaders.cookie;
  if (lan && compilerPage) {
    proxyHeaders['accept-encoding'] = 'identity';
    delete proxyHeaders['if-none-match'];
    delete proxyHeaders['if-modified-since'];
  }
  const upstream = http.request(new URL(target.pathname + target.search,comfy),{method:req.method,headers:proxyHeaders},async response => {
    try {
      const headers = response.headers;
      if (compilerPage) {
        delete headers['x-frame-options'];
        headers['content-security-policy'] = 'frame-ancestors ' + studioOrigins().join(' ');
      }
      if (lan && compilerPage && response.statusCode === 200) {
        const parts = [];
        for await (const chunk of response) parts.push(chunk);
        const page = Buffer.concat(parts).toString('utf8').replace(/<head[^>]*>/i,tag => tag+'<script src="/_solricks/uuid.js"></script>');
        delete headers['content-length'];
        delete headers.etag;
        headers['cache-control'] = 'no-store';
        headers['referrer-policy'] = 'same-origin';
        if (bootstrap) headers['set-cookie'] = compilerCookie+'='+bridgeAccess+'; Path=/; HttpOnly; SameSite=Strict';
        res.writeHead(200,headers);
        return res.end(page);
      }
      res.writeHead(response.statusCode,headers);
      response.pipe(res);
    } catch (error) {
      if (!res.headersSent) json(res,{error:error.message},502);
      else res.destroy();
    }
  });
  upstream.on('error',error => {
    if (!res.headersSent) json(res,{error:'ComfyUI could not be reached. ' + error.message},502);
    else res.destroy();
  });
  res.on('close',() => { if (!res.writableEnded) upstream.destroy(); });
  req.pipe(upstream);
});

function proxySocket(server, origins, canAccess = () => true) {
  server.on('upgrade',(req,socket,head) => {
    const accepted = origins();
    if (!canAccess(req) || !accepted.includes(req.headers.origin) || !accepted.some(origin => new URL(origin).host === req.headers.host) || !/^\/ws(?:\?|$)/.test(req.url)) return socket.destroy();
    const request = http.request(new URL(req.url,comfy),{headers:upstreamHeaders(req,accepted)});
    socket.on('error',() => request.destroy());
    request.on('upgrade',(response,upstream,buffer) => {
      const lines = ['HTTP/1.1 101 Switching Protocols'];
      for (let i=0;i<response.rawHeaders.length;i+=2) lines.push(response.rawHeaders[i] + ': ' + response.rawHeaders[i+1]);
      socket.write(lines.join('\r\n') + '\r\n\r\n');
      if (buffer.length) socket.write(buffer);
      if (head.length) upstream.write(head);
      upstream.on('error',() => socket.destroy());
      socket.on('close',() => upstream.destroy());
      upstream.on('close',() => socket.destroy());
      upstream.pipe(socket).pipe(upstream);
    });
    request.on('response',() => socket.destroy());
    request.on('error',() => socket.destroy());
    request.end();
  });
}
proxySocket(studio,studioOrigins);
proxySocket(bridge,() => [bridgeOrigin],hasCompilerAccess);

await new Promise((resolve,reject) => bridge.listen(bridgePort,studioHost,resolve).once('error',reject));
bridgeOrigin = 'http://' + studioHost + ':' + bridge.address().port;
try {
  await new Promise((resolve,reject) => studio.listen(port,studioHost,() => {
    studioOrigin = 'http://' + studioHost + ':' + studio.address().port;
    resolve();
  }).once('error',reject));
} catch (error) {
  bridge.close();
  throw error;
}
console.log('ComfyUI SOLRICKS App  ·  ' + studioOrigin);
console.log('Local ComfyUI  ·  ' + comfy.origin);
if (lan) console.log('LAN compiler  ·  ' + bridgeOrigin);
if (process.env.STUDIO_NO_BROWSER !== '1') {
  void openStudio(studioOrigin).then(opened => {
    if (!opened) console.log('Open ' + studioOrigin + ' in Chrome.');
  }).catch(() => console.log('Open ' + studioOrigin + ' in Chrome.'));
}
