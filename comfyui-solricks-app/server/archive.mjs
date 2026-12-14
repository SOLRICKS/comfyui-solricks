// SPDX-License-Identifier: MIT
//
// Copyright (c) 2026 SOLRICKS
//

import { reportFailure } from '../public/diagnostics.js';
import { createWriteStream } from 'node:fs';
import { mkdir, readFile, readdir, rename, rm, stat, writeFile } from 'node:fs/promises';
import { basename, dirname, extname, join } from 'node:path';
import { randomUUID } from 'node:crypto';
import { Readable } from 'node:stream';
import { pipeline } from 'node:stream/promises';
import { fileURLToPath } from 'node:url';

const jobsFolder = fileURLToPath(new URL('.archive-jobs/',import.meta.url));
export const outputFolder = fileURLToPath(new URL('../output/',import.meta.url));
const jobIdPattern = /^[a-f0-9-]{36}$/i;
const knownModels = {
  minimax_h3_fl2va_pruned_int8_convrot:'MiniMax H3',
  minimax_h3_ref2va_pruned_int8_convrot:'MiniMax H3',
  zimageturbo_turbo:'Z-Image Turbo',
  krea2_turbo_fp8_scaled:'Krea 2 Turbo'
};

function safeSegment(value) {
  const label = value.replace(/[<>:"/\\|?*\u0000-\u001f]/gu,'_').replace(/^[. ]+|[. ]+$/g,'').slice(0,100).replace(/[. ]+$/g,'') || 'Output';
  return /^(con|prn|aux|nul|com[1-9¹²³]|lpt[1-9¹²³])(?:\.|$)/i.test(label) ? '_' + label : label;
}

export function archiveModel(workflow, prompt) {
  const loader = Object.values(prompt).find(node => node.class_type === 'UNETLoader' && typeof node.inputs.unet_name === 'string');
  if (!loader) return safeSegment(workflow.id === 'compare' ? workflow.title : workflow.model);
  const model = basename(loader.inputs.unet_name.replaceAll('\\','/'));
  const stem = basename(model,extname(model));
  const key = stem.toLowerCase();
  return safeSegment(Object.hasOwn(knownModels,key) ? knownModels[key] : (stem || workflow.model));
}

function plan(record, completedAt, outputs) {
  const date = new Date(completedAt);
  const pad = value => String(value).padStart(2,'0');
  const day = [date.getFullYear(),pad(date.getMonth()+1),pad(date.getDate())].join('-');
  const time = [date.getHours(),date.getMinutes(),date.getSeconds()].map(pad).join('-');
  const prefix = time + '_' + record.id.slice(0,8);
  return outputs.map((output,index) => {
    const ext = extname(output.filename);
    const name = safeSegment(basename(output.filename,ext));
    const sequence = outputs.length > 1 ? '_' + pad(index+1) : '';
    return {
      ...output,
      archivePath: ['output',day,safeSegment(record.model),prefix + sequence + '_' + name + ext.toLowerCase()].join('/')
    };
  });
}

async function writeRecord(record) {
  await mkdir(jobsFolder,{recursive:true});
  const path = join(jobsFolder,record.id + '.json');
  const temporary = path + '.' + randomUUID() + '.part';
  try {
    await writeFile(temporary,JSON.stringify(record),{flag:'wx'});
    await rename(temporary,path);
  } finally {
    await rm(temporary, { force: true }).catch(error => reportFailure('Remove temporary archive file', error));
  }
}

async function copyOutput(output, openMedia) {
  const destination = join(outputFolder,...output.archivePath.split('/').slice(1));
  const existing = await stat(destination).catch(error => {
    if (error.code !== 'ENOENT') throw error;
    return null;
  });
  if (existing?.isFile() && existing.size > 0) return;

  await mkdir(dirname(destination),{recursive:true});
  const temporary = destination + '.' + randomUUID() + '.part';
  try {
    const response = await openMedia(output);
    if (response.status !== 200 || !response.body) {
      await response.body?.cancel();
      throw new Error('ComfyUI output is unavailable (HTTP ' + response.status + ').');
    }
    await pipeline(Readable.fromWeb(response.body),createWriteStream(temporary,{flags:'wx'}));
    if (!(await stat(temporary)).size) throw new Error('ComfyUI returned an empty file.');
    await rename(temporary,destination);
  } finally {
    await rm(temporary, { force: true }).catch(error => reportFailure('Remove temporary archive file', error));
  }
}

async function availableArchiveFiles(files) {
  const available = await Promise.all((files || []).map(async file => {
    const parts = String(file.path || '').split('/');
    if (parts.length !== 4 || parts.shift() !== 'output' ||
        parts.some(part => !part || part === '.' || part === '..' || /[\\:]/u.test(part))) return null;
    try {
      return (await stat(join(outputFolder, ...parts))).isFile() ? file : null;
    } catch (error) {
      if (error.code !== 'ENOENT') reportFailure('Check archived output', error);
      return null;
    }
  }));
  return available.filter(Boolean);
}

export async function createOutputArchive({loadHistory, listMedia, openMedia}) {
  const pending = new Map();
  const records = new Map();
  const running = new Set();
  const retryAt = new Map();
  const unrecorded = new Set();

  await mkdir(outputFolder,{recursive:true}).catch(error => console.warn('Studio output folder:',error.message));
  const stored = await readdir(jobsFolder).catch(error => {
    if (error.code !== 'ENOENT') console.warn('Studio output jobs:',error.message);
    return [];
  });
  for (const name of stored) {
    const id = basename(name,'.json');
    if (!name.endsWith('.json') || !jobIdPattern.test(id)) continue;
    try {
      const record = JSON.parse(await readFile(join(jobsFolder,name),'utf8'));
      if (record.id !== id) continue;
      records.set(id,record);
      if (record.status === 'pending') pending.set(id,record);
    } catch (error) {
      console.warn('Studio output job could not be recovered:',error.message);
    }
  }

  async function advance(record, knownHistory) {
    const id = record.id;
    if (running.has(id) || (retryAt.get(id) ?? 0) > Date.now()) return;
    running.add(id);
    try {
      if (unrecorded.has(id)) {
        await writeRecord(record);
        unrecorded.delete(id);
      }
      const history = knownHistory ?? await loadHistory(id);
      if (!history || !pending.has(id)) return;

      const messages = Array.isArray(history.status?.messages) ? history.status.messages : [];
      const failure = messages.find(([event]) => event === 'execution_error' || event === 'execution_interrupted');
      const failed = history.status?.status_str === 'error' || Boolean(failure);
      const error = failure?.[1]?.exception_message || (failure?.[0] === 'execution_interrupted' ? 'Job interrupted.' : 'ComfyUI reported an execution error.');
      const files = [];
      if (!failed) {
        const finished = messages.find(([event]) => event === 'execution_success')?.[1]?.timestamp;
        const completedAt = Number.isFinite(finished) && Math.abs(finished) <= 8.64e15 ? finished : record.completedAt ?? Date.now();
        if (record.completedAt !== completedAt) {
          record.completedAt = completedAt;
          await writeRecord(record);
        }

        for (const output of plan(record,completedAt,listMedia(history.outputs,record.outputIds))) {
          await copyOutput(output,openMedia);
          files.push({url:output.url,path:output.archivePath});
        }
      }

      const begin = messages.find(([event]) => event === 'execution_start')?.[1]?.timestamp;
      const end = messages.find(([event]) => event === 'execution_success')?.[1]?.timestamp;
      const durationMs = Number.isFinite(begin) && Number.isFinite(end) && end >= begin ? end-begin : null;
      const result = {...record,durationMs,status:failed ? 'failed' : files.length ? 'saved' : 'empty',files,error:failed ? error : null};
      await writeRecord(result);
      records.set(id,result);
      pending.delete(id);
      retryAt.delete(id);
    } catch (error) {
      retryAt.set(id,Date.now()+10000);
      console.warn('Studio output save will retry for ' + id + ': ' + error.message);
    } finally {
      running.delete(id);
    }
  }

  let polling = false;
  function poll() {
    if (polling || !pending.size) return;
    polling = true;
    void (async () => {
      try {
        for (const record of pending.values()) await advance(record);
      } finally {
        polling = false;
      }
    })();
  }

  setInterval(poll,2500).unref();

  return {
    async track(id, model, outputIds, recipe = null) {
      if (!jobIdPattern.test(id)) return;
      const record = {id,model,outputIds,status:'pending',createdAt:Date.now(),recipe};
      await writeRecord(record).catch(error => {
        unrecorded.add(id);
        console.warn('Studio output job will retry saving its state:',error.message);
      });
      records.set(id,record);
      pending.set(id,record);
    },
    get(id) { return records.get(id); },
    hasPending() { return pending.size > 0; },
    records() { return Array.from(records.values()); },
    async cancel(id) {
      const record = pending.get(id);
      if (!record) return false;
      pending.delete(id);
      const result = {...record,status:'cancelled'};
      records.set(id,result);
      retryAt.delete(id);
      unrecorded.delete(id);
      await writeRecord(result);
      return true;
    },
    async status(id, history) {
      const record = pending.get(id);
      if (record) {
        void advance(record,history);
        return {status:'saving',retrying:retryAt.has(id)};
      }
      try {
        const saved = JSON.parse(await readFile(join(jobsFolder,id + '.json'),'utf8'));
        if (saved.status === 'saved') return {status:'saved',files:await availableArchiveFiles(saved.files)};
      } catch (error) {
        if (error.code !== 'ENOENT') console.warn('Studio output status unavailable:',error.message);
      }
      return null;
    }
  };
}
