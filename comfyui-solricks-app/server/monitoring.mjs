// SPDX-License-Identifier: MIT
//
// Copyright (c) 2026 SOLRICKS
//

import { execFile } from 'node:child_process';
import { join } from 'node:path';
import { promisify } from 'node:util';

const run = promisify(execFile);
const mib = 1024 * 1024;
const nvidiaArgs = [
  '--query-gpu=index,name,memory.used,memory.total,temperature.gpu,utilization.gpu',
  '--format=csv,noheader,nounits'
];
const emptyReading = { vramUsedBytes:null, vramTotalBytes:null, temperatureC:null, memorySource:null };
const knownExecutablePaths = process.platform === 'win32' ? [
  'nvidia-smi.exe',
  ...(process.env.SystemRoot ? [join(process.env.SystemRoot,'System32','nvidia-smi.exe')] : []),
  ...[process.env.ProgramFiles,process.env['ProgramFiles(x86)']].filter(Boolean)
    .map(directory => join(directory,'NVIDIA Corporation','NVSMI','nvidia-smi.exe'))
] : ['nvidia-smi'];
let executable;
let snapshot;
let pending;

function numeric(value) {
  const input = value?.trim();
  return input && /^-?\d+(\.\d+)?$/.test(input) ? Number(input) : null;
}

function fromNvidiaCsv(stdout) {
  return stdout.trim().split(/\r?\n/).flatMap(line => {
    const [rawIndex,name,used,total,temperature,utilization] = line.split(',').map(value => value.trim());
    const index = numeric(rawIndex);
    if (!Number.isInteger(index) || !name) return [];
    const usedMiB = numeric(used);
    const totalMiB = numeric(total);
    return [{
      index, name: name.toLowerCase(),
      temperatureC:numeric(temperature), utilization:numeric(utilization),
      vramUsedBytes:usedMiB != null && usedMiB >= 0 ? usedMiB * mib : null,
      vramTotalBytes:totalMiB != null && totalMiB > 0 ? totalMiB * mib : null
    }];
  });
}

async function queryNvidia() {
  const candidates = new Set([executable,...knownExecutablePaths].filter(Boolean));
  for (const candidate of candidates) {
    try {
      const {stdout} = await run(candidate,nvidiaArgs,{timeout:2200,windowsHide:true,maxBuffer:32768});
      executable = candidate;
      return fromNvidiaCsv(stdout);
    } catch (error) {
      if (error.code !== 'ENOENT') break;
    }
  }
  return [];
}

async function nvidiaReadings() {
  if (snapshot && Date.now() < snapshot.expires) return snapshot.readings;
  pending ??= queryNvidia().then(readings => {
    snapshot = {readings,expires:Date.now() + (readings.length ? 2200 : 10000)};
    return readings;
  }).finally(() => { pending = null; });
  return pending;
}

function matchCudaDevice(device, readings) {
  const description = (device.name || '').trim().toLowerCase();
  const model = description.replace(/^cuda:\d+\s+/,'').replace(/\s+:\s+[^:]+$/,'');
  const matchingNames = readings.filter(reading => reading.name === model);
  if (matchingNames.length === 1) return matchingNames[0];

  const descriptorIndex = description.match(/^cuda:(\d+)/)?.[1];
  const index = Number.isInteger(device.index) ? device.index : numeric(descriptorIndex);
  if (matchingNames.length) return matchingNames.find(reading => reading.index === index);
  if (!model || /^cuda(?::\d+)?$/.test(model)) return readings.find(reading => reading.index === index);
}

export async function readGpuMonitoring(device) {
  if (!device || !['cuda','xpu'].includes(device.type)) return emptyReading;

  const total = device.vram_total;
  const free = device.vram_free;
  const comfyMemory = Number.isFinite(total) && Number.isFinite(free) && total > 0 && free >= 0 ? {
    vramUsedBytes:Math.max(0,total - free), vramTotalBytes:total, memorySource:'comfyui'
  } : emptyReading;

  const gpu = device.type === 'cuda' ? matchCudaDevice(device,await nvidiaReadings()) : null;
  if (gpu?.vramUsedBytes != null && gpu.vramTotalBytes != null) {
    return {
      vramUsedBytes:gpu.vramUsedBytes, vramTotalBytes:gpu.vramTotalBytes,
      temperatureC:gpu.temperatureC, utilization:gpu.utilization, memorySource:'driver'
    };
  }
  return {...comfyMemory,temperatureC:gpu?.temperatureC ?? null};
}
