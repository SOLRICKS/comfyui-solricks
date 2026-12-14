// SPDX-License-Identifier: MIT
//
// Copyright (c) 2026 SOLRICKS
//

import { reportFailure } from '../public/diagnostics.js';
import { readGpuMonitoring } from './monitoring.mjs';

export function collectGpuTime(archive,fromComfy) {
  let lastSample;
  let sampling = false;
  setInterval(async () => {
    if (sampling) return;
    if (!archive.hasPending()) {
      lastSample = null;
      return;
    }
    sampling = true;
    try {
      const queue = await fromComfy('/queue',{signal:AbortSignal.timeout(2500)});
      const job = queue.queue_running?.map(item => archive.get(item[1])).find(record => record?.status === 'pending');
      if (!job) { lastSample = null; return; }
      const system = await fromComfy('/system_stats',{signal:AbortSignal.timeout(2500)});
      const {utilization} = await readGpuMonitoring(system.devices?.[0]);
      const now = Date.now();
      if (Number.isFinite(utilization) && lastSample?.id === job.id) {
        const interval = Math.min(4500,now-lastSample.time);
        job.gpuMs = (job.gpuMs || 0) + Math.round(interval*utilization/100);
      }
      lastSample = {id:job.id,time:now};
    } catch (error) {
      reportFailure('Sample GPU statistics', error);
      // Never count the time between samples when the connection was lost.
      lastSample = null;
    }
    finally { sampling = false; }
  },3000).unref();
}

export function statsFor(records) {
  const days = new Map();
  for (const job of records) {
    if (job.status !== 'saved' || !job.completedAt) continue;
    const date = new Date(job.completedAt);
    const day = [date.getFullYear(),String(date.getMonth()+1).padStart(2,'0'),String(date.getDate()).padStart(2,'0')].join('-');
    if (!days.has(day)) days.set(day,{day,jobs:0,outputs:0,duration:null,gpu:null});
    const row = days.get(day);
    row.jobs++;
    row.outputs += job.files?.length || 0;
    if (Number.isFinite(job.durationMs)) row.duration += job.durationMs;
    if (Number.isFinite(job.gpuMs)) row.gpu += job.gpuMs;
  }
  return {days:[...days.values()].sort((a,b) => b.day.localeCompare(a.day))};
}
