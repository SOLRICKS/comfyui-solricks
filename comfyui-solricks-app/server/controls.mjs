// SPDX-License-Identifier: MIT
//
// Copyright (c) 2026 SOLRICKS
//

import { randomBytes, scrypt, timingSafeEqual } from 'node:crypto';
import { promisify } from 'node:util';
import { execFile } from 'node:child_process';
import { join } from 'node:path';
import { serialized, store } from './storage.mjs';

const derive = promisify(scrypt);
const access = await store('access',{});
const sessions = new Set();
const cookie = 'solricks_mode_' + (process.env.PORT || '3000') + '=';
const token = req => req.headers.cookie?.split(';').map(item => item.trim()).find(value => value.startsWith(cookie))?.slice(cookie.length);
const lock = serialized();
let nextTry = 0;
export function mode(req) {
  const secured = !!access.read().hash;
  return {secured, client:secured ? !sessions.has(token(req)) : token(req)==='client'};
}

export function changeMode(req,res,data) {
  return lock(async () => {
    const password = String(data.password || '');
    if (password.length > 256) throw new Error('Password too long.');
    const {secured,client} = mode(req);
    if (secured && client && !data.client) {
      if (Date.now() < nextTry) throw new Error('Please wait before retrying.');
      const {salt,hash} = access.read();
      const key = await derive(password,salt,64);
      if (!timingSafeEqual(key,Buffer.from(hash,'hex'))) {
        nextTry = Date.now()+1500;
        throw new Error('Incorrect password.');
      }
    }
    if (data.client && !secured && password) {
      if (password.length < 6) throw new Error('Use at least 6 characters.');
      const salt = randomBytes(16).toString('hex');
      const hash = (await derive(password,salt,64)).toString('hex');
      await access.change(state => Object.assign(state,{salt,hash}));
      sessions.clear();
    }
    sessions.delete(token(req));
    const value = data.client ? 'client' : randomBytes(32).toString('hex');
    if (!data.client) sessions.add(value);
    res.setHeader('Set-Cookie',cookie+value+'; HttpOnly; SameSite=Strict; Path=/');
    return {client:!!data.client};
  });
}

const queueBusy = queue => {
  if (!Array.isArray(queue.queue_running) || !Array.isArray(queue.queue_pending)) throw new Error('Queue unavailable.');
  return queue.queue_running.length + queue.queue_pending.length > 0;
};
export async function freeMemory(fromComfy) {
  if (queueBusy(await fromComfy('/queue'))) throw new Error('Wait until the queue is idle.');
  await fromComfy('/free',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({free_memory:true,unload_models:true})});
  return {ok:true};
}

async function shutdownWindows() {
  const path = join(process.env.SystemRoot,'System32','shutdown.exe');
  await promisify(execFile)(path,['/s','/t','0'],{windowsHide:true});
}

export function powerControl({archive,fromComfy,local,runShutdown=shutdownWindows,platform=process.platform,now=Date.now}) {
  const supported = platform === 'win32' && local;
  let armed = null;
  let error = '';
  let reading = false;
  const status = () => ({supported,armed:!!armed,remaining:armed?.deadline ? Math.max(0,Math.ceil((armed.deadline-now())/1000)) : null,error});
  const queue = () => fromComfy('/queue',{signal:AbortSignal.timeout(4000)});
  function cancel(reason='') {
    armed = null;
    error = reason;
    return status();
  }
  async function arm() {
    if (!supported) throw new Error('Use Studio on the Windows host in local mode.');
    const data = await queue();
    if (!queueBusy(data)) throw new Error('Start a Studio job first.');
    const ids = [...data.queue_running,...data.queue_pending].map(job => job[1]).filter(id => archive.get(id)?.status === 'pending');
    if (!ids.length) throw new Error('Start a Studio job first.');
    armed = {ids:new Set(ids),deadline:0};
    error = '';
    return status();
  }
  async function tick() {
    if (!armed || reading) return;
    const task = armed;
    reading = true;
    try {
      const data = await queue();
      if (armed !== task) return;
      if (queueBusy(data)) {
        task.deadline = 0;
        return;
      }
      const jobs = [...task.ids].map(id => archive.get(id));
      if (jobs.some(job => !job || ['failed','cancelled','empty'].includes(job.status))) {
        cancel('Shutdown cancelled. A job did not finish successfully.');
        return;
      }
      if (jobs.some(job => job.status !== 'saved')) {
        task.deadline = 0;
        return;
      }
      if (!task.deadline) task.deadline = now()+60000;
      if (now() >= task.deadline) {
        cancel();
        await runShutdown();
      }
    } catch (err) {
      if (armed === task || !armed) cancel('Shutdown cancelled. ' + err.message);
    } finally {
      reading = false;
    }
  }
  return {arm,cancel,tick,status,
    add(id) {
      if (armed) {
        armed.ids.add(id);
        armed.deadline = 0;
      }
    }
  };
}
