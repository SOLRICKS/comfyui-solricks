// SPDX-License-Identifier: MIT
//
// Copyright (c) 2026 SOLRICKS
//

import { reportFailure } from './diagnostics.js';

export async function request(path, options = {}) {
  const response = await fetch(path, options);
  const result = await response.json().catch(error => {
    reportFailure('Decode studio response', error);
    return {};
  });
  if (!response.ok) throw new Error(result.error || 'Request failed (' + response.status + ').');
  return result;
}

export function post(path, payload) {
  return request(path, {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(payload)});
}

export class LocalCompiler {
  constructor(origin, access = null) {
    this.origin = origin;
    this.access = access;
  }

  reset() {
    this.frame?.remove();
    this.frame = null;
  }

  async connect() {
    if (this.frame) return;
    this.frame = document.createElement('iframe');
    this.frame.style.cssText = 'position:fixed;left:-10000px;top:0;width:1024px;height:768px;pointer-events:none';
    this.frame.tabIndex = -1;
    this.frame.setAttribute('aria-hidden', 'true');
    this.frame.title = 'Local ComfyUI workflow compiler';
    this.frame.src = this.origin + '/' + (this.access ? '?' + new URLSearchParams({studioCompiler: this.access}) : '');
    document.body.append(this.frame);
    try {
      await this.exchange('connect', undefined, 35000, true);
    } catch (error) {
      this.reset();
      throw error;
    }
  }

  async compile(graph) {
    await this.connect();
    return this.exchange('compile', graph, 60000);
  }

  exchange(action, graph, timeout, repeat = false) {
    const frame = this.frame;
    const id = crypto.randomUUID();
    return new Promise((resolve, reject) => {
      let interval;
      const cleanup = () => {
        clearTimeout(timer);
        clearInterval(interval);
        window.removeEventListener('message', listener);
      };
      const listener = event => {
        if (event.origin !== this.origin || event.source !== frame.contentWindow || event.data?.id !== id || event.data?.channel !== 'solricks-compiler') return;
        cleanup();
        if (event.data.error) reject(new Error(event.data.error));
        else resolve(event.data.result);
      };
      const send = () => frame.contentWindow?.postMessage({channel: 'solricks-studio', id, action, graph}, this.origin);
      const timer = setTimeout(() => {
        cleanup();
        reject(new Error('The local ComfyUI frontend did not respond. Open ComfyUI directly to check that it starts and loads its custom nodes.'));
      }, timeout);
      window.addEventListener('message', listener);
      if (repeat) interval = setInterval(send, 500);
      else send();
    });
  }
}

export function localUpload(file) {
  const suffix = file.name.split('.').at(-1).toLowerCase().replace(/[^a-z0-9]/g, '').slice(0, 8);
  const name = file.name.replace(/\.[^.]*$/, '').normalize('NFKD').replace(/[^a-zA-Z0-9]+/g, '-').replace(/^-|-$/g, '').slice(0, 55) || 'media';
  const form = new FormData();
  form.set('image', file, 'studio-' + crypto.randomUUID().slice(0, 8) + '-' + name + '.' + suffix);
  form.set('type', 'input');
  return request('/studio/upload', {method: 'POST', body: form});
}
