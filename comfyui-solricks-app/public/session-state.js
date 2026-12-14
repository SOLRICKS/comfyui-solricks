// SPDX-License-Identifier: MIT
//
// Copyright (c) 2026 SOLRICKS
//

import { readLocal, readLocalJSON, removeLocal, writeLocal, writeLocalJSON } from './diagnostics.js';
import { restoreSeedValues } from './seeds.js';
import { setMediaEnabled } from './workflow-fields.js';

export function defaults(workflow) {
  return Object.fromEntries(workflow.fields.map(field => [field.key, field.value]));
}

export function createSessionStore(config, delayMs = 300) {
  const scope = config.preview ? 'solricks-preview-' : config.client ? 'solricks-client-' : 'solricks-';
  const read = key => readLocalJSON(scope + key, {});
  const values = read('values');
  const jobs = read('jobs');
  const edits = read('edits');
  const stacks = read('stacks');
  const sessions = new Map();
  let timer;
  let pending;

  function get(workflow) {
    if (!sessions.has(workflow.id)) {
      sessions.set(workflow.id, {
        values: {...defaults(workflow), ...restoreSeedValues(workflow, values[workflow.id])},
        media: {},
        stack: stacks[workflow.id] || [],
        job: jobs[workflow.id] || null,
        selected: 0,
        error: '',
        busy: false,
        variations: 1,
        details: {},
        inspect: null,
        edits: edits[workflow.id] || {},
        node: '',
        inspecting: false
      });
    }
    return sessions.get(workflow.id);
  }

  function save(current) {
    clearTimeout(timer);
    pending = null;
    for (const [id, state] of sessions) {
      values[id] = state.values;
      edits[id] = state.edits;
      stacks[id] = state.stack;
      if (state.job?.id) jobs[id] = state.job;
      else delete jobs[id];
    }
    return [
      writeLocalJSON(scope + 'stacks', stacks),
      writeLocalJSON(scope + 'values', values),
      writeLocalJSON(scope + 'jobs', jobs),
      writeLocalJSON(scope + 'edits', edits),
      writeLocal(scope + 'current', current.id)
    ].every(Boolean);
  }

  function flush() {
    return pending ? save(pending) : true;
  }

  function schedule(current) {
    pending = current;
    clearTimeout(timer);
    timer = setTimeout(flush, delayMs);
  }

  function snapshotForClient(current) {
    if (!save(current)) throw new Error('Could not save Studio settings.');
    const copy = {};
    for (const flow of config.workflows) {
      copy[flow.id] = {...get(flow).values};
      for (const entry of flow.media) setMediaEnabled(flow, copy[flow.id], entry, false);
    }

    const saved = [
      writeLocalJSON('solricks-client-values', copy),
      writeLocalJSON('solricks-client-stacks', stacks),
      writeLocalJSON('solricks-client-edits', edits),
      writeLocal('solricks-client-current', current.id),
      removeLocal('solricks-client-jobs')
    ].every(Boolean);

    if (!saved) throw new Error('Could not save Client Mode settings.');
  }

  return {sessions, get, save, schedule, flush, snapshotForClient, currentId: () => readLocal(scope + 'current')};
}
