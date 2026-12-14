// SPDX-License-Identifier: MIT
//
// Copyright (c) 2026 SOLRICKS
//

import assert from 'node:assert/strict';
import test from 'node:test';
import { createScheduler } from '../public/scheduler.js';

function clock() {
  let time = 0;
  let sequence = 0;
  const timers = new Map();
  const errors = [];
  let hidden = false;

  const scheduler = createScheduler({
    now: () => time,
    setTimer(fn, delay) {
      timers.set(++sequence, {fn, at: time + delay});
      assert.equal(timers.size, 1);
      return sequence;
    },
    clearTimer: id => timers.delete(id),
    hidden: () => hidden,
    onError: (name, error) => errors.push([name, error.message])
  });

  async function flush() {
    for (let i = 0; i < 10; i++) await Promise.resolve();
  }

  async function advance(ms) {
    const end = time + ms;
    for (;;) {
      const next = [...timers.entries()].sort((a, b) => a[1].at - b[1].at)[0];
      if (!next || next[1].at > end) break;
      time = next[1].at;
      timers.delete(next[0]);
      next[1].fn();
      await flush();
    }
    time = end;
    await flush();
  }

  return {
    scheduler, advance, flush, timers, errors,
    visibility(value) {
      hidden = value;
      scheduler.visibilityChanged();
    }
  };
}

test('one timer serves independent tasks without overlapping slow requests', async () => {
  const {scheduler, advance, flush, timers} = clock();
  let slow = 0;
  let fast = 0;
  let release;
  scheduler.schedule('slow', () => {
    slow++;
    return new Promise(resolve => { release = resolve; });
  }, {interval: 10, immediate: true});
  scheduler.schedule('fast', () => { fast++; }, {interval: 5, immediate: true});

  await advance(20);
  assert.equal(slow, 1);
  assert.equal(fast, 5);
  release();
  await flush();
  await advance(9);
  assert.equal(slow, 1);
  await advance(1);
  assert.equal(slow, 2);
  scheduler.stop();
  release();
  await flush();
  assert.equal(timers.size, 0);
});

test('hidden tabs pause visual tasks but preserve job status and refresh on return', async () => {
  const {scheduler, advance, visibility} = clock();
  let visual = 0;
  let jobs = 0;
  scheduler.schedule('visual', () => { visual++; }, {interval: 10, immediate: true});
  scheduler.schedule('jobs', () => { jobs++; }, {interval: 10, immediate: true, visibleOnly: false});
  visibility(true);
  await advance(30);
  assert.equal(visual, 0);
  assert.equal(jobs, 4);
  visibility(false);
  await advance(0);
  assert.equal(visual, 1);
  await advance(10);
  assert.equal(visual, 2);
  assert.equal(jobs, 5);
  scheduler.stop();
});

test('failed tasks retry and dialog cancellation does not invalidate a new registration', async () => {
  const {scheduler, advance, errors, flush} = clock();
  const controller = new AbortController();
  let release;
  let reopened = 0;
  scheduler.schedule('dialog', () => new Promise(resolve => { release = resolve; }),
    {interval: 5, immediate: true, signal: controller.signal});
  scheduler.schedule('failure', () => { throw new Error('offline'); }, {interval: 5, immediate: true});

  await advance(0);
  controller.abort();
  scheduler.schedule('dialog', () => { reopened++; }, {interval: 5, immediate: true});
  release();
  await flush();
  await advance(5);
  assert.equal(reopened, 2);
  assert.deepEqual(errors, [['failure', 'offline'], ['failure', 'offline']]);
  scheduler.stop();
});
