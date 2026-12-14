// SPDX-License-Identifier: MIT
//
// Copyright (c) 2026 SOLRICKS
//

import { reportFailure } from './diagnostics.js';

export function createScheduler({
  now = () => performance.now(),
  setTimer = setTimeout,
  clearTimer = clearTimeout,
  hidden = () => false,
  onError = reportFailure
} = {}) {
  const tasks = new Map();
  let timer = null;
  let stopped = false;

  function eligible(task) {
    return !task.running && (!task.visibleOnly || !hidden());
  }

  function arm() {
    if (timer !== null) clearTimer(timer);
    timer = null;
    if (stopped) return;

    let deadline = Infinity;
    for (const task of tasks.values()) {
      if (eligible(task)) deadline = Math.min(deadline, task.due);
    }
    if (Number.isFinite(deadline)) {
      timer = setTimer(tick, Math.max(0, deadline - now()));
    }
  }

  function tick() {
    timer = null;
    const time = now();
    for (const task of tasks.values()) {
      if (!eligible(task) || task.due > time) continue;
      task.running = true;
      void Promise.resolve()
        .then(() => {
          if (tasks.get(task.name) === task && !stopped) return task.run();
        })
        .catch(error => onError(task.name, error))
        .finally(() => {
          task.running = false;
          task.due = now() + task.interval;
          arm();
        });
    }
    arm();
  }

  function schedule(name, run, {
    interval,
    immediate = false,
    visibleOnly = true,
    signal
  }) {
    if (!Number.isFinite(interval) || interval <= 0) {
      throw new RangeError('Polling interval must be positive.');
    }
    if (stopped || signal?.aborted) return () => {};
    if (tasks.has(name)) throw new Error('Polling task already registered: ' + name);

    const task = {
      name, run, interval, visibleOnly,
      due: now() + (immediate ? 0 : interval),
      running: false
    };

    function cancel() {
      if (tasks.get(name) === task) tasks.delete(name);
      signal?.removeEventListener('abort', cancel);
      arm();
    }

    task.cancel = cancel;
    tasks.set(name, task);
    signal?.addEventListener('abort', cancel, {once: true});
    arm();
    return cancel;
  }

  function visibilityChanged() {
    if (!hidden()) {
      const time = now();
      for (const task of tasks.values()) {
        if (task.visibleOnly && !task.running) task.due = time;
      }
    }
    arm();
  }

  function stop() {
    stopped = true;
    for (const task of tasks.values()) task.cancel();
    arm();
  }

  return {schedule, visibilityChanged, stop};
}
