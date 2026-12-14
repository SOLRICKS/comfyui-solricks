// SPDX-License-Identifier: MIT
//
// Copyright (c) 2026 SOLRICKS
//

const warningIntervalMs = 30_000;

export function createReporter({
  warn = (...args) => console.warn(...args),
  now = Date.now,
  intervalMs = warningIntervalMs
} = {}) {
  const lastWarning = new Map();

  return (operation, error) => {
    if (error?.name === 'AbortError') return;

    const time = now();
    const previous = lastWarning.get(operation);
    if (previous !== undefined && time - previous < intervalMs) return;

    lastWarning.set(operation, time);
    // Error messages may include credentials or local paths.
    const kind = error instanceof Error ? error.name : 'Error';
    warn(`[SOLRICKS] ${operation} (${kind})`);
  };
}

export const reportFailure = createReporter();

export function readLocal(key, fallback = null) {
  try {
    return localStorage.getItem(key) ?? fallback;
  } catch (error) {
    reportFailure('Read local storage', error);
    return fallback;
  }
}

export function readLocalJSON(key, fallback = null) {
  const raw = readLocal(key);
  if (!raw) return fallback;

  try {
    return JSON.parse(raw) ?? fallback;
  } catch (error) {
    reportFailure('Parse local storage', error);
    return fallback;
  }
}

export function writeLocal(key, value) {
  try {
    localStorage.setItem(key, value);
    return true;
  } catch (error) {
    reportFailure('Write local storage', error);
    return false;
  }
}

export function writeLocalJSON(key, value) {
  try {
    return writeLocal(key, JSON.stringify(value));
  } catch (error) {
    reportFailure('Serialize local storage', error);
    return false;
  }
}

export function removeLocal(key) {
  try {
    localStorage.removeItem(key);
    return true;
  } catch (error) {
    reportFailure('Remove local storage', error);
    return false;
  }
}
