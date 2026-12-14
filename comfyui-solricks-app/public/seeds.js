// SPDX-License-Identifier: MIT
//
// Copyright (c) 2026 SOLRICKS
//

export const MAX_SEED = Number.MAX_SAFE_INTEGER;

export function isSeedName(name) {
  return /^(?:noise[ _-]?)?seed(?:[ _-]\d+)?$/i.test(String(name));
}

export function seedLimits(field = {}) {
  const min = Math.max(0, Number.isFinite(field.min) ? Math.ceil(field.min) : 0);
  const max = Math.min(MAX_SEED, Number.isFinite(field.max) ? Math.floor(field.max) : MAX_SEED);
  if (min > max || !Number.isSafeInteger(min) || !Number.isSafeInteger(max)) {
    throw new Error('The node does not provide a supported seed range.');
  }
  return {min, max};
}

export function parseSeed(value, field = {}) {
  const {min, max} = seedLimits(field);
  const number = typeof value === 'number' ? value :
    typeof value === 'string' && /^\d+$/.test(value.trim()) ? Number(value) : NaN;
  if (!Number.isSafeInteger(number) || number < min || number > max) {
    throw new Error(`Enter a whole seed between ${min} and ${max}.`);
  }
  return number;
}

export function seedSeries(field, value, count = 1, random = false) {
  const {min, max} = seedLimits(field);
  if (!Number.isInteger(count) || count < 1 || count > 64 || count - 1 > max - min) {
    throw new Error('The seed range is too small for this batch.');
  }
  const lastStart = max - count + 1;
  const base = random
    ? min + Math.floor(Math.random() * Math.min(2 ** 48, lastStart - min + 1))
    : parseSeed(value, field);
  if (base > lastStart) throw new Error('Choose a smaller starting seed for this batch.');
  return Array.from({length: count}, (_, index) => base + index);
}

export function restoreSeedValues(workflow, saved = {}) {
  const values = {...saved};
  // Migrate the malformed seed saved by the old Z-Image preset.
  if (workflow.id === 'z-image' && typeof values.seed === 'string' &&
      !/^\d+$/.test(values.seed.trim())) {
    const seed = workflow.fields.find(field => field.seed && field.key === 'seed');
    if (seed) values.seed = seed.value;
  }
  return values;
}
