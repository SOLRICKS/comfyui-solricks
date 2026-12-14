// SPDX-License-Identifier: MIT
//
// Copyright (c) 2026 SOLRICKS
//

import { isSeedName, seedSeries } from './seeds.js';

export function submissionPlan(workflow, values, edits, count, rows) {
  if (!Number.isInteger(count) || count < 1 || count > 64 || (rows && rows.length !== count)) {
    throw new Error('Choose between 1 and 64 jobs.');
  }
  const seed = workflow.fields.find(field => field.seed);
  const series = !rows && seed && count > 1
    ? seedSeries(seed, values[seed.key], count, values['random-seed'] === true)
    : null;
  const overrides = structuredClone(edits);

  if (rows || count > 1 || values['random-seed']) {
    for (const inputs of Object.values(overrides)) {
      for (const key of Object.keys(inputs)) {
        if (isSeedName(key)) delete inputs[key];
      }
      if (rows) {
        delete inputs.text;
        delete inputs.prompt;
      }
    }
  }

  const variants = Array.from({length: count}, (_, index) => {
    if (rows) return {...values, ...rows[index]};
    if (series) return {...values, [seed.key]: series[index], 'random-seed': false};
    return values;
  });

  return {variants, edits: overrides};
}
