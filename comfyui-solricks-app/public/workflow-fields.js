// SPDX-License-Identifier: MIT
//
// Copyright (c) 2026 SOLRICKS
//

export function setMediaEnabled(workflow, values, entry, enabled) {
  if (entry?.enableField && workflow.fields.some(field => field.key === entry.enableField)) {
    values[entry.enableField] = enabled;
  }
}

export function missingEnabledMedia(workflow, values, media) {
  return workflow.media.find(entry => entry.enableField && values[entry.enableField] && !media[entry.nodeId]);
}

export function applyLora(workflow, values, key, item) {
  const field = workflow.fields.find(field => field.key === key && field.role === 'lora');
  if (!field) throw new Error('Unknown LoRA slot.');
  values[key] = item.name;

  const { strength, toggle } = field.bindings || {};
  if (strength && Object.hasOwn(values, strength)) values[strength] = item.strength;
  if (toggle && Object.hasOwn(values, toggle)) values[toggle] = true;
}
