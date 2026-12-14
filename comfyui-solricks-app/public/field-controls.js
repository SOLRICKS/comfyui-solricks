// SPDX-License-Identifier: MIT
//
// Copyright (c) 2026 SOLRICKS
//

import { escapeHTML } from './html.js';

function fieldIdentity(field, advancedId) {
  const key = escapeHTML(field.key);
  if (advancedId) {
    return ` data-node="${escapeHTML(advancedId)}" data-native="${key}"`;
  }
  return ` data-field="${key}"`;
}

function optionMarkup(item, selected, suffix = '', literal = false) {
  return `<option value="${escapeHTML(item)}"${literal ? ' translate="no"' : ''}${selected ? ' selected' : ''}>${escapeHTML(item)}${suffix}</option>`;
}

export function createFieldRenderer({choices, knownChoices}) {
  function modelControl(field, value, identity) {
    const available = knownChoices(field);
    if (available === null) {
      return {
        control: `<input type="text"${identity} value="${escapeHTML(value)}" placeholder="Model filename">`,
        hint: '<small class="model-hint">Model list unavailable · enter the exact filename.</small>'
      };
    }

    const missing = !available.includes(value);
    const options = [...new Set([value, ...available])].filter(item => typeof item === 'string');
    const entries = options.map(item => {
      const selected = item === value;
      return optionMarkup(item, selected, selected && missing ? ' (not installed)' : '', true);
    }).join('');
    let hint = '';
    if (missing) {
      const message = available.length ? 'Select an installed compatible model.' : 'No models reported by this loader.';
      hint = `<small class="model-hint warn">${message}</small>`;
    }
    return {
      control: `<select${identity} title="${escapeHTML(value)}">${entries}</select>`,
      hint
    };
  }

  function numberAttributes(field) {
    let attributes = ` step="${escapeHTML(field.step ?? 'any')}"`;
    if (field.min != null) attributes += ` min="${escapeHTML(field.min)}"`;
    if (field.max != null) attributes += ` max="${escapeHTML(field.max)}"`;
    return attributes;
  }

  function renderField(field, value, advancedId = '') {
    const label = escapeHTML(field.label);
    const key = escapeHTML(advancedId ? advancedId + ':' + field.key : field.key);
    const identity = fieldIdentity(field, advancedId) + (field.seed ? ' data-seed-control' : '');
    if (field.kind === 'toggle') {
      return `<label class="toggle" data-render-key="field:${key}"><input type="checkbox"${identity}${value ? ' checked' : ''}><span>${label}</span></label>`;
    }

    let control;
    let hint = '';
    if (field.category) {
      ({ control, hint } = modelControl(field, value, identity));
    } else if (field.kind === 'textarea') {
      const secondary = ['negative', 'auto_prompt_request'].includes(field.key) ? ' class="secondary"' : '';
      control = `<textarea${identity}${secondary} placeholder="Describe the shot or image">${escapeHTML(value)}</textarea>`;
    } else if (field.kind === 'select') {
      const live = field.catalog ? choices(...field.catalog) : [];
      const options = [...new Set([value, ...(live.length ? live : field.options || [])])]
        .filter(item => typeof item === 'string' || typeof item === 'number');
      const entries = options.map(item => optionMarkup(item, String(item) === String(value))).join('');
      control = `<select title="${escapeHTML(value)}"${identity}>${entries}</select>`;
    } else {
      const type = field.kind === 'number' ? 'number' : 'text';
      const attrs = type === 'number' ? numberAttributes(field) : '';
      control = `<input type="${type}"${identity} value="${escapeHTML(value)}"${attrs}>`;
    }

    const wide = field.category || field.role === 'model' || field.kind === 'textarea'
      || ['model', 'unet_name', 'filename_prefix'].includes(field.key);
    return `<label class="field${wide ? ' wide' : ''}" data-render-key="field:${key}"><span class="field-name">${label}</span>${control}${hint}</label>`;
  }

  return renderField;
}
