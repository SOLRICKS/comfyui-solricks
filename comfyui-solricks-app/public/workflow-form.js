// SPDX-License-Identifier: MIT
//
// Copyright (c) 2026 SOLRICKS
//

import { escapeHTML } from './html.js';
import { messageMarkup } from './locale.js';
import { isSeedName } from './seeds.js';

export function errorMarkup(error) {
  return error ? '<div class="inline-error" role="alert">' + messageMarkup('legacy', [error]) + '</div>' : '';
}

export function renderWorkflowForm({workflow, state, client, icon, renderField, inputsOf, choices, stackPanel}) {
  function fields(group) {
    return workflow.fields.filter(field => field.group === group)
      .filter(field => !client || (group === 'prompt' || (group === 'settings' &&
        !field.seed && !['random-seed', 'model', 'unet_name'].includes(field.key) && field.role !== 'model')))
      .filter(field => (!field.exact || state.values['exact-size']) && (!state.values['exact-size'] || !['aspect_ratio', 'megapixels'].includes(field.key)))
      .map(field => renderField(field, state.values[field.key])).join('');
  }

  function mediaActions(entry, source) {
    const actions = [];
    const id = escapeHTML(entry.nodeId);
    if (entry.saved && !source && !client) {
      actions.push(`<button data-action="saved" data-id="${id}" title="${escapeHTML(entry.saved)}">Use workflow file</button>`);
    }
    if (!client) actions.push(`<button data-pick="${id}">Assets</button>`);
    if (source) actions.push(`<button data-action="remove-file" data-id="${id}">Remove</button>`);
    return actions.join('');
  }

  function mediaControls(state) {
    return workflow.media.map((entry, index) => {
      const source = state.media[entry.nodeId];
      const sourceName = source?.name || (source?.saved ? entry.saved : '');
      const visible = escapeHTML(sourceName || 'Choose or drop a file');
      const id = escapeHTML(entry.nodeId);
      const fileId = `upload-${id}`;
      const wide = workflow.media.length % 2 && index === 0 ? ' wide' : '';
      const glyph = ['video', 'audio'].includes(entry.kind) ? entry.kind : 'image';
      const required = entry.required ? ' <span aria-label="Required">*</span>' : '';

      return [
        `<div class="upload${wide}" data-render-key="media:${id}" data-drop="${id}">`,
        `<div class="upload-name">${icon(glyph)}${escapeHTML(entry.label)}${required}</div>`,
        `<input type="file" id="${fileId}" data-file="${id}" accept="${escapeHTML(entry.kind)}/*,.mkv,.flac" hidden>`,
        `<label class="upload-trigger" for="${fileId}" title="${visible}"${sourceName ? ' translate="no"' : ''}>${visible}</label>`,
        `<div class="upload-actions">${mediaActions(entry, source)}</div>`,
        '</div>'
      ].join('');
    }).join('');
  }

  function details(name, label, glyph, contents) {
    if (!contents) return '';
    const opened = (state.details[name] ?? name === 'models') ? ' open' : '';
    return [
      `<details class="details" data-render-key="details:${name}" data-detail="${name}"${opened}>`,
      `<summary>${icon(glyph)}${label}${icon('arrow', 'chev')}</summary>`,
      `<div class="detail-body">${contents}</div></details>`
    ].join('');
  }

  function editableFieldKind(value, options) {
    if (typeof value === 'boolean') return 'toggle';
    if (options.length) return 'select';
    if (typeof value === 'number') return 'number';
    return String(value).length > 76 ? 'textarea' : 'text';
  }

  function nodeParameters(state) {
    if (!state.inspect) {
      return '<div class="advanced-load"><button class="button-secondary" type="button" data-action="inspect"' + (state.inspecting ? ' disabled aria-busy="true"' : '') + '>' + icon('tune') + (state.inspecting ? 'Reading workflow…' : 'Browse node parameters') + '</button></div>';
    }
    const nodes = Object.entries(state.inspect).filter(([, node]) => Object.values(node.inputs || {}).some(value => ['number', 'string', 'boolean'].includes(typeof value)));
    if (!nodes.length) return '<p class="advanced-note">No additional editable node parameters were found.</p>';
    const nodeId = nodes.some(([id]) => id === state.node) ? state.node : nodes[0][0];
    const node = state.inspect[nodeId];
    const entries = Object.entries(node.inputs).flatMap(([key, original]) => {
      if (!['number', 'string', 'boolean'].includes(typeof original)) return [];
      const def = inputsOf(node.class_type)[key];
      const opts = choices(node.class_type, key);
      const constraint = def?.[1] || {};
      const value = state.edits[nodeId]?.[key] ?? original;
      const field = {
        key,
        label: constraint.display_name || key.replaceAll('_', ' '),
        kind: editableFieldKind(original, opts),
        seed: isSeedName(key),
        options: opts,
        min: constraint.min,
        max: constraint.max,
        step: constraint.step
      };
      return [renderField(field, value, nodeId)];
    });
    const options = nodes.map(([id, entry]) => {
      const label = (entry._meta?.title || entry.class_type) + ' #' + id;
      return `<option value="${escapeHTML(id)}"${id === nodeId ? ' selected' : ''}>${escapeHTML(label)}</option>`;
    }).join('');

    return [
      '<div class="advanced-select"><label class="field">',
      '<span class="field-name">Node parameters</span>',
      `<select data-node-picker>${options}</select></label>`,
      `<div class="fields node-options">${entries.join('')}</div>`,
      '<p class="advanced-note">Changes here override the compiled node values for this workflow.</p></div>'
    ].join('');
  }

  const settings = fields('settings');
  const models = fields('models');
  const prompts = fields('prompt');
  const media = mediaControls(state);
  const lora = fields('lora');
  const studio = !client;
  const hasLora = studio && (lora || state.stack.length || workflow.supportsStack);
  const advanced = fields('advanced');
  const output = fields('output');
  let action = `Generate ${workflow.output}`;
  if (workflow.id === 'compare') action = 'Compare videos';
  else if (workflow.id === 'h3-upscale') action = 'Upscale video';
  const withSeed = studio && workflow.fields.some(field => field.seed);
  const variants = withSeed ? '<label class="variation-control"><span>Seed variations</span><select id="variation-count" aria-label="Seed variations">' + [1, 2, 3, 4, 6, 8].map(count => '<option' + (count === state.variations ? ' selected' : '') + '>' + count + '</option>').join('') + '</select></label>' : '';
  const shortcuts = [['inputs', 'Inputs'], ...(models ? [['models', 'Models']] : []), ...(hasLora ? [['lora', 'LoRA']] : []), ['advanced', 'Advanced'], ...(output ? [['output', 'Output']] : [])]
    .map(([id, label]) => '<button type="button" data-jump="' + id + '">' + label + '</button>').join('');
  const blocks = [];
  if (media) {
    blocks.push(`<div class="form-block" data-render-key="media"><h3>Source media</h3><div class="media-list">${media}</div></div>`);
  }
  if (prompts) {
    const links = studio ? [
      '<div class="prompt-links">',
      `<button class="text-button" data-tool="prompts">${icon('file')}Prompt Library</button>`,
      `<button class="text-button" data-tool="batch">${icon('layers')}Batch</button>`,
      '</div>'
    ].join('') : '';
    blocks.push(`<div class="form-block" data-render-key="prompts"><div class="fields">${prompts}</div>${links}</div>`);
  }
  if (settings) {
    const heading = workflow.id === 'compare' ? 'Comparison settings' : 'Generation settings';
    blocks.push(`<div class="form-block" data-render-key="settings"><h3>${heading}</h3><div class="fields tight">${settings}</div></div>`);
  }
  if (studio && models) blocks.push(details('models', 'Models & encoders', 'chip', `<div class="fields">${models}</div>`));
  if (studio && workflow.checked && workflow.missingNodes?.length) {
    const warnings = workflow.missingNodes.map(name => `<div class="warn">${escapeHTML(name)}</div>`).join('');
    blocks.push([
      `<details class="details" data-render-key="dependencies" data-detail="dependencies"${state.details.dependencies ? ' open' : ''}><summary>${icon('file')}${messageMarkup('dependencies', [workflow.missingNodes.length])}</summary>`,
      '<div class="detail-body"><p class="advanced-note">These nodes occur in the workflow, including optional branches.</p>',
      warnings,
      '</div></details>'
    ].join(''));
  }
  if (hasLora) {
    blocks.push(details('lora', 'LoRA & style', 'layers', stackPanel(state.stack) + `<div class="fields">${lora}</div>`));
  }
  if (studio) {
    const advancedFields = advanced ? `<div class="fields">${advanced}</div>` : '';
    blocks.push(details('advanced', 'Advanced settings', 'tune', advancedFields + nodeParameters(state)));
    blocks.push(details('output', 'Output settings', workflow.output, output ? `<div class="fields">${output}</div>` : ''));
  }

  const shortcutBar = studio
    ? `<div class="form-shortcuts" aria-label="Jump to settings">${shortcuts}<button type="button" class="presets-shortcut" data-action="presets">Presets</button></div>`
    : '';
  let runLabel = escapeHTML(action);
  if (state.busy) runLabel = 'Preparing workflow…';
  else if (withSeed && state.variations > 1) runLabel = messageMarkup('variations', [state.variations]);

  return [
    `<section class="panel form-panel" data-render-key="${escapeHTML(workflow.id)}" aria-label="Workflow inputs">`,
    `<div class="panel-header"><h2>${icon('sliders')}Workflow inputs</h2><button type="button" class="text-button" data-action="reset">${icon('reset')}Reset</button></div>`,
    shortcutBar,
    `<div class="form-content">${blocks.join('')}</div>`,
    `<div class="run-footer"><div id="form-error">${errorMarkup(state.error)}</div>${variants}`,
    `<button class="run" type="button" data-action="run"${state.busy ? ' disabled aria-busy="true"' : ''}>${icon(workflow.id === 'compare' ? 'compare' : 'sparkle')}${runLabel}</button>`,
    '</div></section>'
  ].join('');
}
