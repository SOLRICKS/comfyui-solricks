// SPDX-License-Identifier: MIT
//
// Copyright (c) 2026 SOLRICKS
//

import { readFile } from 'node:fs/promises';

import { managerFor, mappedNode, exportedPrompt, describe } from './workflow-manager.mjs';

import { modelOverrides, seedOverrides, promptBindings, matchChoice, choicesOf, inputSpecs } from './schema.mjs';
import { isSeedName, parseSeed, seedSeries } from '../public/seeds.js';

const h3Workflows = new Set(['h3-text','h3-image','h3-reference','h3-motion']);
const metadata = [
  ['h3-text', 'Text to Video', 'MiniMax H3', 'video', 'video', 'Generate a video with sound from a written scene.', 43, [48]],
  ['h3-image', 'Image to Video', 'MiniMax H3', 'video', 'video', 'Animate a source image with a prompt and optional reference audio.', 43, [48]],
  ['h3-reference', 'Reference to Video', 'MiniMax H3', 'video', 'video', 'Direct a video with reference images, clips and audio.', 43, [48]],
  ['h3-motion', 'Motion Transfer', 'MiniMax H3', 'video', 'video', 'Transfer movement from a guide video to your reference subject.', 43, [48]],
  ['z-image', 'Z-Image Turbo', 'Z-Image', 'image', 'image', 'Create images with the Z-Image Turbo workflow and your local LoRA.', 36, [8]],
  ['krea', 'Krea 2 Turbo', 'Krea 2 Turbo', 'image', 'image', 'Create images with optional prompt enhancement and LoRA styling.', 30, [29]],
  ['visual-ai', 'Solricks Visual AI', 'Z-Image', 'image', 'image', 'Use the Solricks image workflow with its optional upscale pass.', 62, [65, 99]],
  ['h3-upscale', 'Video Upscale', 'MiniMax H3', 'tools', 'video', 'Upscale a source video while carrying its frame rate and audio.', null, [6]],
  ['compare', 'Compare Videos', 'VideoHelperSuite', 'tools', 'video', 'Combine two source clips into one comparison video.', null, [17]]
];

const mediaByWorkflow = {
  'h3-text': [[67, 'Reference audio', 'audio', false]],
  'h3-image': [[45, 'Start image', 'image', true], [67, 'Reference audio', 'audio', false]],
  'h3-reference': [[45, 'Reference image 1', 'image', false], [127, 'Reference image 2', 'image', false], [156, 'Reference video 1', 'video', false], [155, 'Reference video 2', 'video', false], [67, 'Reference audio', 'audio', false]],
  'h3-motion': [[45, 'Reference subject', 'image', true], [174, 'Second subject', 'image', false], [137, 'Guide video', 'video', true], [67, 'Reference audio', 'audio', false]],
  'h3-upscale': [[1, 'Source video', 'video', true]],
  compare: [[1, 'Video A', 'video', true], [2, 'Video B', 'video', true]]
};

const labels = {
  prompt: 'Prompt', value: 'Duration', float: 'Frame rate', noise_seed: 'Seed',
  aspect_ratio: 'Aspect ratio', megapixels: 'Megapixels', lora_name: 'LoRA 1',
  lora_name_1: 'LoRA 2', strength_model: 'Strength 1', strength_model_1: 'Strength 2'
};
const ratios = ['16:9 (Widescreen)', '9:16 (Portrait Widescreen)', '1:1 (Square)', '4:3 (Standard)', '3:4 (Portrait Standard)'];
const directions = ['right', 'down', 'left', 'up'];
const find = (graph, id) => graph.nodes.find(node => node.id === id);

function field(key, label, kind, value, group, target, extra = {}) {
  return { key, label, kind, value, group, target, ...extra };
}

function rootField(graph, id, index, key, label, kind, group, extra) {
  return field(key, label, kind, find(graph, id).widgets_values[index], group, { scope: 'root', id, index }, extra);
}

function innerField(definition, id, index, key, label, kind, group, extra) {
  return field(key, label, kind, find(definition, id).widgets_values[index], group, { scope: 'inner', id, index }, extra);
}

function exposedFields(graph, parent, definition) {
  return definition.inputs.filter(input => ['STRING','COMBO','INT','FLOAT','BOOLEAN'].includes(input.type)).flatMap((input, index) => {
    const name = input.name;
    const value = parent.widgets_values[index];
    if (!['string', 'number', 'boolean'].includes(typeof value)) return [];
    let kind = typeof value === 'boolean' ? 'toggle' : typeof value === 'number' ? 'number' : 'text';
    let group = 'advanced';
    let label = input.label || labels[name] || name.replaceAll('_', ' ');
    const extra = {};
    if (['prompt', 'auto_prompt_request', 'text'].includes(name) || (parent.id === 30 && name === 'value')) {
      group = 'prompt';
      kind = 'textarea';
      if (name === 'value' || name === 'text') label = 'Prompt';
    }
    if (['aspect_ratio', 'megapixels', 'value', 'float', 'seed', 'noise_seed', 'width', 'height', 'width_1', 'height_1', 'seed_1'].includes(name) && group !== 'prompt' && typeof value !== 'boolean') group = 'settings';
    if (name === 'value' && group === 'settings') { label = 'Duration (s)'; extra.min = 0.2; extra.step = 0.1; }
    if (name === 'float') { label = 'Frame rate'; extra.min = 1; extra.step = 0.01; }
    if (name === 'megapixels') { extra.min = 0.05; extra.step = 0.05; }
    if (name === 'aspect_ratio') { kind = 'select'; extra.options = [...new Set([value, ...ratios])]; extra.catalog = ['ResolutionSelector', 'aspect_ratio']; }
    if (isSeedName(name)) {
      label = 'Seed'; kind = 'number'; group = 'settings';
      extra.min = 0; extra.step = 1; extra.seed = true;
    }
    if (/^(width|height)(_|$)/.test(name)) { label = name.startsWith('width') ? 'Width' : 'Height'; extra.min = 16; extra.step = 1; }
    if (/lora|strength_model/.test(name) || name === 'value_3' || name === 'string_b_1') group = 'lora';
    if (name.startsWith('lora_name')) {
      kind = 'select';
      label = parent.id === 30 ? 'LoRA file' : name.endsWith('_1') ? 'LoRA 2' : 'LoRA 1';
      extra.catalog = ['LoraLoaderModelOnly', 'lora_name'];
    }
    if (name.startsWith('strength_model')) { label = parent.id === 30 ? 'LoRA strength' : name.endsWith('_1') ? 'Strength 2' : 'Strength 1'; extra.step = 0.05; }
    if (name === 'value_3') label = 'Enable LoRA';
    if (name === 'string_b_1') label = 'LoRA trigger';
    if (name === 'value_1') label = 'Enhance prompt';
    if (name === 'thinking') label = 'LLM thinking';
    if (name === 'max_length_1') { label = 'LLM max tokens'; extra.min = 1; extra.step = 1; }
    if (/^(unet|clip|vae)_name$/.test(name)) {
      kind = 'select';
      label = { unet_name: 'Diffusion model', clip_name: 'Text encoder', vae_name: 'VAE' }[name];
      group = name === 'unet_name' ? 'settings' : 'advanced';
      extra.catalog = [{ unet_name: 'UNETLoader', clip_name: 'CLIPLoader', vae_name: 'VAELoader' }[name], name];
    }
    if (name === 'weight_dtype') { label = 'Model weight type'; kind = 'select'; extra.catalog = ['UNETLoader', name]; }
    if (name === 'sampler_name' || name === 'scheduler') { kind = 'select'; extra.catalog = ['KSampler', name]; }
    if (parent.id === 62 && name === 'text') return [rootField(graph, 661, 0, name, label, kind, group)];
    return [field(name, label, kind, value, group, { scope: 'root', id: parent.id, index }, extra)];
  });
}

function samplerFields(definition, ids) {
  return ids.flatMap((id, index) => {
    const node = find(definition, id);
    if (!node) return [];
    const suffix = ids.length > 1 ? ' · pass ' + (index + 1) : '';
    return [[2, 'Steps', 'number', {min: 1, step: 1}], [3, 'CFG', 'number', {min: 0, step: 0.1}], [4, 'Sampler', 'select', {catalog: ['KSampler', 'sampler_name']}], [5, 'Scheduler', 'select', {catalog: ['KSampler', 'scheduler']}], [6, 'Denoise', 'number', {min: 0, max: 1, step: 0.01}]]
      .filter(([slot]) => !node.inputs?.some(input => input.link != null && input.name === {4:'sampler_name',5:'scheduler'}[slot]))
      .map(([slot, label, kind, extra]) => innerField(definition, id, slot, 'sampler-' + id + '-' + slot, label + suffix, kind, 'advanced', extra));
  });
}

function build(meta, graph) {
  const [id, title, model, section, output, parentId, outputIds] = meta;
  const parent = parentId ? find(graph, parentId) : null;
  const definition = parent ? graph.definitions.subgraphs.find(item => item.id === parent.type) : null;
  const fields = parent ? exposedFields(graph, parent, definition) : [];
  const h3 = h3Workflows.has(id);
  const roots = mediaByWorkflow[id] || [];
  const media = roots.map(([nodeId, label, kind, required]) => {
    const value = find(graph, nodeId).widgets_values;
    return {
      nodeId, label, kind, required, saved: Array.isArray(value) ? value[0] : value.video,
      ...(h3 && kind === 'audio' ? {enableField:'boolean'} : {})
    };
  });
  if (h3 || id === 'z-image' || id === 'visual-ai') {
    const unet = h3 ? 34 : id === 'z-image' ? 21 : 28;
    fields.push(innerField(definition, unet, 0, 'model', 'Diffusion model', 'select', 'settings', { catalog: ['UNETLoader', 'unet_name'] }));
  }
  if (h3) {
    for (const [nodeId, label, catalog] of [[21, 'Text encoder', ['CLIPLoader','clip_name']], [7, 'Video VAE', ['VAELoader','vae_name']], [13, 'Audio VAE', ['VAELoader','vae_name']]]) {
      fields.push(innerField(definition, nodeId, 0, 'layer-' + nodeId, label, 'select', 'advanced', { catalog }));
    }
    for (const nodeId of [133,134,135]) {
      const node = find(definition, nodeId);
      if (!node) continue;
      fields.push(field('lora-on-' + nodeId, nodeId === 133 ? 'Enable Pika LoRA' : 'Enable LoRA ' + (nodeId - 133), 'toggle', node.mode === 0, 'lora', {scope:'mode', id:nodeId}));
      if (nodeId === 133) {
        fields.push(innerField(definition, nodeId, 0, 'pika-lora', 'Pika LoRA', 'select', 'lora', {catalog:['LoraLoaderModelOnly','lora_name']}));
        fields.push(innerField(definition, nodeId, 1, 'pika-weight', 'Pika strength', 'number', 'lora', {step:0.05}));
      }
    }
    for (const node of definition.nodes.filter(node => ['KSamplerSelect','ManualSigmas'].includes(node.type))) {
      const isSampler = node.type === 'KSamplerSelect';
      const title = (isSampler ? 'Sampler' : 'Sigmas') + (node.id === (isSampler ? 29 : 90) ? ' · pass 1' : ' · pass 2');
      fields.push(innerField(definition, node.id, 0, 'sampling-' + node.id, title, isSampler ? 'select' : 'text', 'advanced', isSampler ? {catalog:['KSamplerSelect','sampler_name']} : {}));
    }
    fields.push(field('exact-size','Exact base dimensions','toggle',false,'settings',null));
    fields.push(field('width','Width','number',960,'settings',null,{min:32,step:32,exact:true}));
    fields.push(field('height','Height','number',544,'settings',null,{min:32,step:32,exact:true}));
    fields.push(field('stage2-mp','Stage 2 target megapixels','number',find(definition,27).widgets_values[0],'advanced',{scope:'inner',id:27,index:0},{min:0.05,step:0.05}));
  }
  if (id === 'z-image') {
    fields.push(field('lora-on-43', 'Enable LoRA', 'toggle', true, 'lora', { scope:'mode',id:43 }));
    fields.push(innerField(definition,43,2,'clip-strength','Text encoder strength','number','lora',{step:0.05}));
    fields.push(innerField(definition,27,0,'negative','Negative prompt','textarea','prompt'));
    fields.push(...samplerFields(definition,[29,33]));
  }
  if (id === 'visual-ai') fields.push(...samplerFields(definition,[3,615]));
  if (id === 'krea') {
    fields.push(...samplerFields(definition,[3]));
    for (const [key,value] of [['width_1',752], ['height_1',1336], ['seed_1',find(graph,51).widgets_values[0]]]) {
      fields.find(field => field.key === key).value = value;
    }
  }
  if (id === 'h3-upscale') {
    fields.push(rootField(graph,5,1,'upscale-mp','Target megapixels','number','settings',{min:0.1,step:0.1}));
    fields.push(rootField(graph,3,0,'model','Diffusion model','select','settings',{catalog:['UNETLoader','unet_name']}));
    fields.push(rootField(graph,5,0,'upscale-model','Latent upscaler','text','advanced'));
    fields.push(rootField(graph,5,2,'upscale-refiner','Refiner','text','advanced'));
  }
  if (id === 'compare') {
    fields.push(rootField(graph,23,1,'direction','Layout','select','settings',{options:directions}));
    fields.push(rootField(graph,23,2,'match','Fit videos to the same size','toggle','settings'));
  }
  for (const outputId of outputIds) {
    const node = find(graph, outputId);
    if (node.type === 'SaveImage') fields.push(rootField(graph, outputId,0,'filename','File name prefix','text','output'));
    if (node.type !== 'VHS_VideoCombine') continue;
    for (const [key,label,kind,extra] of [
      ['filename_prefix','File name prefix','text',{}],
      ['format','Video format','select',{options:['video/nvenc_h264-mp4','video/h264-mp4','video/h265-mp4','video/webm']}],
      ['pix_fmt','Pixel format','select',{options:['yuv420p','yuv444p','yuv420p10le']}],
      ['bitrate','Bitrate','number',{min:1,step:1}],
      ['megabit','Bitrate in Mb/s','toggle',{}],
      ['save_metadata','Embed metadata','toggle',{}],
      ['save_output','Save to ComfyUI output folder','toggle',{}],
      ['pingpong','Ping-pong loop','toggle',{}],
      ['loop_count','Loop count','number',{min:0,step:1}],
      ...(id === 'compare' ? [['frame_rate','Output FPS','number',{min:1,step:0.01}]] : [])
    ]) {
      fields.push(field(key,label,kind,node.widgets_values[key],'output',{scope:'root',id:outputId,index:key},extra));
    }
  }
  const loraBindings = h3 ? [
    ['lora_name','strength_model','lora-on-134'],
    ['lora_name_1','strength_model_1','lora-on-135'],
    ['pika-lora','pika-weight','lora-on-133']
  ] : id === 'z-image' ? [['lora_name','strength_model','lora-on-43']]
    : id === 'krea' ? [['lora_name_1','strength_model_1','value_3']] : [];
  for (const [key,strength,toggle] of loraBindings) {
    const slot = fields.find(field => field.key === key);
    if (!slot) continue;
    slot.role = 'lora';
    slot.bindings = {strength,toggle};
    const weight = fields.find(field => field.key === strength);
    if (weight) weight.role = 'strength';
  }
  if (fields.some(field => field.seed)) fields.push(field('random-seed','Randomize seed','toggle',false,'settings',null));
  return { id, title, model, section, output, parentId, outputIds, media, fields };
}

export const registry = Object.fromEntries(await Promise.all(metadata.map(async meta => {
  const [id,title,model,section,output,description,parent,outputs] = meta;
  const graph = JSON.parse(await readFile(new URL('../workflows/' + id + '.json', import.meta.url), 'utf8'));
  return [id, { graph, ui: { ...build([id,title,model,section,output,parent,outputs], graph), description }}];
})));
export const catalog = Object.values(registry).map(record => record.ui);

export const workflowManager = managerFor(registry,catalog);
await workflowManager.refresh();

function setWidget(node, index, value) {
  const key = typeof index === 'string' ? index : Object.keys(node.widgets_values_named || {})[index];
  node.widgets_values[index] = value;
  if (key && node.widgets_values_named) node.widgets_values_named[key] = value;
}

function cleanValue(field, value) {
  if (value === undefined) value = field.value;
  if (field.seed) return parseSeed(value, field);
  if (field.kind === 'number') {
    const number = Number(value);
    if (value === '' || value === null || !Number.isFinite(number) || (field.min !== undefined && number < field.min) || (field.max !== undefined && number > field.max)) {
      throw new Error('Enter a valid value for ' + field.label + '.');
    }
    return number;
  }
  if (field.kind === 'toggle') return value === true;
  if (typeof value !== 'string') return field.value;
  return value;
}

export function prepare(id, submitted = {}, files = {}, { inspect = false, definitions } = {}) {
  const record = registry[id];
  if (!Object.hasOwn(registry,id)) throw new Error('Unknown workflow.');
  const {ui} = record;
  const graph = structuredClone(record.graph);
  const parent = ui.parentId ? find(graph, ui.parentId) : null;
  const definition = parent ? graph.definitions.subgraphs.find(item => item.id === parent.type) : null;
  const seedField = ui.fields.find(entry => entry.seed);
  const randomize = !inspect && submitted['random-seed'] === true && seedField;
  const values = Object.fromEntries(ui.fields.map(entry => {
    let value = submitted[entry.key];
    if (randomize && entry === seedField) value = seedSeries(entry, null, 1, true)[0];
    if (entry.category && entry.catalog) {
      value = matchChoice(value ?? entry.value, choicesOf(inputSpecs(definitions?.[entry.catalog[0]])[entry.catalog[1]]));
    }
    return [entry.key, cleanValue(entry, value)];
  }));
  // Submission revalidates the prepared graph. Keep the chosen seed fixed.
  if (seedField) values['random-seed'] = false;
  const activeFiles = Object.fromEntries(ui.media.map(entry => {
    const chosen = files[entry.nodeId];
    const name = chosen === 'saved' ? entry.saved : typeof chosen === 'string' && !/^[\\/]|[\\:\x00-\x1f]/u.test(chosen) && !chosen.split('/').includes('..') ? chosen : '';
    if (!inspect && entry.required && !name) throw new Error('Choose a file for ' + entry.label + '.');
    return [entry.nodeId, name];
  }));
  if (!inspect && id === 'h3-reference' && ![45,127,155,156].some(nodeId => activeFiles[nodeId])) throw new Error('Choose at least one reference image or video.');
  for (const entry of ui.media.filter(entry => entry.enableField)) {
    if (!inspect && values[entry.enableField] && !activeFiles[entry.nodeId]) throw new Error('Choose a reference audio file or turn off Custom Ref Audio.');
    if (activeFiles[entry.nodeId]) values[entry.enableField] = true;
  }
  if (values['exact-size'] && (values.width % 32 || values.height % 32)) throw new Error('Exact H3 width and height must be multiples of 32.');
  for (const {key,target} of ui.fields) {
    if (!target) continue;
    const node = target.scope === 'mapped' ? mappedNode(graph,target) : find(target.scope === 'root' ? graph : definition, target.id);
    if (target.scope === 'mode') node.mode = values[key] ? 0 : 4;
    else setWidget(node,target.index,values[key]);
  }
  for (const entry of ui.media) {
    const node = entry.target ? mappedNode(graph,entry.target) : find(graph,entry.nodeId);
    const name = activeFiles[entry.nodeId];
    if (name) {
      node.mode = 0;
      if (entry.target) {
        setWidget(node,entry.target.index,name);
        if (node.widgets_values.videopreview?.params) node.widgets_values.videopreview.params.filename = name;
      } else if (Array.isArray(node.widgets_values)) setWidget(node,0,name);
      else {
        setWidget(node,'video',name);
        if (node.widgets_values.videopreview?.params) {
          const preview = node.widgets_values.videopreview;
          preview.params.filename = name;
          setWidget(node,'videopreview',preview);
        }
      }
    } else if (entry.nodeId === 67 && ['h3-text','h3-image'].includes(id)) {
      node.mode = 0;
    } else if (!inspect) { if(graph.api) delete node.widgets_values[entry.target.index]; else node.mode = 2; }
  }
  if (h3Workflows.has(id) && values.float !== 24) {
    const durationFrames = find(definition,23);
    setWidget(durationFrames,0,durationFrames.widgets_values[0].replace(/a \* 24/g, 'a * ' + values.float));
  }
  if (id === 'visual-ai') {
    setWidget(find(definition,493),0,values.model);
    find(graph,99).mode = values.value ? 0 : 2;
  }
  if (id === 'z-image') {
    const inputSize = find(definition,28);
    const resize = find(definition,31);
    setWidget(inputSize,0,values.width);
    setWidget(inputSize,1,values.height);
    setWidget(resize,1,values.width);
    setWidget(resize,2,values.height);
  }
  const {candidates} = describe(graph, definitions);
  return {
    graph, prompt: exportedPrompt(graph),
    modelOverrides: modelOverrides(graph, candidates),
    seedOverrides: seedOverrides(graph, ui),
    promptBindings: promptBindings(graph, ui, candidates),
    values, activeFiles,
    needsSilence: ['h3-text', 'h3-image'].includes(id) && !activeFiles[67],
    seed: seedField ? values[seedField.key] : null
  };
}

export function tunePrompt(id, prompt, values) {
  function set(nodeId,key,value) {
    const entry = prompt[String(nodeId)];
    if (entry) entry.inputs[key] = value;
  }
  if (id === 'krea') {
    set('30:5','width',values.width_1);
    set('30:5','height',values.height_1);
    set('30:3','seed',values.seed_1);
  }
  if (values['exact-size']) {
    const ratio = values.width / values.height;
    const snap = value => Math.max(32, Math.round(value / 32) * 32);
    const stage2 = [snap(Math.sqrt(values['stage2-mp'] * 1e6 * ratio)), snap(Math.sqrt(values['stage2-mp'] * 1e6 / ratio))];
    const dims = { '43:22':[values.width,values.height], '43:60':stage2 };
    for (const {inputs} of Object.values(prompt)) {
      for (const [key,link] of Object.entries(inputs)) {
        if (Array.isArray(link) && dims[link[0]] && [0,1].includes(link[1])) inputs[key] = dims[link[0]][link[1]];
      }
    }
  }
  return prompt;
}
