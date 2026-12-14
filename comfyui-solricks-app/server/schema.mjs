// SPDX-License-Identifier: MIT
//
// Copyright (c) 2026 SOLRICKS
//

import { isSeedName, parseSeed } from '../public/seeds.js';

// ComfyUI's loader-specific object_info is the authority, not filename guesses.
const weightPattern = /\.(?:safetensors|sft|ckpt|pt|pth|bin|gguf|onnx|pkl|torchscript|pt2|engine|tflite)$/i;
export const isWeight = value => typeof value === 'string' && weightPattern.test(value);
export const canonical = value => String(value).replaceAll('\\','/');
export const inputSpecs = def => ({...def?.input?.required,...def?.input?.optional});
export const choicesOf = spec => Array.isArray(spec?.[0]) ? spec[0] : Array.isArray(spec?.[1]?.options) ? spec[1].options : null;
export function modelCategory(type, key, value, options = []) {
  if(typeof value!=='string') return null;
  const t=String(type).toLowerCase(), k=String(key).toLowerCase();
  if (/^lora(?:_name)?(?:_?\d+)?$|^refiner_lora$|^lora_model$/.test(k)) return 'loras';
  if (/^ckpt(?:_name)?$|checkpoint_name/.test(k)) return 'checkpoints';
  if (/unet|diffusion_model|transformer_name/.test(k)) return 'diffusion_models';
  if (/vae(?:_name)?(?:_?\d+)?$/.test(k)) return 'vae';
  if (/clip_vision|vision_encoder/.test(k) || /clipvision/.test(t)) return 'clip_vision';
  if (/clip_name|text_encoder|encoder_name|gemma_path/.test(k) || /cliploader|textencoderloader/.test(t) && /model|name|path|encoder/.test(k)) return 'text_encoders';
  if (/control.?net/.test(k) || /controlnetloader/.test(t)) return 'controlnet';
  if (/upscale_model|upscaler_name/.test(k) || /upscale.*loader|latentupscaler/.test(t) && /model|name|file/.test(k) && (isWeight(value)||options.some(isWeight))) return /latent|h3/.test(t) ? 'latent_upscale_models' : 'upscale_models';
  if (/embeddings?/.test(k)) return 'embeddings';
  if (/style_model/.test(k)) return 'style_models';
  if (/gligen/.test(k)) return 'gligen';
  if (/hypernetwork/.test(k)) return 'hypernetworks';
  if (/model_name|^model$|model_path|model_file|^name$/.test(k) && /loader|upscaler|model/.test(t) && (isWeight(value)||options.some(isWeight)||/loader/.test(t)&&options.length>0)) return /facerestore/.test(t) ? 'facerestore_models' : 'models';
  if (isWeight(value) || options.some(isWeight)) return 'models';
  return null;
}
export function matchChoice(value, options) {
  if (!Array.isArray(options)) return value;
  if (options.includes(value)) return value;
  const normalized=options.filter(item=>typeof item==='string'&&canonical(item)===canonical(value));
  if(normalized.length===1) return normalized[0];
  const base=canonical(value).split('/').at(-1);
  if(!base) return value;
  const matches=options.filter(item=>typeof item==='string'&&canonical(item).split('/').at(-1)===base);
  return matches.length===1?matches[0]:value;
}
export function makeFamily(name, graph) {
  const groups=[graph,...(graph.definitions?.subgraphs||[])];
  const types=groups.flatMap(g=>(g.nodes||[]).map(n=>n.type)).join(' ');
  const weights=groups.flatMap(g=>(g.nodes||[]).flatMap(n=>Object.values(n.widgets_values||{}).filter(isWeight))).join(' ');
  // Workflow title and actual model paths take precedence over supporting nodes
  // (e.g. MiniMax H3 graphs can also contain LTX latent utility nodes).
  const patterns=[['MiniMax H3',/mini.?max[ _.-]*h3|\bh3[-_ ]/i],['LTX-2.5',/ltx[ _.-]*2[_.-]5|ltx2_5/i],['LTX-2.3',/ltx[ _.-]*2[_.-]3|ltx2_3/i],['LTX',/\bltx(?:v|[-_ .]2)?/i],['Z-Image Turbo',/z[ _.-]*image|zimage|\bzit\b/i],['Krea 2 Turbo',/krea[ _.-]*2|krea/i],['Wan',/\bwan(?:[ _.-]*2|video)/i],['FLUX',/flux/i],['Qwen Image',/qwen[ _.-]*image/i],['SDXL',/sdxl|stable.diffusion.xl/i],['Hunyuan',/hunyuan/i],['Cosmos',/cosmos/i]];
  for(const source of [name,weights,types]) for(const [family,re] of patterns) if(re.test(source)) return family;
  return 'Custom workflows';
}
export function workflowMode(name,analysis,output) {
  const s=name.replaceAll('_',' ').replaceAll('-',' ');
  if (/motion.transfer|\br2v.motion/i.test(s)) return 'Motion transfer';
  if (/first.*last|\bflf\b|\bflf2v\b/i.test(s)) return 'First / last frame';
  if (/reference.to.video|\bref2v\b|\br2v\b/i.test(s)) return 'Reference to video';
  if (/image.to.video|\bi2v\b/i.test(s)) return 'Image to video';
  if (/text.to.video|\bt2v\b/i.test(s)) return 'Text to video';
  if (/video.to.video|\bv2v\b/i.test(s)) return 'Video to video';
  if (/upscal|compar|repair|hdr|anti.alias/i.test(s)) return 'Tools';
  const images=analysis.candidates.filter(c=>c.role==='image').length;
  const videos=analysis.candidates.filter(c=>c.role==='video').length;
  if(output==='video') return videos?'Video to video':images>1?'Reference to video':images?'Image to video':'Text to video';
  if(output==='audio') return 'Audio';
  return images?'Image to image':'Text to image';
}
export const defaultCatalog = (type,key,category) => {
  const defaults={checkpoints:['CheckpointLoaderSimple','ckpt_name'],diffusion_models:['UNETLoader','unet_name'],vae:['VAELoader','vae_name'],text_encoders:['CLIPLoader','clip_name'],loras:['LoraLoaderModelOnly','lora_name'],clip_vision:['CLIPVisionLoader','clip_name'],controlnet:['ControlNetLoader','control_net_name'],upscale_models:['UpscaleModelLoader','model_name'],latent_upscale_models:['LatentUpscaleModelLoader','model_name']};
  return type && key ? [type,key] : defaults[category] || null;
};

// Follow a widget through nested subgraph inputs to the executable node IDs.
function mappedOverrides(graph, candidates) {
  const groups = new Map((graph.definitions?.subgraphs || []).map(group => [group.id, group]));
  const result = [];

  function destination(node, name, path, value, seen, fieldKey) {
    const group = groups.get(node.type);
    if (!group) {
      result.push({id:path, type:node.type, name, value, ...(fieldKey ? {fieldKey} : {})});
      return;
    }
    if (seen.has(group.id)) return;

    const next = new Set(seen).add(group.id);
    const links = group.inputs?.find(input => input.name === name)?.linkIds || [];
    for (const id of links) {
      const link = group.links?.find(entry => String(entry.id ?? entry[0]) === String(id));
      const child = group.nodes?.find(entry => String(entry.id) === String(link?.target_id ?? link?.[3]));
      const childName = child?.inputs?.[link?.target_slot ?? link?.[4]]?.name;
      if (childName) destination(child, childName, path + ':' + child.id, value, next, fieldKey);
    }
  }

  function walk(nodes, group = '', prefix = '', seen = new Set()) {
    for (const node of nodes) {
      if ([2, 4].includes(node.mode)) continue;
      const id = prefix + node.id;
      for (const field of candidates) {
        if (String(field.target.id) !== String(node.id) || field.target.group !== group) continue;
        destination(node, field.name, id, node.widgets_values[field.target.index], new Set(), field.fieldKey);
      }
      if (groups.has(node.type) && !seen.has(node.type)) {
        walk(groups.get(node.type).nodes, node.type, id + ':', new Set(seen).add(node.type));
      }
    }
  }

  walk(graph.nodes);
  return result;
}

export function modelOverrides(graph, candidates) {
  return mappedOverrides(graph, candidates.filter(candidate => candidate.category));
}

export function seedOverrides(graph, ui) {
  const group = graph.nodes.find(node => node.id === ui.parentId)?.type;
  const candidates = ui.fields.filter(field => field.seed && field.target).map(field => ({
    fieldKey: field.key,
    name: field.target.name || field.key,
    target: {
      ...field.target,
      group: field.target.scope === 'mapped' ? field.target.group :
        field.target.scope === 'inner' ? group : ''
    }
  }));
  return mappedOverrides(graph, candidates);
}

export function promptBindings(graph, ui, candidates) {
  const parentGroup = graph.nodes.find(node => node.id === ui.parentId)?.type;
  const fields = ui.fields.filter(field => field.group === 'prompt' && field.target);
  const mapped = fields.flatMap(field => {
    const {scope, group, id, index} = field.target;
    const targetGroup = scope === 'mapped' ? group : scope === 'inner' ? parentGroup : '';
    const candidate = candidates.find(({target}) => target.group === targetGroup &&
      String(target.id) === String(id) && target.index === index);
    return candidate ? [{...candidate, fieldKey: field.key}] : [];
  });
  return mappedOverrides(graph, mapped).map(({id, name, fieldKey}) => ({id, name, fieldKey}));
}

export function applySeedOverrides(prompt, definitions = {}, overrides = []) {
  for (const override of overrides) {
    const node = prompt[override.id];
    if (node?.class_type === override.type && Object.hasOwn(node.inputs, override.name) &&
        !Array.isArray(node.inputs[override.name])) {
      const spec = inputSpecs(definitions[node.class_type])[override.name];
      try {
        node.inputs[override.name] = parseSeed(override.value, spec?.[1]);
      } catch (error) {
        throw new Error(`#${override.id} ${node.class_type} / ${override.name}: ${error.message}`);
      }
    }
  }
  return prompt;
}

export function validateSeeds(prompt, definitions = {}, overrides = []) {
  applySeedOverrides(prompt, definitions, overrides);
  for (const [id, node] of Object.entries(prompt)) {
    const specs = inputSpecs(definitions[node.class_type]);
    for (const [key, value] of Object.entries(node.inputs || {})) {
      if (!isSeedName(key) || Array.isArray(value)) continue;
      try {
        node.inputs[key] = parseSeed(value, specs[key]?.[1]);
      } catch (error) {
        throw new Error(`#${id} ${node.class_type} / ${key}: ${error.message}`);
      }
    }
  }
  return prompt;
}

export function executedSeed(prompt, prepared, primaryKey) {
  if (prepared.seed == null) return null;
  const values = new Set();
  for (const binding of prepared.seedOverrides.filter(item => item.fieldKey === primaryKey)) {
    const node = prompt[binding.id];
    const value = node?.inputs?.[binding.name];
    if (node?.class_type === binding.type && Number.isSafeInteger(value)) values.add(value);
  }
  return values.size > 1 ? null : values.size === 1 ? values.values().next().value : prepared.seed;
}

export function validateModels(prompt,definitions,overrides=[]) {
  for(const item of overrides) {
    const node=prompt[item.id];
    if(node?.class_type===item.type && Object.hasOwn(node.inputs,item.name) && typeof node.inputs[item.name]==='string') {
      node.inputs[item.name]=item.value;
    }
  }
  const errors=[];
  for(const [id,node] of Object.entries(prompt)) {
    if(!Object.hasOwn(definitions,node.class_type)) { errors.push('#'+id+' Missing node: '+node.class_type); continue; }
    for(const [key,value] of Object.entries(node.inputs||{})) {
      const opts=choicesOf(inputSpecs(definitions[node.class_type])[key]);
      if(!modelCategory(node.class_type,key,value,opts||[])||!opts) continue;
      const matched=matchChoice(value,opts);
      if(!opts.includes(matched)) errors.push('#'+id+' '+node.class_type+' / '+key+': '+(value||'(select a model)'));
      else node.inputs[key]=matched;
    }
  }
  if(errors.length) throw new Error('Resolve missing nodes or model selections before generating:\n'+errors.slice(0,25).join('\n'));
  return prompt;
}
