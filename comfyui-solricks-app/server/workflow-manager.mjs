// SPDX-License-Identifier: MIT
//
// Copyright (c) 2026 SOLRICKS
//

import { readdir, readFile, stat, writeFile, mkdir } from 'node:fs/promises';
import { createHash, randomUUID } from 'node:crypto';
import { join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { dataDir,label, serialized, store } from './storage.mjs';
import { modelCategory, choicesOf, defaultCatalog, makeFamily, workflowMode, matchChoice, inputSpecs } from './schema.mjs';
import { isSeedName, MAX_SEED } from '../public/seeds.js';

const folder = fileURLToPath(new URL('../workflows/', import.meta.url));
const userFolder=join(dataDir,'workflows');
await mkdir(userFolder,{recursive:true});
const roots = [folder,userFolder,...(process.env.STUDIO_WORKFLOWS_DIR || '').split(';').filter(Boolean).map(p=>resolve(p.trim()))];
async function workflowFiles(root,prefix='') {
  const entries=await readdir(join(root,prefix),{withFileTypes:true}).catch(()=>[]);
  const results=[];
  for(const entry of entries) {
    const name=join(prefix,entry.name);
    if(entry.isDirectory()) results.push(...await workflowFiles(root,name));
    else if(entry.isFile() && /\.json$/i.test(entry.name)) results.push({name,path:join(root,name),root});
  }
  return results;
}
const settings = await store('workflows', {});
const lock = serialized();
const digest = text => createHash('sha256').update(text).digest('hex').slice(0,16);
const mediaTypes = new Set(['image','audio','video']);
const reserved = new Set(['__proto__','constructor','prototype']);
const widgetNames = {
  KSampler:['seed','control_after_generate','steps','cfg','sampler_name','scheduler','denoise'],
  KSamplerAdvanced:['add_noise','noise_seed','control_after_generate','steps','cfg','sampler_name','scheduler','start_at_step','end_at_step','return_with_leftover_noise'],
  CLIPTextEncode:['text'], UNETLoader:['unet_name','weight_dtype'], CheckpointLoaderSimple:['ckpt_name'],
  LoadImage:['image','upload'], LoadAudio:['audio','upload'], LoadVideo:['file','upload'], VHS_LoadVideo:['video'],
  SaveImage:['filename_prefix'], SaveVideo:['filename_prefix','format','codec'],
  LoraLoader:['lora_name','strength_model','strength_clip'], LoraLoaderModelOnly:['lora_name','strength_model'],
  EmptyLatentImage:['width','height','batch_size'], EmptySD3LatentImage:['width','height','batch_size'],
  RandomNoise:['noise_seed','control_after_generate'], PrimitiveStringMultiline:['value'], PrimitiveString:['value'], PrimitiveFloat:['value'], PrimitiveInt:['value','control_after_generate'], PrimitiveBoolean:['value'], ResolutionSelector:['aspect_ratio','megapixels','align'], KSamplerSelect:['sampler_name'], LatentUpscaleModelLoader:['model_name'], UpscaleModelLoader:['model_name'], VAELoader:['vae_name'], CLIPLoader:['clip_name','type','device']
};

export function graphFrom(data) {
  if (Array.isArray(data?.nodes) && data.nodes.length) return {...data,api:false};
  const prompt = data?.prompt && typeof data.prompt === 'object' ? data.prompt : data;
  if (!prompt || !Object.keys(prompt).length ||
      !Object.entries(prompt).every(([id,node]) => /^[A-Za-z0-9_:-]{1,128}$/.test(id) && !reserved.has(id) && typeof node?.class_type === 'string' && node.inputs)) {
    throw new Error('Expected a ComfyUI workflow or an exported prompt JSON.');
  }
  return {api:true, nodes:Object.entries(prompt).map(([id,node]) => ({
    id, type:node.class_type, title:node._meta?.title, widgets_values:node.inputs
  }))};
}

export function exportedPrompt(graph) {
  if (!graph.api) return null;
  return Object.fromEntries(graph.nodes.filter(node => node.mode !== 2).map(node => [
    node.id, {inputs:node.widgets_values, class_type:node.type, _meta:{title:node.title || node.type}}
  ]));
}

function widgetKeys(node, definition, subgraph) {
  const named = Object.keys(node.widgets_values_named || {});
  if (named.length) return named;
  if (subgraph) return (subgraph.inputs || []).filter(i => ['STRING','BOOLEAN','INT','FLOAT','COMBO'].includes(i.type)).map(i => i.name);
  if (Object.hasOwn(widgetNames,node.type)) {
    const names=widgetNames[node.type];
    const control=names.indexOf('control_after_generate');
    if (control>=0 && typeof node.widgets_values[control]==='number') return names.filter((_,index)=>index!==control);
    return names;
  }
  const widgets = (node.inputs || []).filter(i => i.widget).map(i => i.widget.name || i.name);
  if (widgets.length === node.widgets_values.length) return widgets;
  const names = [];
  const input = definition?.input;
  for (const [key,spec] of Object.entries({...input?.required,...input?.optional})) {
    if (spec[1]?.forceInput || !(Array.isArray(spec[0]) || ['STRING','BOOLEAN','INT','FLOAT','COMBO'].includes(spec[0]))) continue;
    names.push(key);
    if (spec[1]?.control_after_generate) names.push('control_after_generate');
  }
  return names.length ? names : widgets;
}

function roleOf(node, key, value, spec) {
  if(/control_after_generate|upload|^choose file/i.test(key)) return 'hidden';
  if (typeof value === 'string') {
    if (/load|input/i.test(node.type)) {
      for (const kind of mediaTypes) {
        if (key === kind || (['file','filename','path'].includes(key) && node.type.toLowerCase().includes(kind))) return kind;
      }
    }
    if (/lora_name|^lora\d*$/i.test(key)) return 'lora';
    if (/^(ckpt|unet|model|diffusion_model)_name$/i.test(key)) return 'model';
    if (/^(positive|negative|prompt|text|positive_prompt|negative_prompt|positive prompt|negative prompt)$/i.test(key)) return 'prompt';
    if (/filename_prefix|^format$|^codec$/.test(key)) return 'output';
    if (/control_after_generate|upload|^choose file/i.test(key)) return 'hidden';
    if (spec?.[1]?.multiline) return 'prompt';
  }
  if (isSeedName(key)) return 'seed';
  if (/^strength_(model|clip)/.test(key) && /lora/i.test(node.type)) return 'strength';
  if (/width|height|duration|length|fps|frame_rate|aspect_ratio|megapixel|batch_size/i.test(key)) return 'settings';
  return 'advanced';
}

function exposedInput(subgraph,name,groups,definitions,visited=new Set()) {
  if (!subgraph || visited.has(subgraph.id)) return null;
  visited.add(subgraph.id);
  const input=subgraph.inputs?.find(i=>i.name===name);
  for (const id of input?.linkIds || []) {
    const link=subgraph.links?.find(l=>String(l.id ?? l[0])===String(id));
    const target=subgraph.nodes?.find(n=>String(n.id)===String(link?.target_id ?? link?.[3]));
    const key=target?.inputs?.[link?.target_slot ?? link?.[4]]?.name;
    if(!key) continue;
    if(groups.has(target.type)) {
      const result=exposedInput(groups.get(target.type),key,groups,definitions,new Set(visited));
      if(result) return result;
    }
    return {type:target.type,name:key,node:target,spec:inputSpecs(definitions?.[target.type])[key]};
  }
  return null;
}

// Older frontend subgraphs serialize the exposed values only on inner nodes.
// Materialize their wrapper controls without inventing defaults or guessing slots.
export function hydrateGraph(graph,definitions) {
  const groups=new Map((graph.definitions?.subgraphs||[]).map(g=>[g.id,g]));
  for(const owner of [graph,...groups.values()]) for(const node of owner.nodes||[]) {
    const group=groups.get(node.type);
    if(!group || !Array.isArray(node.widgets_values) || node.widgets_values.length) continue;
    const inputs=(group.inputs||[]).filter(i=>['STRING','BOOLEAN','INT','FLOAT','COMBO'].includes(i.type));
    const values=inputs.map(i=>{
      const hit=exposedInput(group,i.name,groups,definitions);
      if(!hit?.node?.widgets_values) return undefined;
      const inner=hit.node;
      const index=Array.isArray(inner.widgets_values)?widgetKeys(inner,definitions?.[inner.type]).indexOf(hit.name):hit.name;
      return inner.widgets_values[index];
    });
    if(values.length && values.every(value=>['string','number','boolean'].includes(typeof value))) {
      node.widgets_values=values;
      node.widgets_values_named=Object.fromEntries(inputs.map((i,index)=>[i.name,values[index]]));
    }
  }
  return graph;
}
export function describe(graph, definitions) {
  const candidates = [];
  const outputs = [];
  const missingNodes = new Set();
  const missingModels = new Set();
  const groups = new Map((graph.definitions?.subgraphs || []).map(group => [group.id,group]));
  const seen = new Set();
  let supportsStack = false;
  function inspect(nodes, group = '') {
    for (const node of nodes) {
      const id = String(node.id);
      if (!/^[\w:-]{1,128}$/.test(id) || reserved.has(id) || typeof node.type !== 'string') throw new Error('Invalid node ID or type.');
      const type = node.type;
      if (['UNETLoader','CheckpointLoaderSimple','CheckpointLoader'].includes(type)) supportsStack=true;
      const subgraph = groups.get(type);
      const definition = definitions?.[type];
      const title = label(node.title,90,subgraph?.name || type);
      if (!title) throw new Error('Missing node type.');
      if (!group) {
        const detected = /^(Save(Image|Animated|Video|Audio)|Preview(Image|Video|Audio)|VHS_VideoCombine)/i.test(type) || definition?.output_node;
        outputs.push({id, title, save:/^Save|VHS_VideoCombine/i.test(type), detected:!!detected && ![2,4].includes(node.mode), video:/video|animated/i.test(type),audio:/audio/i.test(type)});
      }
      if (subgraph && !seen.has(type)) {
        seen.add(type);
        inspect(subgraph.nodes, type);
      }
      if (definitions && !definition && !subgraph && !/^(Note|MarkdownNote|Reroute|PrimitiveNode|SetNode|GetNode|rgthree|.*\(rgthree\))$/i.test(type) && ![2,4].includes(node.mode)) missingNodes.add(type);
      if (/^(Note|MarkdownNote|Reroute)$/i.test(type) || node.mode===2 || !node.widgets_values || typeof node.widgets_values !== 'object') continue;
      const array = Array.isArray(node.widgets_values);
      const names = array ? widgetKeys(node, definition, subgraph) : [];
      for (const [slot,value] of Object.entries(node.widgets_values)) {
        if (!['string','number','boolean'].includes(typeof value) || reserved.has(slot)) continue;
        const index = array ? Number(slot) : slot;
        const name = array ? names[index] || 'widget_' + slot : slot;
        if (node.inputs?.some(input => input.name === name && input.link != null)) continue;
        const exposed=subgraph ? exposedInput(subgraph,name,groups,definitions) : null;
        const lookup=exposed || {type,name,spec:inputSpecs(definition)[name]};
        const spec=lookup.spec;
        const options=choicesOf(spec);
        const alias=subgraph?.inputs?.find(i=>i.name===name)?.label || node.inputs?.find(i=>i.name===name)?.label || (/^value$/.test(name)&&/primitive/i.test(type)?(/prompt/i.test(title)?'prompt':/duration/i.test(title)?'duration':/fps|frame.rate/i.test(title)?'fps':/seed/i.test(title)?'seed':name):name);
        const category=modelCategory(lookup.type,lookup.name,value,options || []);
        const role=category ? category==='loras'?'lora':'model' :
          isSeedName(name) || isSeedName(alias) ? 'seed' : roleOf(node,/load|input/i.test(node.type)?name:alias.replace(/^fram_rate$/,'frame_rate'),value,spec);
        if (definitions && ![2,4].includes(node.mode) && typeof value === 'string' && value &&
            category && Array.isArray(options) && !options.includes(matchChoice(value,options))) missingModels.add(value);
        let display = alias.replaceAll('_',' ');
        if (role === 'prompt') {
          const negative = /negative/i.test(title + name) || (type==='CLIPTextEncode' && nodes.some(target =>
            graph.api ? String(target.widgets_values?.negative?.[0])===id :
            target.inputs?.some(input=>input.name==='negative' && input.link!=null &&
              node.outputs?.some(out=>out.links?.includes(input.link)))));
          display=negative ? 'Negative prompt' : (/^(text|prompt)$/i.test(name) ? 'Prompt' : display);
        }
        if (mediaTypes.has(role)) display = title;
        if (category && !subgraph) display = ({diffusion_models:'Diffusion model',vae:'VAE',text_encoders:'Text encoder',clip_vision:'Vision encoder',loras:'LoRA',checkpoints:'Checkpoint',latent_upscale_models:'Latent upscaler',upscale_models:'Upscale model',controlnet:'ControlNet'})[category] || display;
        if(category && group) display += ' · #' + id;
        candidates.push({
          key:'input-' + digest(JSON.stringify([group,id,slot])), name, type, node:title + ' #' + id,
          label:display[0]?.toUpperCase() + display.slice(1), role, value:category?matchChoice(value,options):value, category, active:node.mode!==4, target:{scope:'mapped', group, id:node.id,index,name},
          catalog:options || category ? defaultCatalog(lookup.type,lookup.name,category) : null,
          dataType:spec?.[0] === 'INT' ? 'INT' : typeof value,
          min:spec?.[1]?.min,max:spec?.[1]?.max,step:spec?.[1]?.step
        });
      }
    }
  }
  inspect(graph.nodes);
  return {candidates,outputs,supportsStack,missingNodes:[...missingNodes],missingModels:[...missingModels],checked:!!definitions};
}

export function mappedNode(graph, target) {
  const container = target.group ? graph.definitions.subgraphs.find(group => group.id === target.group) : graph;
  const node = container?.nodes.find(node => node.id === target.id);
  if (!node) throw new Error('The mapped node changed. Check Workflow Manager.');
  return node;
}

const roles = ['prompt','seed','model','lora','strength','image','video','audio','settings','advanced','output','hidden'];
function mapping(analysis, settings) {
  const media = [];
  const fields = [];
  for (const candidate of [...analysis.candidates].sort((a,b)=>Number(!!a.target.group)-Number(!!b.target.group))) {
    const {key,value,target,type,name} = candidate;
    const edit = settings.mapping?.[key];
    const role = roles.includes(edit?.role) ? edit.role : candidate.role;
    const title = label(edit?.label,90,candidate.label);
    if (role === 'hidden' || (!candidate.active && !candidate.category)) continue;
    if (mediaTypes.has(role)) {
      if (typeof value !== 'string') throw new Error('Media requires a file name field.');
      media.push({nodeId:key, target, label:title, kind:role, saved:value, required:edit?.required ?? candidate.active});
      continue;
    }
    let catalog = candidate.catalog;
    if (role === 'lora' && !catalog) catalog = ['LoraLoaderModelOnly','lora_name'];
    if (role === 'model' && !catalog) catalog = /checkpoint/i.test(type) ? ['CheckpointLoaderSimple','ckpt_name'] : ['UNETLoader','unet_name'];
    const kind = role === 'seed' ? 'number' : typeof value === 'boolean' ? 'toggle' : typeof value === 'number' ? 'number' :
      role === 'prompt' ? 'textarea' : catalog ? 'select' : 'text';
    const group = ({seed:'settings',model:'models',strength:'lora'})[role] || role;
    fields.push({key,label:title,role,name,target,value,catalog,kind,group,category:candidate.category,
      min:role==='seed'?Math.max(0,candidate.min ?? 0):candidate.min,max:role==='seed'?Math.min(MAX_SEED,candidate.max ?? MAX_SEED):candidate.max,step:role==='seed'||candidate.dataType==='INT'?1:candidate.step,seed:role==='seed'});
  }
  if (fields.some(field => field.seed)) fields.push({key:'random-seed',label:'Randomize seed',kind:'toggle',value:false,group:'settings'});
  return {fields,media};
}

const icons = ['video','image','layers','crop','motion','reference','compare','sparkle','chip','file'];
function profile(id, name, analysis, prefs, original, graph) {
  const candidates=analysis.outputs.filter(entry=>entry.detected);
  const detected=candidates.some(x=>x.save)?candidates.filter(x=>x.save):candidates;
  const outputIds = original?.outputIds || (prefs.outputIds || detected.map(entry => entry.id))
    .filter(key => analysis.outputs.some(entry => entry.id === String(key)));
  const output = original?.output || (['image','video','audio'].includes(prefs.output) ? prefs.output : detected.some(entry=>entry.video)?'video':detected.some(entry=>entry.audio)?'audio':'image');
  const section = ['image','video','tools','audio'].includes(prefs.section) ? prefs.section : original?.section || output;
  const family=makeFamily(name,graph);
  const mode=workflowMode(original?.title || name,analysis,output);
  const official=/^(?:video_(?:minimax_h3|ltx2_5)|image_(?:krea2_turbo|z_image_turbo))/.test(name);
  const displayName=official?(name.includes('style_reference')?'Image style reference':name.includes('controlnet')?'Control to image':mode):name.replace(/\.json$/i,'').split(/[\\/]/).at(-1).replaceAll('_',' ');
  const title=label(prefs.title,100,original ? original.title : displayName+(official&&family!=='LTX-2.5'?' · Native':''));

  const model=label(prefs.model,80,original?.model==='Z-Image'?'Z-Image Turbo':original?.model || family);
  const mapped=mapping(analysis,prefs);
  const fields=original ? original.fields.map(f=>({...f})) : mapped.fields;
  // Extend curated forms with uncovered native model controls, avoiding duplicate destinations.
  if(original) for(const field of mapped.fields.filter(f=>f.category)) {
    const target=field.target;
    const parentGroup=graph.nodes.find(n=>n.id===original.parentId)?.type;
    const match=fields.find(f=>f.target && f.target.id===target.id && f.target.index===target.index &&
      (f.target.scope==='mapped'?f.target.group===target.group:f.target.scope==='inner'?target.group===parentGroup:!target.group&&f.target.scope==='root'));
    if(match) Object.assign(match,{catalog:field.catalog,category:field.category,role:field.role,kind:'select',value:field.value});
    else fields.push({...field,group:field.role==='lora'?'lora':'models'});
  }
  // Curated seed controls also inherit the live destination's integer limits.
  for (const field of fields.filter(field => field.seed && field.target)) {
    const target = field.target;
    const group = target.scope === 'mapped' ? target.group :
      target.scope === 'inner' ? graph.nodes.find(n => n.id === original?.parentId)?.type : '';
    const live = analysis.candidates.find(c => String(c.target.id) === String(target.id) &&
      c.target.group === group && c.target.index === target.index);
    field.min = Math.max(0, field.min ?? 0, live?.min ?? 0);
    field.max = Math.min(MAX_SEED, field.max ?? MAX_SEED, live?.max ?? MAX_SEED);
    field.kind = 'number';
    field.step = 1;
  }
  for(const field of fields) if(field.category || field.role==='model' || field.role==='lora' && field.kind==='select') {
    field.category ||= modelCategory(field.catalog?.[0],field.catalog?.[1] || field.key,field.value);
    if(field.category && field.category!=='loras') field.group='models';
  }
  for (const field of fields.filter(field => field.role === 'lora' && !field.bindings && field.target)) {
    const target = field.target;
    const candidates = fields.filter(item => item.role === 'strength' && item.target &&
      item.target.id === target.id && item.target.group === target.group && item.target.scope === target.scope);
    const name = target.name?.replace(/^lora_name/, 'strength_model');
    const strength = candidates.find(item => item.target.name === name) || (candidates.length === 1 ? candidates[0] : null);
    if (strength) field.bindings = {strength:strength.key};
  }
  const description = label(prefs.description,240,original?.description || (official?'Native ComfyUI workflow · '+family:'Imported ComfyUI workflow'));
  return {
    ...(original || mapped), fields,id,title,model,source:original?'solricks':official?'native':'imported',family:original?.model==='Z-Image'?'Z-Image Turbo':original?.model || model,mode,section,description,output,outputIds,
    supportsStack:analysis.supportsStack, missingNodes:analysis.missingNodes, missingModels:analysis.missingModels, checked:analysis.checked, icon:icons.includes(prefs.icon) ? prefs.icon : undefined, custom:!original,
    enabled:prefs.enabled !== false && outputIds.length > 0
  };
}

export function managerFor(registry, catalog) {
  const builtins = new Map(Object.entries(registry));
  const cached = new Map();
  let records = new Map();
  let lastDefinitions;
  let version = 0;

  async function scan(definitions, force = false) {
    const files=(await Promise.all([...new Set(roots)].map(root=>workflowFiles(root)))).flat();
    const inputs = [];
    for (const file of files) {
      const {name,path,root}=file;
      const stem=name.slice(0,-5);
      if(root===folder && builtins.has(stem)) continue;
      const info=await stat(path).catch(()=>null);
      if(info) inputs.push({name,path,id:'custom-'+digest(root===folder?name:root===userFolder?'user/'+name:root+'/'+name),stamp:info.mtimeMs+'/'+info.size,size:info.size});
    }
    const changed = lastDefinitions !== definitions || inputs.length !== cached.size ||
      inputs.some(file => cached.get(file.id)?.stamp !== file.stamp);
    if (records.size && !changed && !force) return;
    const next = new Map();
    const preferences = settings.read();
    for (const [id,original] of builtins) {
      const name = id + '.json';
      const analysis = describe(original.graph,definitions);
      const ui = profile(id,name,analysis,preferences[id] || {},original.ui,original.graph);
      next.set(id,{ui,name,graph:original.graph,analysis});
    }
    cached.clear();
    for (const file of inputs) {
      const {id,name} = file;
      cached.set(id,file);
      try {
        if (file.size > 16*1024*1024) throw new Error('JSON limit is 16 MiB.');
        const graph = hydrateGraph(graphFrom(JSON.parse((await readFile(file.path,'utf8')).replace(/^\uFEFF/,''))),definitions);
        const analysis = describe(graph,definitions);
        const ui = profile(id,name,analysis,preferences[id] || {},null,graph);
        next.set(id,{ui,name,graph,analysis});
      } catch (error) {
        next.set(id,{name,error:error.message,ui:{id,title:name,custom:true,enabled:false}});
      }
    }
    if (![...next.values()].some(record => record.ui.enabled)) next.get('h3-text').ui.enabled = true;
    for (const key of Object.keys(registry)) delete registry[key];
    catalog.length = 0;
    for (const [id,record] of [...next].sort((a,b)=>Number(b[1].ui.source==='native')-Number(a[1].ui.source==='native'))) {
      if (!record.ui.enabled) continue;
      registry[id] = {graph:record.graph,ui:record.ui};
      catalog.push(record.ui);
    }
    records = next;
    lastDefinitions = definitions;
    version++;
  }

  function list() {
    return {version, entries:[...records.values()].map(({ui,name,error,analysis}) => ({
      id:ui.id, title:ui.title, model:ui.model, family:ui.family, mode:ui.mode, section:ui.section, icon:ui.icon, name, enabled:ui.enabled,
      output:ui.output, custom:ui.custom, description:ui.description, error, outputIds:ui.outputIds,
      checked:analysis?.checked, missingNodes:analysis?.missingNodes, missingModels:analysis?.missingModels
    }))};
  }
  return {
    refresh:(definitions,force) => lock(async () => { await scan(definitions,force); return version; }),
    list,
    details(id) {
      const record = records.get(id);
      if (!record?.analysis) throw new Error('Invalid workflow.');
      return {...record.analysis, mapping:settings.read()[id]?.mapping || {}};
    },
    update: (data,definitions) => lock(async () => {
      const id = data.id;
      const record = records.get(id);
      if (!record?.analysis) throw new Error('Unknown workflow.');
      const prefs = {...settings.read()[id]};
      for (const key of ['title','section','icon','description','output','model','outputIds','mapping','enabled']) {
        if (Object.hasOwn(data,key)) prefs[key] = data[key];
      }
      if (prefs.outputIds && !Array.isArray(prefs.outputIds)) throw new Error('Select an output.');
      const ui = profile(id,record.name,record.analysis,prefs,builtins.get(id)?.ui,record.graph);
      if (prefs.enabled !== false && !ui.outputIds.length) throw new Error('Choose at least one valid output node.');
      if (!ui.enabled && registry[id] && catalog.length === 1) throw new Error('Keep one workflow enabled.');
      await settings.change(state => { state[id] = prefs; });
      await scan(definitions,true);
      return list();
    }),
    upload: (data,definitions) => lock(async () => {
      const name = label(data.name,125,'workflow').replace(/\.json$/i,'').replace(/[\\/:*?"<>|\x00-\x1f]/g,'_').replace(/^[. ]+|[. ]+$/g,'') || 'workflow';
      if (/^(con|prn|aux|nul|com[1-9]|lpt[1-9])(?:\.|$)/i.test(name)) throw new Error('Choose a different file name.');
      const graph = hydrateGraph(graphFrom(data.graph),definitions);
      describe(graph,definitions);
      const json = JSON.stringify(data.graph);
      if (Buffer.byteLength(json) > 16*1024*1024) throw new Error('JSON limit is 16 MiB.');
      let file = name + '.json';
      try {
        await writeFile(join(userFolder,file),json,{flag:'wx'});
      } catch (error) {
        if (error.code !== 'EEXIST') throw error;
        file = name + '-' + randomUUID().slice(0,8) + '.json';
        await writeFile(join(userFolder,file),json,{flag:'wx'});
      }
      await scan(definitions,true);
      return {...list(),id:'custom-' + digest('user/'+file)};
    })
  };
}
