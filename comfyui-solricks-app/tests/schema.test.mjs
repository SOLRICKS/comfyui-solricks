// SPDX-License-Identifier: MIT
//
// Copyright (c) 2026 SOLRICKS
//

import assert from 'node:assert/strict';
import test from 'node:test';
import {mkdtemp,rm} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {matchChoice,modelCategory,validateModels,makeFamily,workflowMode} from '../server/schema.mjs';
const temp=await mkdtemp(join(tmpdir(),'solricks-test-'));
process.env.STUDIO_DATA_DIR=temp;
const {catalog,prepare,workflowManager,registry}=await import('../server/workflows.mjs');
const {describe,graphFrom}=await import('../server/workflow-manager.mjs');
test('model resolution never substitutes a different weight or ambiguous basename',()=>{
  assert.equal(matchChoice('foo.safetensors',['a/foo.safetensors','bar.safetensors']),'a/foo.safetensors');
  assert.equal(matchChoice('foo.safetensors',['a/foo.safetensors','b/foo.safetensors']),'foo.safetensors');
  assert.equal(matchChoice('a\\foo.safetensors',['a/foo.safetensors']),'a/foo.safetensors');
  assert.equal(matchChoice('foo.safetensors',['bar.safetensors']),'foo.safetensors');
});
test('recognizes weight roles without mistaking technique switches for weights',()=>{
  assert.equal(modelCategory('VAELoader','vae_name','v.safetensors'),'vae');
  assert.equal(modelCategory('DualCLIPLoader','clip_name2','v.gguf'),'text_encoders');
  assert.equal(modelCategory('MinimaxH3LatentUpscaler3D','mode','target dimensions'),null);
  assert.equal(modelCategory('MinimaxH3LatentUpscaler3D','model_name','x.safetensors'),'latent_upscale_models');
  assert.equal(modelCategory('LoraLoader','strength_model',1),null);
  assert.equal(modelCategory('NewCustomLoader','whatever','test.gguf'),'models');
});
test('model override prevents silent frontend fallback, checks exact loader options',()=>{
  const definitions={UNETLoader:{input:{required:{unet_name:[['models/a.safetensors','b.safetensors']]}}}};
  const prompt={'1':{class_type:'UNETLoader',inputs:{unet_name:'b.safetensors'}}};
  assert.throws(()=>validateModels(structuredClone(prompt),definitions,[{id:'1',type:'UNETLoader',name:'unet_name',value:'unknown.safetensors'}]),/unknown.safetensors/);
  assert.equal(validateModels(prompt,definitions,[{id:'1',type:'UNETLoader',name:'unet_name',value:'a.safetensors'}])['1'].inputs.unet_name,'models/a.safetensors');
  assert.throws(()=>validateModels({'1':{class_type:'Unknown',inputs:{}}},definitions),/Missing node/);
});
test('family aliases and task inference',()=>{
  assert.equal(makeFamily('MiniMax H3 R2V',{nodes:[{type:'LTXVConcatAVLatent'}]}),'MiniMax H3');
  assert.equal(makeFamily('LTX-2.5 I2V',{nodes:[]}),'LTX-2.5');
  assert.equal(workflowMode('Wan I2V',{candidates:[]},'video'),'Image to video');
});
test('all bundled workflows expose a valid output and prepare without changing source graph',()=>{
  assert.equal(catalog.length,19);
  for(const w of catalog){
    const before=JSON.stringify(registry[w.id].graph);
    const p=prepare(w.id,{}, {},{inspect:true});
    assert.ok(w.outputIds.length,w.title);
    assert.ok(w.fields.length,w.title);
    assert.equal(JSON.stringify(registry[w.id].graph),before,w.title);
    for(const f of w.fields.filter(f=>f.category)) assert.equal(typeof f.value,'string',w.title+' '+f.label);
    assert.ok(p.graph,w.title);
  }
});
test('native LTX wrappers map model, encoder, video/audio VAE and distinct media inputs',()=>{
  const ltx=catalog.filter(w=>w.model==='LTX-2.5');
  assert.equal(ltx.length,3);
  for(const w of ltx){
    assert.ok(w.fields.some(f=>f.category==='diffusion_models'));
    assert.equal(w.fields.filter(f=>f.category==='vae').length,2);
    assert.ok(w.fields.some(f=>f.category==='text_encoders'));
    const p=prepare(w.id,{}, {},{inspect:true});
    assert.ok(p.modelOverrides.some(o=>o.type==='UNETLoader'&&o.value.startsWith('ltx-2.5')));
  }
  assert.equal(ltx.find(w=>w.mode==='First / last frame').media.length,2);
  assert.throws(()=>prepare(ltx.find(w=>w.mode==='Image to video').id),/Choose a file/);
});
test('older Z-Image subgraph exposes hydrated loader widgets',()=>{
  const w=catalog.find(w=>w.title==='Text to image · Native'&&w.model==='Z-Image Turbo');
  assert.equal(w.fields.filter(f=>f.category).length,3);
  const p=prepare(w.id,{}, {},{inspect:true});
  assert.ok(p.modelOverrides.some(o=>o.type==='UNETLoader'&&o.value==='z_image_turbo_bf16.safetensors'));
});
test('generic API workflow import detects nonstandard loader combo, media, encoder, and output',async()=>{
  const graph={model:{class_type:'OtherLoader',inputs:{weights:'new.gguf'}},image:{class_type:'LoadImage',inputs:{image:'demo.png'}},out:{class_type:'SaveImage',inputs:{images:['image',0],filename_prefix:'test'}}};
  const defs={OtherLoader:{input:{required:{weights:[['folder/new.gguf','different.gguf']]}}},LoadImage:{input:{required:{image:[['demo.png']]}}},SaveImage:{output_node:true,input:{required:{filename_prefix:['STRING']}}}};
  const imported=await workflowManager.upload({name:'Custom I2I.json',graph},defs);
  const row=registry[imported.id].ui;
  assert.equal(row.mode,'Image to image');
  assert.equal(row.media.length,1);
  assert.equal(row.fields.find(f=>f.category).value,'folder/new.gguf');
  const p=prepare(row.id,{}, {[row.media[0].nodeId]:'input.png'},{definitions:defs});
  assert.equal(p.prompt.model.inputs.weights,'folder/new.gguf');
  assert.equal(p.prompt.image.inputs.image,'input.png');
  assert.equal(p.prompt.out.inputs.images[0],'image');
});
test('invalid exported prompt IDs are rejected',()=>{
  assert.throws(()=>graphFrom(JSON.parse('{"__proto__":{"class_type":"X","inputs":{}}}')),/Expected/);
});
test('curated LoRA and reference audio bindings are valid in the workflow catalog',()=>{
  for(const id of ['h3-text','h3-image','h3-reference','h3-motion','z-image','krea']){
    const flow=catalog.find(w=>w.id===id);
    const fields=new Map(flow.fields.map(field=>[field.key,field]));
    const bound=flow.fields.filter(field=>field.role==='lora'&&field.bindings?.toggle);
    assert.equal(bound.length,id.startsWith('h3-')?3:1,id);
    for(const field of bound){
      assert.equal(fields.get(field.bindings.strength)?.kind,'number',field.key);
      assert.equal(fields.get(field.bindings.toggle)?.kind,'toggle',field.key);
    }
    for(const entry of flow.media.filter(entry=>entry.enableField)){
      assert.equal(entry.kind,'audio');
      assert.equal(fields.get(entry.enableField)?.kind,'toggle');
    }
    if(id.startsWith('h3-')) assert.equal(flow.media.filter(entry=>entry.enableField).length,1);
  }
  const native=catalog.find(w=>w.custom&&w.fields.some(f=>f.role==='lora'&&f.bindings?.strength));
  assert.ok(native,'native LoRA strength mapping');
  const slot=native.fields.find(f=>f.role==='lora'&&f.bindings?.strength);
  assert.equal(native.fields.find(f=>f.key===slot.bindings.strength).role,'strength');
});
test.after(async()=>rm(temp,{recursive:true,force:true}));
