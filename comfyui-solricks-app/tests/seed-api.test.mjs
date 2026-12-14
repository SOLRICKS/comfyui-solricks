// SPDX-License-Identifier: MIT
//
// Copyright (c) 2026 SOLRICKS
//

import assert from 'node:assert/strict';
import test from 'node:test';
import { createServer } from 'node:http';
import { randomUUID } from 'node:crypto';
import { spawn } from 'node:child_process';
import { cp, mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join, basename } from 'node:path';
import { fileURLToPath } from 'node:url';
import { submissionPlan, editsForVariant } from '../public/submission.js';

test('HTTP submission sends the selected seed to ComfyUI and records the actual value', {timeout:20000}, async t => {
  const temp = await mkdtemp(join(tmpdir(), 'solricks-seed-api-'));
  const source = fileURLToPath(new URL('../', import.meta.url));
  const cwd = join(temp, 'app');
  await cp(source, cwd, {
    recursive:true,
    filter:path => !['studio-data','output','.archive-jobs','preview.html','node_modules'].includes(basename(path))
  });

  const submitted = [];
  const definitions = {
    SeededImage:{input:{required:{
      seed:['INT',{min:0,max:999}], prompt:['STRING',{multiline:true}],
      negative_prompt:['STRING',{multiline:true}], style:['STRING']
    }}, output:['IMAGE']},
    TextSource:{input:{required:{text:['STRING',{multiline:true}]}},output:['STRING']},
    SaveImage:{output_node:true,input:{required:{filename_prefix:['STRING'],images:['IMAGE']}}}
  };
  const upstream = createServer(async (req,res) => {
    let body = {};
    if (req.method === 'POST' && req.url === '/prompt') {
      const chunks = [];
      for await (const chunk of req) chunks.push(chunk);
      submitted.push(JSON.parse(Buffer.concat(chunks)));
      body = {prompt_id:randomUUID(),number:1};
    } else if (req.url === '/object_info') {
      body = definitions;
    } else if (req.url === '/queue') {
      body = {queue_pending:[],queue_running:[]};
    }
    res.writeHead(200, {'Content-Type':'application/json'});
    res.end(JSON.stringify(body));
  });
  await new Promise(resolve => upstream.listen(0,'127.0.0.1',resolve));
  const child = spawn(process.execPath, ['server/index.mjs'], {
    cwd,
    env:{...process.env, PORT:'0', STUDIO_HOST:'127.0.0.1', STUDIO_NO_BROWSER:'1',
      STUDIO_DATA_DIR:join(temp,'data'), STUDIO_WORKFLOWS_DIR:'',
      COMFYUI_URL:'http://127.0.0.1:' + upstream.address().port},
    stdio:['ignore','pipe','pipe']
  });
  t.after(async () => {
    if (child.exitCode === null && child.signalCode === null) {
      const closed = new Promise(resolve => child.once('close',resolve));
      child.kill();
      await closed;
    }
    await new Promise(resolve => upstream.close(resolve));
    await rm(temp, {recursive:true,force:true});
  });
  const origin = await new Promise((resolve,reject) => {
    let output = '';
    let error = '';
    child.stderr.on('data', chunk => { error += chunk; });
    child.stdout.on('data', chunk => {
      output += chunk;
      const match = output.match(/ComfyUI SOLRICKS App\s+·\s+(http:\/\/127\.0\.0\.1:\d+)/);
      if (match) resolve(match[1]);
    });
    child.once('error', reject);
    child.once('exit', code => reject(new Error('Studio exited (' + code + '): ' + error)));
  });
  const post = async (path, data) => {
    const response = await fetch(origin + path, {
      method:'POST',headers:{'Content-Type':'application/json',Origin:origin},body:JSON.stringify(data)
    });
    const json = await response.json();
    assert.equal(response.status,200,JSON.stringify(json));
    return json;
  };
  await fetch(origin + '/studio/config');
  const imported = await post('/studio/workflows/import', {
    name:'Test seed pipeline.json',
    graph:{
      '1':{class_type:'SeededImage',inputs:{seed:13,prompt:'positive',negative_prompt:'negative',style:['3',0]}},
      '3':{class_type:'TextSource',inputs:{text:'style'}},
      '2':{class_type:'SaveImage',inputs:{filename_prefix:'test',images:['1',0]}}
    }
  });
  const config = await (await fetch(origin + '/studio/config')).json();
  const flow = config.workflows.find(item => item.id === imported.id);
  const key = flow.fields.find(field => field.seed).key;
  const prepared = await post('/studio/prepare', {id:flow.id,values:{[key]:'91'}});
  const compiled = structuredClone(prepared.prompt);
  compiled['1'].inputs.seed = 0;
  const job = await post('/studio/submit', {
    id:flow.id,clientId:randomUUID(),values:prepared.values,
    result:{output:compiled,workflow:prepared.graph},files:{},stack:[],edits:{}
  });
  assert.equal(submitted[0].prompt['1'].inputs.seed,91);
  assert.equal(job.seed,91);
  const recipe = await (await fetch(origin + '/studio/recipe?job=' + job.id)).json();
  assert.equal(recipe.recipe.seed,91);
  const advancedJob = await post('/studio/submit', {
    id:flow.id,clientId:randomUUID(),values:prepared.values,
    result:{output:compiled,workflow:prepared.graph},files:{},stack:[],edits:{'1':{seed:92}}
  });
  assert.equal(submitted[1].prompt['1'].inputs.seed,92);
  assert.equal(advancedJob.seed,92);

  await t.test('batch prompt changes reach ComfyUI without losing unrelated advanced inputs', async () => {
    const promptField = flow.fields.find(field => field.target?.id === '1' && field.target?.name === 'prompt');
    assert.ok(promptField);
    const manualEdits = {'1': {prompt: 'advanced positive', negative_prompt: 'advanced negative'}, '3': {text: 'advanced style'}};
    const rows = [{[key]: 93}, {[key]: 94, [promptField.key]: 'batch positive'}];
    const plan = submissionPlan(flow, prepared.values, manualEdits, rows.length, rows);
    for (const [index, variant] of plan.variants.entries()) {
      const next = await post('/studio/prepare', {id: flow.id, values: variant});
      const edits = editsForVariant(flow, plan.edits, rows[index], next.promptBindings);
      const queued = await post('/studio/submit', {
        id:flow.id,clientId:randomUUID(),values:next.values,
        result:{output:next.prompt,workflow:next.graph},files:{},stack:[],edits
      });
      const actual = submitted[index + 2].prompt;
      assert.equal(actual['1'].inputs.seed, 93 + index);
      assert.equal(actual['1'].inputs.prompt, index ? 'batch positive' : 'advanced positive');
      assert.equal(actual['1'].inputs.negative_prompt, 'advanced negative');
      assert.equal(actual['3'].inputs.text, 'advanced style');
      const {recipe} = await (await fetch(origin + '/studio/recipe?job=' + queued.id)).json();
      assert.deepEqual(recipe.edits, edits);
    }
  });
});
