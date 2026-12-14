// SPDX-License-Identifier: MIT
//
// Copyright (c) 2026 SOLRICKS
//

import assert from 'node:assert/strict';
import test from 'node:test';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { MAX_SEED, isSeedName, parseSeed, seedSeries, restoreSeedValues } from '../public/seeds.js';
import { executedSeed, validateSeeds } from '../server/schema.mjs';

const temp = await mkdtemp(join(tmpdir(), 'solricks-seeds-'));
process.env.STUDIO_DATA_DIR = temp;
const { catalog, prepare, registry, workflowManager } = await import('../server/workflows.mjs');
test.after(() => rm(temp, {recursive:true, force:true}));

test('seed parsing rejects invalid, negative, fractional and unsafe values', () => {
  assert.equal(parseSeed('00042'), 42);
  assert.equal(parseSeed(0), 0);
  assert.equal(parseSeed(String(MAX_SEED)), MAX_SEED);
  for (const bad of ['', null, true, 'a prompt instead of a seed', '-1', 2.5, '1e4', '9007199254740993']) {
    assert.throws(() => parseSeed(bad), /whole seed/);
  }
  assert.throws(() => parseSeed(65536, {max:65535}), /65535/);
  assert.equal(isSeedName('Noise_seed'), true);
  assert.equal(isSeedName('seed_1'), true);
  assert.equal(isSeedName('seed_strength'), false);
});

test('variation batches respect integer limits and never roll past the maximum', () => {
  const field = {min:10, max:20};
  assert.deepEqual(seedSeries(field, '18', 3), [18,19,20]);
  assert.throws(() => seedSeries(field, '19', 3), /smaller starting seed/);
  assert.throws(() => seedSeries(field, 10, 12), /range is too small/);
  for (let i = 0; i < 50; i++) {
    const values = seedSeries(field, null, 4, true);
    assert.ok(values[0] >= 10 && values.at(-1) <= 20);
    assert.equal(values.at(-1) - values[0], 3);
  }
});

test('all bundled seed controls prepare as valid nonnegative integers', () => {
  assert.equal(catalog.length, 19);
  for (const workflow of catalog) {
    const before = JSON.stringify(registry[workflow.id].graph);
    const prepared = prepare(workflow.id, {}, {}, {inspect:true});
    for (const field of workflow.fields.filter(field => field.seed)) {
      assert.ok(Number.isSafeInteger(prepared.values[field.key]), workflow.title + ': ' + field.key);
      assert.ok(prepared.values[field.key] >= 0);
    }
    assert.equal(JSON.stringify(registry[workflow.id].graph), before);
  }
});

test('classic Z-Image fixes corrupt seed and binds both sampler passes', () => {
  const ui = registry['z-image'].ui;
  assert.equal(ui.fields.find(field => field.seed).value, 0);
  const saved = restoreSeedValues(ui, {seed:'A cinematic photograph', width:768});
  assert.deepEqual(saved, {seed:0, width:768});
  assert.deepEqual(restoreSeedValues(ui, {seed:'234'}), {seed:'234'});
  const prepared = prepare('z-image', {seed:'321'}, {}, {inspect:true});
  assert.equal(prepared.seed, 321);
  const node = prepared.graph.nodes.find(node => node.id === 36);
  assert.equal(node.widgets_values[0], 321);
  assert.equal(node.widgets_values_named.seed, 321);
  assert.deepEqual(prepared.seedOverrides.filter(item => item.name === 'seed').map(item => item.id).sort(), ['36:29','36:33']);

  const prompt = {
    '36:29':{class_type:'KSampler',inputs:{seed:0}},
    '36:33':{class_type:'KSampler',inputs:{seed:529047677313119}},
  };
  validateSeeds(prompt, {}, prepared.seedOverrides);
  assert.equal(prompt['36:29'].inputs.seed, 321);
  assert.equal(prompt['36:33'].inputs.seed, 321);
  assert.equal(executedSeed(prompt, prepared, 'seed'), 321);
  prompt['36:33'].inputs.seed = 456;
  assert.equal(executedSeed(prompt, prepared, 'seed'), null);
});

test('imported sampler limits apply to defaults, manual seeds and frozen random preparation', async () => {
  const defs = {
    RandomNoise:{input:{required:{noise_seed:['INT',{min:0,max:65535}]}}},
    SaveImage:{output_node:true,input:{required:{filename_prefix:['STRING']}}}
  };
  const imported = await workflowManager.upload({
    name:'Test limited seed.json',
    graph:{noise:{class_type:'RandomNoise',inputs:{noise_seed:0}},out:{class_type:'SaveImage',inputs:{filename_prefix:'test'}}}
  }, defs);
  const ui = registry[imported.id].ui;
  const seed = ui.fields.find(field => field.seed);
  assert.equal(seed.max, 65535);
  assert.throws(() => prepare(ui.id, {[seed.key]:65536}), /65535/);
  const random = prepare(ui.id, {[seed.key]:'bad saved seed','random-seed':true});
  assert.ok(random.seed >= 0 && random.seed <= 65535);
  assert.equal(random.values['random-seed'], false);
  assert.equal(prepare(ui.id, random.values, {}, {inspect:true}).seed, random.seed);
  assert.equal(random.prompt.noise.inputs.noise_seed, random.seed);
});

test('native seed checks preserve linked inputs and report exact failing node', () => {
  const defs = {RandomNoise:{input:{required:{noise_seed:['INT',{min:0,max:100}]}}}};
  const prompt = {node:{class_type:'RandomNoise',inputs:{noise_seed:['upstream',0]}}};
  validateSeeds(prompt, defs, [{id:'node',type:'RandomNoise',name:'noise_seed',value:33}]);
  assert.deepEqual(prompt.node.inputs.noise_seed, ['upstream',0]);
  prompt.node.inputs.noise_seed = '101';
  assert.throws(() => validateSeeds(prompt,defs), /#node RandomNoise \/ noise_seed:.*100/);
  prompt.node.inputs.noise_seed = '99';
  validateSeeds(prompt,defs);
  assert.equal(prompt.node.inputs.noise_seed,99);
});
