// SPDX-License-Identifier: MIT
//
// Copyright (c) 2026 SOLRICKS
//

// Build a self-contained offline HTML demo using the real UI and sample choices
// extracted from the bundled workflows. No remote requests or model execution.
import { readFile, writeFile, readdir, mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

const previewData = await mkdtemp(join(tmpdir(), 'solricks-preview-'));
process.env.STUDIO_DATA_DIR = previewData;
delete process.env.STUDIO_WORKFLOWS_DIR;
try {
  const { catalog, workflowManager } = await import('../server/workflows.mjs');
  const root = new URL('../', import.meta.url);
  const read = name => readFile(new URL(name,root),'utf8');
  const inventory = {};
  for (const flow of catalog) for (const f of flow.fields) {
    if (!f.catalog || !f.category || typeof f.value !== 'string') continue;
    const [node, key] = f.catalog;
    inventory[node] ||= {input:{required:{}}};
    const choices = (inventory[node].input.required[key] ||= [[]])[0];
    if (!choices.includes(f.value)) choices.push(f.value);
  }
  const models = [...new Map(catalog.flatMap(flow=>flow.fields.filter(f=>f.category&&f.value).map(f=>[f.category+'/'+f.value,{type:f.category,name:f.value,size:null,registered:true}]))).values()];
  const config = {preview:true,workflows:catalog,bridgeOrigin:'http://127.0.0.1:8188',comfy:'http://127.0.0.1:8188',version:workflowManager.list().version,client:false,secured:false,initialWorkflow:catalog.find(f=>f.model==='MiniMax H3'&&f.source==='native'&&f.mode==='Text to video').id};
  const responses = {
    '/studio/config':config,'/studio/definitions':inventory,'/studio/workflows':workflowManager.list(),
    '/studio/workflows/version':{version:config.version},'/studio/workspace':{projects:[],scenes:[],assets:[],prompts:[],loras:[]},
    '/studio/power':{armed:false},'/studio/gallery':{items:[]},'/studio/jobs':{jobs:[],online:false},
    '/studio/models':{models,hasFolder:false},'/studio/statistics':{days:[]}
  };
  const details = Object.fromEntries(catalog.map(f=>[f.id,workflowManager.details(f.id)]));
  const safe = value=>JSON.stringify(value).replaceAll('<','\\u003c');
  const logo = 'data:image/webp;base64,'+(await readFile(new URL('public/solricks-logo.webp',root))).toString('base64');
  const imports = {};
  for (const file of (await readdir(new URL('public/',root))).filter(f=>f.endsWith('.js')&&f!=='uuid.js')) {
    const js = (await read('public/'+file)).replace(/(['"])\.\/([^'"]+\.js)\1/g,(_,quote,name)=>quote+'preview/'+name+quote).replaceAll('/solricks-logo.webp',logo);
    imports['preview/'+file] = 'data:text/javascript;base64,'+Buffer.from(js).toString('base64');
  }
  const html = `<!doctype html>
  <html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
  <meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline' data:; style-src 'unsafe-inline'; img-src data: blob:; media-src data: blob:; connect-src 'none'; font-src data:">
  <title>ComfyUI SOLRICKS App — Interactive preview</title>
  <style>${await read('public/styles.css')}\n${await read('public/tools.css')}</style>
  <script>${await read('public/uuid.js')}</script>
  <script>
  const responses=${safe(responses)}, workflowDetails=${safe(details)};
  window.fetch=async function(path, options={}) {
    const url = new URL(typeof path==='string'?path:path.url, 'http://demo.invalid');
    let data, status = 200;
    if ((options.method || 'GET').toUpperCase()!=='GET') {
      status=400; data={error:'Preview only. Install the app to use this action.'};
    } else if (url.pathname==='/studio/workflows/details') {
      data=workflowDetails[url.searchParams.get('id')];
    } else { data=responses[url.pathname]; }
    if (data===undefined) {status=404;data={error:'Not available in the offline preview.'};}
    return new Response(JSON.stringify(data),{status,headers:{'Content-Type':'application/json'}});
  };
  </script>
  <script type="importmap">${safe({imports})}</script>
  <script type="module">import 'preview/app.js';</script>
  </head><body><div id="app"></div><noscript>Enable JavaScript to open the preview.</noscript></body></html>`;
  await writeFile(new URL('preview.html',root),html);

} finally {
  await rm(previewData, {recursive:true, force:true});
}
