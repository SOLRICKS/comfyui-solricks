// SPDX-License-Identifier: MIT
//
// Copyright (c) 2026 SOLRICKS
//

import { app } from '../scripts/app.js';

const studioOrigins = /* STUDIO_ORIGINS */ [];
if (window.parent !== window) {
  app.registerExtension({
    name: 'Solricks.Studio.Compiler',
    setup() {
      let work = Promise.resolve();
      window.addEventListener('message', event => {
        if (event.source !== window.parent || !studioOrigins.includes(event.origin) || event.data?.channel !== 'solricks-studio') return;
        const { action, id, graph } = event.data;
        const respond = (result, error) => window.parent.postMessage({channel:'solricks-compiler',id,result,error},event.origin);
        if (action === 'connect') {
          respond(true);
          return;
        }
        if (action !== 'compile' || !graph) return;
        // Recover the queue before accepting another graph.
        work = work.catch(error => {
          console.warn('[SOLRICKS] Workflow compiler queue recovered', error?.name || 'Error');
        }).then(async () => {
          try {
            const loaded = await app.loadGraphData(graph, true, false, null, {
              showMissingNodesDialog:false, showMissingModelsDialog:false, skipAssetScans:true, silentAssetErrors:true, deferWarnings:true
            });
            if (loaded === false) throw new Error('ComfyUI could not open this workflow. Check its custom nodes and models.');
            const result = await app.graphToPrompt();
            if (!result?.output || !result.workflow) throw new Error('The installed ComfyUI frontend did not return an executable workflow.');
            respond(result);
          } catch (error) {
            respond(null,error.message);
          }
        });
      });
    }
  });
}
