// SPDX-License-Identifier: MIT
//
// Copyright (c) 2026 SOLRICKS
//

import { spawn } from 'node:child_process';
import { join } from 'node:path';

function launch(command, args) {
  return new Promise(resolve => {
    const browser = spawn(command,args,{detached:true,stdio:'ignore',windowsHide:true});
    browser.once('error',() => resolve(false));
    browser.once('spawn',() => {
      browser.unref();
      resolve(true);
    });
  });
}

export async function openStudio(url) {
  if (process.platform === 'win32') {
    const directories = [process.env.LOCALAPPDATA,process.env.ProgramFiles,process.env['ProgramFiles(x86)']];
    const chrome = directories.filter(Boolean).map(directory => join(directory,'Google','Chrome','Application','chrome.exe'));
    for (const executable of [...new Set(chrome),'chrome.exe']) {
      if (await launch(executable,[url])) return true;
    }
    return launch('explorer.exe',[url]);
  }

  if (process.platform === 'darwin') {
    const chrome = '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';
    return await launch(chrome,[url]) || launch('open',[url]);
  }

  for (const executable of ['google-chrome-stable','google-chrome','chromium','chromium-browser','xdg-open']) {
    if (await launch(executable,[url])) return true;
  }
  return false;
}
