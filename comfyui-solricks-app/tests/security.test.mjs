// SPDX-License-Identifier: MIT
//
// Copyright (c) 2026 SOLRICKS
//

import assert from 'node:assert/strict';
import test from 'node:test';
import http from 'node:http';
import net from 'node:net';
import { spawn } from 'node:child_process';
import { createHash } from 'node:crypto';
import { mkdtemp, readdir, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { createCompilerBridge } from '../server/bridge.mjs';
import { HttpError, jsonLimit, positiveInteger, requestTarget, upstreamURL } from '../server/http.mjs';

async function listen(t, server) {
  await new Promise((resolve, reject) => server.listen(0, '127.0.0.1', resolve).once('error', reject));
  t.after(() => {
    server.closeAllConnections();
    return new Promise(resolve => server.close(resolve));
  });
  return 'http://127.0.0.1:' + server.address().port;
}

function raw(origin, path, {method = 'GET', headers = {}, chunks = []} = {}) {
  const target = new URL(origin);
  return new Promise((resolve, reject) => {
    const request = http.request({
      hostname: target.hostname, port: target.port, path, method, headers,
      agent: false, timeout: 4000
    }, response => {
      const parts = [];
      response.on('data', part => parts.push(part));
      response.on('error', reject);
      response.on('end', () => resolve({
        status: response.statusCode,
        headers: response.headers,
        body: Buffer.concat(parts).toString()
      }));
    });
    request.on('error', reject);
    request.on('timeout', () => request.destroy(new Error('Test request timed out.')));
    for (const chunk of chunks) request.write(chunk);
    request.end();
  });
}

function handshake(origin, path, requestOrigin = origin, cookie = '') {
  const {hostname, port, host} = new URL(origin);
  return new Promise((resolve, reject) => {
    let response = '';
    const socket = net.connect(Number(port), hostname, () => {
      socket.write([
        'GET ' + path + ' HTTP/1.1',
        'Host: ' + host, 'Origin: ' + requestOrigin, 'Connection: Upgrade',
        'Upgrade: websocket', 'Sec-WebSocket-Version: 13',
        'Cookie: ' + cookie,
        'Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==', '', ''
      ].join('\r\n'));
    });
    socket.setTimeout(2000, () => socket.destroy(new Error('WebSocket test timed out.')));
    socket.on('data', chunk => {
      response += chunk;
      if (response.includes('\r\n\r\n')) socket.end();
    });
    socket.on('error', error => {
      if (error.code !== 'ECONNRESET') reject(error);
    });
    socket.on('close', () => resolve(response));
  });
}

test('URL parsing rejects ambiguous targets and upstream construction retains the configured origin', () => {
  const origin = 'http://127.0.0.1:3000';
  for (const path of ['//[', '//another.test/a', '/.//another.test/a', '/a/..//another.test/a',
    'http://another.test/', '/\\another.test/a', '/a#fragment', '/a b']) {
    assert.throws(() => requestTarget(path, origin), {status: 400});
  }
  const path = requestTarget('/api/view?filename=a%20b.png', origin);
  const base = new URL('http://127.0.0.1:8188');
  assert.equal(upstreamURL(base, path).href, base.origin + '/api/view?filename=a%20b.png');
  assert.equal(upstreamURL(base, {pathname: '//another.test/a', search: ''}).origin, base.origin);
  assert.throws(() => positiveInteger('-1', 1, 'limit'), /positive integer/);
  assert.throws(() => positiveInteger('1001', 1, 'limit', 1000), /positive integer/);
});

test('HTTP and WebSocket security on a running Studio', {timeout: 20000}, async t => {
  const calls = [];
  let sentinelCalls = 0;
  const uploadLimit = 1024;
  const sentinelOrigin = await listen(t, http.createServer((req, res) => {
    sentinelCalls++;
    res.end('sentinel');
  }));
  const comfyServer = http.createServer(async (req, res) => {
    calls.push({url: req.url, headers: req.headers});
    if (req.url === '/slow') return;
    if (req.url === '/') {
      res.writeHead(200, {'Content-Type': 'text/html',
        'Content-Security-Policy': "default-src 'self'; frame-ancestors 'none'",
        'X-Frame-Options': 'DENY'});
      return res.end('<html><head></head><body>Compiler</body></html>');
    }
    if (req.url === '/echo' || req.url === '/upload/image') {
      let size = 0;
      try {
        for await (const chunk of req) size += chunk.length;
      } catch {
        return;
      }
      res.setHeader('Content-Type', 'application/json');
      return res.end(JSON.stringify({size, name: 'test.png'}));
    }
    res.setHeader('Content-Type', 'application/json');
    res.end(req.url === '/extensions' ? '[]' : '{}');
  });
  comfyServer.on('upgrade', (req, socket) => {
    calls.push({url: req.url, headers: req.headers});
    const accept = createHash('sha1').update(req.headers['sec-websocket-key'] +
      '258EAFA5-E914-47DA-95CA-C5AB0DC85B11').digest('base64');
    socket.on('error', () => socket.destroy());
    socket.on('end', () => socket.end());
    socket.write('HTTP/1.1 101 Switching Protocols\r\nConnection: Upgrade\r\nUpgrade: websocket\r\n' +
      'Sec-WebSocket-Accept: ' + accept + '\r\n\r\n');
  });
  const comfyOrigin = await listen(t, comfyServer);

  const temp = await mkdtemp(join(tmpdir(), 'solricks-security-'));
  const cwd = fileURLToPath(new URL('../', import.meta.url));
  const child = spawn(process.execPath, ['server/index.mjs'], {
    cwd, env: {...process.env, COMFYUI_URL: comfyOrigin, PORT: '0', STUDIO_HOST: '127.0.0.1',
      STUDIO_NO_BROWSER: '1', STUDIO_DATA_DIR: temp, STUDIO_WORKFLOWS_DIR: '',
      STUDIO_MAX_UPLOAD_BYTES: String(uploadLimit), STUDIO_PROXY_TIMEOUT_MS: '500'},
    stdio: ['ignore', 'pipe', 'pipe']
  });
  t.after(async () => {
    if (child.exitCode === null && child.signalCode === null) {
      const closed = new Promise(resolve => child.once('close', resolve));
      child.kill();
      await closed;
    }
    await rm(temp, {recursive: true, force: true});
  });
  const origin = await new Promise((resolve, reject) => {
    let output = '';
    let errors = '';
    child.stderr.on('data', chunk => { errors += chunk; });
    child.stdout.on('data', chunk => {
      output += chunk;
      const match = output.match(/ComfyUI SOLRICKS App\s+·\s+(http:\/\/127\.0\.0\.1:\d+)/);
      if (match) resolve(match[1]);
    });
    child.once('error', reject);
    child.once('exit', code => reject(new Error('Studio exited (' + code + '): ' + errors)));
  });
  const config = await (await fetch(origin + '/studio/config')).json();
  const bridge = config.bridgeOrigin;
  const postHeaders = {Origin: origin, 'Content-Type': 'multipart/form-data; boundary=test'};
  const sentinelHost = new URL(sentinelOrigin).host;

  await t.test('only the configured backend is reached and malformed URLs do not terminate Studio', async () => {
    const before = calls.length;
    for (const path of ['/.//' + sentinelHost + '/probe', '//[', sentinelOrigin + '/probe']) {
      assert.equal((await raw(bridge, path)).status, 400);
      assert.equal((await raw(origin, path)).status, 400);
    }
    assert.equal(sentinelCalls, 0);
    assert.equal(calls.length, before);
    assert.equal((await raw(bridge, '/object_info')).status, 200);
    assert.equal((await raw(origin, '/studio/status')).status, 200);
    assert.equal(child.exitCode, null);
  });

  await t.test('Studio CSP allows local compiler, local WebSocket and media without inline scripts', async () => {
    const response = await raw(origin, '/');
    const policy = response.headers['content-security-policy'];
    assert.match(policy, /script-src 'self';/);
    assert.doesNotMatch(policy, /script-src [^;]*unsafe-inline/);
    assert.ok(policy.includes('frame-src ' + bridge));
    assert.ok(policy.includes(origin.replace('http:', 'ws:')));
    assert.match(policy, /img-src 'self' blob: data:/);
    assert.match(policy, /frame-ancestors 'none'/);
    assert.equal(response.headers['x-content-type-options'], 'nosniff');
    assert.equal(response.headers['x-frame-options'], 'DENY');

    const framed = await raw(bridge, '/');
    assert.equal(framed.status, 200);
    assert.ok(framed.headers['content-security-policy'].includes("default-src 'self'"));
    assert.ok(framed.headers['content-security-policy'].includes('frame-ancestors ' + origin));
    assert.equal(framed.headers['x-frame-options'], undefined);
    const extensions = await raw(bridge, '/extensions');
    assert.deepEqual(JSON.parse(extensions.body), ['/_solricks/compiler.js']);
    assert.match((await raw(bridge, '/_solricks/compiler.js')).body, /solricks-compiler/);
  });

  await t.test('uploads permit bounded bodies and reject declared or streamed overflow', async () => {
    const upload = (headers, chunks) => raw(origin, '/studio/upload', {
      method: 'POST', headers: {...postHeaders, ...headers}, chunks
    });
    const ok = await upload({'Content-Length': '16'}, [Buffer.alloc(16)]);
    assert.equal(ok.status, 200, ok.body);
    assert.equal(JSON.parse(ok.body).size, 16);
    const before = calls.length;
    assert.equal((await upload({'Content-Length': String(uploadLimit + 1)}, [])).status, 413);
    assert.equal(calls.length, before);
    const overflow = await upload({'Transfer-Encoding': 'chunked'}, [Buffer.alloc(600), Buffer.alloc(600)]);
    assert.equal(overflow.status, 413, overflow.body);
    assert.equal(overflow.headers.connection, 'close');
    assert.equal((await upload({'Content-Length': '8'}, [Buffer.alloc(8)])).status, 200);
  });

  await t.test('assets use the same limits and clean up a rejected partial file', async () => {
    const path = '/studio/assets?name=test.png';
    const upload = (headers, chunks) => raw(origin, path, {
      method: 'POST', headers: {Origin: origin, 'Content-Type': 'image/png', ...headers}, chunks
    });
    assert.equal((await upload({'Content-Length': String(uploadLimit + 1)}, [])).status, 413);
    assert.equal((await upload({'Transfer-Encoding': 'chunked'}, [Buffer.alloc(600), Buffer.alloc(600)])).status, 413);
    assert.deepEqual(await readdir(join(temp, 'assets')), []);
    const valid = await upload({'Content-Length': '4'}, [Buffer.alloc(4)]);
    assert.equal(valid.status, 200);
    assert.equal((await readdir(join(temp, 'assets'))).length, 1);
  });

  await t.test('JSON size checks return 413 before parsing', async () => {
    const response = await raw(origin, '/studio/prepare', {
      method: 'POST', headers: {Origin: origin, 'Content-Type': 'application/json',
        'Content-Length': String(jsonLimit + 1)}
    });
    assert.equal(response.status, 413);
  });

  await t.test('compiler proxy rejects oversized bodies and times out stalled upstream responses', async () => {
    const upload = (headers, chunks) => raw(bridge, '/echo', {
      method: 'POST', headers: {Origin: bridge, ...headers}, chunks
    });
    const valid = await upload({'Content-Length': '4'}, [Buffer.alloc(4)]);
    assert.equal(valid.status, 200, valid.body);
    assert.equal(JSON.parse(valid.body).size, 4);
    assert.equal((await upload({'Content-Length': String(uploadLimit + 1)}, [])).status, 413);
    assert.equal((await upload({'Transfer-Encoding': 'chunked'}, [Buffer.alloc(600), Buffer.alloc(600)])).status, 413);
    const timedOut = await raw(bridge, '/slow');
    assert.equal(timedOut.status, 504, timedOut.body);
    assert.equal((await raw(bridge, '/object_info')).status, 200);
  });

  await t.test('WebSocket upgrade preserves the path and origin without forwarding Studio cookies', async () => {
    assert.match(await handshake(origin, '/ws?clientId=test', origin, 'solricks_mode_3000=secret; allowed=value'), /101 Switching Protocols/);
    assert.equal(calls.at(-1).url, '/ws?clientId=test');
    assert.equal(calls.at(-1).headers.origin, comfyOrigin);
    assert.equal(calls.at(-1).headers.cookie.trim(), 'allowed=value');
    assert.match(await handshake(bridge, '/ws?clientId=compiler'), /101 Switching Protocols/);
    const before = calls.length;
    assert.equal(await handshake(bridge, '/ws', 'https://invalid.example'), '');
    assert.equal(await handshake(bridge, '/.//' + sentinelHost + '/ws'), '');
    assert.equal(await handshake(bridge, '/extensions'), '');
    assert.equal(sentinelCalls, 0);
    assert.equal(calls.length, before);
  });
});

test('LAN compiler keeps the bootstrap cookie, blocks writes and preserves upstream policy', async t => {
  const cookieName = 'solricks_compiler';
  const access = 'test-access';
  const comfy = new URL(await listen(t, http.createServer((req, res) => {
    assert.equal(req.headers.cookie, undefined);
    res.writeHead(200, {'Content-Type': 'text/html', 'Content-Security-Policy': "script-src 'self'"});
    res.end('<html><head></head><body>Compiler</body></html>');
  })));
  let bridgeOrigin;
  const studioOrigin = 'http://192.168.10.10:3000';
  const bridge = createCompilerBridge({
    comfy, origin: () => bridgeOrigin, studioOrigins: () => [studioOrigin], lan: true,
    bridgeAccess: access, compilerCookie: cookieName,
    hasCompilerAccess: req => req.headers.cookie === cookieName + '=' + access,
    fromComfy: async () => [], uploadLimit: 1024, timeout: 1000
  });
  bridgeOrigin = await listen(t, bridge);
  assert.equal((await raw(bridgeOrigin, '/')).status, 403);
  const bootstrap = await raw(bridgeOrigin, '/?studioCompiler=' + access);
  assert.equal(bootstrap.status, 200);
  assert.match(bootstrap.body, /<script src="\/_solricks\/uuid.js"><\/script>/);
  assert.match(bootstrap.headers['set-cookie'][0], /HttpOnly; SameSite=Strict/);
  assert.ok(bootstrap.headers['content-security-policy'].includes("script-src 'self'"));
  assert.ok(bootstrap.headers['content-security-policy'].includes('frame-ancestors ' + studioOrigin));
  const cookie = cookieName + '=' + access;
  assert.equal((await raw(bridgeOrigin, '/', {headers: {Cookie: cookie}})).status, 200);
  assert.equal((await raw(bridgeOrigin, '/echo', {method: 'POST', headers: {Origin: bridgeOrigin, Cookie: cookie}})).status, 403);
});
