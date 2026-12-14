// SPDX-License-Identifier: MIT
//
// Copyright (c) 2026 SOLRICKS
//

import http from 'node:http';
import { readFile } from 'node:fs/promises';
import { Readable } from 'node:stream';
import { pipeline } from 'node:stream/promises';
import {
  HttpError, checkLength, json, limitedChunks, requestTarget, sendError,
  serverOptions, upstreamURL
} from './http.mjs';

const hopHeaders = [
  'connection', 'keep-alive', 'proxy-authenticate', 'proxy-authorization',
  'te', 'trailer', 'transfer-encoding', 'upgrade'
];
const compilerPageLimit = 16 * 1024 ** 2;

function endToEnd(headers) {
  const result = {...headers};
  const nominated = String(headers.connection || '').split(',').map(value => value.trim().toLowerCase());
  for (const key of [...hopHeaders, ...nominated]) delete result[key];
  return result;
}

function upstreamHeaders(req, comfy, origins) {
  const headers = endToEnd(req.headers);
  headers.host = comfy.host;
  if (headers.cookie) {
    headers.cookie = headers.cookie.split(';').filter(value => !value.trim().startsWith('solricks_')).join(';');
    if (!headers.cookie) delete headers.cookie;
  }
  if (origins.includes(headers.origin)) headers.origin = comfy.origin;
  if (headers.referer && origins.some(origin => headers.referer.startsWith(origin + '/'))) {
    headers.referer = comfy.origin + '/';
  }
  return headers;
}

function framePolicy(headers, origins, policies = ['']) {
  const frames = 'frame-ancestors ' + origins.join(' ');
  headers['content-security-policy'] = policies.map(policy => {
    const directives = policy.split(';').map(value => value.trim())
      .filter(value => value && !/^frame-ancestors(?:\s|$)/i.test(value));
    return [...directives, frames].join('; ');
  });
  delete headers['x-frame-options'];
}

async function compilerPage(response, res, headers, bootstrapCookie) {
  const parts = [];
  let length = 0;
  for await (const chunk of response) {
    length += chunk.length;
    if (length > compilerPageLimit) throw new HttpError(502, 'ComfyUI frontend response is too large.');
    parts.push(chunk);
  }
  const page = Buffer.concat(parts).toString('utf8')
    .replace(/<head[^>]*>/i, tag => tag + '<script src="/_solricks/uuid.js"></script>');
  delete headers['content-length'];
  delete headers.etag;
  headers['cache-control'] = 'no-store';
  headers['referrer-policy'] = 'same-origin';
  if (bootstrapCookie) headers['set-cookie'] = bootstrapCookie;
  res.writeHead(200, headers);
  res.end(page);
}

function forwardHTTP(req, res, {comfy, target, headers, limit, timeout, onResponse}) {
  checkLength(req, limit);
  const upstream = http.request(upstreamURL(comfy, target), {method: req.method, headers});

  const fail = error => {
    if (!req.complete && !res.headersSent) res.setHeader('Connection', 'close');
    sendError(res, error, 502, 'ComfyUI could not be reached.');
  };
  upstream.on('error', fail);
  upstream.setTimeout(timeout, () => upstream.destroy(new HttpError(504, 'ComfyUI response timed out.')));
  res.once('close', () => {
    if (!res.writableEnded) upstream.destroy();
  });
  upstream.once('response', response => {
    void onResponse(response).catch(error => {
      response.destroy();
      fail(error);
    });
  });
  void pipeline(Readable.from(limitedChunks(req, limit), {objectMode: false}), upstream).catch(fail);
}

export function createCompilerBridge({
  comfy, origin, studioOrigins, lan, bridgeAccess, compilerCookie,
  hasCompilerAccess, fromComfy, uploadLimit, timeout
}) {
  return http.createServer(serverOptions, async (req, res) => {
    try {
      const bridgeOrigin = origin();
      const target = requestTarget(req.url, bridgeOrigin);
      if (req.headers.host !== new URL(bridgeOrigin).host) {
        return json(res, {error: 'Local connection required.'}, 403);
      }
      if (req.method !== 'GET' && (lan || req.headers.origin !== bridgeOrigin)) {
        return json(res, {error: 'Local connection required.'}, 403);
      }

      const bootstrap = lan && target.pathname === '/' && target.searchParams.get('studioCompiler') === bridgeAccess;
      if (!bootstrap && !hasCompilerAccess(req)) {
        return json(res, {error: 'Open the compiler from Studio.'}, 403);
      }
      target.searchParams.delete('studioCompiler');

      if (target.pathname === '/_solricks/uuid.js' || target.pathname === '/_solricks/compiler.js') {
        const compiler = target.pathname.endsWith('/compiler.js');
        const file = compiler ? './compiler.js' : '../public/uuid.js';
        let source = await readFile(new URL(file, import.meta.url), 'utf8');
        if (compiler) source = source.replace('/* STUDIO_ORIGINS */ []', JSON.stringify(studioOrigins()));
        res.writeHead(200, {'Content-Type': 'text/javascript; charset=utf-8', 'Cache-Control': 'no-store',
          'X-Content-Type-Options': 'nosniff'});
        return res.end(source);
      }

      if (['/api/extensions', '/extensions'].includes(target.pathname)) {
        const extensions = await fromComfy(target.pathname);
        return json(res, [...extensions, '/_solricks/compiler.js']);
      }

      const headers = upstreamHeaders(req, comfy, [bridgeOrigin]);
      const rootPage = target.pathname === '/';
      if (lan) delete headers.cookie;
      if (lan && rootPage) {
        headers['accept-encoding'] = 'identity';
        delete headers['if-none-match'];
        delete headers['if-modified-since'];
      }

      forwardHTTP(req, res, {
        comfy, target, headers, limit: uploadLimit, timeout,
        async onResponse(response) {
          const outgoing = endToEnd(response.headers);
          if (rootPage) framePolicy(outgoing, studioOrigins(), response.headersDistinct['content-security-policy']);
          if (lan && rootPage && response.statusCode === 200) {
            if (outgoing['content-encoding'] && outgoing['content-encoding'] !== 'identity') {
              throw new HttpError(502, 'ComfyUI returned an unsupported frontend encoding.');
            }
            const cookie = bootstrap
              ? compilerCookie + '=' + bridgeAccess + '; Path=/; HttpOnly; SameSite=Strict'
              : null;
            return compilerPage(response, res, outgoing, cookie);
          }
          res.writeHead(response.statusCode, outgoing);
          await pipeline(response, res);
        }
      });
    } catch (error) {
      sendError(res, error, 502, 'ComfyUI could not be reached.');
    }
  });
}

export function proxySocket(server, {comfy, origins, canAccess = () => true, timeout}) {
  server.on('upgrade', (req, socket, head) => {
    let request;
    const close = () => {
      request?.destroy();
      socket.destroy();
    };
    socket.on('error', close);

    try {
      const accepted = origins();
      const origin = req.headers.origin;
      if (!canAccess(req) || !accepted.includes(origin) ||
          req.headers.host !== new URL(origin).host ||
          req.method !== 'GET' || req.headers.upgrade?.toLowerCase() !== 'websocket') return close();

      const target = requestTarget(req.url, origin);
      if (target.pathname !== '/ws') return close();
      const headers = upstreamHeaders(req, comfy, accepted);
      headers.connection = 'Upgrade';
      headers.upgrade = 'websocket';
      delete headers['content-length'];

      request = http.request(upstreamURL(comfy, target), {headers});
      request.setTimeout(timeout, close);
      socket.once('close', () => request.destroy());

      request.on('upgrade', (response, upstream, buffer) => {
        request.setTimeout(0);
        upstream.setTimeout(0);
        const lines = ['HTTP/1.1 101 Switching Protocols'];
        for (let i = 0; i < response.rawHeaders.length; i += 2) {
          lines.push(response.rawHeaders[i] + ': ' + response.rawHeaders[i + 1]);
        }
        upstream.on('error', close);
        socket.once('close', () => upstream.destroy());
        upstream.once('close', () => socket.destroy());
        socket.write(lines.join('\r\n') + '\r\n\r\n');
        if (buffer.length) socket.write(buffer);
        if (head.length) upstream.write(head);
        upstream.pipe(socket).pipe(upstream);
      });
      request.on('response', response => {
        response.destroy();
        close();
      });
      request.on('error', close);
      request.end();
    } catch {
      close();
    }
  });
}
