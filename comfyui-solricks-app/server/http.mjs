// SPDX-License-Identifier: MIT
//
// Copyright (c) 2026 SOLRICKS
//

export const jsonLimit = 18 * 1024 ** 2;
export const defaultUploadLimit = 4 * 1024 ** 3;
export const serverOptions = {
  headersTimeout: 15000,
  requestTimeout: 300000,
  keepAliveTimeout: 5000
};

export class HttpError extends Error {
  constructor(status, message) {
    super(message);
    this.status = status;
  }
}

export function positiveInteger(value, fallback, name, maximum = Number.MAX_SAFE_INTEGER) {
  if (value === undefined || value === '') return fallback;
  const number = Number(value);
  if (!/^[0-9]+$/.test(value) || !Number.isSafeInteger(number) || number < 1 || number > maximum) {
    throw new Error(name + ' must be a positive integer within range.');
  }
  return number;
}

export function requestTarget(raw, origin) {
  if (typeof raw !== 'string' || !raw.startsWith('/') || raw.startsWith('//') || /[\\#\x00-\x20\x7f]/u.test(raw)) {
    throw new HttpError(400, 'Invalid request URL.');
  }

  let target;
  try {
    target = new URL(raw, origin);
  } catch {
    throw new HttpError(400, 'Invalid request URL.');
  }
  if (target.origin !== origin || target.pathname.startsWith('//')) {
    throw new HttpError(400, 'Invalid request URL.');
  }
  return target;
}

export function upstreamURL(base, target) {
  const url = new URL(base.origin);
  url.pathname = target.pathname;
  url.search = target.search;
  return url;
}

export function json(res, payload, status = 200) {
  res.writeHead(status, {'Content-Type': 'application/json; charset=utf-8', 'Cache-Control': 'no-store'});
  res.end(JSON.stringify(payload));
}

export function sendError(res, error, fallbackStatus = 400, fallbackMessage = error?.message || 'Request failed.') {
  if (res.destroyed || res.writableEnded) return;
  if (res.headersSent) return res.destroy();

  const status = error instanceof HttpError ? error.status : fallbackStatus;
  const message = error instanceof HttpError ? error.message : fallbackMessage;
  if (status === 413) res.setHeader('Connection', 'close');
  json(res, {error: message}, status);
}

export function checkLength(req, limit) {
  const length = req.headers['content-length'];
  if (length !== undefined && (!/^\d+$/.test(length) || !Number.isSafeInteger(Number(length)) || Number(length) > limit)) {
    throw new HttpError(413, 'Request body is too large.');
  }
}

export async function* limitedChunks(req, limit) {
  checkLength(req, limit);
  let length = 0;
  for await (const chunk of req.iterator({destroyOnReturn: false})) {
    length += chunk.length;
    if (length > limit) throw new HttpError(413, 'Request body is too large.');
    yield chunk;
  }
}

export async function body(req) {
  const parts = [];
  for await (const chunk of limitedChunks(req, jsonLimit)) parts.push(chunk);
  return JSON.parse(Buffer.concat(parts).toString('utf8'));
}

export function studioHeaders(res, bridgeOrigin, origins) {
  const sockets = origins.map(origin => origin.replace(/^http/, 'ws'));
  res.setHeader('Content-Security-Policy', [
    "default-src 'none'",
    "script-src 'self'",
    "style-src 'self' 'unsafe-inline'",
    "img-src 'self' blob: data:",
    "media-src 'self' blob: data:",
    "font-src 'self' data:",
    "connect-src 'self' " + sockets.join(' '),
    'frame-src ' + bridgeOrigin,
    "frame-ancestors 'none'",
    "base-uri 'none'",
    "form-action 'self'",
    "object-src 'none'"
  ].join('; '));
  res.setHeader('X-Content-Type-Options', 'nosniff');
  res.setHeader('X-Frame-Options', 'DENY');
  res.setHeader('Referrer-Policy', 'no-referrer');
}
