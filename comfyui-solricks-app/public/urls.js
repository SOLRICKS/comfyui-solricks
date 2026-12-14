// SPDX-License-Identifier: MIT
//
// Copyright (c) 2026 SOLRICKS
//

const base = 'https://studio.invalid';

export function mediaUrl(value) {
  if (typeof value !== 'string' || !value.trim()) return 'about:blank';
  try {
    const {protocol} = new URL(value, base);
    if (['http:', 'https:', 'blob:'].includes(protocol)) return value;
  } catch {
  }
  return 'about:blank';
}

export function requireMediaUrl(value) {
  const url = mediaUrl(value);
  if (url === 'about:blank') throw new Error('Media unavailable.');
  return url;
}

export function downloadUrl(value) {
  if (mediaUrl(value) === 'about:blank') return 'about:blank';
  const hashIndex = value.indexOf('#');
  const fragment = hashIndex < 0 ? '' : value.slice(hashIndex);
  const source = hashIndex < 0 ? value : value.slice(0, hashIndex);
  const queryIndex = source.indexOf('?');
  const path = queryIndex < 0 ? source : source.slice(0, queryIndex);
  const query = queryIndex < 0 ? '' : source.slice(queryIndex + 1);
  const params = query.split('&').filter(part => part && !new URLSearchParams(part).has('download'));
  params.push('download=1');
  return path + '?' + params.join('&') + fragment;
}
