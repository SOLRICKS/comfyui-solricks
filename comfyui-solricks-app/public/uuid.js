// SPDX-License-Identifier: MIT
//
// Copyright (c) 2026 SOLRICKS
//

if (typeof crypto.randomUUID !== 'function') {
  // The native method is unavailable when Studio runs over private-LAN HTTP.
  Object.defineProperty(crypto, 'randomUUID', {
    configurable: true,
    value() {
      const bytes = crypto.getRandomValues(new Uint8Array(16));
      bytes[6] = (bytes[6] & 0x0f) | 0x40;
      bytes[8] = (bytes[8] & 0x3f) | 0x80;
      const hex = Array.from(bytes, byte => byte.toString(16).padStart(2, '0')).join('');
      return [hex.slice(0, 8), hex.slice(8, 12), hex.slice(12, 16), hex.slice(16, 20), hex.slice(20)].join('-');
    }
  });
}
