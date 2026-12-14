// SPDX-License-Identifier: MIT
//
// Copyright (c) 2026 SOLRICKS
//

const entities = {
  '&': '&amp;',
  '<': '&lt;',
  '>': '&gt;',
  '"': '&quot;',
  "'": '&#39;'
};

export function escapeHTML(value = '') {
  return String(value ?? '').replace(/[&<>"']/g, char => entities[char]);
}
