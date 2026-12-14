#!/bin/sh
set -e
cd "$(dirname "$0")"
if ! command -v node >/dev/null 2>&1 || ! node -e "process.exit(Number(process.versions.node.split('.')[0]) >= 20 ? 0 : 1)"; then
  echo "Install Node.js 20 or newer from https://nodejs.org/" >&2
  exit 1
fi
exec node server/index.mjs
