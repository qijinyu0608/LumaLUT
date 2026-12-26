#!/bin/bash
set -e
cd -- "$(dirname -- "$0")"
url=http://127.0.0.1:8765/
if curl -fsS --max-time 1 "${url}js/app.js" | grep -q 'LumaLUT'; then
  open "$url"
  exit
fi
exec python3 scripts/serve_web.py --open-browser
