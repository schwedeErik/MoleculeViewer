#!/usr/bin/env bash
# Render public/og-image.png: the 1200x630 preview image shown when a
# chemmaps.de link is pasted into chat apps and social sites (see the
# og:/twitter: tags in index.html). It screenshots og-image.html, which draws
# the explainer's 3D aspirin model with the site's own WebGL code.
#
# Needs the dev server (npm run dev) and Chrome or Chromium:
#   scripts/og-image.sh [url]        default url: http://localhost:5173/og-image.html
# Set CHROME to pick the browser binary.
set -euo pipefail
cd "$(dirname "$0")/.."

url="${1:-http://localhost:5173/og-image.html}"
chrome="${CHROME:-$(command -v google-chrome || command -v chromium || command -v chromium-browser || true)}"
if [[ -z "$chrome" ]]; then
  echo "Chrome or Chromium not found; set CHROME" >&2
  exit 1
fi

profile="$(mktemp -d)"
trap 'rm -rf "$profile"' EXIT

# SwiftShader gives headless Chrome WebGL2 without a GPU. The virtual-time
# budget lets the page load its data and draw before the shot is taken.
"$chrome" --headless=new --user-data-dir="$profile" \
  --use-angle=swiftshader --enable-unsafe-swiftshader \
  --hide-scrollbars --force-device-scale-factor=1 --window-size=1200,630 \
  --virtual-time-budget=20000 \
  --screenshot="$PWD/public/og-image.png" "$url" 2>/dev/null

echo "wrote public/og-image.png"
