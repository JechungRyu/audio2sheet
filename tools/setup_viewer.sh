#!/usr/bin/env bash
# One-time setup (needs network): vendor alphaTab so the viewer runs fully offline.
set -euo pipefail
cd "$(dirname "$0")/.."
version=1.9.0
expected="pG/Um03DdiTW7i9KR+rPTRRnzIW5oJBWs67altBXtCkxGvUG1RuvkgRTZO3GIaOD2vATjcw+5OevMZl9I2/T+Q=="
work=$(mktemp -d)
trap 'rm -rf -- "${work:?}"' EXIT
curl -sSfo "$work/alphatab.tgz" "https://registry.npmjs.org/@coderline/alphatab/-/alphatab-$version.tgz"
actual=$(openssl dgst -sha512 -binary "$work/alphatab.tgz" | base64 -w0)
[ "$actual" = "$expected" ] || { echo "alphaTab checksum mismatch" >&2; exit 1; }
tar -xzf "$work/alphatab.tgz" -C "$work"
mkdir -p viewer/vendor/alphatab
cp -r "$work/package/dist/font" "$work/package/dist/soundfont" "$work/package/LICENSE" viewer/vendor/alphatab/
for name in alphaTab alphaTab.core alphaTab.worker alphaTab.worklet; do
  cp "$work/package/dist/$name.min.mjs" viewer/vendor/alphatab/
done
echo "alphaTab $version installed in viewer/vendor/alphatab"
