#!/usr/bin/env bash
# Rebuild the project page from results/ and publish it to the gh-pages branch.
# Usage: bash site/publish.sh
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
PYTHONPATH=. python site/build.py
REMOTE="$(git remote get-url origin)"
TMP="$(mktemp -d)"
cp site/index.html "$TMP/" && touch "$TMP/.nojekyll"
cd "$TMP"
git init -q -b gh-pages
git add -A
git -c user.name="$(git -C "$ROOT" config user.name || echo fraud-arena)" \
    -c user.email="$(git -C "$ROOT" config user.email || echo noreply@users.noreply.github.com)" \
    commit -qm "Publish site from $(git -C "$ROOT" rev-parse --short HEAD)"
git push -q -f "$REMOTE" gh-pages
rm -rf "$TMP"
echo "Published. Live in 1-2 minutes at https://hallaai.github.io/fraud-arena/"
