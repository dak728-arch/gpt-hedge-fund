#!/usr/bin/env bash
# Commits new results, if there are any.
set -euo pipefail
git config user.name "github-actions[bot]"
git config user.email "41898282+github-actions[bot]@users.noreply.github.com"
for folder in runs state performance; do
  if [ -d "$folder" ]; then git add "$folder"; fi
done
if git diff --cached --quiet; then
  echo "Nothing new to save."
  exit 0
fi
git commit -q -m "$1 $(date -u +%F)"
git pull -q --rebase
git push -q
