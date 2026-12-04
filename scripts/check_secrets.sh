#!/usr/bin/env bash
# Fail if anything shaped like a key is in a tracked file or anywhere in history, or if an env file
# is tracked. Prints file names and counts only, never the matching text. CI runs this; run it
# before pushing too.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"

q="[\"']"
exact=(
  -e 'sk-[A-Za-z0-9_-]{16,}'
  -e 'hf_[A-Za-z0-9]{20,}'
  -e 'gh[pousr]_[A-Za-z0-9]{20,}'
  -e 'github_pat_[A-Za-z0-9_]{20,}'
  -e 'AKIA[0-9A-Z]{16}'
  -e 'AIza[0-9A-Za-z_-]{30,}'
  -e '-----BEGIN [A-Z ]*PRIVATE KEY-----'
  -e 'Bearer[[:space:]]+[A-Za-z0-9._-]{20,}'
)
# an assignment such as api_key = "..." or TOKEN: '...'
assigned=(-e "(api[_-]?key|secret|token|passw(or)?d)$q?[[:space:]]*[:=][[:space:]]*$q[^\"'[:space:]]{8,}$q")
# an env file style line with a value, such as OPENAI_API_KEY=abc
env_line=(-e '^[+]?[[:space:]]*(export[[:space:]]+)?[A-Z0-9_]*(API_KEY|SECRET|TOKEN|PASSWORD)=[^[:space:]$"{}<]{8,}')

failed=0
report() { # description, text
  if [ -n "$2" ]; then
    printf '%s:\n%s\n' "$1" "$2" >&2
    failed=1
  fi
}

report "key-shaped text in tracked files" "$(git grep -I -l -E "${exact[@]}" -- . || true)"
report "assigned secret in tracked files" "$(git grep -I -l -i -E "${assigned[@]}" -- . || true)"
report "env-style secret in tracked files" "$(git grep -I -l -E "${env_line[@]}" -- . || true)"

history=$(mktemp)
trap 'rm -f "$history"' EXIT
git log --all -p --no-color >"$history"
count() { grep -a -c -E "$@" "$history" || true; }
for kind in "key-shaped text:$(count "${exact[@]}")" \
  "assigned secret:$(count -i "${assigned[@]}")" \
  "env-style secret:$(count "${env_line[@]}")"; do
  [ "${kind##*:}" = 0 ] || report "${kind%:*} in history" "${kind##*:} line(s)"
done

report "env file is tracked" "$(git ls-files | grep -E '(^|/)\.env($|\.)' | grep -v '\.env\.example$' || true)"

if [ "$failed" = 0 ]; then
  echo "no keys found in $(git ls-files | wc -l | tr -d ' ') tracked files or $(git rev-list --all --count) commits"
fi
exit "$failed"
