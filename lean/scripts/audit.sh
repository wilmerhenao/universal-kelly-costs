#!/usr/bin/env bash
# Static audit of the Lean sources: no `sorry`, `admit`, new `axiom`, `native_decide` or
# `implemented_by`. (`lake build --wfail` already fails on a `sorry`; the axioms used by the main
# theorems are pinned by `#guard_msgs` in KellyCosts/Axioms.lean.)
set -euo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/.."
pat='\bsorry\b|\badmit\b|^\s*axiom\b|native_decide|implemented_by'
if grep -nE "$pat" KellyCosts.lean KellyCosts/*.lean | grep -v '^\S*:\s*--' ; then
  echo "audit: forbidden token found" >&2; exit 1
fi
echo "audit: $(ls KellyCosts/*.lean | wc -l) files, 0 sorry, 0 admit, 0 axiom, 0 native_decide"
