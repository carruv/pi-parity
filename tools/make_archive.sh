#!/usr/bin/env bash
# Source archive for a machine without git access: tools/make_archive.sh [archive.tar.gz] [git reference]
# Only versioned files of the reference (default HEAD), with Linux line endings, plus a file GIT_HASH that the build
# writes into every run file (cmake/git_hash.cmake).
# On the machine: mkdir pi-parity && tar xzf archive.tar.gz -C pi-parity && cd pi-parity && bash tools/cloud_setup.sh
set -e
cd "$(dirname "$0")/.."
REF=${2:-HEAD}
HASH=$(git rev-parse --short=12 "$REF^{commit}")
OUT=${1:-pi-parity-$HASH.tar.gz}
[ "$REF" != HEAD ] || [ -z "$(git status --porcelain -- src tools CMakeLists.txt cmake tests reference)" ] ||
  echo "WARNING: uncommitted changes (not included)"
TMP=$(mktemp -d)
# always LF: with core.autocrlf=true, git archive would write CRLF on Windows
git -c core.autocrlf=false -c core.eol=lf archive --format=tar -o "$TMP/archive.tar" "$REF"
echo "$HASH" > "$TMP/GIT_HASH"
tar -rf "$TMP/archive.tar" -C "$TMP" GIT_HASH
gzip -c "$TMP/archive.tar" > "$OUT"
rm -rf "$TMP"
echo "archive: $OUT ($(du -h "$OUT" | cut -f1)), $REF = $HASH"
