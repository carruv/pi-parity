#!/usr/bin/env bash
# Checks that the repository holds nothing that must not be published. Run it before every tag.
#
#   tools/check_public.sh [--no-private]
#
# 1. Every commit reachable from HEAD is searched for data that must never be published:
#    local paths, IPv4 addresses, ssh commands, keys and tokens, e-mail addresses other than the contact one.
# 2. Commit and tag metadata: author and committer of every commit, and tagger of every tag, must be the contact
#    address of tools/contact_email.txt (and not a placeholder).
# 3. The tree of HEAD is searched, in addition, for files that do not belong in the public repository
#    (development notes, correspondence, prototypes, checkpoints) and for words that must not appear in the
#    current version (see SOFT_PATTERNS).
# 4. Run files: the system field may only hold the machine description written by the program (known keys; no
#    IP address, e-mail address or path in the values).
# 5. Commit and tag messages (subject and body): the patterns of 1., the words of MESSAGE_WORDS, and the private
#    patterns of lines starting with "msg:" in the private file (searched only in messages).
# 6. Private patterns (user names, e-mail addresses, folder names, other private names) are not written here,
#    since this file is public: they are read, one extended regular expression per line, from the file named by
#    PP_PRIVATE_PATTERNS (default: ../pi-parity-private-patterns.txt next to the repository). A plain line is
#    searched in the files of every commit and in the commit and tag metadata; a line "path:<regex>" in the file
#    names of every commit; a line "msg:<regex>" only in the messages (step 5). Without that file, or with
#    --no-private, these checks are skipped and a note is printed.
#
# Exit status: 0 if nothing was found, 1 otherwise. Every finding is printed as <commit>:<file>:<line>.
set -u
cd "$(dirname "$0")/.."
ROOT=$(pwd)
NO_PRIVATE=0
[ "${1:-}" = "--no-private" ] && NO_PRIVATE=1
PRIVATE=${PP_PRIVATE_PATTERNS:-$ROOT/../pi-parity-private-patterns.txt}
CONTACT_EMAIL_FILE=tools/contact_email.txt   # the one address allowed in the repository (empty until chosen)
FOUND=0

# Patterns that must not appear in any commit (case-insensitive extended regular expressions).
HARD_PATTERNS=(
  '(^|[^a-z0-9])[d-z]:[\\/]'
  '[a-z]:[\\/]+users[\\/]+[a-z0-9]'
  '/mnt/[a-z]/'
  '/home/[a-z0-9_]+'
  '/c/users/[a-z0-9]'
  '/workspace/'
  '(^|[^0-9.])([0-9]{1,3}\.){3}[0-9]{1,3}([^0-9.]|$)'
  'ssh +-p'
  '-l +[0-9]+:localhost'
  'container_api_key|container_id|vastai '
  '(api[_-]?key|secret|token|password) *[=:] *[^ ]'
  'begin [a-z ]*private key'
  'gh[pousr]_[a-z0-9]{20,}'
  'sk-[a-z0-9-]{20,}'
)
# Words that must not appear in the current version (tree of HEAD only).
SOFT_PATTERNS=(
  '(^|[^a-z])records?([^a-z]|$)'
  'author@tbd|\(tbd\)'
  '\bbrief\b|\bdiario\b|journal\.md|claude\.md'
  # running-time exponents, theoretical or measured, and the proof stay out until the paper is released
  '(^|[^0-9])3/7([^0-9]|$)|7/15'
  '(^|[^0-9.])0\.4[3-6][0-9]{2}([^0-9]|$)'
  'O\((sqrt|log|x|y|n|[0-9])'
  '\((ln|log) ?x\)\^|grows like|would cost'
  '\b(proofs?|theorems?|lemmas?)\b'
)
# Words that must not appear in commit and tag messages: development process and correspondence.
MESSAGE_WORDS='\bbriefs?\b|\breports?\b|\bdiario\b|journal\.md'
# Paths that must not exist in the tree of HEAD.
# The note and its companions stay out until the note is released: prime-parity.tex/.pdf, the reference parity.py,
# the animation, the proof documents.
FORBIDDEN_PATHS='prime-parity\.(tex|pdf)|(^|/)parity\.py$|animation|animazione|(^|/)proofs?(/|\.|_|-)|(^|/)(CLAUDE\.md|\.claude/|docs/briefs/|docs/reports/|docs/ricerca/|docs/journal\.md|docs/papers/|paper/|docs/lifchitz/|src/prototype/)|lifchitz|ppi_comparison|ppidemp|parpius|dimostrazione|_experiment\.cpp$|dfree[0-9]*\.cu$|(^|/)campagna_|\.bin$'
# Italian words that should not appear in the current version, outside the files that keep the original output
# of version 1.0 (run files), the stamped results and results/README.md, which explains the Italian keys of the run files.
ITALIAN='\b(della|delle|degli|nella|sono|anche|quindi|perché|corsa|campagna|spazzata|cammino|parità|fermo|risultato|uguali|diversi)\b'
ITALIAN_EXEMPT='results/(runs/|RISULTATI-v1\.0|README\.md)|tools/compare_runs\.py'  # output of version 1.0, its glossary, its reader

report() { FOUND=1; echo "$1"; }

COMMITS=$(git rev-list HEAD)
EMAIL_RE='[a-z0-9._%+-]+@[a-z0-9.-]+\.[a-z]{2,}'
ALLOWED_EMAIL=""
[ -s "$CONTACT_EMAIL_FILE" ] && ALLOWED_EMAIL=$(tr -d ' \r\n' < "$CONTACT_EMAIL_FILE")

echo "== 1. every commit: local paths, addresses, keys"
TMP=$(mktemp)
for c in $COMMITS; do
  for p in "${HARD_PATTERNS[@]}"; do
    git grep -I -n -i -E -e "$p" "$c" -- . ':!tools/check_public.sh' >> "$TMP" 2>/dev/null
  done
  git grep -I -n -i -o -E -e "$EMAIL_RE" "$c" -- . ':!tools/check_public.sh' 2>/dev/null | while IFS= read -r line; do
    [ -n "$ALLOWED_EMAIL" ] && [ "${line##*:}" = "$ALLOWED_EMAIL" ] && continue
    echo "$line"
  done >> "$TMP"
done
if [ -s "$TMP" ]; then sort -u "$TMP"; FOUND=1; fi
rm -f "$TMP"

echo "== 2. commit and tag metadata"
git log --format='%h %an <%ae> / %cn <%ce>' HEAD | grep -i -E 'tbd|invalid|placeholder' && FOUND=1
# author, committer and tagger addresses: only the contact address (no personal address in the metadata)
if [ -n "$ALLOWED_EMAIL" ]; then
  { git log --format='%h author %ae' HEAD; git log --format='%h committer %ce' HEAD
    git for-each-ref refs/tags --format='%(refname:short) tagger %(taggeremail)'; } |
    tr -d '<>' | awk -v ok="$ALLOWED_EMAIL" 'NF == 3 && $3 != ok {print "address in metadata: " $1 " " $2}' |
    sort -u | grep . && FOUND=1
else
  echo "no contact address in $CONTACT_EMAIL_FILE"; FOUND=1
fi

echo "== 3. tree of HEAD: forbidden files and words"
git ls-tree -r --name-only HEAD | grep -i -E "$FORBIDDEN_PATHS" | sed 's/^/forbidden file: /' | grep . && FOUND=1
for p in "${SOFT_PATTERNS[@]}"; do
  git grep -I -n -i -E -e "$p" HEAD -- . ':!tools/check_public.sh' ':!results/runs' && FOUND=1
done
git grep -I -n -i -E -e "$ITALIAN" HEAD -- . ':!tools/check_public.sh' | grep -v -E "^HEAD:($ITALIAN_EXEMPT)" | grep . && FOUND=1

echo "== 4. run files: the system field holds only the known machine description (no host or user names, addresses)"
PY=""
for c in python3 python; do "$c" -c "import sys" > /dev/null 2>&1 && { PY=$c; break; }; done
[ -z "$PY" ] && { echo "Python 3 not found: run files not checked"; FOUND=1; PY=false; }
git ls-tree -r --name-only HEAD -- results | grep -E '\.json$' | "$PY" -c '
import json, re, subprocess, sys
ALLOWED = {
    # run files of version 1.0 (Italian keys)
    "os", "compilatore", "cpu", "core_fisici", "thread_logici", "thread_openmp", "memoria_GB", "cpu_affinita",
    "cpu_quota_cgroup", "gpu", "sm", "cc", "clock_MHz", "memoria_gpu_GB", "driver", "runtime", "fornitore",
    # later run files
    "compiler", "physical_cores", "logical_threads", "openmp_threads", "memory_gb", "cpu_affinity",
    "cgroup_cpu_quota", "compute_capability", "clock_mhz", "gpu_memory_gb", "provider"}
BAD = re.compile(r"([0-9]{1,3}\.){3}[0-9]{1,3}|@|/|\\")
found = 0
for path in sys.stdin.read().split():
    try:
        data = json.loads(subprocess.run(["git", "show", "HEAD:" + path], capture_output=True, check=True).stdout)
    except (ValueError, subprocess.CalledProcessError):
        continue
    system = data.get("sistema", data.get("system")) if isinstance(data, dict) else None
    if system is None:
        continue
    for key, value in system.items():
        text = str(value)
        if key not in ALLOWED:
            print(f"{path}: unknown key in the system field: {key}"); found = 1
        elif BAD.search(text) or (key in ("fornitore", "provider") and not re.fullmatch(r"[A-Za-z0-9 ._-]{1,40}", text)):
            print(f"{path}: suspicious value in the system field: {key}"); found = 1
sys.exit(found)
' || FOUND=1

echo "== 5. commit and tag messages"
MSGS=$(mktemp)
{ git log --format='@@@ %h%n%B' HEAD; git for-each-ref refs/tags --format='@@@ tag %(refname:short)%n%(contents)'; } |
  awk '/^@@@ /{id = substr($0, 5); next} {print id ": " $0}' > "$MSGS"
for p in "${HARD_PATTERNS[@]}" "$MESSAGE_WORDS"; do
  grep -i -E -e "$p" "$MSGS" | sed 's/^/message: /' | grep . && FOUND=1
done
if [ -f "$PRIVATE" ] && [ $NO_PRIVATE -eq 0 ]; then
  while IFS= read -r p || [ -n "$p" ]; do
    p=${p%$'\r'}
    case "$p" in msg:*) p=${p#msg:} ;; *) continue ;; esac
    grep -q -i -E -e "$p" "$MSGS" && { echo "private message pattern found in: $(grep -i -E -e "$p" "$MSGS" | cut -d: -f1 | sort -u | tr '\n' ' ')"; FOUND=1; }
  done < "$PRIVATE"
fi
rm -f "$MSGS"

echo "== 6. personal identifiers (private patterns)"
if [ -f "$PRIVATE" ] && [ $NO_PRIVATE -eq 0 ]; then
  while IFS= read -r p || [ -n "$p" ]; do
    p=${p%$'\r'}
    [ -z "$p" ] && continue
    case "$p" in \#* | msg:*) continue ;; esac
    if [ "${p#path:}" != "$p" ]; then
      for c in $COMMITS; do
        git ls-tree -r --name-only "$c" | grep -q -i -E -e "${p#path:}" &&
          { echo "private pattern found in a file name of commit $(git rev-parse --short "$c") (pattern not shown)"; FOUND=1; }
      done
      continue
    fi
    for c in $COMMITS; do
      git grep -q -I -i -E -e "$p" "$c" -- . 2>/dev/null && { echo "private pattern found in commit $(git rev-parse --short "$c") (pattern not shown)"; FOUND=1; }
    done
    git log --format='%an %ae %cn %ce %B' HEAD | grep -q -i -E -e "$p" && { echo "private pattern found in commit metadata (pattern not shown)"; FOUND=1; }
    git for-each-ref refs/tags --format='%(taggername) %(taggeremail) %(contents)' | grep -q -i -E -e "$p" &&
      { echo "private pattern found in tag metadata (pattern not shown)"; FOUND=1; }
  done < "$PRIVATE"
elif [ $NO_PRIVATE -eq 1 ]; then
  echo "note: private patterns not checked (--no-private)"
else
  echo "note: private patterns not checked (no file $PRIVATE; set PP_PRIVATE_PATTERNS to use one)"
fi

if [ $FOUND -eq 0 ]; then echo "check_public: OK"; else echo "check_public: FAILED"; fi
exit $FOUND
