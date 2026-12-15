# Windows (Git Bash) only:  . tools/env.sh  puts the WinLibs GCC (installed with winget) on PATH.
COMPILER_DIR=$(ls -d /c/Users/*/AppData/Local/Microsoft/WinGet/Packages/BrechtSanders.WinLibs*/mingw64/bin 2>/dev/null | head -1)
[ -n "$COMPILER_DIR" ] && export PATH="$COMPILER_DIR:$PATH"
