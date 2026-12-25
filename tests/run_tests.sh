#!/bin/bash
# Builds and runs the self-test in every configuration (about 40 min on 2 slow cores).
# Usage: tests/run_tests.sh [build directory] [configuration ...]
# clang, the two WASM builds and the two ARM64 builds (emulated by qemu) are skipped if their compiler, node or qemu-aarch64
# is missing. A skipped build is reported, not passed.
set -u
cd "$(dirname "$0")/.." || exit 1
B=$(mkdir -p "${1:-/tmp/spinarc_tests}" && cd "${1:-/tmp/spinarc_tests}" && pwd); shift; only=" $* "; export TMPDIR=$B
W="-std=c++17 -ffp-contract=off -Wall -Wextra -Werror -Iinclude"; fail=0; skipped=""
wanted() { [ "$only" = "  " ] || [[ "$only" == *" $1 "* ]]; }
report() { # name rc   (an exit code of 0 is not enough: the program must also have said that it passed)
  [ "$2" = 0 ] && ! grep -q "^PASSED: [1-9]" "$B/$1.log" && set -- "$1" "0 but no result"
  echo "$1 | rc $2 | $(tail -1 "$B/$1.log" 2>/dev/null)"
  [ "$2" = 0 ] || { fail=1; grep -m5 -E "FAILED|ERROR|WARNING|runtime error" "$B/$1.log"; }
}
run() { # name compiler options...
  local name=$1 cxx=$2 rc; shift 2; wanted "$name" || return; rm -f "$B/$name.log"
  command -v "$cxx" > /dev/null || { echo "$name | skipped, no $cxx"; skipped="$skipped $name"; return; }
  if $cxx $W -pthread "$@" tests/test_spinarc.cpp -o "$B/$name" 2> "$B/$name.err"; then
    # On kernels with high address randomisation ThreadSanitizer often aborts before main; retry exactly that case.
    for _ in $(seq 100); do
      "$B/$name" > "$B/$name.log" 2>&1; rc=$?
      grep -q "ThreadSanitizer: unexpected memory mapping" "$B/$name.log" || break
    done
  else rc=build; head -20 "$B/$name.err"; fi
  report "$name" "$rc"
}
wasm() { # name options...   (one thread: the thread test is not part of these builds)
  local name=$1 rc; shift; wanted "$name" || return; rm -f "$B/$name.log"
  command -v em++ > /dev/null && command -v node > /dev/null || { echo "$name | skipped, no em++ or node"; skipped="$skipped $name"; return; }
  # The loader of older Emscripten versions must not see the fetch() of Node 18+.
  local flag=""; node --no-experimental-fetch -e 0 2> /dev/null && flag=--no-experimental-fetch
  if em++ $W -O2 "$@" -sALLOW_MEMORY_GROWTH=1 -sTOTAL_STACK=4MB -fexceptions tests/test_spinarc.cpp -o "$B/$name.js" 2> "$B/$name.err"; then
    (cd "$B" && node $flag "$name.js") > "$B/$name.log" 2>&1; rc=$?
  else rc=build; head -20 "$B/$name.err"; fi
  report "$name" "$rc"
}
arm64() { # name emulated-cpu options...   (static, so that no ARM64 system libraries are needed)
  local name=$1 cpu=$2 cxx=aarch64-linux-gnu-g++ qemu rc; shift 2; wanted "$name" || return; rm -f "$B/$name.log"
  qemu=$(command -v qemu-aarch64 || command -v qemu-aarch64-static)
  [ -n "$qemu" ] && command -v $cxx > /dev/null || { echo "$name | skipped, no $cxx or qemu-aarch64"; skipped="$skipped $name"; return; }
  if $cxx $W -O2 -static -pthread "$@" tests/test_spinarc.cpp -o "$B/$name" 2> "$B/$name.err"; then "$qemu" -cpu "$cpu" "$B/$name" > "$B/$name.log" 2>&1; rc=$?
  else rc=build; head -20 "$B/$name.err"; fi
  report "$name" "$rc"
}
run avx2_O2 g++ -O2 -march=native
run avx512_native g++ -O3 -march=native
run avx2_O3 g++ -O3 -mavx2 -mfma
run sse_baseline g++ -O2
run scalar g++ -O2 -march=native -DSPN_FORCE_SCALAR
run no_mmap g++ -O2 -march=native -DSPN_NO_MMAP
run asan_ubsan g++ -O1 -g -march=native -fsanitize=address,undefined -fno-sanitize-recover=all
run asan_ubsan_scalar g++ -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all -DSPN_FORCE_SCALAR
run tsan g++ -no-pie -O1 -g -march=native -fsanitize=thread
run clang clang++ -O2 -march=native
wasm wasm_simd -msimd128
wasm wasm_scalar
arm64 arm64_v8.0 cortex-a57
arm64 arm64_v8.2_dotprod max -march=armv8.2-a+dotprod
if wanted c11_header; then
  echo '#include "spinarc/spinarc.h"
int main(void) { spn_decision d; (void)d; return sizeof(spn_decision) == 136 ? 0 : 1; }' > "$B/c.c" && gcc -std=c11 -Wall -Wextra -Werror -pedantic -Iinclude "$B/c.c" -o "$B/c11" && "$B/c11"; rc=$?
  echo "c11_header | rc $rc"; [ $rc = 0 ] || fail=1
fi
[ -z "$skipped" ] || echo "NOT RUN:$skipped"
[ $fail = 0 ] && echo "ALL CONFIGURATIONS THAT RAN PASSED" || echo "SOME CONFIGURATIONS FAILED"
exit $fail
