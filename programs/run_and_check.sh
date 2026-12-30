#!/bin/bash
# Usage: ./run_and_check.sh "END OF THE RESULT LINE" command [arguments]
# Runs the command, shows its output, and succeeds only if the command ends without an error, the output has exactly one line that
# begins with RESULT, this line contains the expected words and not the word NOT, and the word FAILED does not occur.
expected="$1"; shift
out=$(mktemp)
"$@" 2>&1 | tee "$out"
status=${PIPESTATUS[0]}
if [ "$status" -ne 0 ]; then echo "the command ended with status $status"; exit 1; fi
if grep -q 'FAILED' "$out"; then echo "a check failed"; exit 1; fi
if [ "$(grep -c '^RESULT' "$out")" -ne 1 ]; then echo "there is not exactly one RESULT line"; exit 1; fi
if grep '^RESULT' "$out" | grep -qw 'NOT'; then echo "the RESULT line is negative"; exit 1; fi
if ! grep '^RESULT' "$out" | grep -qF "$expected"; then echo "the RESULT line is not the expected one"; exit 1; fi
