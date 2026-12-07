#!/bin/bash
# The clauses of the P100 contract (docs/p100.md, section 1), checked against the tree.
#
# Each clause is one thing that is true of a tree that runs CUDA 13 programs on a Tesla P100 and
# false of one that still runs them on a V100. The script says which clause fails, and where the
# code that fails it is: it is the progress report of B0..B5, not a substitute for their gates.
#
# Usage: scripts/p100-check.sh [--enforce]
#   Without --enforce it always exits 0: use it while a phase is being built.
#   With --enforce it exits 1 if any clause fails: use it in a gate once B0 is done.
set -uo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root" || exit 2
enforce=0
[ "${1:-}" = "--enforce" ] && enforce=1

pass=0
fail=0
report() { # report <ok|fail> <clause> <what is true when the clause holds> <evidence>
    if [ "$1" = ok ]; then
        pass=$((pass + 1))
        printf '  [ ok ] %-3s %s\n' "$2" "$3"
    else
        fail=$((fail + 1))
        printf '  [FAIL] %-3s %s\n' "$2" "$3"
        [ -n "${4:-}" ] && printf '         %s\n' "$4"
    fi
}

echo "p100 contract check (docs/p100.md, section 1), tree at $(git rev-parse --short HEAD 2>/dev/null || echo '?')"

# C1. The assembler targets sm_60, and no longer rewrites a request to sm_70.
ptxas=crates/vf-cli/src/bin/vf-ptxas.rs
if grep -q 'Some("sm_60")' "$ptxas" && ! grep -q 'Some("sm_70")' "$ptxas"; then
    report ok C1 "target architecture is sm_60"
else
    report fail C1 "target architecture is sm_60" \
        "$(grep -n 'Some("sm_70")\|"sm_60"' "$ptxas" | head -3 | tr '\n' ' ')"
fi

# C2. The capability asked for is bounded to what the fork can deliver: 6.0 at the bottom,
# 7.5 at the top. Every value above 7.5 has no code path and must be refused.
adapt=crates/vf-adapt/src/lib.rs
if grep -q 'sm < 60' "$adapt" && grep -q 'sm > 75' "$adapt"; then
    report ok C2 "capability bounded to 6.0..7.5"
else
    report fail C2 "capability bounded to 6.0..7.5" \
        "$(grep -n 'sm < \|sm > ' "$adapt" | head -3 | tr '\n' ' ')"
fi

# C3. One multiprocessor of the target has 64 KB of shared memory, not 96 KB.
prof=crates/vf-proxy/src/profile.rs
if ! grep -q '96 \* 1024' "$prof" && grep -q '64 \* 1024' "$prof"; then
    report ok C3 "shared memory budget is 64 KB per SM"
else
    report fail C3 "shared memory budget is 64 KB per SM" \
        "$(grep -n '96 \* 1024\|64 \* 1024\|shared_mem_per_sm:' "$prof" | head -3 | tr '\n' ' ')"
fi

# C4. No sm_80 machine code path: the Ampere translator is gone, and adaptation of an sm_80
# image is a refusal rather than a translation.
if [ ! -e crates/vf-sass/src/translate/ampere.rs ] && ! grep -rq 'ampere_word' crates/vf-adapt/src; then
    report ok C4 "no sm_80 machine code path"
else
    report fail C4 "no sm_80 machine code path" \
        "$(ls crates/vf-sass/src/translate/ampere.rs 2>/dev/null; grep -rln 'ampere_word' crates/vf-adapt/src 2>/dev/null | tr '\n' ' ')"
fi

# C5. No cuBLAS bf16 tensor-core variant: nothing here can execute a tensor core instruction.
if [ ! -d crates/vf-fwdgen/bf16tc ]; then
    report ok C5 "no bf16 tensor-core forwarder"
else
    report fail C5 "no bf16 tensor-core forwarder" "crates/vf-fwdgen/bf16tc/ is present"
fi

# C6. Triton compiles its products for the target, not for sm_80 behind the program's back.
if ! grep -rq 'VF_TRITON_TC' python/; then
    report ok C6 "no Triton tensor-core opt-in"
else
    report fail C6 "no Triton tensor-core opt-in" \
        "$(grep -rln 'VF_TRITON_TC' python/ | tr '\n' ' ')"
fi

# C7. One device is admitted: the tree names the device it accepts and refuses the others.
if grep -rq 'P100\|GP100' crates/ scripts/vf; then
    report ok C7 "the P100 is admitted, others refused"
else
    report fail C7 "the P100 is admitted, others refused" \
        "nothing in crates/ or scripts/vf names the device"
fi

# C8. One code path, one device: no per-card selection and no mixed-GPU tests.
if [ ! -e tests/proxy/mixed_gpus.py ] && [ ! -e tests/gpu/mixed-gpus.py ]; then
    report ok C8 "no per-card code selection"
else
    report fail C8 "no per-card code selection" \
        "$(ls tests/proxy/mixed_gpus.py tests/gpu/mixed-gpus.py 2>/dev/null | tr '\n' ' ')"
fi

echo "$((pass + fail)) clauses, $pass pass, $fail fail"
if [ "$enforce" = 1 ] && [ "$fail" -gt 0 ]; then
    exit 1
fi
exit 0
