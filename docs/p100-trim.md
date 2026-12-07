# B0 trim worklist: what is V100 in this tree, and where it goes

This page is the inventory behind [B0](p100.md#4-phases). It counts the places where the code,
the reference implementations and the tests name the V100 architecture, and says for each group
whether B0 deletes it, B3 replaces it, or the fork keeps it.

The counts are `grep -c` over the tree at `v0.1.7` (prose files, `CHANGELOG.md` and the generated
tables of `crates/vf-tables` excluded; a hit is one occurrence, not one line). They are a measure
of coupling, not of work: one file with 59 hits may be a single table.

## 1. Where the coupling is

| file | loc | V100 | sm_70 | sm_75 | sm_80 | 96 KB | tensor core |
|---|---|---|---|---|---|---|---|
| `tests/python/triton_tc.py` | 2771 | 3 | 5 | 46 | 111 | 0 | 4 |
| `tests/gpu/run.sh` | 1068 | 6 | 16 | 71 | 44 | 0 | 19 |
| `tests/README.md` | 973 | 46 | 32 | 19 | 26 | 0 | 6 |
| `crates/vf-adapt/src/lib.rs` | 3649 | 4 | 20 | 53 | 37 | 0 | 8 |
| `crates/vf-sass/src/translate/ampere.rs` | 1779 | 3 | 0 | 6 | 59 | 0 | 0 |
| `tests/proxy/mixed_gpus.py` | 455 | 42 | 9 | 5 | 6 | 0 | 0 |
| `reference/translate.py` | 3450 | 8 | 25 | 6 | 14 | 0 | 16 |
| `tests/gpu/llamacpp-text.txt` | 825 | 9 | 18 | 18 | 1 | 0 | 9 |
| `tests/proxy/driver_capability.py` | 779 | 13 | 2 | 17 | 10 | 0 | 0 |
| `crates/vf-ptx/src/deps.rs` | 3607 | 1 | 37 | 3 | 0 | 0 | 0 |
| `crates/vf-jitlink/src/lib.rs` | 1631 | 0 | 32 | 8 | 0 | 0 | 0 |
| `python/volta_forever_triton.py` | 934 | 6 | 0 | 7 | 26 | 0 | 1 |
| `crates/vf-proxy/src/images.rs` | 2344 | 9 | 13 | 9 | 4 | 0 | 4 |
| `crates/vf-proxy/src/hooks.rs` | 4135 | 26 | 1 | 3 | 4 | 0 | 0 |
| `reference/validate.py` | 6397 | 6 | 16 | 10 | 2 | 0 | 22 |
| `crates/vf-sass/src/translate/tests.rs` | 2676 | 5 | 7 | 13 | 5 | 0 | 0 |
| `scripts/vf` | 1466 | 11 | 3 | 2 | 10 | 0 | 7 |
| `reference/ampere.py` | 277 | 1 | 0 | 0 | 23 | 0 | 0 |
| `crates/vf-proxy/src/callers.rs` | 1042 | 10 | 1 | 9 | 3 | 0 | 0 |
| `crates/vf-proxy/src/kernels.rs` | 1432 | 3 | 2 | 5 | 9 | 0 | 0 |

108 files under `crates/`, `reference/`, `scripts/`, `python/` and `tests/` carry at least five
of these hits. The largest single body is `crates/vf-tables` (128 kLOC, generated from the
disassembler's own descriptions of the instruction set), which is why the table above stops at the
hand-written code.

## 2. Groups, and where each goes

### G1 — `sm_80` machine code translation (B0: delete)

The whole Ampere path is dead weight for a device told 7.5 and refused 8.0.

- `crates/vf-sass/src/translate/ampere.rs` (1779 lines) and its export in
  `translate/mod.rs:7,35`.
- `crates/vf-adapt/src/lib.rs:1447,1621-1624,2465-2473`: the `ampere_word` decisions taken while
  adapting an `sm_80` image. Replaced by a refusal with the reason.
- `crates/vf-tables/src/ampere.rs` and its `lib.rs` entry.
- `reference/ampere.py`, `ampere_check.py`, `ampere_evidence.py`, `ampere_forms.py`,
  `ampere-evidence.txt`, `ampere-forms.txt`.
- `tests/kernels/k_ampere.*`, `tests/kernels/translate/k_ampere*.ptx`,
  `tests/kernels/k_ampere.135.sm80.ptx`.

Gate after the group: host gate green; `tests/sass/compare.sh` still runs for `sm_75`; the
`VF_CAPABILITY=8.0` test in `tests/proxy/driver_capability.py` changes from "translated" to
"refused".

### G2 — bf16 cuBLAS tensor-core variant (B0: delete)

- `crates/vf-fwdgen/bf16tc/` (7 files: `decls.h`, `abi.h`, `kernels.cu`, `kernels.S`,
  `kernels.fatbin`, `kernels.manifest`, `runtime.c`), `src/bf16.rs`, `src/bf16_variant.c`,
  `src/bf16_variant.S`.
- Its wiring: `crates/vf-fwdgen/src/main.rs:15,232-256,271,295-296`, `verify.rs:17-38`,
  `scripts/build-bf16-kernels.sh`, the `bf16` section of `scripts/package.sh`, and
  `tests/forward/bf16/`.

Gate: `vf-fwdgen --verify` no longer emits `OUT/bf16tc/`; `tests/forward/` still passes for the
variants that remain; forwarding of `libcublas.so.13` to CUDA 12.9.2 is unchanged (checked with
the existing forwarding tests).

### G3 — Volta instruction tables, rules and latencies (B3: replace, not delete first)

- `crates/vf-tables/src/classes.rs` (Volta segment), `rules.rs` (`sm_75`→`sm_70`),
  `distances.rs`, `special.rs`, `assembly.rs`, `fields.rs`.
- `reference/rules-sm75.tsv`, `reference/distances-sm70.tsv`, `reference/classes.py`,
  `reference/remap.py`, `reference/both.py`.
- `crates/vf-sass/src/rule.rs`, `effects.rs`, `distance.rs`.

**Ordering note.** [The plan](p100.md) has B0 delete these and B3 write the Pascal ones. That
order costs more than it saves: the Volta rule set is the only worked example of what a rule for
this instruction set must contain (operand classes, predicates, scoreboard barriers, register
lifetime), and it is the thing `reference/controls.py` is calibrated against. This fork keeps the
files in place during B0, ports them class by class in B3 with the `sm_60` data written beside the
`sm_70` data, and deletes the Volta columns when B3's gate is green. Until then the target of a
rule is chosen by one place per class, so the fork never runs Volta code on a P100 by accident.

### G4 — Volta memory and scheduling model (B3/B4: replace)

- `crates/vf-proxy/src/profile.rs:95` — `shared_mem_per_sm: 96 * 1024`; a P100 has 64 KB per SM.
- `crates/vf-sass/src/translate/schedule.rs`, `context.rs`, `finish.rs` — independent thread
  scheduling, `BSSY`/`BSYNC`/`BRA.DIV`/`BRA.CONV` convergence. Pascal is a lockstep warp: the
  rules cannot be copied, they are rewritten or refused.
- `crates/vf-proxy/src/images.rs`, `kernels.rs`, `fit.rs`, `lazy.rs` — register and shared-memory
  fitting for 64 KB and the P100 register file.

### G5 — capability and tensor-core switches (B1/B5: delete)

- `VF_CAPABILITY=8.0` and `VF_CAPABILITY_ALL` — `crates/vf-adapt/src/lib.rs:207-231`,
  `crates/vf-proxy/src/callers.rs:20,30`.
- `VF_TRITON_TC` — `python/volta_forever_triton.py`, `python/sitecustomize.py`, the `tc` tests
  under `tests/gpu/` and `tests/python/triton_tc.py`.
- The Triton `tl.dot` path: `python/volta_forever_triton*.py` compile for `sm_80`; on this fork
  they compile for `sm_60` with scalar products, or the opt-in does not exist.

### G6 — several cards, one code path each (B0: delete)

`0.1.7` chooses the code per card. One device means one path.

- `crates/vf-proxy/src/images.rs`, `kernels.rs` (per-card selection), `tests/proxy/mixed_gpus.py`,
  `tests/gpu/mixed-gpus.py`, the "A V100 beside a later GPU" section of `LIMITS.md`, and the
  matching paragraph of `README.md`.

### G7 — device admission (B1: add)

Nothing in the tree says `P100` or `Pascal` today (`grep -rn "P100\|Pascal" crates/` is empty):
`vf doctor` accepts a V100 by asking the driver for `(7, 0)`. B1 adds the single accepted
`(6, 0)` and the refusal of everything else, in `scripts/vf` and in the device queries of the
proxy.

## 3. Order of work in B0

1. G6 (per-card code): smallest, and it removes the shape that G1 has to keep alive.
2. G1 (`sm_80`): self-contained once G6 is gone.
3. G2 (bf16 variant): touches only `vf-fwdgen` and its scripts.
4. Prose: `README.md`, `AGENTS.md`, `INSTALL.md`, `LIMITS.md`, `CONTRIBUTING.md` and
   `docs/guides/` — every claim about the V100 replaced by the contract of `docs/p100.md`.
   `CHANGELOG.md` is history: it is not rewritten.

Each step ends with the host gate green (`scripts/build.sh`, `cargo fmt --all --check`,
`cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace`) and with
`scripts/p100-check.sh` reporting fewer violations than before. A step that cannot keep the gate
green is not merged.

## 4. What B0 does not do

It does not make a P100 run anything. After B0 the tree is a single-architecture framework whose
translator still speaks Volta: the target, the tables, the rules and the scheduling model change
in B2–B4. `scripts/p100-check.sh` prints that state as it stands, clause by clause.
