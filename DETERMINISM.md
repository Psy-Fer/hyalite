# The determinism contract

Determinism *is* the product. `hyalite` uses runtime CPU dispatch, so different machines run
different kernels — and the crate's central promise is that this never changes results, only
speed. This document is the single specification every backend must implement against. It is the
authority the code points to; if code and this document disagree, that is a bug in one of them.

Status: the scalar oracle and the SIMD backends (SSE4.1/AVX2 on x86-64, NEON on aarch64) are all
implemented, at `i8`/`i16`/`i32` score width, so the cross-backend guarantee is actively exercised —
the differential proptests assert full-struct equality of every backend against the scalar oracle.

## The promise

> For identical inputs, every backend returns bit-identical results: the same score, the same
> database index, the same query end position, and the same target end position. The selected
> backend affects performance only, never results.

## Scope and preconditions

"Identical inputs" means all of: the encoded query and target sequences (pre-encoded alphabet
indices, not ASCII), `alphabet_len`, the substitution matrix, `gap_open`, `gap_ext`, the
[`Mode`], and the [`SearchType`]. The caller owns encoding; in particular **`N` is not
special-cased** by the library — the substitution matrix defines every symbol's scores, including
`N`, and two runs are only "identical inputs" if they use the same matrix.

The guarantee covers the observable fields of every search type: `Score` and `ScoreEnd` (`score`,
`db_index`, `query_end`, `target_end`), and `Alignment` (additionally the start positions and the
operation list). It presumes the score-width proof succeeded; if scores could exceed the usable
range of even `i32` (§2) the builder fails loudly with `ScoreRangeTooWide` — a build error, never a
silent divergence.

**Start positions.** `SearchType::Alignment` (via [`align`]/`scan_aligned`) and `align_pair_span`
report where the alignment begins. Each is computed by a single deterministic path (the scalar
traceback and the scalar forward start-tracking respectively), so each is bit-identical across runs.
The guaranteed invariant on the reported span is *self-consistency* — a global alignment of the
aligned substrings recovers the score — which holds even when several optimal alignments tie; the
two entry points are verified to agree on the exact start wherever that is a theorem (every short
pair, checked exhaustively).

## 1. One arithmetic model, defined once

Every backend computes scores as **signed integers of a single width `W`**, where
`W ∈ {i8, i16, i32}` is chosen once per `Database`/`align_pair` by the width proof (§2). The
invariant every realization upholds is the same:

- **A reserved `−∞` sentinel that stays below every reachable cell.** Unreachable cells (e.g. a gap
  that cannot have opened yet at a border) hold the sentinel. The width proof (§2) confines every
  real cell strictly above it, so **the sentinel never wins a `max`** — the *result* depends only on
  real cell values, and those are exactly the values the proof guarantees no backend mis-computes.

There are two arithmetic realizations of that invariant, and the width proof reserves the right
usable range for each:

- **`i8` / `i16` — saturating.** Adds/subtracts saturate at `W::MIN` / `W::MAX`. The sentinel is
  `W::MIN`; real scores are confined to `[W::MIN + 1, W::MAX]`. A value driven past the range
  saturates toward `W::MIN` and so still loses every `max` — saturation *is* the mechanism that
  keeps out-of-range intermediates harmless.
- **`i32` — plain (non-saturating).** There is no saturating 32-bit SIMD add/subtract, so the `i32`
  kernels use wrapping arithmetic. Two consequences the proof and kernels must (and do) honour:
  - The sentinel is **`i32::MIN / 4`**, not `i32::MIN` — chosen low enough to sit below every real
    cell yet high enough that subtracting a gap penalty from it does not wrap. The usable magnitude
    is therefore `|i32::MIN / 4| − 1`, **not** `i32::MAX`; the width proof rejects any input whose
    scores could reach the sentinel (`ScoreRangeTooWide`), because a real cell colliding with the
    sentinel would let it wrongly win a `max`.
  - Without saturation, an intermediate that leaves the range *wraps* instead of pinning. The proof
    reserves one step of headroom so a single `cell ± penalty` / `diag = cell + sub` cannot wrap;
    and any kernel that subtracts a sentinel **repeatedly without re-anchoring** (the striped
    lazy-F) explicitly floors the running value at the sentinel each step, restoring the pinning that
    saturation would otherwise provide.

The **scalar reference kernel** is the `i32` realization (`NEG = i32::MIN / 4`, wrapping arithmetic,
per-cell re-anchored so it never drifts). A narrow saturating backend, a wide `i32` backend, and the
scalar oracle therefore compute the *same maxima over the same real values*, which is what makes
them bit-identical.

The gap-penalty convention is fixed: a gap of length `n` costs `gap_open + (n - 1) * gap_ext`
(Opal's convention). `gap_open >= gap_ext >= 0` is enforced at construction (Opal issue #28), so
the kernel may assume it.

**Asymmetric gaps** (`Scoring::new_asymmetric`) do not change any of this. A scheme may carry a
distinct pair per direction — deletions (the horizontal `E` state) charge the *deletion* pair,
insertions (the vertical `F` state) the *insertion* pair — but the recurrence, the `−∞` sentinel,
the `0`-clamp, and the tie-break are identical; a symmetric scheme is exactly the `del == ins` case.
`open >= ext >= 0` is enforced **per direction**, never across directions. Every backend (scalar
oracle, inter-sequence SIMD, striped pairwise, and the traceback) applies the same per-direction
model, so results stay bit-identical. The width proof (§2) bounds the negative reach against the
per-direction **maxima** (`max(open_del, open_ins)`, `max(ext_del, ext_ins)`); since that bound is
monotonic in the gap magnitudes it stays a safe over-estimate for both directions at once.

## 2. The score-width proof bounds *every cell*, not just the final score

`required_width` picks the narrowest `W` whose range provably holds all scores. The subtle,
load-bearing point for cross-backend determinism: the proof must bound **every intermediate
`H`/`E`/`F` cell**, not only the reported final score. A mid-path `E` gap-accumulator that
saturated at a narrow width while the scalar oracle kept the true value would diverge.

It does bound them, and here is why: each cell `H[i][j]`, `E[i][j]`, `F[i][j]` is itself the score
of an optimal *partial* alignment (ending, for `E`/`F`, in a gap), so it is subject to the same
`magnitude_bound` used for the final score:

- **Positive reach** (all modes): at most `min(m, n)` aligned pairs, each `≤ max(0, max_entry)`;
  gaps only subtract. So every cell `≤ min(m, n) · max(0, max_entry)`.
- **Negative reach is mode-specific.** A *free* end gap lets any path restart at a `0` border,
  which caps how negative a cell can get — so the bound must not assume a full-span charged gap for
  modes that don't have one:
  - `SW` (local, cells clamped at 0): mismatches vanish; a gap opening from a `≥ 0` cell reaches
    `-gap_open`. → `gap_open`.
  - `OV` (both ends free): every cell is reachable by a pure diagonal from a `0` border in `≤
    min(m, n)` steps, so `|H| ≤ min(m, n) · |min_entry|`; `E`/`F` add one `gap_open`.
    → `min(m, n) · max(0, −min_entry) + gap_open`.
  - `NW` / `HW` / `SHW` (a penalised border): each cell is the *best* alignment of a prefix pair, so
    it is at least the diagonal-then-single-gap path and never more negative than `min(i, j) ·
    |min_entry| + gap_penalty(|i − j|)`. Maximised over the box (linear in `min(i, j)`) at an
    endpoint → `max( gap_penalty(max(m, n)), min(m, n) · |min_entry| + gap_penalty(|m − n|) ) +
    gap_open` (the trailing `gap_open` covers an `E`/`F` cell sitting one open below its `H`). `SHW`
    is the transpose of `HW`; a free border only raises cells, so both share the `NW` bound. This is
    much tighter than a full-mismatch-run-plus-full-span-gap over-count, so short global/semi-global
    problems prove a narrower width — never a wider one, so it cannot affect results.

Getting these bounds *tight* matters: too loose and a workload over-provisions to a wider integer
and loses SIMD (e.g. the CR4 overlap scan would fall back to scalar under a global-style bound);
too tight and a real cell saturates and diverges. The `intermediate_cells_fit_the_proven_width`
test enforces the second direction — **any future change to a bound must keep it green.**

Therefore no *real* cell reaches `W::MIN`; only sentinels sit at or below it. This is verified by
two tests: `width_proof_contains_actual_score` (the final score fits `W`) and
`intermediate_cells_fit_the_proven_width` (**every** real `H`/`E`/`F` cell fits `W`). The bound is
deliberately conservative — it may pick a wider `W` than strictly necessary. Over-provisioning
costs a little performance and never costs correctness, but **any future tightening of the bound
must keep the intermediate-cell test green**, or a narrow backend will silently diverge.

## 3. Tie-breaks are lane-order-independent — and this is a requirement, not just behavior

Ties are common on real data (near-identical adapter variants, homopolymers), and *which*
candidate wins is an observable the caller acts on. Both tie-breaks below are resolved by explicit
scalar comparison so they do not depend on lane order. **A SIMD backend must reproduce these exact
comparisons; a natural "first/last lane wins" reduction is a determinism bug.**

- **End position, within one alignment.** Among cells achieving the best score, report the one with
  the **smallest target end, then the smallest query end**. (For `Score` search the ends are
  `None`, so this does not apply; the score is tie-break-independent anyway.)
- **Database index, across sequences.** Among sequences achieving the best score, report the
  **smallest `db_index`**. The reduction must first materialize a per-sequence best score, then
  take a **scalar argmax** over the index — never a horizontal lane-wise max, which a 16-lane and a
  32-lane backend would resolve differently on the same input.

## 4. Per-sequence score width — static, not bucketed

The width proof runs **per sequence**: each target's width is proven from *its own* length (plus the
declared max query length, mode, and scoring), and the database is partitioned into groups by that
width — short sequences run at `i8` (more lanes) while a few long ones run at `i16`/`i32`, instead of
forcing the whole database to the single widest width. `Database::score_width()` reports the widest
group.

This is safe precisely because the decision is **static**: which sequence runs at which width is a
function of the sequence's *length* alone, never of the lane count or of any runtime saturation
detection. It is therefore lane-count-independent — a 16-lane and a 32-lane backend partition the
database identically. And any width the proof accepts is *sufficient* (no real cell saturates; §2,
§6), so a sequence computed at its own narrow width yields the byte-identical score, index, and ends
it would at any wider width. A grouped scan is bit-identical to both the uniform-width and scalar
paths.

This is deliberately **not** Opal's `OVERFLOW_BUCKETS`: bucketed *runtime* escalation makes which
sequence is recomputed at which precision a function of the lane batching, so it makes performance
ISA-dependent and turns a detection bug into an ISA-dependent wrong answer. `hyalite` partitions
statically by the length-based proof, so the width map is fixed before any query is seen. When all
sequences prove the same width (e.g. a fixed-length adapter set), there is a single group and the
behaviour is exactly the old uniform-width path.

## 5. "Bit-identical across backends" is relative to the scalar oracle — not to Opal

The guarantee is that **every `hyalite` backend agrees with the `hyalite` scalar oracle**. It is
*not* a claim that `hyalite` matches Opal or STAR byte-for-byte. The `HW`/`OV` end-gap semantics
are standard textbook definitions chosen for a well-defined oracle; exact Opal/STAR parity is a
separate concern verified against reference vectors during the rustar integration (M5). Do not read
the determinism promise as a correctness proof against external tools.

## 6. Entry points may resolve different widths — results are still identical

`align_pair` (single pair) proves a width from the exact input lengths; `Database::scan`
(inter-sequence) proves one from the declared maximum lengths. The same pair can therefore be
computed at different widths through different entry points. This does not violate the contract:
any width the proof accepts is *sufficient* (no real cell saturates), so all of them yield the same
score and ends.

The **kernel [`Layout`]** (`Gathered` vs `Precomputed`) is the same kind of choice: `Precomputed`
bakes `score(q, target)` into a table while `Gathered` shuffles a per-letter profile, but both
produce the identical substitution value per cell, so the layout — auto-selected by database size
or forced via the builder — changes only speed. **Width, backend, and layout are performance
details, never result details.**

## How this is enforced

- **Differential vs an independent oracle:** proptest compares the kernel against an exhaustive
  brute-force scorer over all short inputs (`tests/properties.rs`, `tests/alignment.rs`).
- **Cross-backend agreement:** the differential proptests force each backend (`Scalar`, `Sse41`,
  `Avx2`, `Neon`) via `.backend(...)` and assert full-struct equality against the scalar oracle, at
  each score width (`scan_identical_across_simd_backends*`, the `i16`/`i32`, escalation, and
  large-alphabet variants in `tests/properties.rs`).
- **Width proof, final and intermediate:** `width_proof_contains_actual_score` and
  `intermediate_cells_fit_the_proven_width`.
- **Tie-breaks and the cross-sequence reduction:** covered by the differential `scan`-vs-reference
  tests and dedicated tie-break cases.
- **Backend override for CI:** `HYALITE_BACKEND` and the builder `.backend()` let CI force each
  backend in turn; the CI matrix runs the suite on x86-64 (`sse4.1`/`avx2`) and aarch64 (`neon`).
- **Real-data composition:** phiX/lambda/CR4 tests (`tests/real_data.rs`) exercise the invariants on
  homopolymers and real adapter overlaps, not just random bytes.
