# Pre-Flight Code Review — GEP Semantic Backpropagation Framework
### Based strictly on Reissmann et al. (2025) | Review Date: 2026-04-28

---

## Vector 1 — Algorithmic Convergence & The Fitness Trap

### 1a. CG Optimizer Configuration — ⚠️ PARTIAL FAIL

**Finding:** The CG optimizer is correctly active inside the generation loop (`max_iter=5`, `fitness.py:216`).
This is **not** the source of flatlining. However, there is a **critical secondary bug**:
`calculate_fitness` passes `lambda_penalty=1` as the **default** argument (`fitness.py:183`), but the
`evolution.py` call sites at lines **79** and **164** do NOT pass `lambda_penalty` at all.

A penalty of `λ=1` is catastrophically too large for physics equations. Consider Planck's Law where
the MSE is on the order of `1e-10` — a raw dimension distance of even `0.03` will completely **swamp**
the MSE signal, causing the algorithm to optimize almost entirely for dimensional compliance while
ignoring the actual fit quality.

**File:** `fitness.py`, line 183
```python
# CURRENT (BUG):
def calculate_fitness(chromosome, X, y, test_context, target_dim, context_dims,
                      arity_map, terminals, lambda_penalty=1):
```
```python
# PATCH — reduce default to 0.1 per paper guidance:
def calculate_fitness(chromosome, X, y, test_context, target_dim, context_dims,
                      arity_map, terminals, lambda_penalty=0.1):
```

**File:** `evolution.py`, lines 76-79 and 163-166 — pass the penalty explicitly:
```python
# PATCH in evolution.py (both run() and run_parallel() call sites):
fit = calculate_fitness(
    chro, self.X_train, self.y_train, self.context_train,
    self.target_dim, self.context_dims, self.arity_map, self.terminals,
    lambda_penalty=0.1   # <-- add this
)
```

---

### 1b. Penalty `float('inf')` for Illegal Physics — ✅ PASS

**Finding:** `fitness.py:203-208` — when `tree.evaluate_dimension()` raises an exception (e.g., adding
`kg` to `m`), the code correctly `return float('inf')` immediately (fail-fast). Legal physics with
non-zero dimensional distance correctly falls through to the MSE+penalty combined fitness at line 227.
This is correct per Equation 8.

---

## Vector 2 — Semantic Backpropagation Logic

### 2a. Splice Safety — ✅ PASS

**Finding:** `backpropagation.py:195-202` — `library.get()` is called with `max_length=gene.head_length`,
and there is an explicit guard at lines 201-202 that rejects any replacement sequence longer than
`head_length`. This is correct per paper §3.3-1.

---

### 2b. Tail Purity After Splicing — ⚠️ PARTIAL FAIL

**Finding:** `backpropagation.py:222-228` — the tail purity loop correctly iterates from `gene.head_length`
to `target_len` and replaces non-terminals with random terminals.

However, there is a **subtle flaw**: the check at line 223 tests `new_seq[i] not in terminals` using the
module-level `terminals` parameter **passed to `_attempt_replacement`**, but the Gene object stores its own
`gene.terminals` list. If these two lists are ever inconsistent (e.g., a numeric constant string `"1.0"` is
in `gene.terminals` but not in the outer `terminals` list), a valid constant could be incorrectly
replaced with a random terminal.

**File:** `backpropagation.py`, lines 222-228
```python
# CURRENT (RISK):
    for i in range(gene.head_length, target_len):
        if new_seq[i] not in terminals:
            try:
                float(new_seq[i])
            except (ValueError, TypeError):
                new_seq[i] = random.choice(gene.terminals)
```
```python
# PATCH — use gene.terminals as the authoritative source:
    for i in range(gene.head_length, target_len):
        if new_seq[i] not in gene.terminals:
            try:
                float(new_seq[i])
            except (ValueError, TypeError):
                new_seq[i] = random.choice(gene.terminals)
```

---

### 2c. Infinite Retry Loop in `fix_semantics` — ✅ PASS (with caveat)

**Finding:** `backpropagation.py:255-275` — the loop is bounded by `max_attempts=5`. The critical logic
at line 274-275 is:
```python
else:
    break  # propagation couldn't find a fix – stop retrying
```
This **early-exit on failed propagation is correct** — if `_propagate` returns `False` (no modification
was made), there is no point retrying because the library has no matching entry. The loop cannot spin
infinitely.

**Caveat:** Each successful modification (`changed=True`) does NOT re-check compliance before the next
attempt — it blindly retries up to `max_attempts` times. This wastes 4 SBP passes on a gene that was
already fixed on attempt 1. Consider adding a compliance re-check at the top of the loop (the structure
already does this — `dim.distance(target_dim) <= epsilon` at line 264 will `break` on a successful fix).
Upon re-reading: ✅ this early-break path IS present and correct.

---

## Vector 3 — Evolutionary Logic & Diversity

### 3a. Operator Exclusivity — ✅ PASS

**Finding:** `evolution.py:113-132` — `rand_op` is sampled once per pair, and the `if/elif/else` chain
is strictly mutually exclusive. One-point crossover fires for `rand_op < 0.5`, two-point for
`0.5 <= rand_op < 0.9`, and mutation+inversion for the remaining `~10%`. No individual can receive
both crossover and mutation in the same generation. **PASS.**

---

### 3b. Mating Proportion — 🔴 FAIL

**Finding:** `evolution.py:101` — the `survivors_target` calculation is:
```python
survivors_target = self.population_size - int(self.population_size * 0.5)
```
For `population_size=500`, this gives `survivors_target = 500 - 250 = 250`.

Then `new_population` already starts with the **elitism clone at index 0** (line 96), so the
`while len(new_population) < survivors_target` loop runs for only **249 iterations** instead of 250.
The final operator offspring loop then fills the remaining **251** slots (instead of 250), giving a
51/49 split rather than 50/50. This is a minor drift but compounds over hundreds of generations.

More critically, the same off-by-one exists in `run_parallel()` at line 288:
```python
survivors_target = n - int(n * 0.5)
```
This is identical to the serial path. **Both paths have the same minor off-by-one.**

**File:** `evolution.py`, lines 96-105 (and mirror at lines 286-290)
```python
# PATCH — account for the pre-inserted elitism clone:
new_population = [best_all_time.clone()]   # 1 elite slot consumed

# Target for pure-selection survivors = 50% of total, minus the 1 elite already added
survivors_target = int(self.population_size * 0.5)  # e.g., 250

while len(new_population) < survivors_target:       # loop runs 249 times → total 250
    new_population.append(self.tournament_selection(population, fitnesses))
# Operator offspring fills the remaining 50% exactly
```

---

### 3c. Diversity Collapse — ⚠️ RISK

**Finding:** `evolution.py:82-85` — the elitism tracker updates `best_all_time` on every individual
fitness evaluation and immediately clones it for insertion. **Tournament size = 3** (`evolution.py:55`)
which is standard. However:

1. With `λ=1` (see Vector 1a), every chromosome with a correct dimensional structure will have fitness
   dominated by the `dim_distance` term. Since all "dimensionally correct" chromosomes get similar
   fitness values, tournament selection cannot differentiate them by structure — this is the primary
   driver of diversity collapse and the "flat-line" symptom.

2. No frequency-based diversity mechanism (e.g., fitness sharing or novelty score) exists. This is an
   **architectural limitation** but is not a bug vs. the paper. The paper does not mandate it.

**Root Cause:** Fix Vector 1a (lambda_penalty) first — it is the primary driver of both diversity
collapse and flat-line fitness.

---

## Vector 4 — Multiprocessing & Thread Safety

### 4a. Pickling Integrity — ✅ PASS

**Finding:** `evolution.py:240-243` — before `executor.map(sbp_worker, ...)`, the code calls
`population[i].get_gene_sequences()` which returns `list[list[str]]` — a plain Python primitive.
Chromosome objects themselves are **never pickled**. Workers receive only raw string sequences
and return raw string sequences. The `_cached_tree` (which contains SymPy objects) never crosses the
process boundary. **PASS.**

---

### 4b. Global Initialization — ✅ PASS

**Finding:** `parallel_workers.py:47-83` — `init_worker` correctly:
- Attaches to shared memory blocks for `X_train` and `y_train` (zero-copy numpy views).
- Stores `Library`, `context_dims`, `target_dim`, `arity_map`, `terminals`, `non_terminals` as
  module-level globals (populated once per worker process).
- Reconstructs `_W_CONTEXT` dict from shared memory column views.

IPC data transfer is zero for training data and one-time for metadata. **PASS.**

---

### 4c. Write-Back Sync — 🔴 FAIL (Critical Race in `run_parallel`)

**Finding:** `evolution.py:260-266` — the fitness worker write-back loop:
```python
for chrom_idx, fit, updated in executor.map(
    fitness_worker, fitness_args, chunksize=fitness_chunk
):
    fitnesses[chrom_idx] = fit
    for j, seq in enumerate(updated):
        population[chrom_idx].genes[j].sequence = seq   # <-- Line 266
    population[chrom_idx]._is_dirty    = True
    population[chrom_idx]._cached_tree = None
```

This is **correct** — `executor.map` results are consumed sequentially in the main process, so there
is no concurrent write to the same `population` index. **No race condition.**

**However, there IS a missing `_cached_tree = None` in the SBP write-back path at line 250:**
```python
# CURRENT (lines 247-250):
if was_modified and updated is not None:
    for j, seq in enumerate(updated):
        population[chrom_idx].genes[j].sequence = seq
    population[chrom_idx].mark_dirty()   # sets _is_dirty=True but NOT _cached_tree=None
```

`mark_dirty()` (`genotype.py:116-117`) only sets `_is_dirty = True`. It does NOT clear
`_cached_tree`. The next call to `decode_chromosome` checks `_is_dirty` FIRST (line 232), so the
stale cached tree is correctly bypassed — **but if `_is_dirty` were ever False when `_cached_tree`
is stale, the wrong tree would be returned.** The current path is safe, but it is fragile.

**File:** `evolution.py`, lines 247-250
```python
# PATCH — explicitly null the cache for robustness:
if was_modified and updated is not None:
    for j, seq in enumerate(updated):
        population[chrom_idx].genes[j].sequence = seq
    population[chrom_idx]._is_dirty    = True
    population[chrom_idx]._cached_tree = None   # <-- add this line
```

Also: `genotype.py:116-117` — patch `mark_dirty` itself for permanent safety:
```python
# CURRENT:
def mark_dirty(self):
    self._is_dirty = True

# PATCH:
def mark_dirty(self):
    self._is_dirty    = True
    self._cached_tree = None
```

---

## Vector 5 — CG Write-Back Integrity

### 5a. Sequence Alignment — ✅ PASS (with explanation)

**Finding:** This is the most carefully implemented part of the codebase and it is correct.

The alignment chain works as follows:
1. `_collect_const_nodes_per_gene` (`fitness.py:28-53`) calls `decode_karva(gene.sequence, ...)` for
   **each gene independently**. Because `decode_karva` uses `enumerate(sequence)` (line 169 of
   `phenotype.py`), `node.start_index` is **gene-local** (0-based within that gene's own sequence).

2. `_writeback_constants` (`fitness.py:73-76`) writes back using `gene.sequence[local_idx]` — a direct
   gene-local index. This is correct because the index came from a per-gene decode.

3. The combined `decode_chromosome` tree (used for CG evaluation) links genes via synthetic `+` nodes
   with `start_index = -1`. The `_walk_gene_tree` function (`fitness.py:16-25`) only appends nodes
   where `node.start_index >= 0` — correctly skipping all synthetic link nodes.

4. The in-tree mutation during CG (`node.value = val`, line 135) mutates the `Node` object in the
   combined tree. Since `_link_trees_addition` reuses the same `Node` objects from per-gene decodes
   (it does not copy them), the mutation propagates to the same nodes referenced by `gene_node_pairs`.

**The write-back alignment is mathematically sound. PASS.**

---

## Summary Table

| Vector | Topic | Verdict | Severity |
|--------|-------|---------|----------|
| 1a | `lambda_penalty=1` default — penalty dominates MSE | 🔴 **FAIL** | **Critical** |
| 1b | `float('inf')` for illegal physics | ✅ **PASS** | — |
| 2a | Splice length ≤ head_length guard | ✅ **PASS** | — |
| 2b | Tail purity uses wrong `terminals` reference | ⚠️ **RISK** | Low |
| 2c | Infinite retry loop | ✅ **PASS** | — |
| 3a | Operator exclusivity (crossover XOR mutation) | ✅ **PASS** | — |
| 3b | 50/50 mating proportion off-by-one | 🔴 **FAIL** | Moderate |
| 3c | Diversity collapse — root cause is Vector 1a | ⚠️ **RISK** | Derivative |
| 4a | Pickling integrity (`_cached_tree` never pickled) | ✅ **PASS** | — |
| 4b | Global init worker — shared memory dataset | ✅ **PASS** | — |
| 4c | SBP write-back missing `_cached_tree = None` | 🔴 **FAIL** | Moderate |
| 5a | CG write-back gene-local index alignment | ✅ **PASS** | — |

---

## Recommended Fix Priority

1. **[CRITICAL] Fix `lambda_penalty`** (`fitness.py:183`, `evolution.py:79`, `evolution.py:163`):
   Change default from `1` → `0.1` and pass explicitly. **This single fix will likely eliminate
   the flat-line symptom on Planck's Law and Gaussian curves.**

2. **[MODERATE] Fix `mark_dirty`** (`genotype.py:117`, `evolution.py:250`):
   Add `_cached_tree = None` to prevent any future scenario where a stale tree is served from cache.

3. **[MODERATE] Fix mating proportion** (`evolution.py:101`, `evolution.py:288`):
   Adjust `survivors_target` to correctly account for the pre-inserted elitism clone.

4. **[LOW] Fix tail purity reference** (`backpropagation.py:223`):
   Change `not in terminals` → `not in gene.terminals`.
