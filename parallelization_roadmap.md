# GEP Framework — Optimization & Parallelization Roadmap

## Executive Summary

Two serial `for` loops dominate every generation's wall-clock time, each scaling as O(N):

| Loop | Location | Estimated share |
|---|---|---|
| Semantic Backpropagation (SBP) | `evolution.py:66-68` | ~25–35% |
| Fitness Evaluation + CG | `evolution.py:72-77` | ~60–70% |
| Offspring construction + selection | `evolution.py:91-129` | ~5% |

The offspring/selection loop is inherently sequential (tournament sampling has data dependencies on the full `fitnesses` list). The SBP and fitness loops are **embarrassingly parallel** — each chromosome is independent of every other chromosome inside those loops. This is where the ≥5× speedup lives.

---

## 1. Bottleneck Decomposition

### 1.1 Fitness Evaluation Pass (`calculate_fitness`)

Per individual, the work is:
1. `decode_chromosome` → Karva decode of 3 genes → tree construction
2. `_collect_const_nodes_per_gene` → 3× `decode_karva` + tree walk
3. `scipy.minimize(method='CG', maxiter=50)` → up to 50 × N_data forward passes
4. `tree.evaluate_dimension` → dimensional algebra walk
5. `_writeback_constants` → gene sequence mutation

Steps 2–3 alone can be **50–500 ms per individual** on a dataset of 7,500 training points. At N=1000 chromosomes, this is 50–500 s per generation serially. With 8 cores this becomes 6–62 s/generation — a 8× theoretical maximum.

### 1.2 Semantic Backpropagation Pass (`fix_semantics`)

Per individual:
1. For each of 3 genes: `decode_karva` + `evaluate_dimension`
2. Up to `max_attempts=5` retry loops, each calling `_propagate`
3. `_propagate` recurses into the tree, calling `evaluate_dimension` at every node
4. `library.get(target_dim)` — a pure read on a shared, immutable dict

`library.get` is **read-only**. The only mutation is `gene.sequence = new_seq` (local to the chromosome). This makes SBP **trivially parallelizable** with zero write conflicts between workers.

---

## 2. Data Dependency Map

This section identifies every object that must cross a process boundary.

### 2.1 Objects sent TO each worker (input)

| Object | Type | Size per individual | Picklable? | Notes |
|---|---|---|---|---|
| `Chromosome` | Custom class | ~51 strings × 3 genes | ✅ Yes | Contains `genes: list[Gene]`; each `Gene` holds a `list[str]` sequence. Pure Python, trivially picklable. |
| `library` | `Library` instance | ~100k entries (shared) | ✅ Yes, but **DO NOT** pickle per-worker | Must be shared via `initializer` pattern |
| `context_dims` | `dict[str, Dimension]` | Tiny (n_vars × 7 floats) | ✅ Yes | Send once at pool init |
| `target_dim` | `Dimension` | 7 floats | ✅ Yes | Send once at pool init |
| `arity_map` | `dict[str, int]` | Tiny | ✅ Yes | Send once at pool init |
| `terminals` | `list[str]` | Tiny | ✅ Yes | Send once at pool init |

### 2.2 The Training Dataset — the critical shared object

| Object | Type | Size (10k rows, 5 vars) | Strategy |
|---|---|---|---|
| `X_train` | `np.ndarray` (float64) | ~400 KB | **`multiprocessing.shared_memory`** |
| `y_train` | `np.ndarray` (float64) | ~60 KB | **`multiprocessing.shared_memory`** |
| `context_train` | `dict[str, ndarray]` | Same data, different view | Reconstruct in worker from shared memory |

> [!IMPORTANT]
> **Never pickle numpy arrays into worker arguments.** At N=1000 workers, pickling 400 KB of X_train 1000 times = 400 MB of IPC traffic per generation. This will make parallelism **slower** than serial. Use `multiprocessing.shared_memory` (Python 3.8+) for a single copy accessible read-only by all workers.

### 2.3 The `Library` object — the second critical shared object

The `Library.mapped_subtrees` dict is **read-only after construction**. It must not be pickled per-worker.

**Strategy:** Pass it via a **pool initializer** function. The initializer runs once in each worker process at startup, storing the library in a module-level global. Workers then access it as `_WORKER_LIBRARY` without any IPC cost per task.

### 2.4 Objects returned FROM each worker (output)

This is the synchronization contract:

| Operation | What to return | How to merge |
|---|---|---|
| **Fitness eval** | `(chromosome_index, fitness_value, updated_gene_sequences)` | Main process updates `fitnesses[i]` and `population[i].genes[j].sequence` |
| **SBP pass** | `(chromosome_index, was_modified, updated_gene_sequences)` | Main process applies updated sequences back to population |

> [!WARNING]
> **Never return the full `Chromosome` object.** Return only the raw gene sequences (`list[list[str]]`) and the fitness scalar. This minimizes pickle size on the return path and avoids any risk of cache invalidation state being inconsistent.

---

## 3. Parallel Strategy Recommendation

### 3.1 Tool: `concurrent.futures.ProcessPoolExecutor`

**Recommended over `multiprocessing.Pool`** for these reasons:

| Feature | `Pool` | `ProcessPoolExecutor` |
|---|---|---|
| `initializer` support | ✅ | ✅ |
| `map` with chunking | ✅ | ✅ via `chunksize` |
| Exception propagation | ❌ Silent failures common | ✅ Raises in main process |
| `submit` + `as_completed` | ❌ Complex | ✅ Native |
| Python 3.8+ | ✅ | ✅ |
| `concurrent.futures.wait` | ❌ | ✅ Cleaner |

Use `executor.map(worker_fn, args_list, chunksize=chunk)` where `chunk = N // n_workers`. This avoids per-task IPC overhead and batches work efficiently.

### 3.2 Number of Workers

```
n_workers = min(os.cpu_count(), population_size // 4)
```

Do not use all cores for N=500: if N=500 and cores=32, each worker gets ~15 tasks — overhead dominates. Optimal is typically `n_workers = 4–16` for N=500–1000.

### 3.3 Chunking Strategy

Chunk size of 1 means maximum parallelism but maximum IPC overhead. The optimal chunk depends on per-task time:
- CG fitness eval: ~100ms/task → chunk = 1 is fine (long tasks)
- SBP pass: ~5–20ms/task → chunk = 4–8 is better

---

## 4. Shared Memory Design for the Dataset

### 4.1 Construction (main process, before pool creation)

```
Step 1: Allocate SharedMemory blocks for X_train and y_train
Step 2: Copy numpy arrays into shared memory buffers
Step 3: Store (shm_name, shape, dtype) metadata as picklable descriptors
Step 4: Pass descriptors to pool initializer
```

### 4.2 Worker Initializer (runs once per process at startup)

```
Step 1: Receive (shm_name, shape, dtype) descriptors
Step 2: Attach to SharedMemory by name (zero-copy, read-only view)
Step 3: Reconstruct numpy arrays as np.ndarray(buffer=shm.buf, ...)
Step 4: Reconstruct context_train dict from the shared X_train view
Step 5: Store library, context_dims, target_dim, arity_map, terminals as globals
```

### 4.3 Cleanup (after pool shutdown)

```
Step 1: Call shm.close() and shm.unlink() in the main process
```

> [!NOTE]
> On Windows (the user's OS), `fork` is not available — `spawn` is the default start method. This means the initializer pattern is **mandatory** for sharing the library; fork-based global inheritance does not work. All worker state must be passed explicitly through the initializer.

---

## 5. Synchronization Design: "Preserve Learning" Requirement

This is the most architecturally critical requirement. When a worker:
- **Optimizes a constant (CG):** it mutates `node.value` in-place during optimization, then writes back to `gene.sequence[local_idx]`
- **Splices a gene (SBP):** it sets `gene.sequence = new_seq`

Both mutations happen on a **local copy** of the chromosome inside the worker process. They must be shipped back to the main process and applied.

### 5.1 Return Contract

Every worker function returns a lightweight tuple:

```
FitnessResult = (
    chrom_idx,          # int: position in population list
    fitness_value,      # float
    gene_sequences,     # list[list[str]]: one list per gene, post-CG
)

SBPResult = (
    chrom_idx,          # int
    was_modified,       # bool
    gene_sequences,     # list[list[str]] if modified, else None
)
```

### 5.2 Main Process Merge Loop

After collecting all results from `executor.map`:

**For fitness results:**
```
for chrom_idx, fitness, gene_seqs in results:
    fitnesses[chrom_idx] = fitness
    if gene_seqs is not None:
        for j, seq in enumerate(gene_seqs):
            population[chrom_idx].genes[j].sequence = seq
        population[chrom_idx]._is_dirty = True
        population[chrom_idx]._cached_tree = None
    if fitness < best_fitness:
        best_fitness = fitness
        best_all_time = population[chrom_idx].clone()
```

**For SBP results:**
```
for chrom_idx, was_modified, gene_seqs in results:
    if was_modified and gene_seqs is not None:
        for j, seq in enumerate(gene_seqs):
            population[chrom_idx].genes[j].sequence = seq
        population[chrom_idx].mark_dirty()
```

> [!IMPORTANT]
> The merge loops run in the **main process only** — completely serial, but they are O(N) over tiny string lists, taking microseconds. No locks required because the main process owns the population exclusively during merge; all workers have finished by this point.

---

## 6. Implementation Roadmap

### Step 1 — Create `parallel_workers.py` (new file)

This module contains all top-level functions that will be dispatched to worker processes. Top-level functions are required because `multiprocessing` on Windows uses `spawn` and cannot pickle lambda functions or instance methods.

**Functions to implement:**
- `init_worker(shm_X_meta, shm_y_meta, lib, context_dims, target_dim, arity_map, terminals)` — pool initializer
- `sbp_worker(args: tuple[int, list[list[str]], int, int, float])` → `SBPResult` — runs `fix_semantics` on a local chromosome copy
- `fitness_worker(args: tuple[int, list[list[str]]])` → `FitnessResult` — runs `calculate_fitness` on a local chromosome copy

Each worker receives **only** the chromosome index + raw gene sequences. It reconstructs a local `Chromosome` object from the sequences, performs its operation, and returns the results tuple.

### Step 2 — Refactor `evolution.py` → add `_run_parallel()`

Add a `_run_parallel(library, n_workers)` method to `GEPEngine` alongside the existing serial `run()`.

**Sub-steps:**
1. Before the generation loop: allocate `SharedMemory`, copy `X_train`/`y_train`, construct the pool with `initializer=init_worker`.
2. Replace the serial SBP loop (`for chro in population: fix_semantics(...)`) with `executor.map(sbp_worker, sbp_args, chunksize=chunk)` then merge.
3. Replace the serial fitness loop (`for chro in population: calculate_fitness(...)`) with `executor.map(fitness_worker, fitness_args, chunksize=1)` then merge.
4. Keep the offspring construction loop **serial** — it has intra-loop data dependencies (tournament sampling reads `fitnesses`).
5. After the generation loop: `shm.close(); shm.unlink()`.

### Step 3 — Modify `fitness.py` → extract a stateless worker-compatible function

Currently `calculate_fitness` receives a `Chromosome` object. For the parallel path, create a wrapper:

**`calculate_fitness_from_sequences(gene_sequences, y, context, ...)`**

This function reconstructs a temporary `Chromosome` from raw gene sequences, calls the existing `calculate_fitness`, and returns `(fitness, updated_gene_sequences)`. The existing `calculate_fitness` is preserved **unchanged** for the serial path and for testing.

### Step 4 — Modify `backpropagation.py` → extract a stateless worker-compatible function

Similarly, create:

**`fix_semantics_from_sequences(gene_sequences, target_dim, library, ...)`**

Reconstructs a temporary `Chromosome`, calls `fix_semantics`, and returns `(was_modified, updated_gene_sequences)`.

### Step 5 — Modify `main.py` → expose `n_workers` parameter

Add `n_workers = os.cpu_count() - 1` (leave one core for the OS and main process) and call `engine._run_parallel(lib, n_workers=n_workers)` instead of `engine.run(lib)`.

### Step 6 — Benchmark and tune

Profile with `n_workers ∈ {1, 2, 4, 8}` and measure:
- Wall time per generation
- IPC overhead (time spent in merge loops vs. compute)
- CG convergence quality (fitness distribution should be identical to serial baseline)

---

## 7. Expected Speedup Analysis

| Component | Serial time (est.) | Parallel time (8 cores) | Speedup |
|---|---|---|---|
| SBP pass (N=1000) | ~15 s | ~2 s | 7.5× |
| Fitness + CG (N=1000) | ~200 s | ~27 s | 7.4× |
| Offspring construction | ~0.5 s | ~0.5 s (serial) | 1× |
| IPC + merge overhead | 0 | ~1 s | — |
| **Total per generation** | **~215 s** | **~30 s** | **~7×** |

> [!NOTE]
> Actual speedup depends on CG convergence depth per individual and dataset size. On equations with 2–3 terminals and simple structures (fast CG convergence), per-task time drops and IPC overhead becomes relatively more significant, reducing effective speedup to 4–5×. On complex equations with many constants (slow CG), the speedup approaches the theoretical maximum of N_cores.

---

## 8. What Must NOT Change

| Item | Reason |
|---|---|
| `decode_karva` logic | Karva invariants (tail purity, head/tail split) are the foundation of GEP structural validity |
| `_link_trees_addition` | 3-gene linking is the multi-gene chromosome contract |
| `fix_semantics` internal retry loop | Algorithm 1's "several attempts" logic is a paper requirement |
| `_attempt_replacement` splice normalization | Tail purity enforcement prevents corrupt chromosomes |
| `calculate_fitness` serial version | Must remain as the fallback/test baseline |
| Population selection logic | Tournament selection has intra-loop dependencies; parallelizing it yields negligible gain |
