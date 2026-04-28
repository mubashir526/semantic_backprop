"""
parallel_workers.py
====================
Top-level worker functions for the GEP parallel execution framework.

Design rules (Windows `spawn` compatibility):
  - Every public symbol is module-level — no lambdas, no instance methods.
  - Training data (X_train, y_train) is accessed via shared memory — zero
    pickling per task, zero copying.
  - Read-only metadata (Library, arity_map, context_dims …) arrives via the
    pool initializer, which runs ONCE per worker process at startup.
  - Workers return lightweight tuples of primitive types; the main process
    owns all Chromosome objects and applies every write-back.
"""

from __future__ import annotations
import numpy as np
from multiprocessing.shared_memory import SharedMemory


# ======================================================================= #
#  Module-level worker state — populated by init_worker()
# ======================================================================= #

_W_LIB           = None
_W_CONTEXT_DIMS  = None
_W_TARGET_DIM    = None
_W_ARITY_MAP     = None
_W_TERMINALS     = None
_W_NON_TERMINALS = None
_W_HEAD_LENGTH   = None
_W_NUM_GENES     = None
_W_MAX_ARITY     = None
_W_VAR_NAMES     = None   # list[str] — column order matching X columns

_W_X_SHM = None           # SharedMemory handle (kept alive to prevent GC)
_W_Y_SHM = None
_W_X     = None           # np.ndarray view into shared memory
_W_Y     = None
_W_CONTEXT = None         # {var_name: column_view}


# ======================================================================= #
#  Pool initializer — runs once per worker process
# ======================================================================= #

def init_worker(
    x_shm_name, x_shape, x_dtype,
    y_shm_name, y_shape, y_dtype,
    var_names,
    lib, context_dims, target_dim,
    arity_map, terminals, non_terminals,
    head_length, num_genes, max_arity,
):
    """
    Attach to shared-memory blocks and store all read-only metadata as
    module-level globals.  Called once per worker process at pool startup.
    """
    global _W_LIB, _W_CONTEXT_DIMS, _W_TARGET_DIM, _W_ARITY_MAP
    global _W_TERMINALS, _W_NON_TERMINALS, _W_HEAD_LENGTH, _W_NUM_GENES
    global _W_MAX_ARITY, _W_VAR_NAMES
    global _W_X_SHM, _W_Y_SHM, _W_X, _W_Y, _W_CONTEXT

    _W_LIB           = lib
    _W_CONTEXT_DIMS  = context_dims
    _W_TARGET_DIM    = target_dim
    _W_ARITY_MAP     = arity_map
    _W_TERMINALS     = terminals
    _W_NON_TERMINALS = non_terminals
    _W_HEAD_LENGTH   = head_length
    _W_NUM_GENES     = num_genes
    _W_MAX_ARITY     = max_arity
    _W_VAR_NAMES     = var_names

    # Attach to shared memory — zero-copy read-only view
    _W_X_SHM = SharedMemory(name=x_shm_name)
    _W_Y_SHM = SharedMemory(name=y_shm_name)

    _W_X = np.ndarray(x_shape, dtype=np.dtype(x_dtype), buffer=_W_X_SHM.buf)
    _W_Y = np.ndarray(y_shape, dtype=np.dtype(y_dtype), buffer=_W_Y_SHM.buf)

    # Reconstruct context dict — each value is a view of a shared-memory column
    _W_CONTEXT = {name: _W_X[:, i] for i, name in enumerate(var_names)}


# ======================================================================= #
#  Internal: reconstruct a transient Chromosome from raw sequences
# ======================================================================= #

def _make_chromosome(gene_sequences):
    """Build a local Chromosome from raw gene sequences using global metadata."""
    from genotype import Chromosome, Gene
    genes = [
        Gene(_W_HEAD_LENGTH, _W_NON_TERMINALS, _W_TERMINALS, _W_MAX_ARITY, seq)
        for seq in gene_sequences
    ]
    return Chromosome(
        _W_HEAD_LENGTH, _W_NON_TERMINALS, _W_TERMINALS,
        _W_NUM_GENES, _W_MAX_ARITY, genes,
    )


# ======================================================================= #
#  SBP worker
# ======================================================================= #

def sbp_worker(args):
    """
    Semantic Backpropagation worker (Algorithm 1, Reissmann et al. 2025).

    Args (packed tuple)
    -------------------
    chrom_idx      : int            — position in the main-process population
    gene_sequences : list[list[str]]— raw per-gene symbol sequences

    Returns
    -------
    (chrom_idx, was_modified, updated_gene_sequences | None)

    updated_gene_sequences is None when no splice occurred, avoiding
    unnecessary pickling on the return path.
    """
    from backpropagation import fix_semantics

    chrom_idx, gene_sequences = args
    chrom = _make_chromosome(gene_sequences)

    was_modified = fix_semantics(
        chrom, _W_TARGET_DIM, _W_LIB,
        _W_CONTEXT_DIMS, _W_ARITY_MAP, _W_TERMINALS,
    )

    updated = [g.sequence[:] for g in chrom.genes] if was_modified else None
    return (chrom_idx, was_modified, updated)


# ======================================================================= #
#  Fitness worker
# ======================================================================= #

def fitness_worker(args):
    """
    Fitness evaluation worker including Conjugate Gradient constant
    optimisation (Table 2, Reissmann et al. 2025).

    Args (packed tuple)
    -------------------
    chrom_idx      : int
    gene_sequences : list[list[str]]

    Returns
    -------
    (chrom_idx, fitness_value, updated_gene_sequences)

    Gene sequences are always returned because the CG optimizer may
    have modified numeric constants even if the fitness value is poor.
    """
    from fitness import calculate_fitness

    chrom_idx, gene_sequences = args
    chrom = _make_chromosome(gene_sequences)

    fit = calculate_fitness(
        chrom, _W_X, _W_Y, _W_CONTEXT,
        _W_TARGET_DIM, _W_CONTEXT_DIMS, _W_ARITY_MAP, _W_TERMINALS,
    )

    # Extract sequences AFTER CG write-back has occurred inside calculate_fitness
    updated = [g.sequence[:] for g in chrom.genes]
    return (chrom_idx, fit, updated)
