import numpy as np
from scipy.optimize import minimize
from phenotype import decode_chromosome


# ======================================================================= #
#  Helper: collect all numeric-constant nodes, tagged with owning gene
# ======================================================================= #

def _walk_gene_tree(node, gene, pairs):
    """
    Recursive pre-order walk of a single gene's expression sub-tree.
    Appends (gene, node) to `pairs` for every numeric-constant terminal.
    Defined at module level to avoid Python closure-over-loop-variable bugs.
    """
    if node is None:
        return
    if node.is_terminal and node.start_index >= 0:
        try:
            float(node.value)   # numeric constant?
            pairs.append((gene, node))
        except (ValueError, TypeError):
            pass
    _walk_gene_tree(node.left,  gene, pairs)
    _walk_gene_tree(node.right, gene, pairs)


def _collect_const_nodes_per_gene(chromosome, arity_map, terminals):
    """
    Decode each gene independently and walk its sub-tree, collecting every
    numeric-constant terminal Node together with a reference to the Gene
    object that owns it.

    Returns
    -------
    list[tuple[Gene, Node]]  —  (gene_ref, node) pairs in stable order.

    Using per-gene decode means node.start_index is always gene-local
    (0-based within gene.sequence), so write-back is a direct index.
    """
    from phenotype import decode_karva

    pairs = []
    if not hasattr(chromosome, 'genes'):
        return pairs  # legacy single-gene path: skip

    for gene in chromosome.genes:
        tree = decode_karva(gene.sequence, arity_map, terminals)
        if tree is None or tree.root is None:
            continue
        _walk_gene_tree(tree.root, gene, pairs)

    return pairs


# ======================================================================= #
#  Helper: write optimized constants back into chromosome gene sequences
# ======================================================================= #

def _writeback_constants(gene_node_pairs, optimized_values):
    """
    Write fitted float values back into each gene's linear sequence.

    Parameters
    ----------
    gene_node_pairs : list[(Gene, Node)]  — from _collect_const_nodes_per_gene
    optimized_values : np.ndarray         — same length, CG result

    Since node.start_index is gene-local (decode_karva receives one gene's
    sequence at a time, so enumerate starts at 0 per gene), the write-back
    is a direct gene.sequence[start_index] = value assignment.
    """
    for (gene, node), val in zip(gene_node_pairs, optimized_values):
        local_idx = node.start_index
        if 0 <= local_idx < gene.length:
            gene.sequence[local_idx] = f"{val:.8g}"


# ======================================================================= #
#  Conjugate Gradient constant optimizer
# ======================================================================= #

def _optimize_constants_cg(tree, context, y, chromosome, arity_map, terminals,
                            max_iter=50):
    """
    Tune all numeric-constant terminals with scipy's Conjugate Gradient
    method to minimise MSE against the training targets `y`.

    Approach
    --------
    * Collect (gene, node) pairs from per-gene decodes — gives gene-local
      indices that can be written back directly after optimisation.
    * During optimisation, mutate node.value in the *combined* tree
      in-place (the combined tree shares the same Node objects that were
      collected from the per-gene decodes, because _link_trees_addition
      reuses existing root nodes without copying).
    * On completion write the fitted floats back into gene.sequence.

    Parameters
    ----------
    tree        : phenotype.Tree  — combined decoded tree (for evaluation)
    context     : dict[str, np.ndarray]
    y           : np.ndarray — training targets
    chromosome  : Chromosome
    arity_map   : dict
    terminals   : list
    max_iter    : int — CG iteration cap (kept small for throughput)

    Returns
    -------
    float  — best MSE found
    """
    gene_node_pairs = _collect_const_nodes_per_gene(chromosome, arity_map, terminals)

    if not gene_node_pairs:
        # No tunable constants — evaluate as-is and return
        try:
            y_pred = tree.evaluate_numeric(context)
            if np.isscalar(y_pred):
                y_pred = np.full_like(y, float(y_pred), dtype=float)
            mse = float(np.mean((y - y_pred) ** 2))
            return mse if np.isfinite(mse) else float('inf')
        except Exception:
            return float('inf')

    # Extract just the nodes for in-tree mutation during optimisation
    const_nodes = [node for (_, node) in gene_node_pairs]

    # ---- Initial parameter vector ---------------------------------------
    x0 = np.array([float(n.value) for n in const_nodes], dtype=float)

    # ---- Objective: mutate node.value in-place, evaluate, restore ------
    def objective(params):
        for node, val in zip(const_nodes, params):
            node.value = val  # float accepted by evaluate_numeric
        try:
            y_pred = tree.evaluate_numeric(context)
            if np.isscalar(y_pred):
                y_pred = np.full_like(y, float(y_pred), dtype=float)
            mse = float(np.mean((y - y_pred) ** 2))
            return mse if np.isfinite(mse) else 1e18
        except Exception:
            return 1e18

    # ---- Run CG --------------------------------------------------------
    try:
        result = minimize(
            objective,
            x0,
            method='CG',
            options={
                'maxiter': max_iter,
                'gtol': 1e-6,
                'disp': False,
            }
        )
        best_params = result.x
        best_mse    = float(result.fun) if np.isfinite(result.fun) else objective(x0)
    except Exception:
        # CG failed entirely — fall back to initial values
        best_params = x0
        best_mse    = objective(x0)

    # ---- Commit optimised values to tree nodes -------------------------
    for node, val in zip(const_nodes, best_params):
        node.value = f"{val:.8g}"  # back to string for consistency

    # ---- Write back into chromosome gene sequences --------------------
    _writeback_constants(gene_node_pairs, best_params)

    # ---- Invalidate decode cache so next generation re-decodes --------
    chromosome._is_dirty = True
    chromosome._cached_tree = None

    return best_mse


# ======================================================================= #
#  Public fitness function
# ======================================================================= #

def calculate_fitness(chromosome, X, y, test_context, target_dim, context_dims,
                      arity_map, terminals, lambda_penalty=0.1):
    """
    Evaluates the fitness of a chromosome combining:
      1. MSE after Conjugate Gradient optimisation of numeric constants
         (Table 2: Coefficient-Optimizer = Conjugated Gradient).
      2. Physical dimensional regularisation penalty (Equation 8).

    The optimised constant values are written back into the chromosome's
    gene sequences so they are inherited by offspring in the next generation.
    """
    tree = decode_chromosome(chromosome, arity_map, terminals)

    if tree is None or tree.root is None:
        return float('inf')

    # ------------------------------------------------------------------ #
    #  Step 1: Dimensional penalty (FAIL FAST)
    #  If the algebra is physically impossible, instantly return infinity
    #  without wasting time computing MSE.
    # ------------------------------------------------------------------ #
    try:
        evaluated_dim = tree.evaluate_dimension(context_dims)
        dim_distance  = evaluated_dim.distance(target_dim)
    except Exception:
        # Invalid dimensional operation (e.g. adding kg to m) -> ∞
        return float('inf')

    # ------------------------------------------------------------------ #
    #  Step 2: Fast Unoptimized MSE
    # ------------------------------------------------------------------ #
    try:
        mse = _optimize_constants_cg(
            tree, test_context, y, chromosome, arity_map, terminals,
            max_iter=5 
        )
    except Exception:
        return float('inf')

    if not np.isfinite(mse):
        return float('inf')

    # ------------------------------------------------------------------ #
    #  Step 3: Combined fitness  L̂ = MSE + λ · d_φ
    # ------------------------------------------------------------------ #
    fitness = mse + lambda_penalty * dim_distance
    return fitness
