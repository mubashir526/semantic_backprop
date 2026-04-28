"""
Semantic Backpropagation for Dimensional Correction
=====================================================
Implements Algorithm 1 from Reissmann et al. (2025), adapted for multi-gene
GEP chromosomes.

Key design decisions:
  - All splicing is isolated to a single Gene object.  No operation ever
    crosses a gene boundary.
  - Library replacement sequences are length-capped to the gene's head_length
    (per Section 3.3 §1: |Si| ≤ head length).
  - After any splice the gene is re-normalised to exactly gene.length symbols,
    with the head/tail purity invariant enforced: tail positions may only hold
    terminals.
  - The wrapper `fix_semantics` only triggers on individuals that actually
    violate dimensional homogeneity, implementing the "several attempts"
    retry logic described in the paper (line 547-548).
"""

import random
from dimension import DimensionRules, Dimension
from phenotype import decode_karva, Tree


# ====================================================================== #
#  Backward rules  (Algorithm 2 & 3, Table 1)
# ====================================================================== #

def _target_dim_for_left(node, target_dim, context_dims):
    """
    Given a node and the *desired* output dimension of that node,
    compute the dimension the LEFT child must satisfy so the node
    as a whole achieves target_dim.

    For binary operators the right child's current dimension is used.
    For unary operators the rule is applied directly.
    """
    val = node.value

    # --- Unary operators ---
    if val in ('sin', 'cos'):
        return DimensionRules.backward_trig(target_dim)
    if val in ('exp', 'log'):
        return DimensionRules.backward_log_exp(target_dim)
    if val == 'sqrt':
        return DimensionRules.backward_root(target_dim)
    if val == 'sq':
        return DimensionRules.backward_sq(target_dim)

    # --- Binary operators (need right child's evaluated dimension) ---
    if node.right is None:
        return None
    try:
        right_dim = Tree(node.right).evaluate_dimension(context_dims)
    except Exception:
        return None

    if val in ('+', '-'):
        # φ_a := φ_c  (backward rule for add/sub)
        return Dimension(target_dim.vector.copy())
    if val == '*':
        # c = a*b  =>  φ_a = φ_c − φ_b
        return DimensionRules.backward_mul(target_dim, dim_b=right_dim)
    if val == '/':
        # c = a/b  =>  φ_a = φ_c + φ_b
        return DimensionRules.backward_div(target_dim, dim_b=right_dim)
    return None


def _target_dim_for_right(node, target_dim, context_dims):
    """
    Mirror of _target_dim_for_left for the RIGHT child.
    """
    val = node.value
    # Unary operators have no right child
    if node.left is None:
        return None
    try:
        left_dim = Tree(node.left).evaluate_dimension(context_dims)
    except Exception:
        return None

    if val in ('+', '-'):
        return Dimension(target_dim.vector.copy())
    if val == '*':
        # c = a*b  =>  φ_b = φ_c − φ_a
        return DimensionRules.backward_mul(target_dim, dim_a=left_dim)
    if val == '/':
        # c = a/b  =>  φ_b = φ_a − φ_c
        return DimensionRules.backward_div(target_dim, dim_a=left_dim)
    return None


# ====================================================================== #
#  Core recursive propagation  (Algorithm 1 lines 1-25)
# ====================================================================== #

def _propagate(node, target_dim, gene, library, context_dims, arity_map,
               terminals, epsilon):
    """
    Algorithm 1: propagate_change(g, φ_t, L)

    Walks the expression tree of a single gene in pre-order.  At each
    node it checks whether the sub-tree already satisfies the target
    dimension; if not, it first attempts a library replacement, then
    recurses into the children.

    Returns True on the FIRST successful modification (because the
    gene's linear sequence shifts, invalidating all remaining tree
    indices).
    """
    # --- Line 3: check if current node already satisfies target ---
    try:
        current_dim = Tree(node).evaluate_dimension(context_dims)
        if current_dim is not None and current_dim.distance(target_dim) <= epsilon:
            return False  # already homogeneous
    except Exception:
        pass  # evaluation failure => definitely needs correction

    # --- Leaf node: the only option is a direct replacement ---
    if node.is_terminal:
        return _attempt_replacement(node, target_dim, gene, library,
                                    arity_map, terminals)

    # --- Line 7: compute target dimension for left child ---
    if node.left is not None:
        target_left = _target_dim_for_left(node, target_dim, context_dims)
        if target_left is not None:
            left_deviates = True
            try:
                left_dim = Tree(node.left).evaluate_dimension(context_dims)
                left_deviates = (left_dim is None
                                 or left_dim.distance(target_left) > epsilon)
            except Exception:
                pass

            if left_deviates:
                # Line 12: try library replacement on left sub-tree
                if _attempt_replacement(node.left, target_left, gene, library,
                                        arity_map, terminals):
                    return True
                # Line 14-15: recurse into left child
                if _propagate(node.left, target_left, gene, library,
                              context_dims, arity_map, terminals, epsilon):
                    return True

    # --- Line 17: identical procedure for right child ---
    if node.right is not None:
        target_right = _target_dim_for_right(node, target_dim, context_dims)
        if target_right is not None:
            right_deviates = True
            try:
                right_dim = Tree(node.right).evaluate_dimension(context_dims)
                right_deviates = (right_dim is None
                                  or right_dim.distance(target_right) > epsilon)
            except Exception:
                pass

            if right_deviates:
                if _attempt_replacement(node.right, target_right, gene,
                                        library, arity_map, terminals):
                    return True
                if _propagate(node.right, target_right, gene, library,
                              context_dims, arity_map, terminals, epsilon):
                    return True

    return False


# ====================================================================== #
#  Safe gene-local replacement
# ====================================================================== #

def _attempt_replacement(node, target_dim, gene, library, arity_map,
                         terminals):
    """
    Splice a library entry into a Gene's sequence, strictly preserving
    the head/tail invariant.

    Safety guarantees:
      1. The replacement sequence length is capped at head_length
         (paper §3.3-1: |Si| ≤ head length).
      2. Indices must fall within [0, gene.length).  Out-of-range or
         synthetic nodes (start_index < 0) are rejected.
      3. After splicing the gene is re-normalised to exactly gene.length
         symbols with tail purity enforced: any non-terminal that lands
         in a tail position is replaced with a random terminal.
    """
    # Reject synthetic linking nodes or invalid index spans
    if node.start_index < 0 or node.end_index < 0:
        return False
    if node.start_index >= gene.length:
        return False

    replacement_seq = library.get(target_dim, max_length=gene.head_length)
    if not replacement_seq:
        return False
    replacement_seq = list(replacement_seq)

    # Paper §3.3-1: replacement length ≤ head_length
    if len(replacement_seq) > gene.head_length:
        return False

    # Clamp end_index to gene boundary
    start = node.start_index
    end = min(node.end_index, gene.length)

    # --- Splice ---
    new_seq = gene.sequence[:start] + replacement_seq + gene.sequence[end:]

    # --- Re-normalise to exactly gene.length ---
    target_len = gene.length
    if len(new_seq) < target_len:
        # Pad with random terminals
        while len(new_seq) < target_len:
            new_seq.append(random.choice(gene.terminals))
    elif len(new_seq) > target_len:
        new_seq = new_seq[:target_len]

    # --- Enforce tail purity ---
    # Every position >= head_length MUST be a terminal.
    for i in range(gene.head_length, target_len):
        if new_seq[i] not in gene.terminals:
            # Check if it's a numeric constant string
            try:
                float(new_seq[i])
            except (ValueError, TypeError):
                new_seq[i] = random.choice(gene.terminals)

    gene.sequence = new_seq
    return True


# ====================================================================== #
#  Public entry point
# ====================================================================== #

def fix_semantics(chromosome, target_dim, library, context_dims,
                  arity_map, terminals, max_attempts=5, epsilon=1e-5):
    """
    Multi-gene semantic backpropagation wrapper.

    Implements the paper's correction strategy:
      - Only triggered when dimensional homogeneity is VIOLATED
        (addresses DEV-E4: no indiscriminate processing).
      - Uses "several attempts" retry loop per Algorithm 1 (line 548).
      - Operates per-gene because the linking function (addition) requires
        every gene sub-expression to match the target dimension.

    Returns True if the chromosome was modified.
    """
    modified = False

    for gene in chromosome.genes:
        for attempt in range(max_attempts):
            # Decode gene into its own sub-tree
            tree = decode_karva(gene.sequence, arity_map, terminals)
            if tree is None or tree.root is None:
                break  # cannot decode – skip this gene

            # --- Check whether this gene already satisfies target_dim ---
            try:
                dim = tree.evaluate_dimension(context_dims)
                if dim is not None and dim.distance(target_dim) <= epsilon:
                    break  # gene is compliant – no correction needed
            except Exception:
                pass  # evaluation failed => needs correction

            # --- Run one propagation pass ---
            changed = _propagate(tree.root, target_dim, gene, library,
                                 context_dims, arity_map, terminals, epsilon)
            if changed:
                modified = True
            else:
                break  # propagation couldn't find a fix – stop retrying

    if modified:
        chromosome.mark_dirty()

    return modified
