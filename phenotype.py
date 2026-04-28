import sympy as sp
import numpy as np


class Node:
    def __init__(self, value, is_terminal=False):
        self.value = value
        self.is_terminal = is_terminal
        self.left = None
        self.right = None
        # Index range in the gene sequence this node (+ subtree) spans
        self.start_index = 0
        self.end_index = 0


class Tree:
    def __init__(self, root):
        self.root = root

    # ------------------------------------------------------------------ #
    #  SymPy symbolic evaluation
    # ------------------------------------------------------------------ #
    def evaluate_sympy(self):
        """
        Recursively translates the Phenotype tree into a SymPy expression
        allowing for analytical algebraic modeling.
        """
        def _eval(node):
            if node is None:
                return sp.Integer(1)  # safe fallback

            if node.is_terminal:
                try:
                    return sp.Float(node.value)
                except (ValueError, TypeError):
                    return sp.Symbol(str(node.value))

            left_val = _eval(node.left)
            right_val = _eval(node.right)

            val = node.value
            if val == '+':    return left_val + right_val
            if val == '-':    return left_val - right_val
            if val == '*':    return left_val * right_val
            if val == '/':    return left_val / right_val if right_val != 0 else sp.Float(1e12)
            if val == 'sin':  return sp.sin(left_val)
            if val == 'cos':  return sp.cos(left_val)
            if val == 'exp':  return sp.exp(left_val)
            if val == 'log':  return sp.log(sp.Abs(left_val) + 1e-12)
            if val == 'sq':   return left_val ** 2          # unary square ()²
            if val == 'sqrt': return sp.sqrt(sp.Abs(left_val))
            # Unknown operator fallback
            return sp.Symbol(str(node.value))

        return _eval(self.root)

    # ------------------------------------------------------------------ #
    #  Numeric (numpy) evaluation
    # ------------------------------------------------------------------ #
    def evaluate_numeric(self, context=None):
        """
        Recursively translates the Phenotype tree into mathematical scalars
        or numpy arrays given a data context mapping
        (e.g. {'x': np.array([1, 2, 3])}).
        """
        if context is None:
            context = {}

        def _eval(node):
            if node is None:
                return 1.0  # safe fallback – dimensionless constant

            if node.is_terminal:
                if str(node.value) in context:
                    return context[str(node.value)]
                try:
                    return float(node.value)
                except (ValueError, TypeError):
                    raise ValueError(f"Variable {node.value} not provided in context")

            left_val = _eval(node.left)
            right_val = _eval(node.right)

            val = node.value
            if val == '+':    return left_val + right_val
            if val == '-':    return left_val - right_val
            if val == '*':    return left_val * right_val
            if val == '/':
                if np.isscalar(right_val):
                    return left_val / right_val if right_val != 0 else np.full_like(np.atleast_1d(left_val), 1e12, dtype=float)
                denom = np.where(right_val == 0, 1e-12, right_val)
                return left_val / denom
            if val == 'sin':  return np.sin(left_val)
            if val == 'cos':  return np.cos(left_val)
            if val == 'exp':
                # Clamp to avoid overflow
                clamped = np.clip(left_val, -500, 500)
                return np.exp(clamped)
            if val == 'log':  return np.log(np.abs(left_val) + 1e-12)
            if val == 'sq':   return np.square(left_val)    # unary square ()²
            if val == 'sqrt': return np.sqrt(np.abs(left_val))
            raise ValueError(f"Unknown operator {val}")

        return _eval(self.root)

    # ------------------------------------------------------------------ #
    #  Dimensional evaluation
    # ------------------------------------------------------------------ #
    def evaluate_dimension(self, context_dims=None):
        """
        Evaluate the dimensional algebra of the phenotypic tree.
        """
        if context_dims is None:
            context_dims = {}

        from dimension import Dimension, DimensionRules

        def _eval(node):
            if node is None:
                return Dimension.dimensionless()

            if node.is_terminal:
                if str(node.value) in context_dims:
                    return context_dims[str(node.value)]
                # numeric constants are dimensionless
                return Dimension.dimensionless()

            left_dim = _eval(node.left)
            right_dim = _eval(node.right) if node.right is not None else None

            val = node.value
            if val == '+':    return DimensionRules.forward_add(left_dim, right_dim)
            if val == '-':    return DimensionRules.forward_sub(left_dim, right_dim)
            if val == '*':    return DimensionRules.forward_mul(left_dim, right_dim)
            if val == '/':    return DimensionRules.forward_div(left_dim, right_dim)
            if val == 'sin':  return DimensionRules.forward_trig(left_dim)
            if val == 'cos':  return DimensionRules.forward_trig(left_dim)
            if val == 'exp':  return DimensionRules.forward_log_exp(left_dim)
            if val == 'log':  return DimensionRules.forward_log_exp(left_dim)
            if val == 'sq':   return DimensionRules.forward_sq(left_dim)     # ()²
            if val == 'sqrt': return DimensionRules.forward_root(left_dim)
            return Dimension.dimensionless()

        return _eval(self.root)


# ====================================================================== #
#  Karva (K-expression) decoding
# ====================================================================== #

def decode_karva(sequence, arity_map, terminals):
    """
    Decode a single gene's linear sequence into an expression tree
    using prefix (pre-order) traversal per Li et al. [74] as adopted
    by the paper (Appendix B.2).

    The K-expression is the minimal prefix of the sequence that forms
    a structurally complete tree.  With the correct tail-length formula
    (tail = head*(max_arity-1)+1), the sequence is always long enough
    to complete any tree whose operators fit in the head.

    Robustness:
        * If the iterator is exhausted before the tree is complete
          (should never happen with a valid gene), a default terminal
          node ('1.0') is substituted instead of returning None.
        * Tokens not found in either arity_map or terminals are treated
          as terminals (constants).
    """
    iterator = iter(enumerate(sequence))

    def _is_terminal_token(token):
        if token in terminals:
            return True
        if isinstance(token, (int, float)):
            return True
        if isinstance(token, str):
            # Catch numeric string constants not in the terminals list
            try:
                float(token)
                return True
            except ValueError:
                pass
        return False

    def build():
        try:
            idx, token = next(iterator)
        except StopIteration:
            # Exhausted – supply a safe default terminal
            node = Node('1.0', is_terminal=True)
            node.start_index = -1
            node.end_index = -1
            return node

        is_term = _is_terminal_token(token)
        # If token is neither a known operator nor a terminal, treat as terminal
        if not is_term and token not in arity_map:
            is_term = True

        node = Node(token, is_terminal=is_term)
        node.start_index = idx
        node.end_index = idx + 1

        if not is_term:
            arity = arity_map.get(token, 0)
            if arity >= 1:
                node.left = build()
                node.end_index = max(node.end_index, node.left.end_index)
            if arity >= 2:
                node.right = build()
                node.end_index = max(node.end_index, node.right.end_index)

        return node

    root_node = build()
    return Tree(root_node)


def decode_chromosome(chromosome, arity_map, terminals):
    """
    Decode a multi-gene GEP chromosome.

    Each gene is decoded independently into a sub-expression tree.
    The sub-trees are combined via a linking function (addition),
    mirroring standard GEP multi-gene combination.

    Returns a single Tree whose root is:
        Gene0_tree + Gene1_tree + Gene2_tree + ...
    """
    # Use cache when available
    if hasattr(chromosome, '_is_dirty'):
        if not chromosome._is_dirty and chromosome._cached_tree is not None:
            return chromosome._cached_tree

    # --- Decode each gene independently ---
    gene_trees = []
    if hasattr(chromosome, 'genes'):
        for gene in chromosome.genes:
            tree = decode_karva(gene.sequence, arity_map, terminals)
            if tree is not None and tree.root is not None:
                gene_trees.append(tree)
    else:
        # Backwards compatibility: single-gene flat sequence
        tree = decode_karva(chromosome.sequence, arity_map, terminals)
        if tree is not None and tree.root is not None:
            gene_trees.append(tree)

    if not gene_trees:
        # Should never happen with robust decode_karva, but guard anyway
        fallback = Tree(Node('1.0', is_terminal=True))
        if hasattr(chromosome, '_cached_tree'):
            chromosome._cached_tree = fallback
            chromosome._is_dirty = False
        return fallback

    # --- Link genes via addition ---
    if len(gene_trees) == 1:
        combined = gene_trees[0]
    else:
        combined = _link_trees_addition(gene_trees)

    if hasattr(chromosome, '_cached_tree'):
        chromosome._cached_tree = combined
        chromosome._is_dirty = False

    return combined


def _link_trees_addition(trees):
    """
    Combine multiple gene trees using addition as the linking function.
    Produces a left-associative chain: ((T0 + T1) + T2) + ...
    """
    root = trees[0].root
    for t in trees[1:]:
        link_node = Node('+', is_terminal=False)
        link_node.left = root
        link_node.right = t.root
        # The linking '+' nodes are synthetic – mark indices as -1
        link_node.start_index = -1
        link_node.end_index = -1
        root = link_node
    return Tree(root)
