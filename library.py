"""
Semantic Library for Dimensional Backpropagation
==================================================
Implements the function library described in Appendix C.2 of
Reissmann et al. (2025).

The library pre-computes a hash table of valid GEP sub-expressions
keyed by (physical_dimension, sequence_length):

    key(φ, |S_i|) → [f̂₀, f̂₁, …, f̂ᵢ]

Construction follows an iterative process (Appendix C.2 §1):
  1. Start with terminal symbols (length 1).
  2. Iteratively combine existing entries with non-terminal operators.
  3. Enforce |S_i| ≤ head_length at every step.
  4. Enforce dimensional consistency: reject any expression that causes
     a dimensional violation (e.g., adding [kg] + [m]).
  5. Prevent redundant nesting (e.g., exp(log(cos(…)))).
  6. Cap total entries per dimension level at 10^5 (paper line 1171).
"""

import random
import numpy as np
from itertools import product as cartesian_product
from dimension import Dimension, DimensionRules, N_SI_DIMS
from phenotype import decode_karva


# Operators that produce dimensionless output AND require dimensionless input.
# Nesting these is redundant: sin(cos(x)), exp(log(x)), etc.
_TRANSCENDENTAL_OPS = frozenset({'sin', 'cos', 'exp', 'log'})

# Maximum entries per (dimension, length) bucket
_MAX_PER_BUCKET = 100_000


class Library:
    """
    Hash-table of valid GEP sub-expressions indexed by physical dimension.

    Keys:   tuple(dimension.vector)  →  hashable 7-tuple
    Values: list of raw sequence arrays (list[str]) ready for injection
            into a Gene by backpropagation.py
    """

    def __init__(self):
        self.mapped_subtrees = {}   # {dim_tuple: [seq, seq, …]}
        self._total_entries = 0

    # ---- Hashing ----

    @staticmethod
    def _hash_dim(dimension):
        """Round to avoid floating-point key collisions."""
        return tuple(np.round(dimension.vector, 10))

    # ---- Insertion ----

    def add(self, sequence, dimension):
        """Add a valid sub-expression sequence with its evaluated dimension."""
        h = self._hash_dim(dimension)
        bucket = self.mapped_subtrees.setdefault(h, [])
        if len(bucket) < _MAX_PER_BUCKET:
            bucket.append(list(sequence))
            self._total_entries += 1

    # ---- Lookup ----

    def get(self, target_dimension, max_length=None):
        """
        Fetch a random sub-expression matching target_dimension.

        Parameters
        ----------
        target_dimension : Dimension
        max_length : int or None
            If set, only return sequences with len ≤ max_length
            (paper §3.3-1: |S_i| ≤ head_length).

        Returns
        -------
        list[str] or None
        """
        h = self._hash_dim(target_dimension)
        candidates = self.mapped_subtrees.get(h, [])

        if max_length is not None:
            candidates = [s for s in candidates if len(s) <= max_length]

        if candidates:
            return list(random.choice(candidates))  # return a copy

        # Approximate search: find closest dimension within a small tolerance
        best_candidates = []
        best_dist = float('inf')
        epsilon = 1e-5

        for key, seqs in self.mapped_subtrees.items():
            lib_dim = Dimension(list(key))
            d = lib_dim.distance(target_dimension)
            if d <= epsilon:
                filtered = seqs if max_length is None else [s for s in seqs if len(s) <= max_length]
                best_candidates.extend(filtered)

        if best_candidates:
            return list(random.choice(best_candidates))

        return None

    def size(self):
        return self._total_entries

    def num_dimensions(self):
        return len(self.mapped_subtrees)

    def __repr__(self):
        return f"Library({self._total_entries} entries across {self.num_dimensions()} dimensions)"


# ====================================================================== #
#  Library construction  (Appendix C.2)
# ====================================================================== #

def build_library(terminals, terminal_dims, non_terminals, arity_map,
                  head_length=8, max_entries_per_level=100_000):
    """
    Pre-compute the semantic library of valid sub-expressions.
    Optimized to group by sequence length to avoid O(N^2) combinatorial explosion.
    """
    lib = Library()

    # Group entries by their sequence length: {length: [list of (seq, dim)]}
    entries_by_len = {i: [] for i in range(1, head_length + 1)}

    # ---- Length 1: single terminals ----
    for term in terminals:
        dim = terminal_dims.get(term, Dimension.dimensionless())
        entry = ([term], dim)
        lib.add(entry[0], entry[1])
        entries_by_len[1].append(entry)

    # ---- Length 2 to head_length ----
    for current_len in range(2, head_length + 1):
        count = 0

        for op in non_terminals:
            arity = arity_map.get(op, 0)
            if arity == 0:
                continue

            # --- UNARY OPERATORS ---
            if arity == 1:
                # To make a sequence of current_len, we need a child of current_len - 1
                for child_seq, child_dim in entries_by_len[current_len - 1]:
                    if count >= max_entries_per_level:
                        break
                    
                    # Redundancy filter
                    if op in _TRANSCENDENTAL_OPS and child_seq[0] in _TRANSCENDENTAL_OPS:
                        continue
                    
                    try:
                        result_dim = _evaluate_unary_dim(op, child_dim)
                    except Exception:
                        continue  # dimensional violation
                        
                    new_seq = [op] + list(child_seq)
                    entry = (new_seq, result_dim)
                    lib.add(new_seq, result_dim)
                    entries_by_len[current_len].append(entry)
                    count += 1

            # --- BINARY OPERATORS ---
            elif arity == 2:
                # To make a sequence of current_len, the left + right must equal target_sum
                target_sum = current_len - 1
                
                # Iterate through valid length pairs that sum to target_sum
                for left_len in range(1, target_sum):
                    if count >= max_entries_per_level:
                        break
                        
                    right_len = target_sum - left_len
                    
                    for left_seq, left_dim in entries_by_len[left_len]:
                        if count >= max_entries_per_level:
                            break
                            
                        for right_seq, right_dim in entries_by_len[right_len]:
                            try:
                                result_dim = _evaluate_binary_dim(op, left_dim, right_dim)
                            except Exception:
                                continue  # dimensional violation
                                
                            new_seq = [op] + list(left_seq) + list(right_seq)
                            entry = (new_seq, result_dim)
                            lib.add(new_seq, result_dim)
                            entries_by_len[current_len].append(entry)
                            count += 1
                            
                            if count >= max_entries_per_level:
                                break

    return lib


# ---- Dimensional evaluation helpers for library construction ----

def _evaluate_unary_dim(op, child_dim):
    """Evaluate the output dimension of a unary operator."""
    if op in ('sin', 'cos'):
        return DimensionRules.forward_trig(child_dim)
    if op in ('exp', 'log'):
        return DimensionRules.forward_log_exp(child_dim)
    if op == 'sqrt':
        return DimensionRules.forward_root(child_dim)
    if op == 'sq':
        return DimensionRules.forward_sq(child_dim)
    raise ValueError(f"Unknown unary operator: {op}")


def _evaluate_binary_dim(op, left_dim, right_dim):
    """Evaluate the output dimension of a binary operator."""
    if op == '+':
        return DimensionRules.forward_add(left_dim, right_dim)
    if op == '-':
        return DimensionRules.forward_sub(left_dim, right_dim)
    if op == '*':
        return DimensionRules.forward_mul(left_dim, right_dim)
    if op == '/':
        return DimensionRules.forward_div(left_dim, right_dim)
    raise ValueError(f"Unknown binary operator: {op}")
