# GEP Semantic Backpropagation Validation Report

This report provides a comprehensive architectural review of the genetic symbolic regression implementation against the methodology outlined in "Constraining genetic symbolic regression via semantic backpropagation" (Reissmann et al., 2025).

## 1. Full Cycle Trace (Multi-Gene Integrity)

**Lifecycle Trace:** 
The 3-gene chromosome generation and evaluation lifecycle successfully preserves structural integrity without any risk of array bounds issues.
* **Initialization (`evolution.py`):** Chromosomes are initialized with `head_length=8` and `max_arity=2`. The `Gene` class correctly computes `tail_length = head_length * (max_arity - 1) + 1 = 9`, resulting in a safe sequence length of 17 per gene. 
* **Decoding (`phenotype.py`):** The prefix-based `decode_karva` traversal is protected against sequence exhaustion. The tree linking function (`_link_trees_addition`) safely bounds the subtrees.
* **Semantic Correction (`backpropagation.py`):** Splicing explicitly operates within individual gene boundaries. The `_attempt_replacement` function leverages exact subtree indices (`node.start_index` and `node.end_index`) mapped during Karva decoding.

**Answer:** There are **no edge cases** where the 3-gene structure breaks. The code effectively prevents out-of-bounds errors during splicing by explicitly re-normalizing the gene sequence to `gene.length` and padding with random terminals if the library splice is shorter than the removed subtree (lines 212-218 in `backpropagation.py`). The tail purity invariant is also mathematically enforced (lines 222-228), guaranteeing safe Karva strings.

## 2. Deviation Audit

* **Constant Optimization: [MISSING]**
  There is no Conjugate Gradient method integrated into the fitness evaluation loop. `fitness.py` calculates the Mean Squared Error dynamically using the raw numeric values present in the terminal nodes. This violates the specification in Table 2 of the paper and will severely impact the system's ability to find correct scaling coefficients for the target equations.
* **Dimensional Penalty: [RESOLVED]**
  The implementation strictly conforms to Equation 8. `dimension.py` calculates the dimensional distance exactly as `(1/7) * Σ(diff²)`. Furthermore, `fitness.py` combines `mse + lambda_penalty * dim_distance` and explicitly uses `try/except` blocks (lines 29-34) to return `float('inf')` for mathematically or dimensionally invalid trees, exactly as the paper requires.
* **Genetic Operators: [DEVIATION]**
  While the mating proportion is correctly set to 50% (`evolution.py`, line 97), the crossover and mutation operators are **not mutually exclusive**. In `evolution.py` (lines 108-119), after one crossover type is chosen, standard mutations (`mutate` and `invert`) are sequentially applied to the *same* offspring. This inflates the destructive probability beyond the paper's specified behavior.

## 3. Library Constraints

**Verification:** The `library.py` implementation strictly and robustly adheres to the constraints in Appendix C.2. 

**Answer:** Yes, it properly enforces the `|Si| <= head_length` rule. This is handled defensively at two levels:
1. **Pre-computation (`library.py`):** The `build_library` function bounds generation by iterating strictly up to `head_length` (`for current_len in range(2, head_length + 1):`). Combinatorial explosion is heavily throttled via `_MAX_PER_BUCKET`.
2. **Runtime Retrieval (`backpropagation.py`):** During semantic backpropagation, `_attempt_replacement` requests sequences via `library.get(target_dim, max_length=gene.head_length)` and includes a secondary sanity check (`if len(replacement_seq) > gene.head_length: return False`). Sequence overflow is mathematically impossible under these constraints.

## 4. "Empty Equation" Sanity Check

**Answer:** 
* **Empty Tree Generation:** It is mathematically impossible for the system to generate an empty tree or return `None`. If Karva decoding exhausts the iterator early, `decode_karva` safely catches the `StopIteration` and substitutes a dimensionless constant `Node('1.0')`. If a chromosome lacks genes entirely, `decode_chromosome` intercepts the empty list and returns a synthetic `'1.0'` tree.
* **SymPy Evaluation Crash:** The system is protected against catastrophic SymPy evaluation failures. The division safeguard (`left_val / right_val if right_val != 0 else sp.Float(1e12)`) safely executes because SymPy structural equality operations evaluate correctly in standard boolean contexts without raising relational type errors for numerical checks. Terminals inherently fallback to `sp.Symbol` if conversion to `Float` fails.
* **Infinite Recursion in Propagation:** Impossible. The Karva decoding algorithm inherently produces a strict Directed Acyclic Graph (DAG) with a maximum depth bounded by the gene sequence length. Because there are no cyclic references, `_propagate` operates via a standard finite pre-order traversal.

## 5. Final Verdict & Risk Highlight

**Verdict:** The system demonstrates a structurally sound, highly robust implementation of physical dimension tracking and semantic backpropagation. The mathematical core perfectly mirrors the paper's algorithms. **However, the code is NOT fully ready for production runs** due to critical deviations in the evolutionary configuration.

> [!WARNING]
> **Critical Risks Identified**
> 
> The following files and lines pose a direct risk to the framework's convergence capabilities and require immediate refactoring:
> 
> 1. **`evolution.py` (Lines 115-119):** Genetic operators are applied sequentially. To enforce mutual exclusivity, `parent.mutate()` and `parent.invert()` must be placed in an `else` block relative to the crossover probability thresholds.
> 2. **`fitness.py` (Lines 14-26) / `evolution.py` (Lines 72-77):** The continuous coefficient optimizer is missing. A Conjugate Gradient step must be implemented to optimize numerical terminals before the `MSE` calculation is finalized. Without this, the system relies purely on random terminal mutation to guess float values, which is practically impossible for complex regression tasks.
