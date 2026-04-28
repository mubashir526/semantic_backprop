# Semantic Backpropagation for Genetic Symbolic Regression
## Technical Manual

This comprehensive documentation details the architectural mappings and algorithm derivations underlying the structural implementation of Reissmann et al. (2025)'s Semantic Backpropagation framework within Gene Expression Programming (GEP).

---

### 1. File Hierarchy & Responsibility

#### `genotype.py`
The mathematical basis of candidate storage. The `Chromosome` class actively manages solutions natively as continuous 1-Dimensional sequence arrays avoiding memory-heavy graph manipulations during stochastic crossover combinations. 
- **Head/Tail Constraints**: Initializes arrays enforcing rigidly that non-terminals (functions) never cross terminal boundaries. Dictated exactly as $tail = head + 1$, preventing any probability that a derivation lacks sufficient mathematical terminating leaves.

#### `phenotype.py`
Bridges raw genetic data strings up to analytical abstract syntax trees (ASTs) tracking complex relationships simultaneously processing arrays.
- **Pre-Order Prefix Decoding**: Executed through `decode_chromosome()` overriding manual array indexing invoking `decode_preorder()`. Reads the linear array strictly left-to-right processing depth-first branches natively corresponding directly with Prefix-GEP methodologies.
- Critically tracks bounding algorithms passing `start_index` and `end_index` onto every instantiated `Node`. Under Pre-order traversal logic, these hierarchical limits translate 1-to-1 against contiguous subsets nested within the flat Genotype slice, laying the foundation for in-place modifications.

#### `library.py`
Maps physics domains to abstract mathematical formulas. The `Library` instance locally scopes multi-sets of functional subtree expressions bounding them entirely matching valid underlying 7-dimensional Physical representations.
- Uses `get(target_dimension)` to leverage discrete spatial caching mappings (`np.round()`) looking up nearest candidate branches structurally fulfilling missing physical targets locally solving expressions linearly.

---

### 2. The Evolutionary Loop Lifecycle

The iterative model evaluates environments orchestrated entirely through the `GEPEngine.run()` loop.

1. **The SBP Intervention (Algorithm 1):** Before any fitness tracking begins, mathematical deviation checking executes natively. 
   - Generational candidates loop through `fix_semantics()` inside `backpropagation.py`.
   - `propagate_change_pass()` triggers the strict recursive AST checks parsing down the tree evaluating variables dimensions natively.
   - If deviation spans evaluate invalid targets mathematically, `backprop` isolates missing physical requirements, checking the `Library` extracting substitution substrings.
2. **Re-Encoding & Correction Arrays:** When substitutions generate length differences, arrays map index translations dynamically:
   - Splicing operations replace linear sequences safely mapped locally against exact original lengths, ensuring padding operations normalize bounds stringently via `head/tail` structural rule validations.
3. **Fitness Calculation**: `calculate_fitness()` numerically grades matrices returning analytical limits via predictions tracking target dataset points exactly. 
4. **Selection & Competition**: `tournament_selection(size=3)` draws randomized variables tracking highest survivability constraints explicitly tracking `best_all_time` ensuring elites carry forward without execution corruption.
5. **Genetic Operations**: `one_point_crossover(prob=0.5)`, `mutate(prob=0.2)`, and `invert(prob=0.1)` apply stochastic derivations natively. Inversions perfectly track logic restricted locally isolating parameters entirely inside the Chromosome `head`, avoiding structurally crashing expressions mathematically.

---

### 3. Fitness and Dimensional Logic

#### Algebraic Propagation Defaults
Implemented natively throughout `dimension.py` tracking bounds leveraging matrices encoding base constraints mapping SI units locally.
- **Table 1 Derivations**: `DimensionRules` evaluates bounds isolating multiplication (`forward_mul` / `backward_mul`) computing mathematically via vector math tracking `D_c = D_a + D_b`. Logarithmic/trigonometric expressions strictly apply `is_dimensionless()` constraints forcing evaluation cascades correctly mapping structural validity limits safely.

#### Penalty Mechanics & Equations 7/8
Handled structurally extracting physical dimensions dynamically mathematically tracking continuous metrics combining raw predictive efficiency limits natively.
`MSE = np.mean((y - y_pred)^2)`
Following $L_{hat}(Y, X, \hat{f}) = L + \lambda d_{\phi}(\phi, \hat{\phi})$, the regression dynamically evaluates target metrics passing distance metrics multiplied linearly imposing heavy restriction penalty configurations blocking structural anomalies natively overriding fitness thresholds accurately.

---

### 4. Output Analytics

Extracted statically evaluating mathematical limits inside `evaluation.py`.

- **$R^2$ Score**: Calculated bounding coefficient of determination metric `$1 - (SS_{res} / SS_{tot})$` on held-out 0.25 mathematically randomized test subsets tracking underlying regression capabilities explicitly predicting unseen physical parameters.
- **Simplified Complexity**: Invoked natively leveraging analytical simplification processing scaling constants. Handled via `sympy.simplify()` evaluating AST abstractions extracting structural sizes tracked through `sympy.count_ops(expr)`.
- **Symbolic Solution Rate (Equation 6)**: Extracts mathematically evaluating whether underlying predictions natively derived true identical abstractions comparing predictions ($f - \hat{f} = \text{const}$ or $f/\hat{f} = \text{const}$). Employs `multiprocessing` bounds blocking infinite timeout limits scaling dynamically generating NumPy numerical fallback validations mathematically avoiding sympy hang failures!
