# Conjugate Gradient Constant Optimizer Implementation

This plan outlines the steps to implement the missing "Coefficient-Optimizer" (Conjugate Gradient) specified in Table 2 of the paper. We will use `scipy.optimize.minimize` to tune numerical constants in the decoded expression tree and write the optimized values back to the chromosome's linear sequence to preserve the learning across generations.

## Open Questions

None at this time.

## Proposed Changes

### 1. `phenotype.py`
We need to track the origin of each node so that when we optimize a constant, we know exactly where to update it in the chromosome.

#### [MODIFY] `phenotype.py`
- Update the `Node` class to include `self.gene_index = -1`.
- In `decode_chromosome`, when decoding each gene independently via `decode_karva`, traverse the resulting subtree and assign `node.gene_index = i` (where `i` is the index of the gene).
- Add a helper method `get_numeric_nodes()` to the `Tree` class that recursively collects all `is_terminal` nodes whose `value` is a float (and not a variable in the dataset).

### 2. `fitness.py`
We will integrate `scipy.optimize.minimize(method='CG')` to tune the numerical constants before returning the final fitness score.

#### [MODIFY] `fitness.py`
- Import `minimize` from `scipy.optimize`.
- Inside `calculate_fitness`, after the tree is decoded:
  1. Extract all numeric nodes using `tree.get_numeric_nodes(test_context)`.
  2. If numeric nodes exist, extract their current values as the initial guess `x0`.
  3. Define an `objective_function(params)` that:
     - Updates the `node.value` for each numeric node with the new parameters.
     - Calls `tree.evaluate_numeric(test_context)` to compute the MSE.
     - Returns the MSE (or a high penalty on evaluation failure).
  4. Run `minimize(objective_function, x0, method='CG')`.
  5. Extract the optimal parameters, update the `node.value` in the tree.
  6. **Preserve Learning:** Using the `gene_index` and `start_index` from the nodes, update the `chromosome.genes[node.gene_index].sequence[node.start_index]` with the newly optimized string values.
  7. Call `chromosome.mark_dirty()` to ensure cache consistency, though the current cache already holds the updated tree.
- Proceed to calculate the physical restriction penalty and return the combined fitness as usual.

## Verification Plan

### Automated Tests
- No new unit tests will be created as part of this exact change, but we will rely on existing data sets in `main.py` to ensure that it runs without errors.
- We will verify that running `main.py` triggers the CG optimization and does not crash when parsing the new constant strings.

### Manual Verification
- We will print the sequences before and after optimization for one generation (if necessary for debugging) to prove that the sequence updates are propagating.
- We will monitor `main.py` output to confirm successful execution.
