import multiprocessing
import os
import numpy as np
from data_loader import DataLoader
from library import build_library
from evolution import GEPEngine
from dimension import Dimension

def run():
    np.seterr(all='ignore')
    
    print("Initializing Physics Data Loaders...")
    loader = DataLoader('Feynman_with_units', 'FeynmanEquations.csv', 'units.csv')
    
    # Target: II.4.23 (Volt = q / (4*pi*epsilon*r))
    engine = GEPEngine(
        data_loader=loader, 
        target_equation='I.40.1', 
        population_size=1000,         # SRBench Table 2
        max_generations=100            # SRBench Table 2
    )
    
    print("Building the Semantic Backpropagation Dimension Library...")
    
    terminal_dims = {v['name']: v['dimension'] for v in engine.variables}
    terminal_dims['1.0'] = Dimension.dimensionless()
    
    lib = build_library(
        terminals=engine.terminals,
        terminal_dims=terminal_dims,
        non_terminals=engine.non_terminals,
        arity_map=engine.arity_map,
        head_length=8,
        max_entries_per_level=100000
    )
            
    print(f"Library built with {lib.size()} valid sub-expressions.")

    # ---- Parallel execution ----
    # n_workers = cpu_count - 1 leaves one core for the OS and main process.
    # On a 4-core machine this gives 3 workers (~3x), on 8-core it gives ~7x.
    n_workers = max(1, (os.cpu_count() or 2) - 1)
    print(f"\n--- Initializing Parallel Evolutionary Training ({n_workers} workers) ---")
    
    best_candidate = engine.run_parallel(lib, n_workers=n_workers)
    
    print(f"\nCompleted! Best Chromosome: {best_candidate.sequence}")
    from phenotype import decode_chromosome
    tree = decode_chromosome(best_candidate, engine.arity_map, engine.terminals)
    try:
        equation = tree.evaluate_sympy()
        print(f"Final Derived Equation: {equation}")
    except Exception as e:
        print(f"Final Derived Equation: (Could not simplify: {e})")

if __name__ == '__main__':
    multiprocessing.freeze_support()   # required on Windows for PyInstaller / spawn
    run()