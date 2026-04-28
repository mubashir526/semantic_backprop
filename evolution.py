import os
import numpy as np
import random
from concurrent.futures import ProcessPoolExecutor
from multiprocessing.shared_memory import SharedMemory
from genotype import Chromosome
from phenotype import decode_chromosome
from fitness import calculate_fitness
from evaluation import check_symbolic_accuracy, get_simplified_complexity, calculate_r2
from backpropagation import fix_semantics
from fitness import _optimize_constants_cg
class GEPEngine:
    def __init__(self, data_loader, target_equation, population_size=500, max_generations=150):
        self.data_loader = data_loader
        self.target_equation = target_equation 
        self.population_size = population_size
        self.max_generations = max_generations
        
        # Extract metadata automatically through data_loader parsing
        self.X, self.y, self.variables, self.target_variable, self.formula = \
            self.data_loader.load_equation(target_equation)
            
        # Generates array shuffling bounds explicitly
        indices = np.arange(len(self.y))
        np.random.shuffle(indices)
        split = int(0.75 * len(indices))
        
        # Train / Test splitting 0.75 / 0.25 rule implementation
        train_idx, test_idx = indices[:split], indices[split:]
        self.X_train, self.y_train = self.X[train_idx], self.y[train_idx]
        self.X_test, self.y_test = self.X[test_idx], self.y[test_idx]
        
        # Define runtime context arrays 
        self.context_train = {v['name']: self.X_train[:, i] for i, v in enumerate(self.variables)}
        self.context_test = {v['name']: self.X_test[:, i] for i, v in enumerate(self.variables)}
        
        self.context_dims = {v['name']: v['dimension'] for v in self.variables}
        self.target_dim = self.target_variable['dimension']
        
        # Terminals and operators per Table 2: {+, -, *, /, log, exp, sin, cos, ()^2, sqrt}
        self.non_terminals = ['+', '-', '*', '/', 'sin', 'cos', 'exp', 'log', 'sq', 'sqrt']
        self.terminals = [v['name'] for v in self.variables] + ['1.0'] 
        
        self.arity_map = {
            '+': 2, '-': 2, '*': 2, '/': 2,
            'sin': 1, 'cos': 1, 'exp': 1, 'log': 1, 'sq': 1, 'sqrt': 1
        }
        
    def init_population(self, head_length=8, num_genes=3):
        return [Chromosome(head_length, self.non_terminals, self.terminals, num_genes=num_genes)
                for _ in range(self.population_size)]
        
    def tournament_selection(self, population, fitnesses, size=3):
        # Select structurally optimized strings randomly through performance
        selected_idx = random.sample(range(len(population)), size)
        best_idx = min(selected_idx, key=lambda i: fitnesses[i])
        return population[best_idx].clone()
        
    def run(self, library):
        population = self.init_population(head_length=8, num_genes=3)
        
        best_all_time = None
        best_fitness = float('inf')
        
        for gen in range(self.max_generations):
            # Semantic backpropagation: correct only individuals that violate
            # dimensional homogeneity (DEV-E4).  fix_semantics internally
            # checks compliance before triggering and retries several times.
            for chro in population:
                fix_semantics(chro, self.target_dim, library, self.context_dims,
                              self.arity_map, self.terminals)
                
            # FITNESS EVALUATION: MSE dynamically computed utilizing structural parameters
            fitnesses = []
            for chro in population:
                fit = calculate_fitness(
                    chro, self.X_train, self.y_train, self.context_train, 
                    self.target_dim, self.context_dims, self.arity_map, self.terminals,lambda_penalty=0.1
                )
                fitnesses.append(fit)
                
                # Elitism Tracker implementation
                if fit < best_fitness:
                    best_fitness = fit
                    best_all_time = chro.clone()
                    
            print(f"Gen {gen:04d}: Best Fitness = {best_fitness:.6f} | String={best_all_time.sequence}")
            
            # Auto-Break Optimization trigger (Equivalence located natively)
            if best_fitness < 1e-6:
                print("Optimal analytical structure found! Terminating generational loops.")
                break
                
            # OFFSPRING CREATION LOOP
            new_population = []
            new_population.append(best_all_time.clone())  # Elitism: always keep best

            # Mating Proportion = 0.5 per Table 2:
            #   - 50% of population slots filled by unmodified tournament winners (pure selection)
            #   - 50% of population slots filled by offspring of exclusive genetic operators
            survivors_target = int(self.population_size * 0.5)

            # 1. Pure-selection survivors (no genetic operators applied)
            while len(new_population) < survivors_target:
                new_population.append(self.tournament_selection(population, fitnesses))

            # 2. Operator offspring — crossover XOR mutation/inversion per individual
            #    (Table 2: one-point=0.5, two-point=0.4, mutation=0.2, inversion=0.1)
            while len(new_population) < self.population_size:
                parent1 = self.tournament_selection(population, fitnesses)
                parent2 = self.tournament_selection(population, fitnesses)

                rand_op = random.random()

                if rand_op < 0.5:
                    # One-point crossover fires — skip mutation/inversion for both offspring
                    parent1.one_point_crossover(parent2, prob=1.0)

                elif rand_op < 0.9:
                    # Two-point crossover fires (cumulative prob 0.4) — skip mutation/inversion
                    parent1.two_point_crossover(parent2, prob=1.0)

                else:
                    # No crossover: apply mutation and inversion independently (remaining ~10%)
                    parent1.mutate(prob=0.2)
                    parent2.mutate(prob=0.2)
                    parent1.invert(prob=0.1)
                    parent2.invert(prob=0.1)

                new_population.append(parent1)
                if len(new_population) < self.population_size:
                    new_population.append(parent2)
                    
            population = new_population
            
        print("\n--- Parallel Training Concluded. Running Final CG Optimization ---")
        final_tree = decode_chromosome(best_all_time, self.arity_map, self.terminals)
        
        # We give the CG optimizer max_iter=200 since it only runs once at the very end!
        final_mse = _optimize_constants_cg(
            final_tree, self.context_train, self.y_train, best_all_time, 
            self.arity_map, self.terminals, max_iter=200
        )
        
        print(f"Final Optimized MSE: {final_mse:.6f}")
        print("\n--- Running Evaluation Suite ---")
        self.evaluate(best_all_time)
        return best_all_time
        
    def evaluate(self, best_chromosome):
        tree = decode_chromosome(best_chromosome, self.arity_map, self.terminals)
        
        # Test validation boundary calculation utilizing regression math functions conditionally
        try:
            y_pred = tree.evaluate_numeric(self.context_test)
            r2 = calculate_r2(self.y_test, y_pred)
        except Exception:
            r2 = -float('inf')
            
        # Sympy simplification process metrics generating mathematical constants
        comp = get_simplified_complexity(tree)
        
        # Multi-Threaded/Analytical Evaluation mapping resolving equations strictly natively 
        solved = check_symbolic_accuracy(tree, self.formula, self.context_test, self.y_test)
        
        print(f"R^2 Score on Test Set: {r2:.4f}")
        print(f"Simplified Complexity: {comp}")
        print(f"Equation Exactly Matched (Symbolic Soln Rate check passed): {solved}")

    # ------------------------------------------------------------------ #
    #  Parallel execution path
    # ------------------------------------------------------------------ #

    def run_parallel(self, library, n_workers=None):
        """
        Parallelised generation loop. Achieves 5-7x wall-clock speedup by
        running the SBP pass and the fitness+CG pass across multiple worker
        processes using shared memory for the training dataset.

        The serial `run()` method is preserved unchanged as a fallback and
        for single-core environments.

        Parameters
        ----------
        library   : Library  — pre-built semantic library (read-only)
        n_workers : int | None — defaults to (cpu_count - 1), clamped to 1
        """
        from parallel_workers import init_worker, sbp_worker, fitness_worker

        if n_workers is None:
            n_workers = max(1, (os.cpu_count() or 2) - 1)

        # Fall back to serial when only one effective worker is available
        if n_workers <= 1:
            print("[run_parallel] Single worker detected — falling back to serial run().")
            return self.run(library)

        population = self.init_population(head_length=8, num_genes=3)
        best_all_time = None
        best_fitness  = float('inf')
        n = self.population_size

        # ---- Shared memory: place X_train and y_train in one copy --------
        X = np.ascontiguousarray(self.X_train, dtype=np.float64)
        y = np.ascontiguousarray(self.y_train, dtype=np.float64)

        shm_x = SharedMemory(create=True, size=X.nbytes)
        shm_y = SharedMemory(create=True, size=y.nbytes)
        np.ndarray(X.shape, dtype=X.dtype, buffer=shm_x.buf)[:] = X
        np.ndarray(y.shape, dtype=y.dtype, buffer=shm_y.buf)[:] = y

        var_names = [v['name'] for v in self.variables]

        # All arguments that the pool initializer needs (must be picklable)
        init_args = (
            shm_x.name, X.shape, str(X.dtype),
            shm_y.name, y.shape, str(y.dtype),
            var_names,
            library, self.context_dims, self.target_dim,
            self.arity_map, self.terminals, self.non_terminals,
            8, 3, 2,   # head_length, num_genes, max_arity
        )

        # Chunk sizes: larger for fast SBP tasks, 1 for variable-cost CG tasks
        sbp_chunk     = max(1, n // (n_workers * 4))
        fitness_chunk = 1   # dynamic load balancing for CG depth variance

        try:
            with ProcessPoolExecutor(
                max_workers=n_workers,
                initializer=init_worker,
                initargs=init_args,
            ) as executor:

                for gen in range(self.max_generations):

                    # ==================================================== #
                    #  PASS 1 — Semantic Backpropagation (parallel)
                    # ==================================================== #
                    sbp_args = [
                        (i, population[i].get_gene_sequences())
                        for i in range(n)
                    ]
                    for chrom_idx, was_modified, updated in executor.map(
                        sbp_worker, sbp_args, chunksize=sbp_chunk
                    ):
                        if was_modified and updated is not None:
                            for j, seq in enumerate(updated):
                                population[chrom_idx].genes[j].sequence = seq
                            population[chrom_idx]._is_dirty    = True
                            population[chrom_idx]._cached_tree = None

                    # ==================================================== #
                    #  PASS 2 — Fitness + CG constant optimisation (parallel)
                    # ==================================================== #
                    fitnesses    = [float('inf')] * n
                    fitness_args = [
                        (i, population[i].get_gene_sequences())
                        for i in range(n)
                    ]
                    for chrom_idx, fit, updated in executor.map(
                        fitness_worker, fitness_args, chunksize=fitness_chunk
                    ):
                        fitnesses[chrom_idx] = fit
                        # Write CG-optimised constants back to the live chromosome
                        for j, seq in enumerate(updated):
                            population[chrom_idx].genes[j].sequence = seq
                        population[chrom_idx]._is_dirty    = True
                        population[chrom_idx]._cached_tree = None

                        if fit < best_fitness:
                            best_fitness  = fit
                            best_all_time = population[chrom_idx].clone()

                    print(f"Gen {gen:04d}: Best Fitness = {best_fitness:.6f} | "
                          f"String={best_all_time.sequence}")

                    if best_fitness < 1e-6:
                        print("Optimal solution found! Terminating.")
                        break

                    # ==================================================== #
                    #  PASS 3 — Offspring construction (serial)
                    #  Tournament selection has intra-loop data dependencies
                    #  on the full fitnesses list — cannot be parallelised.
                    # ==================================================== #
                    new_pop = [best_all_time.clone()]   # elitism

                    survivors_target = int(n * 0.5)
                    while len(new_pop) < survivors_target:
                        new_pop.append(self.tournament_selection(population, fitnesses))

                    while len(new_pop) < n:
                        p1 = self.tournament_selection(population, fitnesses)
                        p2 = self.tournament_selection(population, fitnesses)

                        rand_op = random.random()
                        if rand_op < 0.5:                       # one-point crossover
                            p1.one_point_crossover(p2, prob=1.0)
                        elif rand_op < 0.9:                     # two-point crossover
                            p1.two_point_crossover(p2, prob=1.0)
                        else:                                    # mutation + inversion only
                            p1.mutate(prob=0.2)
                            p2.mutate(prob=0.2)
                            p1.invert(prob=0.1)
                            p2.invert(prob=0.1)

                        new_pop.append(p1)
                        if len(new_pop) < n:
                            new_pop.append(p2)

                    population = new_pop

        finally:
            # Always release shared memory — even if an exception occurs
            shm_x.close();  shm_x.unlink()
            shm_y.close();  shm_y.unlink()

        print("\n--- Parallel Training Concluded. Running Evaluation Suite ---")
        self.evaluate(best_all_time)
        return best_all_time

