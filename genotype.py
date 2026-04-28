import random


class Gene:
    """
    A single GEP gene with head and tail regions.
    
    Head: may contain both terminal and non-terminal symbols.
    Tail: exclusively terminal symbols.
    Tail length = head * (max_arity - 1) + 1, guaranteeing that even
    the worst-case tree (all max-arity operators in head) can always
    be completed with terminals from the tail.
    """
    def __init__(self, head_length, non_terminals, terminals, max_arity=2, sequence=None):
        self.head_length = head_length
        self.max_arity = max_arity
        # Standard GEP formula: tail = h*(n-1)+1 where n = max arity
        self.tail_length = head_length * (max_arity - 1) + 1
        self.length = self.head_length + self.tail_length
        self.non_terminals = non_terminals
        self.terminals = terminals

        if sequence is not None:
            self.sequence = list(sequence)
        else:
            seq = []
            for _ in range(self.head_length):
                seq.append(random.choice(non_terminals + terminals))
            for _ in range(self.tail_length):
                seq.append(random.choice(terminals))
            self.sequence = seq

    def mutate_position(self):
        """Flip a single random position respecting head/tail boundary."""
        pos = random.randint(0, self.length - 1)
        if pos < self.head_length:
            self.sequence[pos] = random.choice(self.non_terminals + self.terminals)
        else:
            self.sequence[pos] = random.choice(self.terminals)

    def invert_head(self):
        """Reverse a random contiguous segment strictly within the head."""
        if self.head_length > 1:
            start = random.randint(0, self.head_length - 2)
            end = random.randint(start + 1, self.head_length - 1)
            self.sequence[start:end + 1] = self.sequence[start:end + 1][::-1]

    def clone(self):
        return Gene(self.head_length, self.non_terminals, self.terminals,
                     self.max_arity, self.sequence)

    def __repr__(self):
        return f"Gene({self.sequence})"


class Chromosome:
    """
    Multi-gene GEP chromosome (default 3 genes, linked by addition).
    
    Paper Table 2:  Number of genes = 3,  Head length = 8
    Genome layout:  [Gene0_head|Gene0_tail | Gene1_head|Gene1_tail | Gene2_head|Gene2_tail]

    Genetic operators work on the flat genome (concatenation of all gene
    sequences).  Since every chromosome in the population shares identical
    structure, swapping segments at the same absolute positions between two
    parents always preserves head/tail validity.
    """
    def __init__(self, head_length, non_terminals, terminals,
                 num_genes=3, max_arity=2, genes=None):
        self.head_length = head_length
        self.num_genes = num_genes
        self.max_arity = max_arity
        self.non_terminals = non_terminals
        self.terminals = terminals

        self._cached_tree = None
        self._is_dirty = True

        if genes is not None:
            self.genes = [g.clone() for g in genes]
        else:
            self.genes = [
                Gene(head_length, non_terminals, terminals, max_arity)
                for _ in range(num_genes)
            ]

    # ---------- genome helpers ----------

    @property
    def gene_length(self):
        """Length of a single gene."""
        return self.genes[0].length

    @property
    def genome_length(self):
        """Total length across all genes."""
        return self.gene_length * self.num_genes

    @property
    def sequence(self):
        """Flat genome: concatenation of all gene sequences."""
        return [sym for gene in self.genes for sym in gene.sequence]

    @sequence.setter
    def sequence(self, flat_seq):
        """Distribute a flat sequence back into individual genes."""
        gl = self.gene_length
        for i, gene in enumerate(self.genes):
            gene.sequence = list(flat_seq[i * gl : (i + 1) * gl])
        self._is_dirty = True

    def get_gene_sequences(self):
        """Return a list of individual gene sequences (copies)."""
        return [gene.sequence[:] for gene in self.genes]

    def mark_dirty(self):
        self._is_dirty = True
        self._cached_tree = None

    # ---------- genetic operators ----------

    def mutate(self, prob=0.2):
        """
        Mutation operator (prob: 0.2).
        Flips 1-2 random positions across the genome respecting
        per-gene head/tail boundaries.
        """
        if random.random() < prob:
            num_mutations = random.randint(1, max(1, self.genome_length // 10))
            for _ in range(num_mutations):
                gene = random.choice(self.genes)
                gene.mutate_position()
            self.mark_dirty()

    def invert(self, prob=0.1):
        """
        Inversion (prob: 0.1).
        Reverses a random contiguous segment within one gene's head.
        """
        if random.random() < prob:
            gene = random.choice(self.genes)
            gene.invert_head()
            self.mark_dirty()

    def one_point_crossover(self, other, prob=0.5):
        """One-point crossover on the flat genome (prob: 0.5)."""
        if random.random() < prob:
            gl = self.genome_length
            point = random.randint(1, gl - 1)
            s1, s2 = self.sequence, other.sequence
            self.sequence  = s1[:point] + s2[point:]
            other.sequence = s2[:point] + s1[point:]
            self.mark_dirty()
            other.mark_dirty()

    def two_point_crossover(self, other, prob=0.4):
        """Two-point crossover on the flat genome (prob: 0.4)."""
        if random.random() < prob:
            gl = self.genome_length
            if gl > 2:
                p1 = random.randint(1, gl - 2)
                p2 = random.randint(p1 + 1, gl - 1)
                s1, s2 = self.sequence, other.sequence
                self.sequence  = s1[:p1] + s2[p1:p2] + s1[p2:]
                other.sequence = s2[:p1] + s1[p1:p2] + s2[p2:]
                self.mark_dirty()
                other.mark_dirty()

    def gene_crossover(self, other, prob=0.3):
        """Swap an entire gene between two chromosomes."""
        if random.random() < prob:
            idx = random.randint(0, self.num_genes - 1)
            self.genes[idx], other.genes[idx] = other.genes[idx].clone(), self.genes[idx].clone()
            self.mark_dirty()
            other.mark_dirty()

    # ---------- utilities ----------

    def clone(self):
        return Chromosome(self.head_length, self.non_terminals, self.terminals,
                          self.num_genes, self.max_arity, self.genes)

    def __str__(self):
        parts = [str(g.sequence) for g in self.genes]
        return "Chromosome(" + " | ".join(parts) + ")"

    def __repr__(self):
        return str(self)
