"""
Physical Dimension Vector Algebra
===================================
Implements the 7-component SI dimension vector representation and the
transformation rules from Table 1, Table 4, and Appendix C.1 of
Reissmann et al. (2025).

Vector positions:
    [0] Mass       (kg)
    [1] Length     (m)
    [2] Time      (s)
    [3] Temperature (K)
    [4] Current    (A)
    [5] Amount     (mol)
    [6] Luminosity (cd)

Distance metric (Equation 1):
    d_φ(φ_a, φ_b) = (1/7) * Σ( (φ_a - φ_b)² )
"""

import numpy as np

N_SI_DIMS = 7


class Dimension:
    """Immutable 7-component SI dimension vector."""

    __slots__ = ('vector',)

    def __init__(self, vector):
        if len(vector) != N_SI_DIMS:
            raise ValueError(f"Dimension vector must have {N_SI_DIMS} elements, got {len(vector)}")
        self.vector = np.array(vector, dtype=float)

    # ---- Arithmetic operators (for convenient expression building) ----

    def __add__(self, other):
        """Dimensional addition: requires matching dimensions (Table 1 row 1)."""
        if not np.allclose(self.vector, other.vector):
            raise ValueError("Dimensions must match for addition")
        return Dimension(self.vector.copy())

    def __sub__(self, other):
        """Dimensional subtraction: requires matching dimensions (Table 1 row 2)."""
        if not np.allclose(self.vector, other.vector):
            raise ValueError("Dimensions must match for subtraction")
        return Dimension(self.vector.copy())

    def __mul__(self, other):
        """Dimensional multiplication: pointwise addition (Table 1 row 3)."""
        return Dimension(self.vector + other.vector)

    def __truediv__(self, other):
        """Dimensional division: pointwise subtraction (Table 1 row 4)."""
        return Dimension(self.vector - other.vector)

    def __pow__(self, power):
        """c = a^n  =>  φ_c = n * φ_a  (Table 1 row 5)."""
        return Dimension(self.vector * power)

    def root(self):
        """c = √a  =>  φ_c = φ_a / 2  (Table 1 row 6)."""
        return Dimension(self.vector / 2.0)

    # ---- Distance metric (Equation 1) ----

    def distance(self, other):
        """
        Equation 1:  d_φ(φ_a, φ_b) = (1/7) * Σ( (φ_a - φ_b)² )

        This is the mean squared element-wise difference, NOT the
        Euclidean L2-norm.
        """
        diff = self.vector - other.vector
        return np.sum(diff ** 2) / N_SI_DIMS

    # ---- Helpers ----

    @staticmethod
    def dimensionless():
        return Dimension(np.zeros(N_SI_DIMS))

    def is_dimensionless(self):
        return np.allclose(self.vector, 0.0)

    def __eq__(self, other):
        if not isinstance(other, Dimension):
            return NotImplemented
        return np.allclose(self.vector, other.vector)

    def __hash__(self):
        return hash(tuple(np.round(self.vector, 10)))

    def __repr__(self):
        return f"Dimension({list(self.vector)})"


# ====================================================================== #
#  Forward & Backward rules  (Table 1, Algorithm 2, Algorithm 3)
# ====================================================================== #

class DimensionRules:
    """Static methods implementing every row of Table 1 in both directions."""

    # ------------------------------------------------------------------ #
    #  Addition / Subtraction  (Table 1, rows 1-2)
    # ------------------------------------------------------------------ #

    @staticmethod
    def forward_add(dim_a, dim_b):
        """c = a + b  =>  φ_c := φ_a = φ_b  (entries must match)."""
        if not np.allclose(dim_a.vector, dim_b.vector):
            raise ValueError("Dimensions must match for addition")
        return Dimension(dim_a.vector.copy())

    @staticmethod
    def backward_add(dim_c):
        """φ_a := φ_c,  φ_b := φ_c."""
        return Dimension(dim_c.vector.copy()), Dimension(dim_c.vector.copy())

    @staticmethod
    def forward_sub(dim_a, dim_b):
        """c = a − b  =>  φ_c := φ_a = φ_b  (entries must match)."""
        if not np.allclose(dim_a.vector, dim_b.vector):
            raise ValueError("Dimensions must match for subtraction")
        return Dimension(dim_a.vector.copy())

    @staticmethod
    def backward_sub(dim_c):
        """φ_a := φ_c,  φ_b := φ_c."""
        return Dimension(dim_c.vector.copy()), Dimension(dim_c.vector.copy())

    # ------------------------------------------------------------------ #
    #  Multiplication  (Table 1 row 3, Algorithm 2)
    # ------------------------------------------------------------------ #

    @staticmethod
    def forward_mul(dim_a, dim_b):
        """c = a * b  =>  φ_c := φ_a + φ_b  (pointwise addition)."""
        return Dimension(dim_a.vector + dim_b.vector)

    @staticmethod
    def backward_mul(dim_c, dim_a=None, dim_b=None):
        """
        Algorithm 2 – Backward multiplication rule.

        Given the target dimension φ_c of the product c = a * b:
          - If φ_b is known:  φ_a = φ_c − φ_b
          - If φ_a is known:  φ_b = φ_c − φ_a
        Exactly one of dim_a / dim_b must be provided.
        """
        if dim_b is not None and dim_a is None:
            return Dimension(dim_c.vector - dim_b.vector)
        elif dim_a is not None and dim_b is None:
            return Dimension(dim_c.vector - dim_a.vector)
        else:
            raise ValueError("Provide exactly one of dim_a or dim_b")

    # ------------------------------------------------------------------ #
    #  Division  (Table 1 row 4, Algorithm 3)
    # ------------------------------------------------------------------ #

    @staticmethod
    def forward_div(dim_a, dim_b):
        """c = a / b  =>  φ_c := φ_a − φ_b  (pointwise subtraction)."""
        return Dimension(dim_a.vector - dim_b.vector)

    @staticmethod
    def backward_div(dim_c, dim_a=None, dim_b=None):
        """
        Algorithm 3 – Backward division rule.

        Given the target dimension φ_c of the quotient c = a / b:
          - If φ_b is known:  φ_a = φ_c + φ_b   (because φ_c = φ_a − φ_b)
          - If φ_a is known:  φ_b = φ_a − φ_c   (rearranging φ_c = φ_a − φ_b)
        """
        if dim_b is not None and dim_a is None:
            return Dimension(dim_c.vector + dim_b.vector)
        elif dim_a is not None and dim_b is None:
            return Dimension(dim_a.vector - dim_c.vector)
        else:
            raise ValueError("Provide exactly one of dim_a or dim_b")

    # ------------------------------------------------------------------ #
    #  Power / Square  (Table 1 row 5)
    # ------------------------------------------------------------------ #

    @staticmethod
    def forward_pow(dim_a, n):
        """c = a^n  =>  φ_c := n * φ_a."""
        return Dimension(dim_a.vector * n)

    @staticmethod
    def backward_pow(dim_c, n):
        """c = a^n  =>  φ_a := φ_c / n."""
        if n == 0:
            return Dimension.dimensionless()
        return Dimension(dim_c.vector / n)

    @staticmethod
    def forward_sq(dim_a):
        """c = a²  =>  φ_c := 2 * φ_a  (unary square, fixed n=2)."""
        return Dimension(dim_a.vector * 2.0)

    @staticmethod
    def backward_sq(dim_c):
        """c = a²  =>  φ_a := φ_c / 2  (unary square, fixed n=2)."""
        return Dimension(dim_c.vector / 2.0)

    # ------------------------------------------------------------------ #
    #  Square Root  (Table 1 row 6)
    # ------------------------------------------------------------------ #

    @staticmethod
    def forward_root(dim_a):
        """c = √a  =>  φ_c := φ_a / 2."""
        return Dimension(dim_a.vector / 2.0)

    @staticmethod
    def backward_root(dim_c):
        """c = √a  =>  φ_a := 2 * φ_c."""
        return Dimension(dim_c.vector * 2.0)

    # ------------------------------------------------------------------ #
    #  Trigonometric  (Table 1 row 7)
    # ------------------------------------------------------------------ #

    @staticmethod
    def forward_trig(dim_a):
        """
        c = sin(a) / cos(a)  =>  φ_c := 0 * φ_a  (result dimensionless).
        Input MUST be dimensionless.
        """
        if not dim_a.is_dimensionless():
            raise ValueError("Input to trigonometric function must be dimensionless")
        return Dimension.dimensionless()

    @staticmethod
    def backward_trig(dim_c):
        """sin/cos backward: input must be dimensionless  =>  φ_a := [0]."""
        return Dimension.dimensionless()

    # ------------------------------------------------------------------ #
    #  Logarithmic / Exponential  (Table 1 row 8)
    # ------------------------------------------------------------------ #

    @staticmethod
    def forward_log_exp(dim_a):
        """
        c = log(a) / exp(a)  =>  φ_c := 0 * φ_a  (result dimensionless).
        Input MUST be dimensionless.
        """
        if not dim_a.is_dimensionless():
            raise ValueError("Input to log/exp must be dimensionless")
        return Dimension.dimensionless()

    @staticmethod
    def backward_log_exp(dim_c):
        """log/exp backward: input must be dimensionless  =>  φ_a := [0]."""
        return Dimension.dimensionless()
