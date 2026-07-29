"""Exact linear algebra over Fraction. No floats, ever."""
from fractions import Fraction as F
from typing import List

Vec = List[F]
Mat = List[List[F]]


def solve(A: Mat, b: Vec) -> Vec:
    """Solve A x = b exactly by Gauss-Jordan. Raises ValueError if singular."""
    n = len(A)
    if any(len(row) != n for row in A) or len(b) != n:
        raise ValueError("shape mismatch")
    M = [[F(x) for x in A[i]] + [F(b[i])] for i in range(n)]

    for col in range(n):
        piv = next((r for r in range(col, n) if M[r][col] != 0), None)
        if piv is None:
            raise ValueError(f"singular matrix at column {col}")
        M[col], M[piv] = M[piv], M[col]
        p = M[col][col]
        M[col] = [x / p for x in M[col]]
        for r in range(n):
            if r != col and M[r][col] != 0:
                f = M[r][col]
                M[r] = [a - f * c for a, c in zip(M[r], M[col])]
    return [M[i][n] for i in range(n)]
