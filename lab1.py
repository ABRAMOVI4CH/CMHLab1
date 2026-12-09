"""Laboratory 1: counts of y satisfying a**y == c (mod b).

The algorithms in the assignment explicitly compute powers.  In particular,
0**0 is 1, as in Python's modular pow.
"""

from __future__ import annotations

K = 500


def _validate(a: int, b: int, c: int) -> None:
    if not all(isinstance(v, int) for v in (a, b, c)):
        raise TypeError("a, b and c must be integers")
    if b < 2 or not (0 <= a < b and 0 <= c < b):
        raise ValueError("need b >= 2 and 0 <= a,c < b")


def _naive_power(a: int, y: int, b: int) -> int:
    residue = 1
    for _ in range(y):
        residue = residue * a % b
    return residue


def count_naive(a: int, b: int, c: int) -> int:
    _validate(a, b, c)
    return sum(_naive_power(a, y, b) == c for y in range(b))


def count_fastpow(a: int, b: int, c: int) -> int:
    _validate(a, b, c)
    return sum(pow(a, y, b) == c for y in range(b))


def count_iter(a: int, b: int, c: int) -> int:
    _validate(a, b, c)
    residue = 1
    count = 0
    for _ in range(b):
        count += residue == c
        residue = residue * a % b
    return count


def sparse_y(b: int, k: int = K) -> set[int]:
    if b < 2 or k < 2:
        raise ValueError("need b >= 2 and k >= 2")
    return {i * (b - 1) // (k - 1) for i in range(k)}


def count_sp_naive(a: int, b: int, c: int) -> int:
    _validate(a, b, c)
    return sum(_naive_power(a, y, b) == c for y in sparse_y(b))


def count_sp_fastpow(a: int, b: int, c: int) -> int:
    _validate(a, b, c)
    return sum(pow(a, y, b) == c for y in sparse_y(b))


def count_sp_iter(a: int, b: int, c: int) -> int:
    _validate(a, b, c)
    selected = sparse_y(b)
    residue = 1
    count = 0
    for y in range(b):
        if y in selected and residue == c:
            count += 1
        residue = residue * a % b
    return count


def neighbours(a: int, b: int, c: int) -> list[tuple[int, int, int]]:
    """Six requested perturbations (five at b=2)."""
    _validate(a, b, c)
    result = [((a + d) % b, b, c) for d in (-1, 1)]
    result += [(a, b, (c + d) % b) for d in (-1, 1)]
    for d in (-1, 1):
        new_b = b + d
        if new_b >= 2:
            result.append((a % new_b, new_b, c % new_b))
    return result


def sensitivity(
    point: tuple[int, int, int],
    neighbour: tuple[int, int, int],
    count=count_iter,
) -> float:
    """Regularized sensitivity with the actual wrapped coordinate change."""
    base = count(*point)
    changed = count(*neighbour)
    relative_parameter_change = max(
        abs(q - p) / max(abs(p), 1) for p, q in zip(point, neighbour)
    )
    if relative_parameter_change == 0:
        raise ValueError("identical points have undefined sensitivity")
    return abs(changed - base) / max(base, 1) / relative_parameter_change


def kappa_lab(point: tuple[int, int, int], count=count_iter) -> float:
    return max(sensitivity(point, q, count) for q in neighbours(*point))
