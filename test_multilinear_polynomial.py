import itertools
import unittest

import galois
from galois import FieldArray

from counter import OpCounter
from field_element import FieldElement
from multilinear_polynomial import MultilinearPolynomial

# the field these tests run in; the expected strings below assume GF(1031)
F = galois.GF(1031)


def _poly(n: int, values: list[int]) -> MultilinearPolynomial:
    p = MultilinearPolynomial(F, [FieldElement(F, v) for v in values])
    assert p.n == n, "n derived from len(values) must match"
    return p


def _evaluate_from_coefficients(
    poly: MultilinearPolynomial, point: tuple[int, ...]
) -> FieldArray:
    """Sum the coefficients of every monomial that is 1 at a 0/1 point."""
    total = F(0)
    for m, coefficient in enumerate(poly.coefficients()):
        variables = [k for k in range(poly.n) if (m >> (poly.n - 1 - k)) & 1]
        if all(point[k] == 1 for k in variables):
            total = total + coefficient
    return total


class TestPrettyPrint(unittest.TestCase):
    def test_one_variable(self) -> None:
        # f(0) = 3, f(1) = 5  ->  3 + (5 - 3)*x1 = 3 + 2*x1
        self.assertEqual(_poly(1, [3, 5]).pretty_print(), "3 + 2*x1")

    def test_two_variables(self) -> None:
        # values are f(0,0), f(0,1), f(1,0), f(1,1); f = 1 - x1 + x1*x2 and -1 = 1030
        self.assertEqual(_poly(2, [1, 1, 0, 1]).pretty_print(), "1 + 1030*x1 + x1*x2")

    def test_single_variable_polynomials(self) -> None:
        self.assertEqual(_poly(2, [0, 0, 1, 1]).pretty_print(), "x1")
        self.assertEqual(_poly(2, [0, 1, 0, 1]).pretty_print(), "x2")

    def test_constant_and_zero(self) -> None:
        self.assertEqual(_poly(2, [7, 7, 7, 7]).pretty_print(), "7")
        self.assertEqual(_poly(2, [0, 0, 0, 0]).pretty_print(), "0")

    def test_coefficients_reproduce_values(self) -> None:
        """The printed polynomial takes the stored value at every hypercube point."""
        for n in (1, 2, 3, 4):
            values = [int(F.Random()) for _ in range(2**n)]
            poly = _poly(n, values)
            points = itertools.product((0, 1), repeat=n)  # x1 is the slowest-changing
            for expected, point in zip(values, points, strict=True):
                self.assertEqual(_evaluate_from_coefficients(poly, point), F(expected))

    def test_pretty_print_is_not_counted(self) -> None:
        poly = _poly(3, [1, 2, 3, 4, 5, 6, 7, 8])
        with OpCounter() as counts:
            poly.pretty_print()
        self.assertEqual(sum(counts.values()), 0)


if __name__ == "__main__":
    unittest.main()
