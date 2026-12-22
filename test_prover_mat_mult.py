import unittest
from unittest import mock

import galois

from counter import OpCounter

from field_element import Field, FieldElement
from matrix_helpers import Matrix
from multilinear_polynomial import MultilinearPolynomial
from prover1mat_mult import Prover1MatMult
from prover2mat_mult import Prover2MatMult
from univariate_polynomial import UnivariatePolynomial
from verifier_matmul import MatMultProver, Verifier

# the field these tests run in (same as the other test files)
F = galois.GF(1031)

# Every test below runs once per prover in this list. Add a new MatMult prover
# here and it gets the whole suite.
class Prover2MatMult10Bits(Prover2MatMult):
    # test entries are < 2^10 (see _random_matrix) and 1031 > 2^10 - 1; the verifier builds provers as (F, A, B)
    def __init__(self, F: Field, A: Matrix, B: Matrix) -> None:
        super().__init__(F, A, B, num_bits=10)


PROVERS: list[type[MatMultProver]] = [Prover1MatMult, Prover2MatMult10Bits]


def _fe(v: int) -> FieldElement:
    return FieldElement(F, v)


def _random_matrix(n: int) -> Matrix:
    return [
        # entries < 2^10 so Prover2MatMult10Bits can read them in 10 bits
        [FieldElement(F, int(F.Random()) % 2**10) for _ in range(2**n)] for _ in range(2**n)
    ]


def _random_point(n: int) -> list[FieldElement]:
    return [FieldElement.random(F) for _ in range(n)]


def _naive_product(A: Matrix, B: Matrix) -> Matrix:
    """C[i][j] = sum_k A[i][k] * B[k][j], written out directly as the reference."""
    size = len(A)
    C: Matrix = []
    for i in range(size):
        row: list[FieldElement] = []
        for j in range(size):
            acc = _fe(0)
            for k in range(size):
                acc = acc + A[i][k] * B[k][j]
            row.append(acc)
        C.append(row)
    return C


def _bent(g: UnivariatePolynomial, error: FieldElement) -> UnivariatePolynomial:
    """g(X) + error*X as a NEW polynomial (bending g in place would also corrupt
    the prover's own state, since it keeps the g_j it returned)."""
    co = list(g.coefficients)
    co[1] = co[1] + error
    return UnivariatePolynomial(g.F, co)


class _Wrapped:
    """Wraps an honest MatMult prover of class `base` and forwards everything to it.
    The cheaters below override only the messages they lie about."""

    base: type[MatMultProver]

    def __init__(self, F: Field, A: Matrix, B: Matrix) -> None:
        self.F = F
        self.inner = self.base(F, A, B)

    @property
    def counter(self) -> OpCounter:
        return self.inner.counter

    def compute_C(self) -> Matrix:
        return self.inner.compute_C()

    def compute_sum(self, r1: list[FieldElement], r2: list[FieldElement]) -> FieldElement:
        return self.inner.compute_sum(r1, r2)

    def compute_univariate_polynomial(self) -> UnivariatePolynomial:
        return self.inner.compute_univariate_polynomial()

    def compute_univariate_polynomial_next(
        self, r: FieldElement
    ) -> UnivariatePolynomial:
        return self.inner.compute_univariate_polynomial_next(r)


def _wrong_C(C: Matrix) -> Matrix:
    """C with one entry changed (C[0][0] + 1)."""
    bad = [list(row) for row in C]
    bad[0][0] = bad[0][0] + _fe(1)
    return bad


def wrong_C_prover(base: type[MatMultProver]) -> type[MatMultProver]:
    """Claims a wrong C, but runs the honest sumcheck for the true AB.
    Caught at the first check: H != MLE(C)(r1, r2)."""

    class WrongC(_Wrapped):
        def compute_C(self) -> Matrix:
            return _wrong_C(super().compute_C())

    WrongC.base = base
    WrongC.__name__ = f"WrongC[{base.__name__}]"
    return WrongC


def bent_round_prover(base: type[MatMultProver]) -> type[MatMultProver]:
    """Honest C and H, but sends g_1(X) + X. Caught by g_1(0) + g_1(1) != H."""

    class Bent(_Wrapped):
        def compute_univariate_polynomial(self) -> UnivariatePolynomial:
            return _bent(super().compute_univariate_polynomial(), _fe(1))

    Bent.base = base
    Bent.__name__ = f"Bent[{base.__name__}]"
    return Bent


def consistent_wrong_C_cheater(base: type[MatMultProver]) -> type[MatMultProver]:
    """Claims a wrong C' and keeps every message consistent with it:
    H' = MLE(C')(r1, r2) (so the first check passes), then bends each g_j by the
    running error so every round check passes. Only the final check
    g_n(s_n) == A(r1, s) B(s, r2), which the verifier computes itself, catches it."""

    class Cheater(_Wrapped):
        error: FieldElement

        def compute_C(self) -> Matrix:
            self.C_bad = _wrong_C(super().compute_C())
            return self.C_bad

        def compute_sum(
            self, r1: list[FieldElement], r2: list[FieldElement]
        ) -> FieldElement:
            H = super().compute_sum(r1, r2)
            H_bad = MultilinearPolynomial(self.F, self.C_bad).evaluate(r1 + r2)
            self.error = H_bad - H
            return H_bad

        def compute_univariate_polynomial(self) -> UnivariatePolynomial:
            return _bent(super().compute_univariate_polynomial(), self.error)

        def compute_univariate_polynomial_next(
            self, r: FieldElement
        ) -> UnivariatePolynomial:
            g = super().compute_univariate_polynomial_next(r)
            self.error = self.error * r
            return _bent(g, self.error)

    Cheater.base = base
    Cheater.__name__ = f"Cheater[{base.__name__}]"
    return Cheater


CHEATERS = [wrong_C_prover, bent_round_prover, consistent_wrong_C_cheater]


class TestMatMultVerifier(unittest.TestCase):
    """End to end only: run the whole protocol through the Verifier and check its
    answer. An honest prover must get back C = AB; a cheating prover must get None."""

    def test_honest_prover_gets_C(self):
        for prover_class in PROVERS:
            for n in (1, 2, 3):
                with self.subTest(prover=prover_class.__name__, n=n):
                    A, B = _random_matrix(n), _random_matrix(n)
                    print("A,B=", A, B)
                    result = Verifier(F, A, B).execute_matmult_check_protocol(prover_class)
                    self.assertEqual(result, _naive_product(A, B))

    def test_honest_prover_known_2x2(self):
        # hand-checkable: AB = [[1*1 + 2*3, 2], [3, 1]] = [[7, 2], [3, 1]]
        A = [[_fe(1), _fe(2)], [_fe(0), _fe(1)]]
        B = [[_fe(1), _fe(0)], [_fe(3), _fe(1)]]
        expected = [[_fe(7), _fe(2)], [_fe(3), _fe(1)]]
        for prover_class in PROVERS:
            with self.subTest(prover=prover_class.__name__):
                result = Verifier(F, A, B).execute_matmult_check_protocol(prover_class)
                self.assertEqual(result, expected)

    def test_cheating_provers_get_None(self):
        # fix every challenge to 7 so the outcome does not depend on luck: a
        # challenge of 0 or 1 can hide a cheat, which is exactly the soundness error
        with mock.patch.object(F, "Random", return_value=F(7)):
            for prover_class in PROVERS:
                for make_cheater in CHEATERS:
                    for n in (1, 2, 3):
                        cheater = make_cheater(prover_class)
                        with self.subTest(prover=cheater.__name__, n=n):
                            A, B = _random_matrix(n), _random_matrix(n)
                            result = Verifier(F, A, B).execute_matmult_check_protocol(
                                cheater
                            )
                            self.assertIsNone(result)


if __name__ == "__main__":
    unittest.main()


class TestProver2MatMultField(unittest.TestCase):
    def test_rejects_small_characteristic(self):
        for field in (galois.GF(2**8), galois.GF(17), galois.GF(1021)):
            with self.subTest(field=field.name):
                M = [[FieldElement(field, 1)]]
                with self.assertRaises(AssertionError):
                    Prover2MatMult(field, M, M, num_bits=10)

    def test_accepts_large_prime_field(self):
        M = [[_fe(1)]]
        Prover2MatMult(F, M, M, num_bits=10)
