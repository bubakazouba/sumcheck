"""Tests for verifier_matmult3.Verifier on Problem 3 of the starter task:
A = [0, 1, ..., m-1] is a single row and every column of B is one-hot, so
C = AB is the row of (zero-based) hot indices."""

import itertools
import unittest
from unittest import mock

import galois

from counter import OpCounter
from field_element import FieldElement
from matrix_helpers import Matrix
from prover1mat_mult import Prover1MatMult
from prover3mat_mult import Prover3MatMult
from test_prover_mat_mult import (
    bent_round_prover,
    consistent_wrong_C_cheater,
    wrong_C_prover,
)
from univariate_polynomial import UnivariatePolynomial
from verifier_matmul import MatMultProver
from verifier_matmul import Verifier as ReferenceVerifier
from verifier_matmult3 import Verifier

F = galois.GF(1031)

# the generic prover is included so a failure can be pinned on one side
PROVERS: list[type[MatMultProver]] = [Prover1MatMult, Prover3MatMult]

# (m, hot indices), zero-based; p = len(hot indices)
INSTANCES: list[tuple[int, list[int]]] = [
    (4, [2, 1]),
    (8, [0, 7]),  # first and last row
    (8, [5, 5]),  # both columns share an index
    (8, [0, 0]),  # C is all zero
    (16, [3, 9, 14, 6]),
    (16, [1, 2, 0, 3]),  # second half of B is all zero
    (16, [8, 15, 12, 8]),  # first half of B is all zero
]


def _fe(v: int) -> FieldElement:
    return FieldElement(F, v)


def _instance(m: int, hot: list[int]) -> tuple[Matrix, Matrix]:
    A = [[_fe(j) for j in range(m)]]
    B = [[_fe(int(j == s)) for s in hot] for j in range(m)]
    return A, B


def _weighted_cost(counter: OpCounter) -> int:
    return 5 * counter["mul"] + counter["add"]


def _fixed_challenges():
    """Same challenge every time, so rejection never depends on luck (a
    challenge of 0 or 1 can hide a cheat: that is the soundness error)."""
    return mock.patch.object(F, "Random", return_value=F(7))


class TestCompleteness(unittest.TestCase):
    def test_accepts_honest_prover(self):
        for prover, (m, hot) in itertools.product(PROVERS, INSTANCES):
            with self.subTest(prover=prover.__name__, m=m, hot=hot):
                A, B = _instance(m, hot)
                result = Verifier(F, A, B).execute_matmult_check_protocol(prover)
                self.assertEqual(result, [[_fe(s) for s in hot]])

    def test_accepts_every_pair_of_indices(self):
        m = 4
        for hot in itertools.product(range(m), repeat=2):
            with self.subTest(hot=hot):
                A, B = _instance(m, list(hot))
                result = Verifier(F, A, B).execute_matmult_check_protocol(
                    Prover3MatMult
                )
                self.assertEqual(result, [[_fe(s) for s in hot]])


class TestSoundness(unittest.TestCase):
    def _assert_rejected(self, prover: type[MatMultProver], m: int, hot: list[int]):
        A, B = _instance(m, hot)
        with _fixed_challenges():
            result = Verifier(F, A, B).execute_matmult_check_protocol(prover)
        self.assertIsNone(result)

    def test_fixed_challenges_accept_honest_prover(self):
        # control: the rejections below come from the cheating, not from the mock
        for prover, (m, hot) in itertools.product(PROVERS, INSTANCES):
            with self.subTest(prover=prover.__name__, m=m, hot=hot):
                A, B = _instance(m, hot)
                with _fixed_challenges():
                    result = Verifier(F, A, B).execute_matmult_check_protocol(prover)
                self.assertEqual(result, [[_fe(s) for s in hot]])

    def test_rejects_cheating_provers(self):
        cheaters = [wrong_C_prover, bent_round_prover, consistent_wrong_C_cheater]
        for make, prover, (m, hot) in itertools.product(cheaters, PROVERS, INSTANCES):
            cheater = make(prover)
            with self.subTest(prover=cheater.__name__, m=m, hot=hot):
                self._assert_rejected(cheater, m, hot)

    def test_rejects_wrong_index_in_any_column(self):
        hot = [3, 9, 14, 6]
        for column in range(len(hot)):

            class WrongColumn(Prover3MatMult):
                def compute_C(self) -> Matrix:
                    C = super().compute_C()
                    C[0][column] = C[0][column] + _fe(1)
                    return C

            with self.subTest(column=column):
                self._assert_rejected(WrongColumn, 16, hot)

    def test_rejects_wrong_shape_C(self):
        class ExtraColumn(Prover3MatMult):
            def compute_C(self) -> Matrix:
                return [row + [_fe(0)] for row in super().compute_C()]

        class ExtraRow(Prover3MatMult):
            def compute_C(self) -> Matrix:
                C = super().compute_C()
                return C + C

        for prover in (ExtraColumn, ExtraRow):
            with self.subTest(prover=prover.__name__):
                self._assert_rejected(prover, 8, [2, 5])

    def test_rejects_bad_polynomial_in_later_round(self):
        # m = 16 has 4 rounds; round 1 is covered by bent_round_prover
        for bad_round in (2, 3, 4):

            class BentLater(Prover3MatMult):
                round = 1

                def compute_univariate_polynomial_next(
                    self, r: FieldElement
                ) -> UnivariatePolynomial:
                    g = super().compute_univariate_polynomial_next(r)
                    self.round += 1
                    if self.round != bad_round:
                        return g
                    c, b, a = g.coefficients
                    return UnivariatePolynomial(F, [c, b + _fe(1), a])

            with self.subTest(round=bad_round):
                self._assert_rejected(BentLater, 16, [3, 9, 14, 6])

    def test_rejects_degree_three_polynomial(self):
        # adds X^3 - X, which is 0 at X = 0 and X = 1, so g(0) + g(1) still
        # matches: only the degree check can catch it in that round
        def raised(g: UnivariatePolynomial) -> UnivariatePolynomial:
            c, b, a = g.coefficients
            return UnivariatePolynomial(F, [c, b - _fe(1), a, _fe(1)])

        class CubicFirst(Prover3MatMult):
            later_calls = 0

            def compute_univariate_polynomial(self) -> UnivariatePolynomial:
                return raised(super().compute_univariate_polynomial())

            def compute_univariate_polynomial_next(
                self, r: FieldElement
            ) -> UnivariatePolynomial:
                type(self).later_calls += 1
                return super().compute_univariate_polynomial_next(r)

        self._assert_rejected(CubicFirst, 8, [2, 5])
        self.assertEqual(CubicFirst.later_calls, 0, "not rejected in round 1")


class TestOperationCounts(unittest.TestCase):
    def test_costs_no_more_than_reference_verifier(self):
        for m, hot in INSTANCES:
            with self.subTest(m=m, hot=hot):
                A, B = _instance(m, hot)
                verifier, reference = Verifier(F, A, B), ReferenceVerifier(F, A, B)
                with _fixed_challenges():
                    for v in (verifier, reference):
                        self.assertIsNotNone(
                            v.execute_matmult_check_protocol(Prover3MatMult)
                        )
                self.assertGreater(_weighted_cost(verifier.counter), 0)
                self.assertLessEqual(
                    _weighted_cost(verifier.counter), _weighted_cost(reference.counter)
                )


if __name__ == "__main__":
    unittest.main()
