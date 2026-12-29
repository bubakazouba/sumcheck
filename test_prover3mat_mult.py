"""Prover3MatMult must not spend field operations on the zeros of L_B.

FieldElement(F, 0) == 0 is False (a FieldElement never equals a plain int), so a
zero check written against the int 0 silently never fires. The proof stays
correct and only the cost goes up, so these tests look at the work done."""

import unittest

import galois

from counter import OpCounter
from field_element import FieldElement
from prover3mat_mult import Prover3MatMult

F = galois.GF(1031)


def _fe(v: int) -> FieldElement:
    return FieldElement(F, v)


def _prover(
    m: int, hot: list[int], cls: type[Prover3MatMult] = Prover3MatMult
) -> Prover3MatMult:
    A = [[_fe(j) for j in range(m)]]
    B = [[_fe(int(j == s)) for s in hot] for j in range(m)]
    return cls(F, A, B)


class TestSkipsZeros(unittest.TestCase):
    def test_never_reads_L_A_where_L_B_is_zero(self):
        # every read of L_A costs an addition once alpha is non-zero
        reads: list[tuple[int, int, FieldElement]] = []

        class Spy(Prover3MatMult):
            def _get_L_A(self, d: int, j: int) -> FieldElement:
                reads.append((d, j, self.L_B[j]))
                return super()._get_L_A(d, j)

        prover = _prover(16, [3, 9, 14, 6], Spy)
        prover.compute_sum([], [_fe(7), _fe(11)])
        prover.compute_univariate_polynomial()
        for r in (5, 8, 13):
            prover.compute_univariate_polynomial_next(_fe(r))

        self.assertEqual({d for d, _, _ in reads}, {0, 1, 2, 3})  # all rounds ran
        wasted = [(d, j) for d, j, value in reads if value == _fe(0)]
        self.assertEqual(wasted, [], "(round, index) pairs read for a zero of L_B")

    def test_D_B_sum_is_cheaper_when_second_half_is_zero(self):
        prover = _prover(4, [0, 1])
        prover.L_B = [_fe(5), _fe(7), _fe(0), _fe(0)]
        before = OpCounter(prover.counter)
        total = prover.compute_and_sum_D_B()
        self.assertEqual(total, _fe(0) - _fe(12))
        # 5 + 7, then one negation; negating each entry separately would take 3
        self.assertEqual(prover.counter["add"] - before["add"], 2)
        self.assertEqual(prover.counter["mul"] - before["mul"], 0)


if __name__ == "__main__":
    unittest.main()
