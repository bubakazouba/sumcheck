import random
import unittest

import galois

from counter import OpCounter
from field_element import FieldElement
from matrix_helpers import specialized_dot_product
from prover1mat_mult import Prover1MatMult
from prover2mat_mult import Prover2MatMult


def terms(x):
    h = int(x).bit_count()
    return min(h, 12 - h)


def expected_counts(A, B):
    n, m, p = len(A), len(B), len(B[0])
    d = m.bit_length() - 1
    S = sum(max(0, sum(map(terms, v)) - 1) for v in [*zip(*A), *B])
    return n + p + 9*m//2 + 2*d - 12, 11*(n+p) + S + 13*m//2 + 3*d - 13


class TestProblem2Counts(unittest.TestCase):
    def test_all_ten_bit_values(self):
        F = galois.GF(1031)
        w = FieldElement(F, 13)
        prover = Prover2MatMult(F, [[w]], [[w]], 10)
        table = prover.build_doubling_table([w])
        self.assertEqual(prover.counter, {"add": 10})
        for x in range(1024):
            with self.subTest(x=x), OpCounter() as counter:
                product = specialized_dot_product(table, [FieldElement(F, x)], 10)
                self.assertEqual(int(product), (13*x) % 1031)
                self.assertEqual(counter["mul"], 0)
                self.assertEqual(counter["add"], max(0, terms(x)-1))

    def test_prover_counts_and_messages(self):
        # Fixed inputs avoid accidental 0/1 shortcuts in the runtime counter.
        F = galois.GF(65537)
        rng = random.Random(42)
        for n, m, p in [(2, 2, 2), (4, 8, 2), (2, 16, 4), (8, 32, 8)]:
            with self.subTest(n=n, m=m, p=p):
                def matrix(rows, cols):
                    return [[FieldElement(F, rng.randrange(1024)) for _ in range(cols)]
                            for _ in range(rows)]

                A, B = matrix(n, m), matrix(m, p)
                prover = Prover2MatMult(F, A, B, 10)
                dense = Prover1MatMult(F, A, B)
                r = [FieldElement(F, 17+i) for i in range(n.bit_length()-1)]
                c = [FieldElement(F, 31+i) for i in range(p.bit_length()-1)]
                self.assertEqual(prover.compute_sum(r, c), dense.compute_sum(r, c))
                self.assertEqual(prover.compute_univariate_polynomial().coefficients,
                                 dense.compute_univariate_polynomial().coefficients)
                for i in range(m.bit_length()-2):
                    challenge = FieldElement(F, 47+i)
                    self.assertEqual(prover.compute_univariate_polynomial_next(challenge).coefficients,
                                     dense.compute_univariate_polynomial_next(challenge).coefficients)
                M, A_count = expected_counts(A, B)
                self.assertEqual(prover.counter, {"mul": M, "add": A_count})
