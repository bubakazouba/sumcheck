import random
import unittest

import galois

from counter import OpCounter
from field_element import FieldElement
from matrix_helpers import build_window_table, chunks_of, specialized_dot_product
from prover1mat_mult import Prover1MatMult
from prover2mat_mult import Prover2MatMult, choose_chunk_size, dense_counts, table_cost, window_cost


def side_counts(w_len, vectors):
    """Expected (mults, adds) for building one of L_A, L_B, by the option the prover picks."""
    k = choose_chunk_size(w_len, vectors, 10)
    if k is None:
        return dense_counts(vectors)
    return 0, window_cost(k, w_len, vectors, 10)


def expected_counts(A, B):
    n, m, p = len(A), len(B), len(B[0])
    d = m.bit_length() - 1
    columns = [[int(x) for x in col] for col in zip(*A)]
    rows = [[int(x) for x in row] for row in B]
    mA, aA = side_counts(n, columns)
    mB, aB = side_counts(p, rows)
    return n + p + 9*m//2 + 2*d - 12 + mA + mB, (n + p) + 13*m//2 + 3*d - 13 + aA + aB


class TestProblem2Counts(unittest.TestCase):
    def test_table_and_lookups_for_every_chunk_size(self):
        F = galois.GF(1031)
        w = FieldElement(F, 13)
        for k in range(1, 11):
            with OpCounter() as counter:
                table = build_window_table(w, k, 10)
            self.assertEqual(counter["add"], table_cost(k, 10))
            self.assertEqual(counter["mul"], 0)
            for x in range(1024):
                with self.subTest(k=k, x=x), OpCounter() as counter:
                    product = specialized_dot_product([table], [FieldElement(F, x)], k, 10)
                    self.assertEqual(int(product), (13*x) % 1031)
                    self.assertEqual(counter["mul"], 0)
                    self.assertEqual(counter["add"], max(0, sum(c != 0 for c in chunks_of(x, k, 10)) - 1))

    def test_prover_counts_and_messages(self):
        # Large field and fixed challenges avoid accidental 0/1 shortcuts in the runtime counter.
        F = galois.GF(65537)
        rng = random.Random(42)
        for n, m, p in [(2, 2, 2), (4, 8, 2), (2, 16, 4), (8, 32, 8),
                               (2, 256, 2), (4, 4, 4), (2, 1024, 2)]:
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
