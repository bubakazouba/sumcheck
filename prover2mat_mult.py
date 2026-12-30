from __future__ import annotations
from field_element import Field, FieldElement
from matrix_helpers import Matrix, get_jth_column, specialized_dot_product, build_w
from univariate_polynomial import UnivariatePolynomial
from prover1mat_mult import Prover1MatMult

# Same protocol as Prover1MatMult; inherits everything and overrides one method.
# CountedRole.__init_subclass__ wraps methods defined here too, so overrides are
# op-counted the same way (mark with @uncounted from counted_role to exclude one).
class Prover2MatMult(Prover1MatMult):
    def __init__(self, F: Field, A: Matrix, B: Matrix, num_bits: int) -> None:
        # entries are read as ints (int(A[i][k])), so F must be a numeric field
        # of characteristic 0 or > 2^(num_bits)-1
        assert F.degree == 1 and (F.characteristic == 0 or F.characteristic > 2**num_bits - 1), (
            "F must be a numeric field of characteristic 0 or > 2^(num_bits)-1"
        )
        self.F = F
        self.A = A  # A is an nxm matrix
        self.m = len(A[0])
        self.B = B  # B is an mxp matrix
        self.L_A: list[FieldElement] = []
        self.L_B: list[FieldElement] = []
        self.g_j: UnivariatePolynomial | None = None
        self.num_bits = num_bits
        assert len(A[0]) == len(B), "Inner dimensions of A and B must match"
        # TODO: assert that A,B have lengths,width that are some power of 2

    def build_doubling_table(self, v: list[FieldElement]):
        # compute a row for each element of v. row[i]=[v[i],2v[i],..,2^num_bits v[i]]
        table: list[list[FieldElement]] = []
        for i in range(len(v)):
            table.append([v[i]])
            for _ in range(self.num_bits):
                table[-1].append(table[-1][-1]+table[-1][-1])
        return table

    # ofc we claim that its MLE(C)(f_i,f_j)
    # e.g. MLE(C)(r0,r1,r2,c0,c1,c2) = (1-r0)(1-r1)...(1-c2)C(000,000) + (1-r0)...(1-c1)c2 C(000,001)...
    def compute_sum(self, r1: list[FieldElement], r2: list[FieldElement]):
        self.r1 = r1
        self.r2 = r2
        self.w_r1 = build_w(self.F, r1)
        self.w_r2 = build_w(self.F, r2)
        precomputed_w_r1_table = self.build_doubling_table(self.w_r1)
        precomputed_w_r2_table = self.build_doubling_table(self.w_r2)
        # evaluate MLE C(r,c) but by summing up A,B since we can reuse these results when constructing the polynomials
        for i in range(self.m):
            self.L_A.append(specialized_dot_product(precomputed_w_r1_table, get_jth_column(i, self.A), self.num_bits))
            self.L_B.append(specialized_dot_product(precomputed_w_r2_table, self.B[i], self.num_bits) )

        self.sum_first_half, self.sum_second_half, self.subtraction = (
            self._sum_first_and_second_half(None)
        )
        return self.sum_first_half + self.sum_second_half
