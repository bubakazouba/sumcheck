from __future__ import annotations

from counted_role import CountedRole, uncounted
from field_element import Field, FieldElement
from matrix_helpers import Matrix, dot_product, get_jth_column
from univariate_polynomial import UnivariatePolynomial


# This prover takes advantage of folding and remembering the folded list from the previous round
class Prover1MatMult(CountedRole):
    def __init__(self, F: Field, A: Matrix, B: Matrix) -> None:
        self.F = F
        self.A = A  # A is an nxm matrix
        self.m = len(A[0])
        self.B = B  # B is an mxp matrix
        self.L_A: list[FieldElement] = []
        self.L_B: list[FieldElement] = []
        self.g_j: UnivariatePolynomial | None = None
        assert len(A[0]) == len(B), "Inner dimensions of A and B must match"
        # TODO: assert that A,B have lengths,width that are some power of 2

    # the cost model excludes computing C = AB, so its ops are not counted
    @uncounted
    def compute_C(self) -> Matrix:
        self.C: Matrix = []
        for i in range(len(self.A)):
            row: list[FieldElement] = []
            for j in range(len(self.B[0])):
                row.append(dot_product(self.A[i], get_jth_column(j, self.B)))
            self.C.append(row)
        # C is a nxp matrix
        return self.C

    # the goal is to build w=[(1-r1)(1-r2), (1-r1)r2, r1(1-r2),r1r2]
    def _build_w(self, r: list[FieldElement]):
        def expand_w(
            w: list[FieldElement], remainder_r: list[FieldElement]
        ) -> list[FieldElement]:
            if not remainder_r:
                return w
            new_w: list[FieldElement] = []
            for i in range(len(w)):
                wir0 = w[i] * remainder_r[0]
                new_w.append(w[i] - wir0)
                new_w.append(wir0)
            return expand_w(new_w, remainder_r[1:])

        return expand_w([FieldElement(self.F, 1)], r)

    def _sum_first_and_second_half(self, first_plus_second_half: FieldElement | None):
        N = len(self.L_A)
        first = dot_product(self.L_A[: N // 2], self.L_B[: N // 2])
        if first_plus_second_half is None:
            second = dot_product(self.L_A[N // 2 :], self.L_B[N // 2 :])
        else:
            second = first_plus_second_half - first
        self.D_A = self._subtract(self.L_A[: N // 2], self.L_A[N // 2 :])
        self.D_B = self._subtract(self.L_B[: N // 2], self.L_B[N // 2 :])
        # subtraction = (A[N/2:] - A[:N/2]) . (B[N/2:] - B[:N/2])
        subtraction = dot_product(self.D_A, self.D_B)
        return first, second, subtraction

    # Returns l2-l1
    def _subtract(
        self, l1: list[FieldElement], l2: list[FieldElement]
    ) -> list[FieldElement]:
        assert len(l1) == len(l2)
        return [l2[i] - l1[i] for i in range(len(l1))]

    # ofc we claim that its MLE(C)(f_i,f_j)
    # e.g. MLE(C)(r0,r1,r2,c0,c1,c2) = (1-r0)(1-r1)...(1-c2)C(000,000) + (1-r0)...(1-c1)c2 C(000,001)...
    def compute_sum(self, r1: list[FieldElement], r2: list[FieldElement]):
        self.r1 = r1
        self.r2 = r2
        self.w_r1 = self._build_w(r1)
        self.w_r2 = self._build_w(r2)
        # evaluate MLE C(r1,r2) but by summing up A,B since we can reuse these results when constructing the polynomials
        for i in range(self.m):
            self.L_A.append(dot_product(self.w_r1, get_jth_column(i, self.A)))
            self.L_B.append(dot_product(self.w_r2, self.B[i]))

        self.sum_first_half, self.sum_second_half, self.subtraction = (
            self._sum_first_and_second_half(None)
        )
        return self.sum_first_half + self.sum_second_half

    def compute_univariate_polynomial(self) -> UnivariatePolynomial:
        g_0 = self.sum_first_half
        g_1 = self.sum_second_half
        a = self.subtraction
        c = g_0
        b = g_1 - a - c
        # g_j(x) = c + bx + ax^2
        self.g_j = UnivariatePolynomial(self.F, [c, b, a])
        return self.g_j

    def compute_univariate_polynomial_next(
        self, r: FieldElement
    ) -> UnivariatePolynomial:
        assert self.g_j is not None, (
            "compute_univariate_polynomial should have been called first"
        )
        # we are going to reduce L_A and L_B now
        new_L_A: list[FieldElement] = []
        new_L_B: list[FieldElement] = []
        N = len(self.L_A)
        for j in range(N // 2):
            new_L_A.append(self.L_A[j] + r * (self.D_A[j]))
            new_L_B.append(self.L_B[j] + r * (self.D_B[j]))
        self.L_A = new_L_A
        self.L_B = new_L_B
        next_g_0, next_g_1, subtraction = self._sum_first_and_second_half(
            self.g_j.evaluate(r)
        )
        a = subtraction
        c = next_g_0
        b = next_g_1 - a - c
        self.g_j = UnivariatePolynomial(self.F, [c, b, a])
        return self.g_j
