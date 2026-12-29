from __future__ import annotations
from matrix_helpers import Matrix, dot_product, build_w

from counted_role import CountedRole
from field_element import Field, FieldElement
from multilinear_polynomial import MultilinearPolynomial
from univariate_polynomial import UnivariatePolynomial
import math
from verifier_matmul import MatMultProver


class Verifier(CountedRole):
    def __init__(self, F: Field, A: Matrix, B: Matrix) -> None:
        self.F = F
        self.A = A
        self.B = B
        # A is nxm, B is mxp, C is nxp
        self.n = len(A)
        self.m = len(A[0])
        self.p = len(B[0])
        assert int(math.log2(self.n)) == math.log2(self.n)
        assert int(math.log2(self.p)) == math.log2(self.p)
        assert int(math.log2(self.m)) == math.log2(self.m)
        assert len(A[0]) == len(B), (
            "Inner dimensions of A and B must match"
        )
        # the prover created by the most recent run, kept so its counts can be read
        self.prover: MatMultProver | None = None

    def execute_matmult_check_protocol(
        self, prover_class: type[MatMultProver]
    ) -> Matrix | None:
        # the verifier sends the values to a new prover of the given kind
        prover = prover_class(self.F, self.A, self.B)
        C: Matrix = prover.compute_C()
        r1, r2 = (
            [FieldElement.random(self.F) for _ in range(int(math.log2(self.n)))],
            [FieldElement.random(self.F) for _ in range(int(math.log2(self.p)))],
        )
        # Compute MLE(C)(r,c) and compare to the prover's claimed sum
        if len(C) != len(self.A) or len(C[0]) != len(self.B[0]):
            return None
        # n = 1, so r1 is empty and MLE(C)(r2) = <w_c, C[0]>.
        # w_c is built once here and reused for MLE(B)(s, r2) at the end.
        # Cost: build_w is p-2 mults, p-1 adds; the dot product is p mults, p-1 adds
        w_c: list[FieldElement] = build_w(self.F, r2)
        print(
            "------------------ self.n=", self.n, "self.m=", self.m, "self.p=", self.p
        )
        H: FieldElement = prover.compute_sum(r1, r2)
        
        if H != dot_product(w_c, C[0]):
            return None
        # now do check sum over H
        g0 = prover.compute_univariate_polynomial()
        if not g0.has_degree_at_most(2):
            return None
        if (
            g0.evaluate(FieldElement(self.F, 0)) + g0.evaluate(FieldElement(self.F, 1))
            != H
        ):
            return None

        # now we will write a loop to repeat this process for the remaining rounds of the sum check protocol
        s_values: list[FieldElement] = []
        previous_g: UnivariatePolynomial = g0
        for _ in range(1, int(math.log2(self.m))):
            sj = FieldElement(self.F, int(self.F.Random()))
            s_values.append(sj)
            gj = prover.compute_univariate_polynomial_next(sj)
            if not gj.has_degree_at_most(2):
                return None
            # 3 additions + 2 mults + 2 additions
            if gj.evaluate(FieldElement(self.F, 0)) + gj.evaluate(
                FieldElement(self.F, 1)
            ) != previous_g.evaluate(sj):
                return None
            previous_g = gj
        # now we will check that g(s1,s2,...,sn)=gn(sn)
        sn = FieldElement(self.F, int(self.F.Random()))
        # g(s) = A(r1,s)B(s,r2)
        # We will compute A(r1,s) and B(s,r2) separately then multiply
        if previous_g.evaluate(sn) != self._evaluate_A_r1_s_B_s_r2(r1, w_c, s_values + [sn]):
            return None
        return C

    def _evaluate_A_r1_s_B_s_r2(
        self, r1: list[FieldElement], w_c: list[FieldElement], s_values: list[FieldElement]
    ) -> FieldElement:
        assert r1 == []
        """Evaluate A(r1,s)B(s,r2) where r1 and r2 are random vectors and s is the vector of values from the sum check protocol."""
        # Compute A(r1,s)
        # mle_A: MultilinearPolynomial = MultilinearPolynomial(self.F, self.A)
        mle_B: MultilinearPolynomial = MultilinearPolynomial(self.F, self.B)
        # A_r1_s: FieldElement = mle_A.evaluate(r1 + s_values)
        A_r1_s = FieldElement(self.F, 0)
        # cost is 2(log_2m-1) additions and 0 mults
        for si in s_values:
            A_r1_s += A_r1_s + si

        # w_c = build_w(self.F, r2) was already built when checking MLE(C), so it is free here
        L_B = [dot_product(w_c, row) for row in self.B]
        B_s_r2 = MultilinearPolynomial(self.F, L_B).evaluate(s_values)
        # The cost is u^(d)+v^(d)+w^(d) mults and 2w^(d)+1 additions
        # B_s_r2: FieldElement = mle_B.evaluate(s_values + r2)
        return A_r1_s * B_s_r2
