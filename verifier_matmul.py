from __future__ import annotations
from matrix_helpers import Matrix
from typing import Protocol

from counted_role import CountedRole
from counter import OpCounter
from field_element import Field, FieldElement
from multilinear_polynomial import MultilinearPolynomial
from univariate_polynomial import UnivariatePolynomial
import math


class MatMultProver(Protocol):
    """What the matrix-multiplication verifier needs from a prover (the MatMult
    counterpart of SumCheckProver). Prover1MatMult fits, and any future MatMult
    prover does too without inheriting from it."""

    def __init__(self, F: Field, A: Matrix, B: Matrix) -> None: ...

    @property
    def counter(self) -> OpCounter: ...

    def compute_C(self) -> Matrix: ...

    def compute_sum(
        self, r1: list[FieldElement], r2: list[FieldElement]
    ) -> FieldElement: ...

    def compute_univariate_polynomial(self) -> UnivariatePolynomial: ...

    def compute_univariate_polynomial_next(
        self, r: FieldElement
    ) -> UnivariatePolynomial: ...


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
        mle_C: MultilinearPolynomial = MultilinearPolynomial(self.F, C)
        print(
            "------------------ self.n=", self.n, "self.m=", self.m, "self.p=", self.p
        )
        H: FieldElement = prover.compute_sum(r1, r2)
        
        if H != mle_C.evaluate(r1 + r2):
            return None
        # now do check sum over H
        g1 = prover.compute_univariate_polynomial()
        # TODO: a bunch of computations are required to go from g1(0), g1(1) in the prover to a univariate polynomial
        # if we are optimizing for the prover we should move the load of interpolation to the verifier
        if not g1.has_degree_at_most(2):
            return None
        if (
            g1.evaluate(FieldElement(self.F, 0)) + g1.evaluate(FieldElement(self.F, 1))
            != H
        ):
            return None

        # now we will write a loop to repeat this process for the remaining rounds of the sum check protocol
        s_values: list[FieldElement] = []
        previous_g: UnivariatePolynomial = g1
        for _ in range(1, int(math.log2(self.m))):
            sj = FieldElement(self.F, int(self.F.Random()))
            s_values.append(sj)
            gj = prover.compute_univariate_polynomial_next(sj)
            if not gj.has_degree_at_most(2):
                return None
            if gj.evaluate(FieldElement(self.F, 0)) + gj.evaluate(
                FieldElement(self.F, 1)
            ) != previous_g.evaluate(sj):
                return None
            previous_g = gj
        # now we will check that g(s1,s2,...,sn)=gn(sn)
        sn = FieldElement(self.F, int(self.F.Random()))
        # g(s) = A(r1,s)B(s,r2)
        # We will compute A(r1,s) and B(s,r2) separately then multiply
        if previous_g.evaluate(sn) != self._evaluate_A_r1_s_B_s_r2(r1, r2, s_values + [sn]):
            return None
        return C

    def _evaluate_A_r1_s_B_s_r2(
        self, r1: list[FieldElement], r2: list[FieldElement], s_values: list[FieldElement]
    ) -> FieldElement:
        """Evaluate A(r1,s)B(s,r2) where r1 and r2 are random vectors and s is the vector of values from the sum check protocol."""
        # Compute A(r1,s)
        mle_A: MultilinearPolynomial = MultilinearPolynomial(self.F, self.A)
        mle_B: MultilinearPolynomial = MultilinearPolynomial(self.F, self.B)
        A_r1_s: FieldElement = mle_A.evaluate(r1 + s_values)
        B_s_r2: FieldElement = mle_B.evaluate(s_values + r2)
        return A_r1_s * B_s_r2
