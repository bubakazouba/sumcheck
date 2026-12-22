from __future__ import annotations

from typing import Protocol

from counted_role import CountedRole
from counter import OpCounter
from field_element import Field, FieldElement
from multilinear_polynomial import MultilinearPolynomial
from univariate_polynomial import UnivariatePolynomial


class SumCheckProver(Protocol):
    """What the verifier needs from a prover. Prover, Prover2 and Prover3 all fit,
    without having to inherit from one another."""

    values: list[FieldElement]

    def __init__(self, F: Field, n: int, values: list[FieldElement]) -> None: ...

    @property
    def counter(self) -> OpCounter: ...

    def compute_sum(self) -> FieldElement: ...

    def compute_univariate_polynomial(self) -> UnivariatePolynomial: ...

    def compute_univariate_polynomial_next(self, r: FieldElement) -> UnivariatePolynomial: ...


class Verifier(CountedRole):
    def __init__(self, F: Field, n: int, list: list[FieldElement]) -> None:
        self.F = F
        self.n = n
        self.list = list
        assert len(list) == 2**n, "Number of values must be 2^n"
        assert n > 0, "Number of variables must be greater than 0"
        assert list[0].F == F, "Field of values must match the field of the verifier"
        # the prover created by the most recent run, kept so its counts can be read
        self.prover: SumCheckProver | None = None

    def execute_sum_check_protocol(
        self, prover_class: type[SumCheckProver]
    ) -> FieldElement | None:
        # the verifier sends the values to a new prover of the given kind
        prover = prover_class(self.F, self.n, self.list)
        self.prover = prover
        g = MultilinearPolynomial(self.F, self.list)
        # we will execute the sum check protocol by checking that g1(0)+g1(1)=sum, g2(0)+g2(1)=g1(r1), ..., gn(0)+gn(1)=gn-1(rn-1), and g(r1,r2,...,rn)=gn(rn)
        H = prover.compute_sum()  # claimed sum value by the prover
        g1 = prover.compute_univariate_polynomial()
        # we will confirm now that g1 is indeed a univariate polynomial of degree at most 1, and that g1(0)+g1(1)=H
        if not g1.has_degree_at_most(1):
            return None
        if (
            g1.evaluate(FieldElement(self.F, 0)) + g1.evaluate(FieldElement(self.F, 1))
            != H
        ):
            return None

        # now we will write a loop to repeat this process for the remaining rounds of the sum check protocol
        r_values: list[FieldElement] = []
        previous_g: UnivariatePolynomial = g1
        for _ in range(1, self.n):
            rj = FieldElement(self.F, int(self.F.Random()))
            r_values.append(rj)
            gj = prover.compute_univariate_polynomial_next(rj)
            if not gj.has_degree_at_most(1):
                return None
            if gj.evaluate(FieldElement(self.F, 0)) + gj.evaluate(
                FieldElement(self.F, 1)
            ) != previous_g.evaluate(rj):
                return None
            previous_g = gj
        # now we will check that g(r1,r2,...,rn)=gn(rn)
        rn = FieldElement(self.F, int(self.F.Random()))
        if previous_g.evaluate(rn) != g.evaluate(r_values + [rn]):
            return None
        return H
