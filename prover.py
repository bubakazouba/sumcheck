from __future__ import annotations

from counted_role import CountedRole
from field_element import Field, FieldElement
from multilinear_polynomial import MultilinearPolynomial
from univariate_polynomial import UnivariatePolynomial


class Prover(CountedRole):
    def __init__(self, F: Field, n: int, values: list[FieldElement]) -> None:
        self.F = F
        self.n = n
        self.values = values
        self.mle = self.compute_mle()
        self.r_values: list[
            FieldElement
        ] = []  # random values received from the verifier
        assert len(values) == 2**n, "Number of values must be 2^n"
        assert n > 0, "Number of variables must be greater than 0"
        assert values[0].F == F, "Field of values must match the field of the prover"

    def compute_mle(self) -> MultilinearPolynomial:
        return MultilinearPolynomial(self.F, self.values)

    def compute_sum(self) -> FieldElement:
        a = FieldElement(self.F, 0)
        for i in range(len(self.values)):
            a += self.values[i]
        return a

    def bits_of(self, i: int, count: int) -> list[FieldElement]:
        """i written in binary with exactly `count` digits, as field elements.
        For example bits_of(5, 4) is 0, 1, 0, 1."""
        if count == 0:
            return []  # format(i, "00b") would give "0", not an empty string
        binary_digits = format(i, f"0{count}b")
        return [FieldElement(self.F, int(digit)) for digit in binary_digits]

    def compute_coefficients_of_gxj_fixed(
        self,
        fixed_values_before_j: list[FieldElement],
        fixed_values_after_j: list[FieldElement],
    ) -> list[FieldElement]:
        """Compute the coefficients of the univariate polynomial g(xj) = sum_{xj+1,...,xn} g(fixed_values, xj, xj+1, ..., xn)"""
        eval_0 = self.mle.evaluate(
            fixed_values_before_j + [FieldElement(self.F, 0)] + fixed_values_after_j
        )
        eval_1 = self.mle.evaluate(
            fixed_values_before_j + [FieldElement(self.F, 1)] + fixed_values_after_j
        )

        return [eval_0, eval_1 - eval_0]

    def compute_univariate_polynomial(self) -> UnivariatePolynomial:
        self.r_values = []  # round 1: no challenges received yet
        coefficients = [FieldElement(self.F, 0), FieldElement(self.F, 0)]

        for i in range(2 ** (self.n - 1)):
            fixed_values = self.bits_of(i, self.n - 1)

            fixed_coefficients = self.compute_coefficients_of_gxj_fixed(
                [], fixed_values
            )

            coefficients[0] += fixed_coefficients[0]
            coefficients[1] += fixed_coefficients[1]
        g_1 = UnivariatePolynomial(self.F, coefficients)
        return g_1

    def compute_univariate_polynomial_next(
        self, r: FieldElement
    ) -> UnivariatePolynomial:
        self.r_values.append(r)
        j = len(self.r_values)  # current round of the sum check protocol
        coefficients = [FieldElement(self.F, 0), FieldElement(self.F, 0)]

        for i in range(2 ** (self.n - j - 1)):
            fixed_values = self.bits_of(i, self.n - j - 1)
            fixed_coefficients = self.compute_coefficients_of_gxj_fixed(
                self.r_values, fixed_values
            )

            coefficients[0] += fixed_coefficients[0]
            coefficients[1] += fixed_coefficients[1]
        g_j = UnivariatePolynomial(self.F, coefficients)
        return g_j
