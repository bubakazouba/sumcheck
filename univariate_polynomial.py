from __future__ import annotations

from galois import FieldArray

from field_element import FieldElement


class UnivariatePolynomial:
    def __init__(self, F: type[FieldArray], coefficients: list[FieldElement]) -> None:
        self.F = F
        self.coefficients = coefficients

    def __repr__(self) -> str:
        return f"UnivariatePolynomial(coefficients={self.coefficients})"

    def has_degree_at_most(self, d: int) -> bool:
        """Check that the polynomial has degree at most d."""
        for i in range(d + 1, len(self.coefficients)):
            if self.coefficients[i] != FieldElement(self.F, 0):
                return False
        return True

    def naive_evaluate(self, x: FieldElement) -> FieldElement:
        result = FieldElement(self.F, 0)
        for i in range(len(self.coefficients)):
            term = self.coefficients[i] * (x**i)
            result = result + term
        return result

    # Evaluate using Horner's method
    # a0 + a1x + a2x^2 + a3x^3 = a) + x(a1 + x(a2 + x(a3)))
    # first compute xa3
    # add a2
    # compute x . above
    # add a1
    # compute x . above
    def evaluate(self, x: FieldElement) -> FieldElement:
        result = self.coefficients[-1]
        for i in reversed(range(len(self.coefficients)-1)):
            result = result * x + self.coefficients[i]
        return result


