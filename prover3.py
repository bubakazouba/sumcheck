from __future__ import annotations

from counted_role import CountedRole
from field_element import Field, FieldElement
from univariate_polynomial import UnivariatePolynomial

# This prover takes advantage of folding and remembering the folded list from the previous round
class Prover3(CountedRole):
    def __init__(self, F: Field, n: int, values: list[FieldElement]) -> None:
        self.F = F
        self.n = n
        self.values = values
        self.reduced_values = values.copy()
        self.first: FieldElement | None = None
        self.second: FieldElement | None = None
        self.g_j: UnivariatePolynomial | None = None
        assert len(values) == 2**n, "Number of values must be 2^n"
        assert n > 0, "Number of variables must be greater than 0"
        assert values[0].F == F, "Field of values must match the field of the prover"

    def sum_first_half(self, l: list[FieldElement]):
        N = len(l)
        assert N >= 2
        first = l[0]
        for i in range(1, N // 2):
            first += l[i]
        return first
    def sum_second_half(self, l: list[FieldElement]):
        N = len(l)
        assert N >= 2
        second = l[N//2]
        for i in range(N // 2 + 1, N):
            second += l[i]
        return second
    
    def sum_first_and_second_half(self, l:list[FieldElement]):
        return self.sum_first_half(l), self.sum_second_half(l)
                

    def compute_sum(self) -> FieldElement:
        self.first, self.second = self.sum_first_and_second_half(self.values)
        return self.first + self.second

    def compute_univariate_polynomial(self) -> UnivariatePolynomial:
        assert self.g_j is None, "compute_univariate_polynomial should not be called again"
        assert self.first is not None and self.second is not None, "compute_sum should be called first"
        self.g_j = UnivariatePolynomial(self.F, [self.first, self.second - self.first])
        return self.g_j

    def compute_univariate_polynomial_next(
        self, r: FieldElement
    ) -> UnivariatePolynomial:
        assert self.g_j is not None, "compute_univariate_polynomial should have been called first"
        new_reduced_values: list[FieldElement] = []
        N = len(self.reduced_values)
        for j in range(N // 2):
            new_reduced_values.append(self.reduced_values[j] + r * (self.reduced_values[j + N//2] - self.reduced_values[j]))
        
        next_g_0 = self.sum_first_half(new_reduced_values)
        next_g_1 = self.g_j.evaluate(r) - next_g_0
        self.g_j = UnivariatePolynomial(self.F, [next_g_0, next_g_1 - next_g_0])
        self.reduced_values = new_reduced_values
        return self.g_j