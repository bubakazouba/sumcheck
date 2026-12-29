from __future__ import annotations

from typing import cast

from galois import FieldArray

from field_element import FieldElement
from matrix_helpers import Matrix


class MultilinearPolynomial:
    # the constructor takes the values on the hypercube (a list of FieldElements, or a matrix that is
    # flattened row by row); the number of variables n is derived from how many values there are
    def __init__(
        self, F: type[FieldArray], values: list[FieldElement] | Matrix
    ) -> None:
        self.F = F
        if isinstance(values[0], FieldElement):
            matrix: Matrix = [cast(list[FieldElement], values)]
        else:
            matrix = cast(Matrix, values)
        # flatten the matrix into a list of FieldElements
        self.values = [v for row in matrix for v in row]
        size = len(self.values)
        assert size > 0 and size & (size - 1) == 0, (
            "Number of values must be a power of 2"
        )
        self.n = size.bit_length() - 1

    def __repr__(self) -> str:
        return f"MultilinearPolynomial(n={self.n}, values={self.values})"

    def coefficients(self) -> list[FieldArray]:
        """Coefficient of every monomial, computed from the hypercube values.

        Entry m is the coefficient of the product of the variables whose bit
        is set in m, with x1 as the highest bit (the same order evaluate
        uses: the top half of the values is x1 = 1).

        Uses plain field arithmetic, so nothing is added to the op counters.
        """
        coefficients = [v.value for v in self.values]
        for bit in range(self.n):
            for m in range(len(coefficients)):
                if (m >> bit) & 1:
                    coefficients[m] = coefficients[m] - coefficients[m ^ (1 << bit)]
        return coefficients

    def pretty_print(self) -> str:
        """The polynomial as a sum of monomials, e.g. 3 + 6*x1 + x1*x2."""
        coefficients = self.coefficients()
        # (variable numbers, coefficient) for every non-zero term
        monomials: list[tuple[list[int], FieldArray]] = []
        for m, coefficient in enumerate(coefficients):
            if coefficient == 0:
                continue
            variables = [k + 1 for k in range(self.n) if (m >> (self.n - 1 - k)) & 1]
            monomials.append((variables, coefficient))
        # constant first, then by degree, then by variable number
        monomials.sort(key=lambda term: (len(term[0]), term[0]))

        terms: list[str] = []
        for variables, coefficient in monomials:
            product = "*".join(f"x{k}" for k in variables)
            if not variables:
                terms.append(f"{coefficient}")
            elif coefficient == 1:
                terms.append(product)
            else:
                terms.append(f"{coefficient}*{product}")
        return " + ".join(terms) if terms else "0"

    # we will evaluate using the folding method, where we will evaluate the polynomial at a point x = (x1, x2, ..., xn) by folding the hypercube along each dimension
    def evaluate(self, x: list[FieldElement]) -> FieldElement:
        assert len(x) == self.n, (
            "Number of variables must be n, instead got len(x)="
            + str(len(x))
            + ", n="
            + str(self.n)
        )

        values: list[FieldElement] = self.values.copy()
        zero = FieldElement(self.F, 0)
        one = FieldElement(self.F, 1)

        for i in range(self.n):
            new_values: list[FieldElement] = []
            half = len(values) // 2
            one_minus_x = one - x[i]

            for j in range(half):
                if values[j + half] == zero:
                    new_values.append(one_minus_x * values[j])
                else:
                    new_values.append(
                        values[j] + x[i] * (values[j + half] - values[j])
                    )

            values = new_values

        return values[0]