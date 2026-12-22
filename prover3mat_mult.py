from __future__ import annotations

from prover1mat_mult import Prover1MatMult
from field_element import Field, FieldElement
from matrix_helpers import Matrix, dot_product
from univariate_polynomial import UnivariatePolynomial
from collections.abc import Callable

class LazyList:
    def __init__(
        self, fn: Callable[[int], FieldElement], n: int
    ) -> None:
        self.fn = fn
        self.n = n

    def __getitem__(self, i: int) -> FieldElement:
        return self.fn(i)

    def __len__(self) -> int:
        return self.n

def lazy_dot_product(l1: LazyList, l2: list[FieldElement]) -> FieldElement:
    s = FieldElement(l2[0].F, 0)
    for i in range(len(l2)):
        if l2[i] != 0:
            s += l1[i] * l2[i]
    return s

# This prover takes advantage of folding and remembering the folded list from the previous round
class Prover3MatMult(Prover1MatMult):
    def __init__(self, F: Field, A: Matrix, B: Matrix) -> None:
        self.F = F
        self.A = A  # A is a 1xm matrix
        self.m = len(A[0])
        self.B = B  # B is an mxp matrix
        self.L_B: list[FieldElement] = []
        self.g_j: UnivariatePolynomial | None = None
        self.d: int = 0 # round number
        self.alphas: list[FieldElement] = [FieldElement(self.F, 0)]
        assert len(A[0]) == len(B), "Inner dimensions of A and B must match"
        # TODO: assert that A,B have lengths,width that are some power of 2
        assert len(A)==1 # A should be a single row
        # TODO: assert that A is [0,1,...,m-1]


    def _sum_first_and_second_half(self, first_plus_second_half: FieldElement | None):
        N = len(self.L_B)
        first: FieldElement
        second: FieldElement
        if first_plus_second_half is None:
            first = lazy_dot_product(
                LazyList(lambda j: self._get_L_A(self.d, j), N // 2),
                self.L_B[: N // 2],
            )

            second = lazy_dot_product(
                LazyList(lambda j: self._get_L_A(self.d, j + N // 2), N // 2),
                self.L_B[N // 2 :],
            )
            # first = dot_product(self.L_A[: N // 2], self.L_B[: N // 2])
            # second = dot_product(self.L_A[N // 2 :], self.L_B[N // 2 :])
        else:
            def _decide_first_or_second() -> int:
                num_zeros_in_first_half = (self.L_B[:N//2]).count(FieldElement(self.F, 0))
                num_zeros_in_second_half = (self.L_B[N//2:]).count(FieldElement(self.F, 0))
                return 1 if num_zeros_in_first_half > num_zeros_in_second_half else 2
            first_or_second = _decide_first_or_second()
            if first_or_second == 1:
                first = lazy_dot_product(
                    LazyList(lambda j: self._get_L_A(self.d, j), N // 2),
                    self.L_B[: N // 2],
                )
                second = first_plus_second_half - first
            else:  # first_or_second == 2
                second = lazy_dot_product(
                    LazyList(lambda j: self._get_L_A(self.d, j + N // 2), N // 2),
                    self.L_B[N // 2 :],
                )
                first = first_plus_second_half - second
        # A[N/2:] - A[:N/2] . B[N/2:] - B[:N/2]
        # self.D_B: list[FieldElement] = self._subtract(self.L_B[: N // 2], self.L_B[N // 2 :])
        # subtraction = sum_list(self.D_B) * FieldElement(self.F, N//2)
        subtraction = self.compute_and_sum_D_B() * FieldElement(self.F, N//2)
        return first, second, subtraction

    def compute_and_sum_D_B(self) -> FieldElement:
        N = len(self.L_B)
        s = FieldElement(self.F, 0)
        negative_sum = FieldElement(self.F, 0)
        self.D_B: list[FieldElement] = []
        for i in range(N//2):
            if self.L_B[i+N//2] == 0:
                self.D_B.append(FieldElement(self.F, 0)) # We are putting a dummy value here that wont be accessed
                # The cost of computing -L_B[i] is one addition which we are saving here
                negative_sum += self.L_B[i]
            else:
                self.D_B.append(self.L_B[i+N//2] - self.L_B[i])
                s+= self.D_B[-1]
        return s - negative_sum

    def _get_L_A(self, d: int, j: int) -> FieldElement:
        return self.A[0][j] + self.alphas[d]

    # ofc we claim that its MLE(C)(f_i,f_j)
    # e.g. MLE(C)(r0,r1,r2,c0,c1,c2) = (1-r0)(1-r1)...(1-c2)C(000,000) + (1-r0)...(1-c1)c2 C(000,001)...
    def compute_sum(self, r1: list[FieldElement], r2: list[FieldElement]):
        assert r1 == []
        self.r1 = r1
        self.r2 = r2
        self.w_c = self._build_w(r2)
        # evaluate MLE C(r,c) but by summing up A,B since we can reuse these results when constructing the polynomials
        for i in range(self.m):
            self.L_B.append(dot_product(self.w_c, self.B[i]))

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
        # we are going to fold L_B now
        new_L_B: list[FieldElement] = []
        N = len(self.L_B)
        # alpha_d = (m/2)r_1 + m/4 r_2 + .. + m/2^d r_d
        # alpha_{d+1} = alpha_d + r_{d+1} N/2
        self.alphas.append(self.alphas[-1] + r * FieldElement(self.F, N//2))
        self.d += 1
        one_minus_r: FieldElement = FieldElement(self.F, 1)-r
        for j in range(N // 2):
            if self.L_B[N//2 + j] == FieldElement(self.F, 0):
                # save one addition
                new_L_B.append(one_minus_r * self.L_B[j])
            else:
                new_L_B.append(self.L_B[j] + r * (self.D_B[j]))
        self.L_B = new_L_B  # pyright: ignore[reportConstantRedefinition]
        next_g_0, next_g_1, subtraction = self._sum_first_and_second_half(
            self.g_j.evaluate(r)
        )
        a = subtraction
        c = next_g_0
        b = next_g_1 - a - c
        self.g_j = UnivariatePolynomial(self.F, [c, b, a])
        return self.g_j
