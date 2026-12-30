from __future__ import annotations
from field_element import Field, FieldElement
from matrix_helpers import Matrix, get_jth_column, specialized_dot_product, build_w, build_window_table, chunks_of, dot_product, num_chunks
from univariate_polynomial import UnivariatePolynomial
from prover1mat_mult import Prover1MatMult

def table_cost(k: int, num_bits: int) -> int:
    """Additions build_window_table spends per entry of w."""
    widths = [min(k, num_bits - k * pos) for pos in range(num_chunks(k, num_bits))]
    return sum((1 << width) - 2 for width in widths) + len(widths) - 1

def window_cost(k: int, w_len: int, vectors: list[list[int]], num_bits: int) -> int:
    """Exact additions to build one table per entry of w with chunk size k, then one
    specialized_dot_product per vector."""
    lookups = sum(max(0, sum(sum(d != 0 for d in chunks_of(x, k, num_bits)) for x in v) - 1) for v in vectors)
    return w_len * table_cost(k, num_bits) + lookups

def dense_counts(vectors: list[list[int]]) -> tuple[int, int]:
    """Exact (mults, additions) of one dot_product per vector: entries 0 and 1 need no mult."""
    mults = sum(sum(x not in (0, 1) for x in v) for v in vectors)
    adds = sum(max(0, sum(x != 0 for x in v) - 1) for v in vectors)
    return mults, adds

def choose_chunk_size(w_len: int, vectors: list[list[int]], num_bits: int) -> int | None:
    """The chunk size k with the lowest weighted cost 5M + A, or None if the plain dot
    product is cheaper. Only integer work, so it costs no field operations.
    Ties go to the table, which has fewer mults."""
    best_k = min(range(1, num_bits + 1), key=lambda k: (window_cost(k, w_len, vectors, num_bits), k))
    dense_mults, dense_adds = dense_counts(vectors)
    if 5 * dense_mults + dense_adds < window_cost(best_k, w_len, vectors, num_bits):
        return None
    return best_k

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

    def _build_L(self, w: list[FieldElement], vectors: list[list[FieldElement]]) -> list[FieldElement]:
        """[w . v for v in vectors], by window tables or by plain dot products, whichever is cheaper."""
        k = choose_chunk_size(len(w), [[int(x) for x in v] for v in vectors], self.num_bits)
        if k is None:
            return [dot_product(w, v) for v in vectors]
        tables = [build_window_table(w_i, k, self.num_bits) for w_i in w]
        return [specialized_dot_product(tables, v, k, self.num_bits) for v in vectors]

    # ofc we claim that its MLE(C)(f_i,f_j)
    # e.g. MLE(C)(r0,r1,r2,c0,c1,c2) = (1-r0)(1-r1)...(1-c2)C(000,000) + (1-r0)...(1-c1)c2 C(000,001)...
    def compute_sum(self, r1: list[FieldElement], r2: list[FieldElement]):
        self.r1 = r1
        self.r2 = r2
        self.w_r1 = build_w(self.F, r1)
        self.w_r2 = build_w(self.F, r2)
        # evaluate MLE C(r,c) but by summing up A,B since we can reuse these results when constructing the polynomials
        self.L_A = self._build_L(self.w_r1, [get_jth_column(j, self.A) for j in range(self.m)])
        self.L_B = self._build_L(self.w_r2, self.B)

        self.sum_first_half, self.sum_second_half, self.subtraction = (
            self._sum_first_and_second_half(None)
        )
        return self.sum_first_half + self.sum_second_half
