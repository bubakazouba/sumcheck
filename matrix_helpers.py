from field_element import Field, FieldElement
type Matrix = list[list[FieldElement]]

def dot_product(
        l1: list[FieldElement], l2: list[FieldElement]
    ) -> FieldElement:
        s = FieldElement(l2[0].F, 0)
        for i in range(len(l2)):
            if l2[i] != 0:
                s += l1[i] * l2[i]
        return s
    
def bits_of(i: int, count: int) -> str:
    """i written in binary with exactly `count` digits, as field elements.
    For example bits_of(5, 4) is 0, 1, 0, 1."""
    if count == 0:
        return ""  # format(i, "00b") would give "0", not an empty string
    binary_digits = format(i, f"0{count}b")
    return binary_digits

def sum_list(l: list[FieldElement]) -> FieldElement:
    x: FieldElement = FieldElement(l[0].F, 0)
    for i in range(len(l)):
        x+= l[i]
    return x

def specialized_dot_product(doubling_table: list[list[FieldElement]], constrained_vector: list[FieldElement], num_bits: int) -> FieldElement:
    """Computes dot product of w and v (constrained_vector).

    doubling_table[i] is the doubling table of w[i], [w[i], 2w[i], 4w[i], ..., 2^num_bits w[i]],
    as built by build_doubling_table. Every entry of constrained_vector must be an integer
    in {0, ..., 2^num_bits - 1}. Returns sum_i (w[i] * v[i]).
    """
    F = constrained_vector[0].F
    def _mult(doublings: list[FieldElement], f: FieldElement) -> FieldElement:
        """Add set bits or subtract missing bits from (2^num_bits - 1) * w."""
        s: FieldElement = FieldElement(F, 0)
        b = bits_of(int(f), num_bits)
        h = b.count("1")
        if h - 1 > 1 + num_bits - h:
            s = doublings[num_bits] - doublings[0]
            for i in range(num_bits):
                if b[num_bits - 1 - i] == "0":
                    s -= doublings[i]
            return s
        for i in range(num_bits):
            if b[num_bits - 1 - i] == "1":
                s+=doublings[i]
        return s

    s: FieldElement = _mult(doubling_table[0], constrained_vector[0])
    for i in range(1, len(constrained_vector)):
         s += _mult(doubling_table[i], constrained_vector[i])
    return s

def get_jth_column[T](j: int, M: list[list[T]]) -> list[T]:
    return [row[j] for row in M]

# the goal is to build w=[(1-r1)(1-r2), (1-r1)r2, r1(1-r2),r1r2]
def build_w(F: Field, r: list[FieldElement]) -> list[FieldElement]:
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
    # an empty r gives [1]: a single row (or column) with weight 1
    return expand_w([FieldElement(F, 1)], r)
