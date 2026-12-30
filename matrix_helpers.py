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

def num_chunks(k: int, num_bits: int) -> int:
    """How many k-bit chunks a num_bits-bit number splits into: ceil(num_bits / k)."""
    return -(-num_bits // k)

def chunks_of(x: int, k: int, num_bits: int) -> list[int]:
    """x split into k-bit chunks, lowest chunk first. For example chunks_of(13, 2, 4) is [1, 3]."""
    return [(x >> (k * pos)) & ((1 << k) - 1) for pos in range(num_chunks(k, num_bits))]

def build_window_table(w: FieldElement, k: int, num_bits: int) -> list[list[FieldElement]]:
    """table[pos][d - 1] = d * 2^(k*pos) * w for every chunk position pos and chunk value d >= 1.

    Each entry is the previous entry plus the position's base 2^(k*pos) * w, and the next
    base is the last entry plus the base. Cost: 0 mults and
    sum over positions of (2^width - 2), plus (number of positions - 1), additions.
    With k = 1 this is the doubling table [w, 2w, 4w, ..., 2^(num_bits-1) w].
    """
    table: list[list[FieldElement]] = []
    base = w
    positions = num_chunks(k, num_bits)
    for pos in range(positions):
        width = min(k, num_bits - k * pos)
        row = [base]
        for _ in range(2, 1 << width):
            row.append(row[-1] + base)
        table.append(row)
        if pos < positions - 1:
            base = row[-1] + base
    return table

def specialized_dot_product(tables: list[list[list[FieldElement]]], constrained_vector: list[FieldElement], k: int, num_bits: int) -> FieldElement:
    """Computes the dot product of w and v (constrained_vector) using only additions.

    tables[i] is build_window_table(w[i], k, num_bits). Every entry of v must be an integer
    in {0, ..., 2^num_bits - 1}. v[i] * w[i] is the sum of one table entry per nonzero
    k-bit chunk of v[i], so this costs 0 mults and
    (number of nonzero chunks over all entries of v) - 1 additions (0 if v is all zero).
    """
    s: FieldElement = FieldElement(constrained_vector[0].F, 0)
    for table, x in zip(tables, constrained_vector):
        for pos, d in enumerate(chunks_of(int(x), k, num_bits)):
            if d != 0:
                s += table[pos][d - 1]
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
