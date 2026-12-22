from field_element import FieldElement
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

def specialized_dot_product(table: list[list[FieldElement]], constrainted_vector: list[FieldElement], num_bits: int) -> FieldElement:
    F = table[0][0].F
    def _mult(exponents: list[FieldElement], f: FieldElement) -> FieldElement:
        s: FieldElement = FieldElement(F, 0)
        b = bits_of(int(f), num_bits)
        for i in range(num_bits):
            if b[num_bits - 1 - i] == "1":
                if s == FieldElement(F, 0):
                    s=exponents[i]
                else:
                    s+=exponents[i]
        return s

              
    s: FieldElement = _mult(table[0], constrainted_vector[0])
    for i in range(1, len(constrainted_vector)):
         s += _mult(table[i], constrainted_vector[i])
    return s

def get_jth_column[T](j: int, M: list[list[T]]) -> list[T]:
    return [row[j] for row in M]