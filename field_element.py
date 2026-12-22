from __future__ import annotations

from galois import FieldArray

from counter import OpCounter

# anything FieldElement accepts as a value: a plain int or a galois element
type FieldLike = int | FieldArray

# a field itself: what galois.GF(...) returns, e.g. galois.GF(2**8) or galois.GF(17)
type Field = type[FieldArray]


def _check_operand(other: object, operation: str) -> None:
    if not isinstance(other, FieldElement):
        raise TypeError(f"Unsupported operand type for {operation}")


class FieldElement:
    def __init__(self, F: type[FieldArray], value: FieldLike) -> None:
        self.F = F
        # always stored as an element of F, so 3 and F(3) behave the same
        self.value: FieldArray = F(value)

    @classmethod
    def random(cls, F: type[FieldArray]) -> FieldElement:
        """Return a random element of the field F."""
        return cls(F, F.Random())

    # override add and subtract and multiply

    def __add__(self, other: FieldElement) -> FieldElement:
        _check_operand(other, "addition")
        # adding 0 needs no real work, so it is not counted as an operation
        if other.value == 0:
            return FieldElement(self.F, self.value)
        if self.value == 0:
            return FieldElement(self.F, other.value)
        OpCounter.record("add")
        return FieldElement(self.F, self.F(self.value) + self.F(other.value))

    def __sub__(self, other: FieldElement) -> FieldElement:
        _check_operand(other, "subtraction")
        if other.value == 0:  # subtracting 0 is free, like adding 0
            return FieldElement(self.F, self.value)
        OpCounter.record("add")  # a subtraction costs the same as an addition
        return FieldElement(self.F, self.F(self.value) - self.F(other.value))

    def __mul__(self, other: FieldElement) -> FieldElement:
        _check_operand(other, "multiplication")
        # multiplying by 0 or 1 needs no real work, so it is not counted as an operation
        if self.value == 0 or other.value == 0:
            return FieldElement(self.F, 0)
        if self.value == 1:
            return FieldElement(self.F, other.value)
        if other.value == 1:
            return FieldElement(self.F, self.value)
        OpCounter.record("mul")
        return FieldElement(self.F, self.F(self.value) * self.F(other.value))

    def __pow__(self, exponent: int) -> FieldElement:
        # repeated multiplication, so every mul is counted
        if exponent < 0:
            raise ValueError("Exponent must be non-negative")
        if exponent == 0:
            return FieldElement(self.F, 1)
        result = self
        for _ in range(exponent - 1):
            result = result * self
        return result

    # two elements are equal when they are the same value in the same field;
    # comparing is not counted as an operation
    def __int__(self) -> int:
        return int(self.value)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, FieldElement):
            return NotImplemented
        return self.F is other.F and bool(self.value == other.value)

    def __hash__(self) -> int:
        return hash((self.F, int(self.value)))

    def __repr__(self) -> str:
        return f"FieldElement({self.value})"
