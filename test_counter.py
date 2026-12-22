import unittest

import galois

from counter import OpCounter
from field_element import FieldElement

# the field these tests run in
F = galois.GF(1031)


class TestOperatorCounter(unittest.TestCase):
    def test_counter(self) -> None:
        """Add and sub are both counted as "add"; mul is counted separately."""
        with OpCounter() as counts:
            a = FieldElement(F, F.Random())
            b = FieldElement(F, F.Random())
            _ = a + b
            _ = a - b
            _ = a * b

        self.assertEqual(counts["add"], 2)  # one addition + one subtraction
        self.assertEqual(counts["sub"], 0)  # nothing is recorded as "sub"
        self.assertEqual(counts["mul"], 1)
        print("Counts:", counts)

    def test_separate_counters(self) -> None:
        """Prover and verifier counters don't leak into each other."""
        with OpCounter() as prover_counter:
            a = FieldElement(F, F.Random())
            b = FieldElement(F, F.Random())
            _ = a + b
            _ = a - b
            _ = a * b

        with OpCounter() as verifier_counter:
            a = FieldElement(F, F.Random())
            b = FieldElement(F, F.Random())
            _ = a + b
            _ = a * b

        print("Prover counter:", prover_counter)
        print("Verifier counter:", verifier_counter)
        self.assertEqual(prover_counter, OpCounter(add=2, mul=1))
        self.assertEqual(verifier_counter, OpCounter(add=1, mul=1))

    def test_ops_outside_context_not_counted(self) -> None:
        with OpCounter() as counts:
            pass
        a = FieldElement(F, F(3))
        b = FieldElement(F, F(5))
        _ = a + b
        self.assertEqual(sum(counts.values()), 0)

    def test_pow_counts_multiplications(self) -> None:
        """x**3 is two multiplications; x**0 and x**1 are none."""
        x = FieldElement(F, F(3))
        with OpCounter() as counts:
            cubed = x**3
            _ = x**0
            _ = x**1
        self.assertEqual(counts, OpCounter(mul=2))
        self.assertEqual(cubed.value, F(3) ** 3)


if __name__ == "__main__":
    unittest.main()
