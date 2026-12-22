import unittest

import galois

from counter import OpCounter
from field_element import FieldElement
from prover import Prover
from verifier import Verifier

# the field these tests run in
F = galois.GF(1031)


# Subclasses with simple methods, since the real sum-check methods are not
# working yet. They go through the same CountedRole wrapping as Prover/Verifier.
class _Prover(Prover):
    def mul(self, a: FieldElement, b: FieldElement) -> FieldElement:
        return a * b

    def fail(self, a: FieldElement, b: FieldElement) -> None:
        _ = a + b
        raise ValueError("boom")


class _Verifier(Verifier):
    def check(self, prover: _Prover, a: FieldElement, b: FieldElement) -> FieldElement:
        product = prover.mul(a, b)  # prover's work
        return product + a - b  # verifier's work


def _setup(n: int = 1) -> tuple[_Prover, _Verifier]:
    values = [FieldElement(F, F(i + 1)) for i in range(2**n)]
    return _Prover(F, n, values), _Verifier(F, n, values)


class TestRoleCounters(unittest.TestCase):
    def setUp(self) -> None:
        self.a = FieldElement(F, F(3))
        self.b = FieldElement(F, F(5))

    def test_prover_method_counts_to_prover(self) -> None:
        prover, verifier = _setup()
        _ = prover.mul(self.a, self.b)
        self.assertEqual(prover.counter, OpCounter(mul=1))
        self.assertEqual(sum(verifier.counter.values()), 0)

    def test_nested_call_splits_counts(self) -> None:
        """Verifier calling into the prover: each side gets its own ops."""
        prover, verifier = _setup()
        _ = verifier.check(prover, self.a, self.b)
        self.assertEqual(prover.counter, OpCounter(mul=1))
        self.assertEqual(verifier.counter, OpCounter(add=2))

    def test_counts_accumulate_across_calls(self) -> None:
        prover, _ = _setup()
        prover.mul(self.a, self.b)
        prover.mul(self.a, self.b)
        self.assertEqual(prover.counter, OpCounter(mul=2))

    def test_each_instance_has_its_own_counter(self) -> None:
        p1, _ = _setup()
        p2, _ = _setup()
        p1.mul(self.a, self.b)
        self.assertEqual(p1.counter, OpCounter(mul=1))
        self.assertEqual(sum(p2.counter.values()), 0)

    def test_exception_restores_counter(self) -> None:
        """After a method raises, ops are no longer counted to that party."""
        prover, _ = _setup()
        with self.assertRaises(ValueError):
            prover.fail(self.a, self.b)
        _unused = self.a + self.b  # outside any role method
        self.assertEqual(prover.counter, OpCounter(add=1))

    def test_ops_outside_methods_not_counted(self) -> None:
        prover, verifier = _setup()
        _unused = self.a * self.b
        self.assertEqual(sum(prover.counter.values()), 0)
        self.assertEqual(sum(verifier.counter.values()), 0)


if __name__ == "__main__":
    unittest.main()
