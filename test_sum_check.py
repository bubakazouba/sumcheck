import unittest
from unittest import mock

import galois

from counter import OpCounter
from field_element import Field, FieldElement
from prover import Prover
from prover2 import Prover2
from prover3 import Prover3
from univariate_polynomial import UnivariatePolynomial
from verifier import SumCheckProver, Verifier

# the field these tests run in
F = galois.GF(1031)

# Every test below runs once per prover in this list. Add a new prover here and
# it gets the whole suite (honest, wrong-sum, consistent-cheater, bookkeeping).
PROVERS: list[type[SumCheckProver]] = [Prover, Prover2, Prover3]


def _random_values(n: int) -> list[FieldElement]:
    return [FieldElement(F, int(F.Random())) for _ in range(2**n)]


def _true_sum(values: list[FieldElement]) -> FieldElement:
    return FieldElement(F, sum((v.value for v in values), start=F(0)))


def _bent(g: UnivariatePolynomial, error: FieldElement) -> UnivariatePolynomial:
    """g(X) + error*X, as a NEW polynomial.

    A copy on purpose: Prover3 keeps the g it returned (self.g_j) and uses it
    next round, so bending it in place would also corrupt the prover's own
    state and test something other than "the prover sent a bent polynomial"."""
    return UnivariatePolynomial(g.F, [g.coefficients[0], g.coefficients[1] + error])


class _Wrapped:
    """Wraps an honest prover of class `base` and forwards everything to it.
    The cheaters below override just the messages they lie about. Wrapping
    (instead of subclassing) works for any prover in PROVERS and keeps the
    honest prover's own state untouched."""

    base: type[SumCheckProver]

    def __init__(self, F: Field, n: int, values: list[FieldElement]) -> None:
        self.F = F
        self.values = values
        self.inner = self.base(F, n, values)

    @property
    def counter(self) -> OpCounter:
        return self.inner.counter

    def compute_sum(self) -> FieldElement:
        return self.inner.compute_sum()

    def compute_univariate_polynomial(self) -> UnivariatePolynomial:
        return self.inner.compute_univariate_polynomial()

    def compute_univariate_polynomial_next(self, r: FieldElement) -> UnivariatePolynomial:
        return self.inner.compute_univariate_polynomial_next(r)


def wrong_sum_prover(base: type[SumCheckProver]) -> type[SumCheckProver]:
    """A prover that claims H + 1 but otherwise follows `base`'s protocol."""

    class WrongSum(_Wrapped):
        def compute_sum(self) -> FieldElement:
            return super().compute_sum() + FieldElement(self.F, 1)

    WrongSum.base = base
    WrongSum.__name__ = f"WrongSum[{base.__name__}]"
    return WrongSum


def consistent_cheater(base: type[SumCheckProver]) -> type[SumCheckProver]:
    """A prover that claims H + 1 and bends every polynomial so each round
    check passes.

    The honest round polynomial is g_j(X) = c0 + c1*X. The cheater
    sends g_j'(X) = c0 + (c1 + error)*X = g_j(X) + error*X.

    g_j'(0) + g_j'(1) = g_j(0) + g_j(1) + error.
    """

    class Cheater(_Wrapped):
        # how much the cheater's current claim differs from the truth
        error: FieldElement

        def compute_sum(self) -> FieldElement:
            # claim H + 1 instead of H
            return super().compute_sum() + FieldElement(self.F, 1)

        def compute_univariate_polynomial(self) -> UnivariatePolynomial:
            # We need g_1'(0) + g_1'(1) == H'.
            # We have that g_1(0) + g_1(1) = H, so if we set g_1'(1) = g_1(1) + 1 and g_1'(0) = g_1(0) we are good
            # So we simply need g_1'(X) = g_1(X) + 1*X
            self.error = FieldElement(self.F, 1)
            return _bent(super().compute_univariate_polynomial(), self.error)

        def compute_univariate_polynomial_next(self, r: FieldElement) -> UnivariatePolynomial:
            # Round j. We need g_j'(0) + g_j'(1) == g_{j-1}'(r)
            # but at round j-1 we provided g_{j-1}'(X) = g_{j-1}(X) + error*X, so g_{j-1}'(r) = g_{j-1}(r) + error*r
            # so we need g_j'(1) = g_j(1) + error*r
            g = super().compute_univariate_polynomial_next(r)
            self.error = self.error * r
            return _bent(g, self.error)

        # Cheater would succeed if error*r_n = 0

    Cheater.base = base
    Cheater.__name__ = f"Cheater[{base.__name__}]"
    return Cheater


class TestSumCheck(unittest.TestCase):
    def test_honest_prover_is_accepted_with_the_true_sum(self) -> None:
        for prover in PROVERS:
            for n in (1, 2, 3, 4, 5):
                with self.subTest(prover=prover.__name__, n=n):
                    values = _random_values(n)
                    result = Verifier(F, n, values).execute_sum_check_protocol(prover)
                    self.assertEqual(result, _true_sum(values))

    def test_wrong_sum_is_rejected(self) -> None:
        for prover in PROVERS:
            for n in (1, 2, 3, 4):
                with self.subTest(prover=prover.__name__, n=n):
                    values = _random_values(n)
                    result = Verifier(F, n, values).execute_sum_check_protocol(
                        wrong_sum_prover(prover)
                    )
                    self.assertIsNone(result)

    def test_consistent_cheater_is_caught_by_the_final_check(self) -> None:
        # fix the verifier's challenges to a non-zero value so the outcome
        # does not depend on luck (a challenge of 0 hides this cheat)
        with mock.patch.object(F, "Random", return_value=F(7)):
            for prover in PROVERS:
                for n in (1, 2, 3, 4):
                    with self.subTest(prover=prover.__name__, n=n):
                        values = _random_values(n)
                        result = Verifier(F, n, values).execute_sum_check_protocol(
                            consistent_cheater(prover)
                        )
                        self.assertIsNone(result)

    def test_verifier_creates_the_prover_itself(self) -> None:
        for prover in PROVERS:
            with self.subTest(prover=prover.__name__):
                values = _random_values(3)
                verifier = Verifier(F, 3, values)
                self.assertIsNone(verifier.prover)  # no prover until the protocol runs

                cls = wrong_sum_prover(prover)
                verifier.execute_sum_check_protocol(cls)
                made = verifier.prover
                self.assertIsInstance(made, cls)  # the class it was given
                assert made is not None
                self.assertIs(made.values, values)  # built from the verifier's values
                assert isinstance(made, _Wrapped)
                self.assertIsInstance(made.inner, prover)  # and the real prover inside it
                self.assertIs(made.inner.values, values)

    def test_each_run_gets_a_fresh_prover(self) -> None:
        for prover in PROVERS:
            with self.subTest(prover=prover.__name__):
                values = _random_values(3)
                verifier = Verifier(F, 3, values)

                self.assertEqual(verifier.execute_sum_check_protocol(prover), _true_sum(values))
                first_prover = verifier.prover
                self.assertEqual(verifier.execute_sum_check_protocol(prover), _true_sum(values))
                self.assertIsNot(verifier.prover, first_prover)

    def test_prover_and_verifier_each_report_their_own_count(self) -> None:
        for prover in PROVERS:
            with self.subTest(prover=prover.__name__):
                values = _random_values(3)
                verifier = Verifier(F, 3, values)
                verifier.execute_sum_check_protocol(prover)
                made = verifier.prover
                assert made is not None

                print(f"{prover.__name__} counts:", made.counter, "| verifier:", verifier.counter)
                # only "add" (additions and subtractions together) and "mul" are counted
                self.assertEqual(set(made.counter), {"add", "mul"})
                self.assertEqual(set(verifier.counter), {"add", "mul"})
                # (The old check "prover does more mults than the verifier" was a
                # property of the naive Prover only: the folding provers do fewer
                # mults than the verifier's own MLE evaluation, so it can't apply
                # to every prover in the list.)

    def test_all_provers_send_the_same_polynomials(self) -> None:
        """Same values + same challenges => every prover sends identical g_1..g_n.
        Catches a prover that passes the verifier's checks by luck but computes
        something different from the reference Prover."""
        with mock.patch.object(F, "Random", return_value=F(7)):
            for n in (1, 2, 3, 4, 5):
                values = _random_values(n)
                r = FieldElement(F, 7)
                transcripts: dict[str, list[list[FieldElement]]] = {}
                for prover in PROVERS:
                    p = prover(F, n, values)
                    sent = [[p.compute_sum()], p.compute_univariate_polynomial().coefficients]
                    for _ in range(1, n):
                        sent.append(p.compute_univariate_polynomial_next(r).coefficients)
                    transcripts[prover.__name__] = sent
                reference = transcripts[PROVERS[0].__name__]
                for name, sent in transcripts.items():
                    with self.subTest(prover=name, n=n):
                        self.assertEqual(sent, reference)


if __name__ == "__main__":
    unittest.main()
