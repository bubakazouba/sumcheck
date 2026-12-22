import unittest

from benchmark import best_fit


class TestBestFit(unittest.TestCase):
    def test_recovers_an_exponential_formula(self) -> None:
        ns = list(range(1, 9))
        fit = best_fit(ns, [float(4 * 4**n - 4 * 2**n + 1) for n in ns])
        self.assertEqual(fit.coefficients, [4, -4, 0, 1])
        self.assertTrue(fit.exact)
        self.assertEqual(fit.formula(plain=True), "4*4^n - 4*2^n + 1")
        self.assertEqual(fit.at(20), 4 * 4**20 - 4 * 2**20 + 1)

    def test_recovers_a_straight_line(self) -> None:
        ns = list(range(1, 9))
        fit = best_fit(ns, [float(2 * n + 3) for n in ns])
        self.assertEqual(fit.formula(plain=True), "2n + 3")
        self.assertTrue(fit.exact)

    def test_reports_when_the_formula_is_only_approximate(self) -> None:
        ns = list(range(1, 9))
        fit = best_fit(ns, [float(n**3) for n in ns])  # not one of the shapes
        self.assertFalse(fit.exact)


if __name__ == "__main__":
    unittest.main()
