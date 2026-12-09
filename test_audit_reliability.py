import io
import unittest
from contextlib import redirect_stdout
from portfolio_audit import print_reliability, reliability


class ReliabilityTests(unittest.TestCase):
    def test_endpoints_and_exact_band_boundaries(self):
        pairs = [(0, 0), (0.199, 1), (0.2, 0), (0.4, 1), (0.6, 0), (0.8, 1), (1, 1)]
        groups = reliability(pairs)
        self.assertEqual(groups, [pairs[:2], pairs[2:3], pairs[3:4], pairs[4:5], pairs[5:]])

    def test_empty_bands_and_weighted_error(self):
        output = io.StringIO()
        with redirect_stdout(output):
            print_reliability([(0.1, 0), (0.1, 0), (0.9, 0)])
        self.assertIn("36.67 pp", output.getvalue())
        self.assertEqual(len(reliability([])), 5)
        self.assertTrue(all(not group for group in reliability([])))

    def test_invalid_observations(self):
        for observation in [(-0.01, 0), (1.1, 1), (0.4, 2), (float("nan"), 1)]:
            with self.subTest(observation=observation), self.assertRaises(ValueError):
                reliability([observation])


if __name__ == "__main__":
    unittest.main()
