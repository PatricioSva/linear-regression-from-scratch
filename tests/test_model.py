
"""Unit tests for the linear regression model."""

import unittest

from model import LinearRegression


class TestLinearRegression(unittest.TestCase):

    def test_initial_prediction(self):
        self.assertEqual(
            LinearRegression().predict(5), 0.0
        )

    def test_learning(self):

        model = LinearRegression(
            learning_rate=0.01,
            epochs=3000
        )

        model.fit(
            [1, 2, 3, 4],
            [3, 5, 7, 9]
        )

        self.assertAlmostEqual(
            model.predict(5), 11, delta=0.1
        )

        self.assertLess(
            model.loss_history[-1],
            model.loss_history[0]
        )

    def test_invalid_input_sizes(self):

        with self.assertRaises(ValueError):
            LinearRegression().fit([1, 2], [3])

    def test_invalid_parameters(self):

        with self.assertRaises(ValueError):
            LinearRegression(learning_rate=0)


if __name__ == "__main__":
    unittest.main()
