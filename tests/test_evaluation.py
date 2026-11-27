
"""Unit tests for model evaluation and dataset splitting."""

import unittest

from model import LinearRegression

from evaluation import (
    mean_absolute_error,
    mean_squared_error,
    train_test_split,
)


class TestEvaluation(unittest.TestCase):

    def test_split_without_leakage(self):

        train_x, train_y, test_x, test_y = train_test_split(
            [1, 2, 3, 4, 5],
            [10, 20, 30, 40, 50],
            [1, 3]
        )

        self.assertEqual(
            (train_x, train_y),
            ([1, 3, 5], [10, 30, 50])
        )

        self.assertEqual(
            (test_x, test_y),
            ([2, 4], [20, 40])
        )

    def test_known_metric_results(self):

        self.assertEqual(
            mean_absolute_error([2, 4], [3, 7]), 2
        )

        self.assertEqual(
            mean_squared_error([2, 4], [3, 7]), 5
        )

    def test_invalid_metrics(self):

        for metric in (
            mean_absolute_error,
            mean_squared_error
        ):

            with self.subTest(metric=metric.__name__):

                with self.assertRaises(ValueError):
                    metric([], [])

                with self.assertRaises(ValueError):
                    metric([1, 2], [1])

    def test_invalid_split(self):

        cases = [
            ([1], [2], [0]),
            ([1, 2], [3], [0]),
            ([1, 2], [3, 4], []),
            ([1, 2], [3, 4], [1, 1]),
            ([1, 2], [3, 4], [2]),
            ([1, 2], [3, 4], [0, 1]),
        ]

        for inputs, targets, indices in cases:

            with self.subTest(
                case=(inputs, targets, indices)
            ):

                with self.assertRaises(ValueError):
                    train_test_split(inputs, targets, indices)

    def test_test_data_does_not_affect_training(self):

        hours = [1, 2, 3, 4, 5, 6, 7]
        scores = [22, 31, 43, 49, 63, 70, 83]

        train_x, train_y, _, _ = train_test_split(
            hours, scores, [2, 5]
        )

        model_1 = LinearRegression().fit(
            train_x, train_y
        )

        # Modify only the held-out test targets.
        modified_scores = [22, 31, 999, 49, 63, 999, 83]

        train_x2, train_y2, _, _ = train_test_split(
            hours, modified_scores, [2, 5]
        )

        model_2 = LinearRegression().fit(
            train_x2, train_y2
        )

        self.assertEqual(
            (model_1.weight, model_1.bias),
            (model_2.weight, model_2.bias)
        )

    def test_reference_results(self):

        hours = [1, 2, 3, 4, 5, 6, 7]
        scores = [22, 31, 43, 49, 63, 70, 83]

        train_x, train_y, test_x, test_y = train_test_split(
            hours, scores, [2, 5]
        )

        model = LinearRegression().fit(train_x, train_y)

        train_predictions = [
            model.predict(x) for x in train_x
        ]

        test_predictions = [
            model.predict(x) for x in test_x
        ]

        self.assertAlmostEqual(
            mean_squared_error(train_y, train_predictions),
            1.9649,
            places=4
        )

        self.assertAlmostEqual(
            mean_squared_error(test_y, test_predictions),
            3.5650,
            places=4
        )

        self.assertAlmostEqual(
            mean_absolute_error(train_y, train_predictions),
            1.1228,
            places=4
        )

        self.assertAlmostEqual(
            mean_absolute_error(test_y, test_predictions),
            1.8684,
            places=4
        )


if __name__ == "__main__":
    unittest.main()
