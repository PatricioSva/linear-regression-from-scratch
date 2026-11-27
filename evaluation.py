
"""Educational data splitting and evaluation utilities."""


def train_test_split(inputs, targets, test_indices):
    """Split data using fixed test indices while preserving order."""

    if len(inputs) != len(targets) or len(inputs) < 2:
        raise ValueError(
            "At least two input-target pairs are required."
        )

    indices = list(test_indices)

    if not indices or len(set(indices)) != len(indices):
        raise ValueError(
            "Test indices must be unique and nonempty."
        )

    if any(
        not isinstance(i, int)
        or i < 0
        or i >= len(inputs)
        for i in indices
    ):
        raise ValueError("Invalid test index.")

    if len(indices) == len(inputs):
        raise ValueError(
            "At least one observation must remain for training."
        )

    indices = set(indices)

    train_x, train_y = [], []
    test_x, test_y = [], []

    for i, (x, y) in enumerate(zip(inputs, targets)):

        if i in indices:
            test_x.append(x)
            test_y.append(y)

        else:
            train_x.append(x)
            train_y.append(y)

    return train_x, train_y, test_x, test_y


def mean_squared_error(actual, predicted):
    """Calculate Mean Squared Error (MSE)."""

    if len(actual) != len(predicted) or not actual:
        raise ValueError(
            "Both lists must have the same nonzero length."
        )

    return sum(
        (y - prediction) ** 2
        for y, prediction in zip(actual, predicted)
    ) / len(actual)


def mean_absolute_error(actual, predicted):
    """Calculate Mean Absolute Error (MAE)."""

    if len(actual) != len(predicted) or not actual:
        raise ValueError(
            "Both lists must have the same nonzero length."
        )

    return sum(
        abs(y - prediction)
        for y, prediction in zip(actual, predicted)
    ) / len(actual)
