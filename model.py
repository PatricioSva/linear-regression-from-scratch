
"""Linear regression implemented from scratch using batch gradient descent."""


class LinearRegression:

    def __init__(self, learning_rate=0.01, epochs=3000):

        if learning_rate <= 0 or epochs < 1:
            raise ValueError(
                "Learning rate must be positive and epochs must be at least 1."
            )

        self.learning_rate = learning_rate
        self.epochs = epochs

        self.weight = 0.0
        self.bias = 0.0
        self.loss_history = []

    def predict(self, x):
        """Predict an output using the linear regression equation."""

        return self.weight * x + self.bias

    def fit(self, inputs, targets):
        """Train the model using batch gradient descent."""

        if len(inputs) != len(targets) or not inputs:
            raise ValueError(
                "Inputs and targets must have the same nonzero length."
            )

        n = len(inputs)
        self.loss_history = []

        for _ in range(self.epochs):

            # Calculate prediction errors.
            errors = [
                self.predict(x) - y
                for x, y in zip(inputs, targets)
            ]

            # Calculate the partial derivatives.
            weight_gradient = (2 / n) * sum(
                error * x
                for error, x in zip(errors, inputs)
            )

            bias_gradient = (2 / n) * sum(errors)

            # Update model parameters.
            self.weight -= (
                self.learning_rate * weight_gradient
            )

            self.bias -= (
                self.learning_rate * bias_gradient
            )

            # Calculate Mean Squared Error.
            mse = sum(
                (self.predict(x) - y) ** 2
                for x, y in zip(inputs, targets)
            ) / n

            self.loss_history.append(mse)

        return self
