
"""Project 001, version 0.2.0: linear regression training and evaluation."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from evaluation import (
    mean_absolute_error,
    mean_squared_error,
    train_test_split,
)

from model import LinearRegression


def run():

    # Synthetic dataset.
    hours = [1, 2, 3, 4, 5, 6, 7]
    scores = [22, 31, 43, 49, 63, 70, 83]

    # Separate training and testing observations.
    train_x, train_y, test_x, test_y = train_test_split(
        hours, scores, test_indices=[2, 5]
    )

    # Train exclusively on the training dataset.
    model = LinearRegression(
        learning_rate=0.01,
        epochs=3000
    )

    model.fit(train_x, train_y)

    # Generate predictions.
    train_predictions = [
        model.predict(x) for x in train_x
    ]

    test_predictions = [
        model.predict(x) for x in test_x
    ]

    # Calculate evaluation metrics.
    train_mse = mean_squared_error(
        train_y, train_predictions
    )

    test_mse = mean_squared_error(
        test_y, test_predictions
    )

    train_mae = mean_absolute_error(
        train_y, train_predictions
    )

    test_mae = mean_absolute_error(
        test_y, test_predictions
    )

    # Display experiment results.
    print("Project 001 | Version 0.2.0 | Synthetic data")

    print(
        f"Training: {len(train_x)} samples | "
        f"Testing: {len(test_x)} samples"
    )

    print(
        f"Weight: {model.weight:.4f} | "
        f"Bias: {model.bias:.4f}"
    )

    print(
        f"Training MSE: {train_mse:.4f} | "
        f"Test MSE: {test_mse:.4f}"
    )

    print(
        f"Training MAE: {train_mae:.4f} | "
        f"Test MAE: {test_mae:.4f}"
    )

    print(
        f"Prediction for 8 hours (extrapolation): "
        f"{model.predict(8):.2f}"
    )

    print(
        "Warning: only two test samples; "
        "results do not establish real-world performance."
    )

    # Create the results directory.
    output_dir = Path(__file__).resolve().parent / "results"
    output_dir.mkdir(exist_ok=True)

    # Visualize predictions and dataset split.
    plt.figure()

    plt.scatter(
        train_x, train_y,
        marker="o",
        label="Training (5)"
    )

    plt.scatter(
        test_x, test_y,
        marker="x",
        s=85,
        label="Testing (2)"
    )

    plt.plot(
        hours,
        [model.predict(x) for x in hours],
        label="Fitted Regression Line"
    )

    plt.xlabel("Study Hours (Synthetic)")
    plt.ylabel("Score (Synthetic)")
    plt.title("Linear Regression: Training vs. Testing")
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        output_dir / "predictions_v0_2_0.png"
    )

    plt.close()

    # Visualize training loss.
    plt.figure()

    plt.plot(
        range(1, len(model.loss_history) + 1),
        model.loss_history
    )

    plt.xlabel("Epoch")
    plt.ylabel("Training MSE")
    plt.title("Training Loss over Epochs")
    plt.tight_layout()

    plt.savefig(
        output_dir / "loss_v0_2_0.png"
    )

    plt.close()

    print("Charts saved in results/")

    return {
        "model": model,
        "train_x": train_x,
        "test_x": test_x,
        "train_mse": train_mse,
        "test_mse": test_mse,
        "train_mae": train_mae,
        "test_mae": test_mae,
    }


if __name__ == "__main__":
    run()
