
# Experiment Report | Version 0.2.0

## Configuration

- Synthetic study hours: [1, 2, 3, 4, 5, 6, 7]
- Synthetic scores: [22, 31, 43, 49, 63, 70, 83]
- Training inputs: [1, 2, 4, 5, 7]
- Testing inputs: [3, 6]
- Learning rate: 0.01
- Epochs: 3000
- Optimization: Batch gradient descent

## Reference Results

| Parameter | Value |
|---|---:|
| Weight | 10.2456 |
| Bias | 10.6667 |
| Training MSE | 1.9649 |
| Test MSE | 3.5650 |
| Training MAE | 1.1228 |
| Test MAE | 1.8684 |
| Prediction for 8 hours | 92.63 |

## Prediction Visualization

![Linear regression predictions](predictions_v0_2_0.png)

## Training Loss

![Training loss](loss_v0_2_0.png)

## Interpretation

Both MSE and MAE were higher on the testing observations
than on the training observations.

However, the extremely small dataset does not provide
sufficient evidence of model generalization.

The prediction for eight hours represents extrapolation
and should not be used for real-world decisions.

## Validation

The internationalized implementation preserves the
reference results and mathematical behavior of the
original implementation.

Ten automated tests passed during local validation.

All data is synthetic and intended for educational purposes.
