
# Linear Regression from Scratch

**Project 001 | Machine Learning & Applied Mathematics**

A hands-on implementation of linear regression in pure Python using batch gradient descent, without relying on pre-built machine learning algorithms.

**Version:** 0.2.0 — November 21, 2026

## Project Motivation

The main objective is to understand how a machine learning model learns from data, focusing on the mathematical principles behind parameter optimization, prediction errors, and model evaluation.

## Key Features

- Linear regression implemented from scratch.
- Batch gradient descent.
- Weight and bias optimization.
- Mean Squared Error (MSE).
- Mean Absolute Error (MAE).
- Reproducible training and testing split.
- Training loss visualization.
- Prediction visualization.
- Ten automated tests.
- Data leakage prevention test.

## Mathematical Foundations

The linear regression model is defined as:

$$\hat{y} = wx + b$$

Where:

- x represents the input feature.
- w represents the model weight.
- b represents the bias.
- ŷ represents the predicted value.

The model parameters are optimized using batch gradient descent.

## Dataset

The dataset consists of seven synthetic observations relating study hours to hypothetical academic scores.

- Training set: 5 observations.
- Test set: 2 observations.
- Training inputs: 1, 2, 4, 5, and 7 hours.
- Test inputs: 3 and 6 hours.

The dataset is entirely fictional and intended exclusively for educational purposes.

## Reference Results — Version 0.2.0

| Metric | Training Set | Test Set |
|---|---:|---:|
| MSE | 1.9649 | 3.5650 |
| MAE | 1.1228 | 1.8684 |

These results were obtained during the original local execution.

The small dataset does not support reliable conclusions about model generalization.

## Technologies

- Python
- Matplotlib
- Git
- Python unittest

## Repository Structure

```text
main.py
model.py
evaluation.py
tests/
├── test_model.py
└── test_evaluation.py
results/
DEVELOPMENT_LOG.md
requirements.txt
README.md
```

## Getting Started

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python main.py
```

## Running Tests

```bash
python -m unittest discover -s tests -v
```

## Limitations

- All observations are synthetic.
- The training and test datasets are extremely small.
- Test observations are selected using fixed indices.
- Predictions outside the observed range represent extrapolation.
- The model is not intended for real-world academic predictions.

## Future Development

- Experiment with larger datasets.
- Compare different learning rates.
- Analyze gradient descent convergence.
- Explore alternative training and testing splits.
- Extend the implementation to multiple linear regression.

## Transparency

The initial implementation and version 0.2.0 were developed with AI assistance. Independent experiments, code modifications, and validation are progressively documented.

## Author

**Alysson Henrique Patrício da Silva**

Computer Science Student | Academic Teaching Assistant

Machine Learning · Artificial Intelligence · Applied Mathematics

[GitHub](https://github.com/PatricioSva) |
[LinkedIn](https://www.linkedin.com/in/alysson-henrique-patrício-da-silva-596657449/)


## Experiment Visualizations

### Linear Regression Predictions

![Predictions](results/predictions_v0_2_0.png)

### Training Loss

![Training Loss](results/loss_v0_2_0.png)

For further details, see the
[Experiment Report](results/evaluation_v0_2_0.md)
and [Development Log](DEVELOPMENT_LOG.md).
