"""The original XOR implementation written directly with matrix operations."""

import math
import random

from neural_networks.matrix import Matrix


def generate_random() -> float:
    return random.uniform(-0.5, 0.5)


def sigmoid(x: float) -> float:
    return 1 / (1 + math.exp(-x))


def activate(weighted_sum: Matrix) -> Matrix:
    return weighted_sum.map(sigmoid)


def feed_forward(
    inputs: Matrix,
    hidden_weights: Matrix,
    hidden_bias: Matrix,
    output_weights: Matrix,
    output_bias: Matrix,
) -> tuple[Matrix, Matrix]:
    hidden_output = activate(inputs @ hidden_weights + hidden_bias)
    prediction = activate(hidden_output @ output_weights + output_bias)
    return hidden_output, prediction


def learn(
    inputs: Matrix,
    target: Matrix,
    hidden_weights: Matrix,
    hidden_bias: Matrix,
    output_weights: Matrix,
    output_bias: Matrix,
    learning_rate: float,
) -> tuple[float, Matrix, Matrix, Matrix, Matrix]:
    hidden_output, prediction = feed_forward(
        inputs, hidden_weights, hidden_bias, output_weights, output_bias
    )

    error = prediction - target
    mean_square_error = (error**2) * (1 / prediction.rows)
    print("MSE: ", mean_square_error.sum())

    output_delta = (
        (prediction - target) * prediction * (1 - prediction) * (2 / len(prediction))
    )
    hidden_delta = (output_delta @ output_weights.T) * (
        hidden_output * (1 - hidden_output)
    )

    output_weights = output_weights - learning_rate * (hidden_output.T @ output_delta)
    output_bias = output_bias - learning_rate * output_delta.sum()
    hidden_weights = hidden_weights - learning_rate * (inputs.T @ hidden_delta)
    hidden_bias = hidden_bias - learning_rate * hidden_delta.sum_columns()

    return (
        float(mean_square_error.sum()),
        hidden_weights,
        hidden_bias,
        output_weights,
        output_bias,
    )


def train(
    inputs: Matrix,
    target: Matrix,
    hidden_weights: Matrix,
    hidden_bias: Matrix,
    output_weights: Matrix,
    output_bias: Matrix,
    learning_rate: float,
    epochs: int,
    target_error: float = 0.001,
) -> tuple[Matrix, Matrix, Matrix, Matrix]:
    for epoch in range(epochs):
        _, prediction = feed_forward(
            inputs, hidden_weights, hidden_bias, output_weights, output_bias
        )
        print("Predictions:", prediction.data)
        mistake_count = sum(
            (value[0] >= 0.5) != (expected[0] == 1)
            for value, expected in zip(prediction.data, target.data, strict=True)
        )

        mse, hidden_weights, hidden_bias, output_weights, output_bias = learn(
            inputs,
            target,
            hidden_weights,
            hidden_bias,
            output_weights,
            output_bias,
            learning_rate,
        )
        print(f"============ EPOCH: {epoch} ============")
        print(f"mistakes = {mistake_count}")

        if mse <= target_error:
            print(f"Converged at epoch {epoch + 1}, MSE: {mse}")
            break
    else:
        print("Training did not converge")

    return hidden_weights, hidden_bias, output_weights, output_bias


def main() -> None:
    random.seed(42)

    inputs = Matrix([[0, 0], [0, 1], [1, 0], [1, 1]])
    targets = Matrix([[0], [1], [1], [0]])

    # Preserve the original initialization order for reproducible comparison.
    hidden_bias = Matrix.init(1, 2).map(lambda _: generate_random())
    hidden_weights = Matrix.init(2, 2).map(lambda _: generate_random())
    output_weights = Matrix.init(2, 1).map(lambda _: generate_random())
    output_bias = Matrix.init(1, 1).map(lambda _: generate_random())

    train(
        inputs,
        targets,
        hidden_weights,
        hidden_bias,
        output_weights,
        output_bias,
        learning_rate=1,
        epochs=10_000,
    )


if __name__ == "__main__":
    main()
