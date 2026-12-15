import math
import random

from neural_networks.matrix import Matrix


def generate_random():
    return random.uniform(-0.5, 0.5)


# @title Activation Function
def sigmoid(x: float) -> float:
    return 1 / (1 + math.exp(-x))


def activate(weighted_sum: Matrix):
    return weighted_sum.map(sigmoid)


# @title Forward Pass/ Feed Forward


"""
Inputs: n * 2
Hidden weights: 2 * 2
Hidden Bias: 1 * 2

Output Weights: n * 1
Output Bias: 1 * 1
"""


def feed_forward(
    inputs: Matrix,
    hidden_weights: Matrix,
    hidden_bias: Matrix,
    output_weights: Matrix,
    output_bias: Matrix,
) -> tuple[Matrix, Matrix]:

    # Hidden layer output
    hidden_output = activate(inputs @ hidden_weights + hidden_bias)

    # Final prediction(Output neuron output)
    prediction = activate(hidden_output @ output_weights + output_bias)

    # Hidden output: 4 * 2, Prediction: 4 * 1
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
    mean_square_error = (error**2) * (1 / (prediction.rows))
    print("MSE: ", mean_square_error.sum())

    # Output Delta δz = (z - t).z.(z - t).2/n
    # Although prediction and target are all 4 * 1 matrices, element wise multiplication
    # (Hadamard product) will work.
    # Output Delta: 4 * 1
    output_delta = (
        (prediction - target) * prediction * (1 - prediction) * (2 / len(prediction))
    )

    # Hidden Deltas = h1(1- h1).δz.w5 => H(1 - H).δz.Output_Weights
    # But we need to transform here to match the shape for matrix multiplication
    ## Hidden Delta  = 4 * 2
    hidden_delta = (output_delta @ output_weights.T) * (
        hidden_output * (1 - hidden_output)
    )

    # Update Weights to Output Layer
    # Wnew = Wold - LR * Gradient, Gradient = Delta(Neuron).InputGoingToThatNeuron
    # All output weights are updated in a batch
    output_weights = output_weights - (learning_rate * (hidden_output.T @ output_delta))

    # For bias, we sum the delta contribution for all samples. 1 by 1
    output_bias = output_bias - (learning_rate * output_delta.sum())

    # Hidden Layers Updated Weights :
    hidden_weights = hidden_weights - (learning_rate * (inputs.T @ hidden_delta))

    # Hidden layers bias = 1 * 2
    hidden_bias = hidden_bias - (learning_rate * (hidden_delta.sum_columns()))
    return (
        float(mean_square_error.sum()),
        hidden_weights,
        hidden_bias,
        output_weights,
        output_bias,
    )


target_error = 0.001


def train(
    inputs: Matrix,
    target: Matrix,
    hidden_weights: Matrix,
    hidden_bias: Matrix,
    output_weights: Matrix,
    output_bias: Matrix,
    learning_rate: float,
    epochs: int,
) -> tuple[Matrix, Matrix, Matrix, Matrix]:

    for epoch in range(epochs):
        mistake_count = 0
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
        print("Training did not converged")
    return hidden_weights, hidden_bias, output_weights, output_bias


def main():
    random.seed(42)

    LEARNING_RATE = 1
    EPOCHS = 10000
    X = Matrix(
        [
            [0, 0],
            [0, 1],
            [1, 0],
            [1, 1],
        ]
    )

    Y = Matrix([[0], [1], [1], [0]])

    hidden_bias = Matrix.init(1, 2).map(lambda _: generate_random())
    hidden_weights = Matrix.init(2, 2).map(lambda _: generate_random())

    output_weights = Matrix.init(2, 1).map(lambda _: generate_random())
    output_bias = Matrix.init(1, 1).map(lambda _: generate_random())

    hidden_weights, hidden_bias, output_weights, output_bias = train(
        X,
        Y,
        hidden_weights,
        hidden_bias,
        output_weights,
        output_bias,
        LEARNING_RATE,
        EPOCHS,
    )
    print("From XOR")

    # Now test
    test = Matrix(
        [
            [0, 0],
            [0, 1],
            [1, 0],
            [1, 1],
        ]
    )
    _, prediction = feed_forward(
        test, hidden_weights, hidden_bias, output_weights, output_bias
    )

    print("Prediction data: ", prediction)


if __name__ == "__main__":
    main()
