class Perceptron:
    def __init__(self, number_of_inputs: int, learning_rate: float = 0.1) -> None:
        self.weights: list[float] = [0.0] * number_of_inputs  # One weight per input
        self.bias: float = 0.0
        self.learning_rate: float = learning_rate

    def predict(self, input_sample: list[float]) -> int:
        weighted_sum: float = 0.0

        for index in range(len(self.weights)):
            weighted_sum = weighted_sum + self.weights[index] * input_sample[index]

        # Apply bias
        weighted_sum += self.bias
        return self.activate(weighted_sum)

    def activate(self, weighted_sum) -> int:
        if weighted_sum >= 0:
            return 1
        else:
            return 0

    def learn(self, input_sample: list[float], target: int) -> None:
        # Update old weights

        prediction_error: int = target - self.predict(input_sample)

        for index in range(len(self.weights)):
            self.weights[index] = (
                self.weights[index]
                + self.learning_rate * prediction_error * input_sample[index]
            )

        # Update the bias
        self.bias = self.bias + self.learning_rate * prediction_error


def main():

    # AND Training Inputs
    training_inputs: list[list[float]] = [
        [0.0, 0.0],
        [0.0, 1.0],
        [1.0, 0.0],
        [1.0, 1.0],
    ]

    # Outputs
    training_outputs: list[int] = [0, 0, 0, 1]

    perceptron = Perceptron(number_of_inputs=2, learning_rate=0.1)

    MAX_EPOCHS = 1000

    for epoch in range(1, MAX_EPOCHS + 1):
        mistake_count = 0
        sum_of_squared_errors = 0

        for input_sample, target_output in zip(training_inputs, training_outputs):
            prediction = perceptron.predict(input_sample)
            if prediction != target_output:
                mistake_count = mistake_count + 1

            prediction_error = target_output - prediction
            sum_of_squared_errors += prediction_error**2

            perceptron.learn(input_sample, target_output)

        # Calculating mean square error in each epoch(after the network
        # has learned from entire training_inputs)
        # Not useful for perceptron, but is good to implement
        mean_square_error = sum_of_squared_errors / len(training_inputs)
        # Get the updated weights are learning
        rounded_weights = [round(weight, 2) for weight in perceptron.weights]
        print(
            f"epoch {epoch}  mistakes: {mistake_count}  "
            f"weights={rounded_weights}  bias={round(perceptron.bias, 2)} "
            f"mean_square_error ={mean_square_error}"
        )
        if mistake_count == 0:  # Learned!
            break

    print("\nResults:")
    for input_sample in training_inputs:
        print(
            f"{int(input_sample[0])} AND {int(input_sample[1])} "
            f"= {perceptron.predict(input_sample)}"
        )


if __name__ == "main":
    main()
