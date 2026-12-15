import math

from neural_networks.matrix import Matrix
from neural_networks.utils import generate_random


class Layer:
    # input_count: neurons in prev. layer, neuron_count: neurons in this layer
    def __init__(self, input_count: int, neuron_count: int):
        self.weights = Matrix.init(input_count, neuron_count).map(
            lambda _: generate_random()
        )
        self.bias = Matrix.init(1, neuron_count).map(lambda _: generate_random())

        self.last_inputs: Matrix | None = None
        self.last_output: Matrix | None = None

        self.weights_gradient: Matrix
        self.bias_gradient: Matrix

    def activationFn(self, x: float) -> float:
        return 1 / (1 + math.exp(-x))

    def feed_forward(self, inputs: Matrix) -> Matrix:
        self.last_inputs = inputs
        self.last_output = (inputs @ self.weights + self.bias).map(self.activationFn)

        return self.last_output

    def backprop(self, output_gradients: Matrix):
        if self.last_output is None or self.last_inputs is None:
            raise RuntimeError("Forward propagation must happen first")
        # This layer delta
        # δb1 = h1(1 - h1).δc.bw0
        # δb2 = h2(1 - h2).δc.bw1
        # We are already receiving: [δc.bw0, δc.bw1] from the next layer
        delta = self.last_output * (1 - self.last_output) * output_gradients

        # We only need to send input_gradient from this layer to previous layer
        # Remember the formula for calculating the delta for "a neuron"?
        # δ =  output (1 - output) * ∑(next_layer's deltas . weights going to next layer)

        # IMPORTANT: Calculate input_gradient before updating the weights.
        input_gradient = delta @ self.weights.T
        # Calculate weight and bias for this layer
        self.weights_gradient = self.last_inputs.T @ delta
        self.bias_gradient = delta.sum_columns()

        # We won't update the parameters immediately here. The optimizer(or external class will update the parameters)
        # Calculating Backprop: Layer 3 -> Layer 2 -> Layer 1
        # Updating parameters: Layer 1 -> Layer 2 -> Layer 3.

        # The input_gradient of this layer is passed ot previous layer as "output_gradients"
        return input_gradient

    def update_parameter(self, learning_rate):
        if self.weights_gradient is None or self.bias_gradient is None:
            raise RuntimeError("Backward propagation must happen first")

        self.weights = self.weights - learning_rate * self.weights_gradient

        self.bias = self.bias - learning_rate * self.bias_gradient
