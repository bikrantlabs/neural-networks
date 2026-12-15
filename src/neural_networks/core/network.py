from neural_networks.matrix import Matrix

from .layer import Layer


class Network:
    def __init__(self, architecture: list[int]):
        if len(architecture) < 2:
            raise ValueError("Network must have at least an input and output layer")
        if any(neuron_count <= 0 for neuron_count in architecture):
            raise ValueError("Every layer must have at least one neuron")

        self.layers: list[Layer] = []
        for input_count, neuron_count in zip(
            architecture[:-1], architecture[1:], strict=True
        ):
            self.layers.append(Layer(input_count, neuron_count))

    def train(
        self,
        inputs: Matrix,
        targets: Matrix,
        learning_rate: float,
        epochs: int,
        target_error: float = 0.001,
    ) -> None:
        for epoch in range(epochs):
            prediction = self.forward(inputs)
            loss = self.calculate_loss(prediction, targets)

            if epoch % 100 == 0:
                print(f"Epoch: {epoch:5d} | Loss: {loss:.8f}")
            if loss <= target_error:
                print(f"Converged at epoch {epoch + 1}")
                break

            output_gradient = (prediction - targets) * (2 / len(prediction))
            self.backward(output_gradient)
            self.update_parameters(learning_rate)
        else:
            print("Training did not converge")

    def forward(self, inputs: Matrix) -> Matrix:
        current_output = inputs
        for layer in self.layers:
            current_output = layer.feed_forward(current_output)
        return current_output

    def backward(self, output_gradients: Matrix) -> None:
        for layer in reversed(self.layers):
            output_gradients = layer.backprop(output_gradients)

    def update_parameters(self, learning_rate: float) -> None:
        for layer in self.layers:
            layer.update_parameter(learning_rate)

    def calculate_loss(self, prediction: Matrix, targets: Matrix) -> float:
        error = prediction - targets
        mean_squared_error = (error**2) * (1 / prediction.rows)
        return float(mean_squared_error.sum())
