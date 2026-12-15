import random

from neural_networks.core import Network, gradient_check
from neural_networks.matrix import Matrix


def main() -> None:
    random.seed(42)

    inputs = Matrix([[0, 0], [0, 1], [1, 0], [1, 1]])
    targets = Matrix([[0], [1], [1], [0]])

    network = Network([2, 4, 1])
    result = gradient_check(network, inputs, targets)
    print("Gradient check passed:", result)

    # network.train(
    #     inputs=inputs,
    #     targets=targets,
    #     learning_rate=1,
    #     epochs=10_000,
    #     target_error=0.001,
    # )


if __name__ == "__main__":
    main()
