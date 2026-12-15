import copy


def gradient_check(
    network,
    inputs,
    targets,
    epsilon: float = 1e-5,
    tolerance: float = 1e-5,
):
    # Work on a copy so the original network remains untouched.
    network_copy = copy.deepcopy(network)

    # First, calculate analytical gradients using backpropagation.
    prediction = network_copy.forward(inputs)

    output_gradient = (prediction - targets) * (2 / len(prediction))

    network_copy.backward(output_gradient)

    total_parameters = 0
    passed_parameters = 0
    failed_parameters = 0

    print("\nNumerical Gradient Checking")
    print("-" * 65)

    # Check every weight and bias in every layer.
    for layer_index, layer in enumerate(network_copy.layers):
        parameters = [
            ("weights", layer.weights, layer.weights_gradient),
            ("bias", layer.bias, layer.bias_gradient),
        ]

        for parameter_name, parameter_matrix, analytical_gradients in parameters:
            for row in range(parameter_matrix.rows):
                for column in range(len(parameter_matrix.data[row])):
                    total_parameters += 1

                    # Preserve the original parameter value.
                    original_value = parameter_matrix.data[row][column]

                    # Calculate loss with the parameter increased.
                    parameter_matrix.data[row][column] = original_value + epsilon

                    prediction = network_copy.forward(inputs)
                    loss_plus = network_copy.calculate_loss(prediction, targets)

                    # Calculate loss with the parameter decreased.
                    parameter_matrix.data[row][column] = original_value - epsilon

                    prediction = network_copy.forward(inputs)
                    loss_minus = network_copy.calculate_loss(prediction, targets)

                    # Restore the original parameter.
                    parameter_matrix.data[row][column] = original_value

                    # Numerical gradient using central difference.
                    numerical_gradient = (loss_plus - loss_minus) / (2 * epsilon)

                    # Gradient calculated by backpropagation.
                    analytical_gradient = analytical_gradients.data[row][column]

                    # Calculate relative error.
                    denominator = max(
                        1e-8,
                        abs(analytical_gradient),
                        abs(numerical_gradient),
                    )

                    relative_error = (
                        abs(analytical_gradient - numerical_gradient) / denominator
                    )

                    passed = relative_error < tolerance

                    if passed:
                        passed_parameters += 1
                    else:
                        failed_parameters += 1

                    status = "PASS" if passed else "FAIL"

                    print(
                        f"Layer {layer_index + 1} | "
                        f"{parameter_name}[{row}, {column}] | "
                        f"Analytical: {analytical_gradient:.8f} | "
                        f"Numerical: {numerical_gradient:.8f} | "
                        f"Relative Error: {relative_error:.8e} | "
                        f"{status}"
                    )

    print("-" * 65)
    print(f"Total parameters: {total_parameters}")
    print(f"Passed: {passed_parameters}")
    print(f"Failed: {failed_parameters}")

    return failed_parameters == 0
