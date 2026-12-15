from __future__ import annotations

from collections.abc import Callable

Scalar = int | float


class Matrix:
    def __init__(self, data: list[list[Scalar]]):
        if not data:
            raise ValueError("Matrix cannot be empty.")

        if not data[0]:
            raise ValueError("Matrix rows cannot be empty.")

        cols = len(data[0])

        if any(len(row) != cols for row in data):
            raise ValueError("All matrix rows must have equal length.")

        self.data = [list(row) for row in data]
        self.rows = len(data)
        self.cols = cols

    def _check_dimensions(self, other: Matrix):
        if self.rows != other.rows or self.cols != other.cols:
            raise ValueError(
                f"Matrix dimensions must match: {self.shape} != {other.shape}"
            )

    @property
    def shape(self):
        return (self.rows, self.cols)

    def _elementwise(self, other, operation):
        if isinstance(other, Matrix):
            # Same dimensions
            if self.shape == other.shape:
                return Matrix(
                    [
                        [operation(a, b) for a, b in zip(row_a, row_b)]
                        for row_a, row_b in zip(self.data, other.data)
                    ]
                )

            # Row broadcasting: (n x m) + (1 x m)
            if other.rows == 1 and other.cols == self.cols:
                return Matrix(
                    [
                        [operation(a, b) for a, b in zip(row_a, other.data[0])]
                        for row_a in self.data
                    ]
                )

            raise ValueError(
                f"Incompatible matrix dimensions: {self.shape} and {other.shape}"
            )

        # Scalar operation
        return Matrix([[operation(value, other) for value in row] for row in self.data])

    # Addition
    def __add__(self, other):
        return self._elementwise(other, lambda a, b: a + b)

    def __radd__(self, other):
        return self + other

    # Subtraction
    def __sub__(self, other):
        return self._elementwise(other, lambda a, b: a - b)

    def __rsub__(self, other):
        return Matrix([[other - value for value in row] for row in self.data])

    # Multiplication (element-wise or scalar)
    def __mul__(self, other):
        return self._elementwise(other, lambda a, b: a * b)

    def __rmul__(self, other):
        return self * other

    # Division
    def __truediv__(self, other):
        return self._elementwise(other, lambda a, b: a / b)

    def __rtruediv__(self, other):
        return Matrix([[other / value for value in row] for row in self.data])

    # Floor division
    def __floordiv__(self, other):
        return self._elementwise(other, lambda a, b: a // b)

    # Power
    def __pow__(self, other):
        return self._elementwise(other, lambda a, b: a**b)

    # Matrix multiplication
    def __matmul__(self, other):
        if not isinstance(other, Matrix):
            raise TypeError("Matrix multiplication requires another Matrix.")

        if self.cols != other.rows:
            raise ValueError(f"Incompatible dimensions: {self.shape} @ {other.shape}")

        result = []

        for row in self.data:
            result_row = []

            for col in zip(*other.data, strict=True):
                value = sum(a * b for a, b in zip(row, col, strict=True))
                result_row.append(value)

            result.append(result_row)

        return Matrix(result)

    @classmethod
    def init(cls, rows: int, cols: int) -> Matrix:
        if rows <= 0 or cols <= 0:
            raise ValueError("Matrix dimensions must be positive.")

        return cls([[0 for _ in range(cols)] for _ in range(rows)])

    def map(self, function: Callable[[float], float]) -> Matrix:
        return Matrix([[function(element) for element in row] for row in self.data])

    def sum_columns(self) -> Matrix:
        return Matrix([[sum(column) for column in zip(*self.data, strict=True)]])

    # Negation
    def __neg__(self):
        return self * -1

    # Equality
    def __eq__(self, other):
        if not isinstance(other, Matrix):
            return False

        return self.data == other.data

    # Transpose
    @property
    def T(self):
        return Matrix([list(row) for row in zip(*self.data, strict=True)])

    # Sum of all elements
    def sum(self):
        return sum(sum(row) for row in self.data)

    # Representation
    def __repr__(self):
        return f"Matrix({self.data})"

    def __str__(self):
        return "\n".join(str(row) for row in self.data)

    def __len__(self):
        return self.rows

    def __getitem__(self, index):
        return self.data[index]
