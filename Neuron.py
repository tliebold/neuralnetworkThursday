import random
from math import tanh


class Neuron:
    def __init__(self, *, nonlinear=False):
        self.weights = []
        self.bias = 0.0
        self.nonlinear = nonlinear

    def initialize_weights(self, input_size):
        self.weights = [random.uniform(-0.1, 0.1) for _ in range(input_size)]

    def get_output(self, inputs):
        score = sum(
            weight * value for weight, value in zip(self.weights, inputs, strict=True)
        ) + self.bias
        return tanh(score) if self.nonlinear else score

    def activation_derivative(self, output):
        return 1 - output ** 2 if self.nonlinear else 1

    def feedback(self, inputs, delta, learning_rate):
        for index, value in enumerate(inputs):
            self.weights[index] += learning_rate * delta * value
        self.bias += learning_rate * delta
