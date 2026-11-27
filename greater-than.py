import random

from NeuralNetwork import NeuralNetwork
from NetworkLayer import InputLayer, NetworkLayer
from Neuron import Neuron


def classify(score):
    if score > 0.5:
        return 1
    if score < -0.5:
        return -1
    return 0


def main():
    input_layer = InputLayer(input_size=2)
    hidden_layer = NetworkLayer([Neuron(nonlinear=True) for _ in range(4)])
    output_layer = NetworkLayer([Neuron()])
    network = NeuralNetwork(input_layer, [hidden_layer, output_layer])
    pairs = [(a, b) for a in range(10) for b in range(10)]
    iterations = 100000
    labels = {-1: "<", 0: "==", 1: ">"}
    for iteration in range(1, iterations + 1):
        a = random.randint(0, 9)
        b = random.randint(0, 9)
        inputs = [a / 9, b / 9]
        expected = (a > b) - (a < b)

        if iteration > iterations - 10:
            score, = network.predict(inputs)
            predicted = labels[classify(score)]
            print(
                f"Iteration {iteration}: prediction {a} {predicted} {b} "
                f"(score: {score:.4f}), expected {a} {labels[expected]} {b}"
            )
        network.train(inputs, [expected], learning_rate=0.03)

    correct = 0
    for a, b in pairs:
        score, = network.predict([a / 9, b / 9])
        expected = (a > b) - (a < b)
        correct += classify(score) == expected

    print(f"Correct comparisons: {correct}/{len(pairs)}")

    custom_pairs = [(9, 9), (1, 1), (100, 100), (1, 99), (999, 1000), (100, 99)]
    print("\nCustom predictions:")
    for a, b in custom_pairs:
        score, = network.predict([a / 9, b / 9])
        predicted = labels[classify(score)]
        expected = (a > b) - (a < b)
        print(f"{a} {predicted} {b} (score: {score:.4f}), expected {a} {labels[expected]} {b}")


if __name__ == "__main__":
    main()
