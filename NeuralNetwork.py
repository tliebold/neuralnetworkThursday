class NeuralNetwork:
    def __init__(self, input_layer, layers):
        self.input_layer = input_layer
        self.layers = []
        for layer in layers:
            self.add_layer(layer)

    def add_layer(self, layer):
        if self.layers:
            input_size = len(self.layers[-1].get_neurons())
        else:
            input_size = self.input_layer.input_size
        layer.connect(input_size)
        self.layers.append(layer)

    def get_output_layer(self):
        return self.layers[-1]

    def _forward(self, inputs):
        outputs = [self.input_layer.get_output(inputs)]
        for layer in self.layers:
            outputs.append(layer.get_output(outputs[-1]))
        return outputs

    def predict(self, inputs):
        return self._forward(inputs)[-1]

    def train(self, inputs, targets, learning_rate):
        outputs = self._forward(inputs)
        errors = [
            target - output for target, output in zip(targets, outputs[-1], strict=True)
        ]

        for index in reversed(range(len(self.layers))):
            neurons = self.layers[index].get_neurons()
            previous_outputs = outputs[index]
            deltas = [
                error * neuron.activation_derivative(output)
                for neuron, error, output in zip(neurons, errors, outputs[index + 1])
            ]
            # Use the original weights to pass the error back before updating them.
            errors = [
                sum(neuron.weights[i] * delta for neuron, delta in zip(neurons, deltas))
                for i in range(len(previous_outputs))
            ]
            for neuron, delta in zip(neurons, deltas):
                neuron.feedback(previous_outputs, delta, learning_rate)
