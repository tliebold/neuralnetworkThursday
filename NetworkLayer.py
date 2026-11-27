class NetworkLayer:
    def __init__(self, neurons):
        self.neurons = neurons
        self.input_size = None

    def add_neuron(self, neuron):
        if self.input_size is not None:
            neuron.initialize_weights(self.input_size)
        self.neurons.append(neuron)

    def connect(self, input_size):
        if self.input_size == input_size:
            return
        if self.input_size is not None:
            raise ValueError("Layer is already connected to a different input size")
        for neuron in self.neurons:
            neuron.initialize_weights(input_size)
        self.input_size = input_size

    def get_neurons(self):
        return self.neurons

    def get_output(self, inputs):
        return [neuron.get_output(inputs) for neuron in self.neurons]

class InputLayer:
    def __init__(self, input_size):
        self.input_size = input_size

    def get_output(self, inputs):
        values = list(inputs)
        if len(values) != self.input_size:
            raise ValueError(f"Expected {self.input_size} inputs, got {len(values)}")
        return values
