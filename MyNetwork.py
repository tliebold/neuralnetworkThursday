class MyNetwork:
    def __init__(self):
        self.epochs = 0
        self.layers = []

    def add_layer(self, layer):
        self.layers.append(layer)

    def train(self, epochs, training_data, validation_data):
        print("Training...")

    def predict(self, data):
        print("Predicting...")