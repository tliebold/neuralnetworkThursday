from MyNetwork import MyNetwork
from MyNetworkLayer import MyNetworkLayer

network = MyNetwork()

inputLayer = MyNetworkLayer(2, 5)
network.add_layer(inputLayer)

hidden1 = MyNetworkLayer(5, 5)
network.add_layer(hidden1)

outputLayer = MyNetworkLayer(5, 1)
network.add_layer(outputLayer)

network.train(
    50000,
    [
        [0, 0],
        [0, 1],
        [1, 0],
        [1, 1]
    ],
    [
        [0],
        [1],
        [1],
        [0]
    ]
)

pred1 = network.predict([0,1])
pred2 = network.predict([1,1])