#Hallo Timi! Lass das bitte stehen.
# und wenn nicht?

import numpy as np

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def sigmoid_derivative(x):
    return x * (1 - x)

# XOR dataset
X = np.array([[0, 0],
              [0, 1],
              [1, 0],
              [1, 1]])

y = np.array([[0], [1], [1], [0]])

# np.random.seed(42)

input_size = 2
hidden_size1 = 10
hidden_size2 = 10
output_size = 1

# Initialize weights and biases
W1 = np.random.randn(input_size, hidden_size1)
b1 = np.zeros((1, hidden_size1))

W2 = np.random.randn(hidden_size1, hidden_size2)
b2 = np.zeros((1, hidden_size2))

W3 = np.random.randn(hidden_size2, output_size)
b3 = np.zeros((1, output_size))

epochs = 100000
learning_rate = 0.1

for epoch in range(epochs):
    # Shuffle dataset indices for better SGD
    indices = np.arange(len(X))

    i = np.random.randint(len(X))

    x_sample = X[i].reshape(1, -1)  # shape (1,2)
    if epoch == 1:
        print(f"First epoch: X = {X[i]}")
    if epoch == 1:
        print(f"First epoch: x_sample = {x_sample}")
    y_sample = y[i].reshape(1, -1)  # shape (1,1)

    # Forward pass
    z1 = np.dot(x_sample, W1) + b1
    if epoch == 1:
        print(f"First epoch: W1 = {W1}")
    a1 = sigmoid(z1)
    if epoch == 1:
        print(f"First epoch: a1 = {a1}")

    z2 = np.dot(a1, W2) + b2
    a2 = sigmoid(z2)

    z3 = np.dot(a2, W3) + b3
    output = sigmoid(z3)

    # Compute loss (optional, per sample)
    loss = (y_sample - output) ** 2

    # Backpropagation
    d_output = (y_sample - output) * sigmoid_derivative(output)
    d_W3 = np.dot(a2.T, d_output)
    d_b3 = d_output

    d_a2 = np.dot(d_output, W3.T)
    d_z2 = d_a2 * sigmoid_derivative(a2)
    d_W2 = np.dot(a1.T, d_z2)
    d_b2 = d_z2

    d_a1 = np.dot(d_z2, W2.T)
    d_z1 = d_a1 * sigmoid_derivative(a1)
    d_W1 = np.dot(x_sample.T, d_z1)
    d_b1 = d_z1

    # Update weights and biases
    W3 += learning_rate * d_W3
    b3 += learning_rate * d_b3

    W2 += learning_rate * d_W2
    b2 += learning_rate * d_b2

    W1 += learning_rate * d_W1
    b1 += learning_rate * d_b1

    # Print loss every 1000 epochs using full dataset (optional)
    if epoch % 1000 == 0:
        # Forward pass for whole dataset to evaluate loss
        a1_full = sigmoid(np.dot(X, W1) + b1)
        a2_full = sigmoid(np.dot(a1_full, W2) + b2)
        output_full = sigmoid(np.dot(a2_full, W3) + b3)
        full_loss = np.mean((y - output_full) ** 2)
        print(f"Epoch {epoch}, Loss: {full_loss:.4f}")

print("\nFinal outputs after training:")
print(output_full)
