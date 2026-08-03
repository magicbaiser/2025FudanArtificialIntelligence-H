import numpy as np
import pickle

def relu(x):
    return np.maximum(0, x)

def relu_derivative(x):
    return np.where(x > 0, 1, 0)

class NeuralNetwork:
    def __init__(self, layers, activation = 'relu', learning_rate = 0.01, task = 'regression'):
        self.layers = layers 
        self.activation = activation
        self.learning_rate = learning_rate
        self.task = task
        self.weights = [np.random.randn(layers[i], layers[i + 1]) * 0.1 for i in range(len(layers) - 1)]
        self.biases = [np.zeros((1, layers[i + 1])) for i in range(len(layers) - 1)]
        self.zs = []
        self.as_ = [] 

    def forward(self, x):
        self.zs = []
        self.as_ = [x]
        a = x
        for i in range(len(self.weights)):
            z = np.dot(a, self.weights[i]) + self.biases[i]
            self.zs.append(z)
            if i < len(self.weights) - 1: 
                a = relu(z) if self.activation == 'relu' else z
            else: 
                a = z 
            self.as_.append(a)
        return self.as_[-1]

    def backward(self, x, y):
        y_pred = self.as_[-1]
        delta = y_pred - y 
        batch_size = x.shape[0]
        for i in range(len(self.weights) - 1, -1, -1):
            dw = np.dot(self.as_[i].T, delta) / batch_size
            db = np.mean(delta, axis = 0, keepdims = True)
            self.weights[i] -= self.learning_rate * dw
            self.biases[i] -= self.learning_rate * db
            if i > 0:
                delta = np.dot(delta, self.weights[i].T) * relu_derivative(self.zs[i - 1])

    def train(self, x_train, y_train, epochs, batch_size):
        for epoch in range(epochs):
            indices = np.random.permutation(x_train.shape[0])
            x_train_shuffled = x_train[indices]
            y_train_shuffled = y_train[indices]
            for i in range(0, len(x_train), batch_size):
                x_batch = x_train_shuffled[i:i + batch_size]
                y_batch = y_train_shuffled[i:i + batch_size]
                self.forward(x_batch)
                self.backward(x_batch, y_batch)
            if epoch % 100 == 0:
                loss = self.calculate_loss(x_train, y_train)
                print(f"Epoch {epoch}, Loss: {loss:.6f}")

    def calculate_loss(self, x, y):
        y_pred = self.forward(x)
        return np.mean((y_pred - y) ** 2) / 2  

    def predict(self, x):
        return self.forward(x)

np.random.seed(0)
x_train = np.random.uniform(-np.pi, np.pi, (3000, 1))
y_train = np.sin(x_train)
x_val = np.random.uniform(-np.pi, np.pi, (1000, 1))
y_val = np.sin(x_val)
layers = [1, 30, 1]
nn = NeuralNetwork(layers, activation = 'relu', learning_rate = 0.01, task = 'regression')
nn.train(x_train, y_train, epochs = 2000, batch_size = 32)
y_pred_val = nn.predict(x_val)
loss_val = nn.calculate_loss(x_val, y_val)
print(f"Validation Loss: {loss_val:.6f}")
model = {'weights': nn.weights, 'biases': nn.biases}
with open('regression_model.pkl', 'wb') as f:
    pickle.dump(model, f)