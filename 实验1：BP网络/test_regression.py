import numpy as np
import pickle

def relu(x):
    return np.maximum(0, x)

class NeuralNetwork:
    def __init__(self, layers, activation = 'relu', task = 'regression'):
        self.layers = layers
        self.activation = activation
        self.task = task
        self.weights = None
        self.biases = None

    def forward(self, x):
        a = x
        for i in range(len(self.weights)):
            z = np.dot(a, self.weights[i]) + self.biases[i]
            if i < len(self.weights) - 1: 
                a = relu(z) if self.activation == 'relu' else z
            else: 
                a = z  
        return a

    def predict(self, x):
        return self.forward(x)

    def calculate_loss(self, x, y):
        y_pred = self.predict(x)
        return np.mean((y_pred - y) ** 2) / 2  

    def calculate_mae(self, x, y):
        y_pred = self.predict(x)
        return np.mean(np.abs(y_pred - y))  

def load_model(filename, layers):
    nn = NeuralNetwork(layers)
    with open(filename, 'rb') as f:
        model = pickle.load(f)
    nn.weights = model['weights']
    nn.biases = model['biases']
    return nn

np.random.seed(42) 
x_test = np.random.uniform(-np.pi, np.pi, (300, 1))
y_test = np.sin(x_test)
layers = [1, 30, 1] 
nn = load_model('regression_model.pkl', layers)
y_pred = nn.predict(x_test)
test_mse = nn.calculate_loss(x_test, y_test)
test_mae = nn.calculate_mae(x_test, y_test)
print(f"Test MSE: {test_mse:.6f}")
print(f"Test MAE: {test_mae:.6f}")