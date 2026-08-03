import numpy as np
import pickle

def relu(x):
    return np.maximum(0, x)

def softmax(x):
    exp_x = np.exp(x - np.max(x, axis = 1, keepdims = True))
    return exp_x / np.sum(exp_x, axis = 1, keepdims = True)

class NeuralNetwork:
    def __init__(self, layers, activation = 'relu', task = 'classification'):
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
                a = softmax(z) if self.task == 'classification' else z
        return a

    def predict(self, x):
        y_pred = self.forward(x)
        if self.task == 'classification':
            return np.argmax(y_pred, axis = 1)
        return y_pred

    def accuracy(self, x, y):
        pred = self.predict(x)
        return np.mean(pred == y)

def read_mnist_images(filename):
    with open(filename, 'rb') as f:
        magic = int.from_bytes(f.read(4), 'big')
        num_images = int.from_bytes(f.read(4), 'big')
        rows = int.from_bytes(f.read(4), 'big')
        cols = int.from_bytes(f.read(4), 'big')
        data = np.frombuffer(f.read(), dtype = np.uint8).reshape(num_images, rows * cols)
        return data / 255.0  

def read_mnist_labels(filename):
    with open(filename, 'rb') as f:
        magic = int.from_bytes(f.read(4), 'big')
        num_labels = int.from_bytes(f.read(4), 'big')
        labels = np.frombuffer(f.read(), dtype = np.uint8)
        return labels

def load_model(filename, layers):
    nn = NeuralNetwork(layers)
    with open(filename, 'rb') as f:
        model = pickle.load(f)
    nn.weights = model['weights']
    nn.biases = model['biases']
    return nn

train_images = read_mnist_images('train_data/train-images.idx3-ubyte')
train_labels = read_mnist_labels('train_data/train-labels.idx1-ubyte')
np.random.seed(42) 
indices = np.random.permutation(train_images.shape[0])
val_idx = indices[50000:60000]
x_test = train_images[val_idx] 
y_test = train_labels[val_idx]
layers = [784, 1024, 10] 
nn = load_model('classification_model.pkl', layers)
y_pred = nn.predict(x_test)
test_acc = nn.accuracy(x_test, y_test)
print(f"Test Accuracy: {test_acc:.4f}")