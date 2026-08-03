import numpy as np
import pickle

def relu(x):
    return np.maximum(0, x)

def relu_derivative(x):
    return np.where(x > 0, 1, 0)

def softmax(x):
    exp_x = np.exp(x - np.max(x, axis = 1, keepdims = True))
    return exp_x / np.sum(exp_x, axis = 1, keepdims = True)

def cross_entropy_loss(y_pred, y_true):
    eps = 1e-15
    y_pred = np.clip(y_pred, eps, 1 - eps)
    return -np.mean(np.sum(y_true * np.log(y_pred), axis = 1))

class NeuralNetwork:
    def __init__(self, layers, activation = 'relu', learning_rate = 0.1, task = 'classification', dropout_rate = 0.5):
        self.layers = layers
        self.activation = activation
        self.learning_rate = learning_rate
        self.task = task
        self.dropout_rate = dropout_rate
        self.weights = [np.random.randn(layers[i], layers[i + 1]) * np.sqrt(2.0 / layers[i]) 
                        for i in range(len(layers) - 1)]
        self.biases = [np.zeros((1, layers[i + 1])) for i in range(len(layers) - 1)]
        self.zs = []
        self.as_ = []
        self.dropout_masks = []

    def forward(self, x, training = True):
        self.zs = []
        self.as_ = [x]
        self.dropout_masks = []
        a = x
        for i in range(len(self.weights)):
            z = np.dot(a, self.weights[i]) + self.biases[i]
            self.zs.append(z)
            if i < len(self.weights) - 1:
                a = relu(z) if self.activation == 'relu' else z
                if training and self.dropout_rate > 0: 
                    mask = np.random.binomial(1, 1 - self.dropout_rate, size = a.shape) / (1 - self.dropout_rate)
                    a *= mask
                    self.dropout_masks.append(mask)
            else: 
                a = softmax(z) if self.task == 'classification' else z
            self.as_.append(a)
        return self.as_[-1]

    def backward(self, x, y, current_lr):
        y_pred = self.as_[-1]
        delta = y_pred - y  
        batch_size = x.shape[0]
        for i in range(len(self.weights) - 1, -1, -1):
            dw = np.dot(self.as_[i].T, delta) / batch_size
            db = np.mean(delta, axis = 0, keepdims = True)
            self.weights[i] -= current_lr * dw 
            self.biases[i] -= current_lr * db
            if i > 0:
                delta = np.dot(delta, self.weights[i].T) * relu_derivative(self.zs[i - 1])
                if self.dropout_rate > 0:
                    delta *= self.dropout_masks[i - 1]

    def train(self, x_train, y_train, x_val, y_val, epochs, batch_size, lr_decay_epochs = 10, lr_decay_factor = 0.95):
        current_lr = self.learning_rate 
        for epoch in range(epochs):
            if epoch > 0 and epoch % lr_decay_epochs == 0:
                current_lr *= lr_decay_factor
                print(f"Epoch {epoch}, Learning Rate decayed to: {current_lr:.6f}")
            indices = np.random.permutation(x_train.shape[0])
            x_train_shuffled = x_train[indices]
            y_train_shuffled = y_train[indices]
            for i in range(0, len(x_train), batch_size):
                x_batch = x_train_shuffled[i:i + batch_size]
                y_batch = y_train_shuffled[i:i + batch_size]
                self.forward(x_batch, training = True) 
                self.backward(x_batch, y_batch, current_lr)  
            if epoch % 10 == 0:
                train_pred = self.forward(x_train, training = False) 
                train_loss = cross_entropy_loss(train_pred, y_train)
                train_acc = self.accuracy(x_train, np.argmax(y_train, axis = 1))
                val_pred = self.forward(x_val, training = False) 
                val_loss = cross_entropy_loss(val_pred, y_val)
                val_acc = self.accuracy(x_val, np.argmax(y_val, axis = 1))
                print(f"Epoch {epoch}, Train Acc: {train_acc:.4f}, Train Loss: {train_loss:.4f}, "
                      f"Val Acc: {val_acc:.4f}, Val Loss: {val_loss:.4f}")

    def predict(self, x):
        y_pred = self.forward(x, training = False)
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

def to_one_hot(labels, num_classes=10):
    return np.eye(num_classes)[labels]

train_images = read_mnist_images('train_data/train-images.idx3-ubyte')
train_labels = read_mnist_labels('train_data/train-labels.idx1-ubyte')
np.random.seed(1)
indices = np.random.permutation(train_images.shape[0])
train_idx, val_idx = indices[:50000], indices[50000:60000]
x_train, x_val = train_images[train_idx], train_images[val_idx]
y_train, y_val = train_labels[train_idx], train_labels[val_idx]
y_train_onehot = to_one_hot(y_train)
y_val_onehot = to_one_hot(y_val)
layers = [784, 1024, 10]
nn = NeuralNetwork(layers, activation = 'relu', learning_rate = 0.12, task = 'classification', dropout_rate = 0.5)
nn.train(x_train, y_train_onehot, x_val, y_val_onehot, epochs = 100, batch_size = 256)
train_pred = nn.forward(x_train, training = False)
final_train_acc = nn.accuracy(x_train, np.argmax(y_train_onehot, axis = 1))
final_train_loss = cross_entropy_loss(train_pred, y_train_onehot)
val_pred = nn.forward(x_val, training = False)
final_val_acc = nn.accuracy(x_val, np.argmax(y_val_onehot, axis = 1))
final_val_loss = cross_entropy_loss(val_pred, y_val_onehot)
print(f"\nFinal Train Accuracy: {final_train_acc:.4f}, Final Train Loss: {final_train_loss:.4f}")
print(f"Final Validation Accuracy: {final_val_acc:.4f}, Final Validation Loss: {final_val_loss:.4f}")
model = {'weights': nn.weights, 'biases': nn.biases}
with open('BP_model.pkl', 'wb') as f:
    pickle.dump(model, f)