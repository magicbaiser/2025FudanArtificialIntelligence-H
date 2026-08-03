import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, Subset
import numpy as np
from sklearn.model_selection import KFold
import pickle
import torchvision.transforms as transforms

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def read_mnist_images(filename):
    with open(filename, 'rb') as f:
        magic = int.from_bytes(f.read(4), 'big')
        num_images = int.from_bytes(f.read(4), 'big')
        rows = int.from_bytes(f.read(4), 'big')
        cols = int.from_bytes(f.read(4), 'big')
        data = np.frombuffer(f.read(), dtype = np.uint8)
        data = data.reshape(num_images, 1, rows, cols)
        return data

def read_mnist_labels(filename):
    with open(filename, 'rb') as f:
        magic = int.from_bytes(f.read(4), 'big')
        num_labels = int.from_bytes(f.read(4), 'big')
        data = np.frombuffer(f.read(), dtype = np.uint8)
        return data

class MNISTDataset(Dataset):
    def __init__(self, images, labels, transform = None):
        self.images = images
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        image = self.images[idx].astype(np.float32) / 255.0
        image = torch.tensor(image)
        label = self.labels[idx]
        if self.transform:
            image = self.transform(image)
        return image, torch.tensor(label)

transform = transforms.Normalize((0.1307,), (0.3081,))
train_images = read_mnist_images('train_data/train-images.idx3-ubyte')
train_labels = read_mnist_labels('train_data/train-labels.idx1-ubyte')
train_dataset = MNISTDataset(train_images, train_labels, transform = transform)

class CNN(nn.Module):
    def __init__(self):
        super(CNN, self).__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size = 3, padding = 1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size = 3, padding = 1)
        self.pool = nn.MaxPool2d(2, 2)
        self.dropout1 = nn.Dropout(0.25)
        self.fc1 = nn.Linear(64 * 7 * 7, 128)
        self.dropout2 = nn.Dropout(0.5)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.dropout1(x) 
        x = self.pool(F.relu(self.conv2(x)))
        x = self.dropout1(x)
        x = x.view(-1, 64 * 7 * 7)
        x = F.relu(self.fc1(x))
        x = self.dropout2(x)
        x = self.fc2(x)
        return x

def train_and_evaluate(model, train_loader, val_loader, criterion, optimizer, num_epochs, eval_interval, is_final = False):
    val_accuracies = []
    for epoch in range(num_epochs):
        model.train()
        train_loss = 0.0
        train_correct = 0
        for data, target in train_loader:
            data, target = data.to(device), target.to(device)
            optimizer.zero_grad()
            outputs = model(data)
            loss = criterion(outputs, target)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * data.size(0)
            _, predicted = torch.max(outputs, 1)
            train_correct += (predicted == target).sum().item()
        if not is_final and (epoch + 1) % eval_interval == 0:
            train_loss = train_loss / len(train_loader.dataset)
            train_accuracy = train_correct / len(train_loader.dataset)
            model.eval()
            val_loss = 0.0
            val_correct = 0
            with torch.no_grad():
                for data, target in val_loader:
                    data, target = data.to(device), target.to(device)
                    outputs = model(data)
                    loss = criterion(outputs, target)
                    val_loss += loss.item() * data.size(0)
                    _, predicted = torch.max(outputs, 1)
                    val_correct += (predicted == target).sum().item()
            val_loss = val_loss / len(val_loader.dataset)
            val_accuracy = val_correct / len(val_loader.dataset)
            val_accuracies.append(val_accuracy)
            print(f'Epoch {epoch+1}/{num_epochs}, '
                  f'Train Loss: {train_loss:.4f}, Train Accuracy: {train_accuracy:.4f}, '
                  f'Val Loss: {val_loss:.4f}, Val Accuracy: {val_accuracy:.4f}')
        elif is_final:
            train_loss = train_loss / len(train_loader.dataset)
            train_accuracy = train_correct / len(train_loader.dataset)
            print(f'Epoch {epoch+1}/{num_epochs}, '
                  f'Train Loss: {train_loss:.4f}, Train Accuracy: {train_accuracy:.4f}')
    return val_accuracies

k_folds = 5
num_epochs = 10
eval_interval = 2
batch_size = 64
weight_decay = 1e-4
kfold = KFold(n_splits = k_folds, shuffle = True)
print(f"Starting {k_folds}-Fold Cross Validation")
all_val_accuracies = []
for fold, (train_ids, val_ids) in enumerate(kfold.split(train_dataset)):
    print(f"\nFold {fold + 1}/{k_folds}")
    train_subsampler = Subset(train_dataset, train_ids)
    val_subsampler = Subset(train_dataset, val_ids)
    train_loader = DataLoader(train_subsampler, batch_size = batch_size, shuffle = True)
    val_loader = DataLoader(val_subsampler, batch_size = batch_size, shuffle = False)
    model = CNN().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr = 0.001, weight_decay = weight_decay)
    fold_val_accuracies = train_and_evaluate(model, train_loader, val_loader, criterion, optimizer, num_epochs, eval_interval, is_final = False)
    all_val_accuracies.append(fold_val_accuracies[-1])
avg_val_accuracy = np.mean(all_val_accuracies)
print(f"\nAverage Validation Accuracy across {k_folds} folds (last epoch only): {avg_val_accuracy:.4f}")
print("\nTraining final model on the entire dataset")
final_train_loader = DataLoader(train_dataset, batch_size = batch_size, shuffle = True)
final_model = CNN().to(device)
final_criterion = nn.CrossEntropyLoss()
final_optimizer = optim.Adam(final_model.parameters(), lr = 0.001, weight_decay = weight_decay)
train_and_evaluate(final_model, final_train_loader, final_train_loader, final_criterion, final_optimizer, num_epochs, eval_interval, is_final = True)
with open('mnist_model.pkl', 'wb') as f:
    pickle.dump(final_model, f)