import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, Subset
import numpy as np
import pickle
import torchvision.transforms as transforms
from simple_resnet18 import resnet18, ResNet18_Weights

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
    def __init__(self, images, labels, transform=None):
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

transform = transforms.Compose([
    transforms.RandomRotation(10),
    transforms.Normalize((0.1307,), (0.3081,))
])

train_images = read_mnist_images('train_data/train-images.idx3-ubyte')
train_labels = read_mnist_labels('train_data/train-labels.idx1-ubyte')
train_dataset = MNISTDataset(train_images, train_labels, transform = transform)

class SimplifiedResNet(nn.Module):
    def __init__(self):
        super(SimplifiedResNet, self).__init__()
        resnet = resnet18(weights = None)
        self.conv1 = nn.Conv2d(1, 64, kernel_size = 7, stride = 2, padding = 3, bias = False)
        self.bn1 = resnet.bn1 
        self.relu = resnet.relu 
        self.maxpool = resnet.maxpool 
        self.layer1 = resnet.layer1 
        self.layer2 = resnet.layer2 
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1)) 
        self.dropout = nn.Dropout(0.5)  
        self.fc1 = nn.Linear(128, 128)  
        self.fc2 = nn.Linear(128, 10)  

    def forward(self, x):
        x = self.conv1(x)   
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x) 
        x = self.layer1(x) 
        x = self.layer2(x) 
        x = self.avgpool(x)  
        x = x.view(-1, 128)  
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)      
        return x

def train_and_evaluate(model, train_loader, val_loader, criterion, optimizer, scheduler, num_epochs, eval_interval, is_final=False):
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
        train_loss = train_loss / len(train_loader.dataset)
        train_accuracy = train_correct / len(train_loader.dataset)
        scheduler.step() 
        if not is_final and (epoch + 1) % eval_interval == 0:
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
                  f'Val Loss: {val_loss:.4f}, Val Accuracy: {val_accuracy:.4f}, '
                  f'Learning Rate: {scheduler.get_last_lr()[0]:.6f}')
        elif is_final:
            print(f'Epoch {epoch+1}/{num_epochs}, '
                  f'Train Loss: {train_loss:.4f}, Train Accuracy: {train_accuracy:.4f}')
    return val_accuracies

num_epochs = 15
eval_interval = 1
batch_size = 64
weight_decay = 1e-3
dataset_size = len(train_dataset)
indices = list(range(dataset_size))
np.random.shuffle(indices)
val_size = dataset_size // 5
train_size = dataset_size - val_size
train_indices = indices[:train_size]
val_indices = indices[train_size:]
train_subset = Subset(train_dataset, train_indices)
val_subset = Subset(train_dataset, val_indices)
train_loader = DataLoader(train_subset, batch_size = batch_size, shuffle = True)
val_loader = DataLoader(val_subset, batch_size = batch_size, shuffle = False)
print("Training and validating with 4/5 train and 1/5 validation split")
model = SimplifiedResNet().to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay = weight_decay)
scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max = num_epochs)
val_accuracies = train_and_evaluate(model, train_loader, val_loader, criterion, optimizer, scheduler, num_epochs, eval_interval, is_final = False)
print(f"\nFinal Validation Accuracy (last epoch): {val_accuracies[-1]:.4f}")
print("\nTraining final model on the entire dataset")
final_train_loader = DataLoader(train_dataset, batch_size = batch_size, shuffle = True)
final_model = SimplifiedResNet().to(device)
final_criterion = nn.CrossEntropyLoss()
final_optimizer = optim.Adam(final_model.parameters(), lr = 0.001, weight_decay = weight_decay)
final_scheduler = optim.lr_scheduler.CosineAnnealingLR(final_optimizer, T_max = num_epochs)
train_and_evaluate(final_model, final_train_loader, final_train_loader, final_criterion, final_optimizer, final_scheduler, num_epochs, eval_interval, is_final = True)
with open('Res_mnist_model.pkl', 'wb') as f:
    pickle.dump(final_model, f)