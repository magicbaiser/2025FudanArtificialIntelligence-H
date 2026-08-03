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

def unpickle(file):
    with open(file, 'rb') as fo:
        data = pickle.load(fo, encoding = 'bytes')
    return data

def load_cifar10_data(data_dir):
    train_images = []
    train_labels = []
    for i in range(1, 6):
        batch_file = data_dir + '/' + f'data_batch_{i}'
        batch = unpickle(batch_file)
        train_images.append(batch[b'data'])
        train_labels.extend(batch[b'labels'])
    train_images = np.concatenate(train_images, axis = 0)
    train_labels = np.array(train_labels)
    train_images = train_images.reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
    return train_images, train_labels

train_transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.RandomCrop(32, padding = 4),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(brightness = 0.2, contrast = 0.2, saturation = 0.2),
    transforms.ToTensor(),
])

val_transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.ToTensor(),
])

class CIFAR10Dataset(Dataset):
    def __init__(self, images, labels, transform = None):
        self.images = images
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        image = self.images[idx].astype(np.uint8)
        label = torch.tensor(self.labels[idx], dtype = torch.long)
        if self.transform:
            image = self.transform(image)
        else:
            image = torch.tensor(image.transpose(2, 0, 1), dtype = torch.float32) / 255.0
        return image, label

class CNN(nn.Module):
    def __init__(self):
        super(CNN, self).__init__()
        self.conv1 = nn.Conv2d(3, 32, kernel_size = 3, padding = 1)
        self.bn1 = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32, 64, kernel_size = 3, padding = 1)
        self.bn2 = nn.BatchNorm2d(64)
        self.pool1 = nn.MaxPool2d(2, 2)
        self.dropout1 = nn.Dropout(0.25)
        self.conv3 = nn.Conv2d(64, 128, kernel_size = 3, padding = 1)
        self.bn3 = nn.BatchNorm2d(128)
        self.conv4 = nn.Conv2d(128, 256, kernel_size = 3, padding = 1)
        self.bn4 = nn.BatchNorm2d(256)
        self.pool2 = nn.MaxPool2d(2, 2) 
        self.dropout2 = nn.Dropout(0.25)
        self.conv5 = nn.Conv2d(256, 512, kernel_size = 3, padding = 1)
        self.bn5 = nn.BatchNorm2d(512)
        self.pool3 = nn.MaxPool2d(2, 2)
        self.dropout3 = nn.Dropout(0.25)
        self.fc1 = nn.Linear(512 * 4 * 4, 1024) 
        self.bn6 = nn.BatchNorm1d(1024)
        self.dropout4 = nn.Dropout(0.5)
        self.fc2 = nn.Linear(1024, 10)

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = self.pool1(x)
        x = self.dropout1(x)
        x = F.relu(self.bn3(self.conv3(x)))
        x = F.relu(self.bn4(self.conv4(x)))
        x = self.pool2(x)
        x = self.dropout2(x)
        x = F.relu(self.bn5(self.conv5(x)))
        x = self.pool3(x)
        x = self.dropout3(x)
        x = x.view(-1, 512 * 4 * 4)
        x = F.relu(self.bn6(self.fc1(x)))
        x = self.dropout4(x)
        x = self.fc2(x)
        return x

def train_and_evaluate(model, train_loader, val_loader, criterion, optimizer, scheduler, num_epochs, eval_interval, is_final = False):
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
                  f'Train Loss: {train_loss:.4f}, Train Accuracy: {train_accuracy:.4f}, '
                  f'Learning Rate: {scheduler.get_last_lr()[0]:.6f}')
    return val_accuracies

data_dir = 'cifar-10-batches-py'
k_folds = 4
num_epochs = 50
eval_interval = 2
batch_size = 64
learning_rate = 0.01
weight_decay = 1e-4
momentum = 0.9
train_images, train_labels = load_cifar10_data(data_dir)
train_dataset = CIFAR10Dataset(train_images, train_labels, transform = train_transform)
val_dataset = CIFAR10Dataset(train_images, train_labels, transform = val_transform)
kfold = KFold(n_splits = k_folds, shuffle = True)
print(f"Starting {k_folds}-Fold Cross Validation")
all_val_accuracies = []
for fold, (train_ids, val_ids) in enumerate(kfold.split(train_dataset)):
    print(f"\nFold {fold + 1}/{k_folds}")
    train_subsampler = Subset(train_dataset, train_ids)
    val_subsampler = Subset(val_dataset, val_ids)
    train_loader = DataLoader(train_subsampler, batch_size = batch_size, shuffle = True)
    val_loader = DataLoader(val_subsampler, batch_size = batch_size, shuffle = False)
    model = CNN().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr = learning_rate, momentum = momentum, weight_decay = weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max = num_epochs)
    fold_val_accuracies = train_and_evaluate(model, train_loader, val_loader, criterion, optimizer, scheduler, num_epochs, eval_interval, is_final = False)
    all_val_accuracies.append(fold_val_accuracies[-1])
avg_val_accuracy = np.mean(all_val_accuracies)
print(f"\nAverage Validation Accuracy across {k_folds} folds (last epoch only): {avg_val_accuracy:.4f}")
print("\nTraining final model on the entire dataset")
final_train_loader = DataLoader(train_dataset, batch_size = batch_size, shuffle = True)
final_model = CNN().to(device)
final_criterion = nn.CrossEntropyLoss()
final_optimizer = optim.SGD(final_model.parameters(), lr = learning_rate, momentum = momentum, weight_decay = weight_decay)
final_scheduler = optim.lr_scheduler.CosineAnnealingLR(final_optimizer, T_max = num_epochs)
train_and_evaluate(final_model, final_train_loader, final_train_loader, final_criterion, final_optimizer, final_scheduler, num_epochs, eval_interval, is_final = True)
with open('cifar10_model.pkl', 'wb') as f:
    pickle.dump(final_model, f)