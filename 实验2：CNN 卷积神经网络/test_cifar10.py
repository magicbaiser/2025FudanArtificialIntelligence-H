import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import numpy as np
import pickle
import torchvision.transforms as transforms

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def unpickle(file):
    with open(file, 'rb') as fo:
        data = pickle.load(fo, encoding = 'bytes')
    return data

def load_cifar10_test_data(file_path):
    batch = unpickle(file_path)
    test_images = batch[b'data']
    test_labels = np.array(batch[b'labels'])
    test_images = test_images.reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
    return test_images, test_labels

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

test_transform = transforms.Compose([
    transforms.ToTensor(), 
])

test_file_path = input("请输入 CIFAR-10 测试文件路径: ")
test_images, test_labels = load_cifar10_test_data(test_file_path)
test_dataset = CIFAR10Dataset(test_images, test_labels, transform = test_transform)
batch_size = 64
test_loader = DataLoader(test_dataset, batch_size = batch_size, shuffle = False)
with open('cifar10_model.pkl', 'rb') as f:
    model = pickle.load(f)
model.to(device)
model.eval()
correct = 0
total = 0
with torch.no_grad():
    for data, target in test_loader:
        data, target = data.to(device), target.to(device)
        outputs = model(data)
        _, predicted = torch.max(outputs, 1)
        total += target.size(0)
        correct += (predicted == target).sum().item()
test_acc = correct / total
print(f"Test Accuracy on CIFAR-10 test set: {test_acc:.4f} ({correct}/{total})")