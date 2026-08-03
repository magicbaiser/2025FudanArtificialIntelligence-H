import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import numpy as np
import pickle
import torchvision.transforms as transforms
import torchvision.models as models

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

class SimplifiedResNet(nn.Module):
    def __init__(self):
        super(SimplifiedResNet, self).__init__()
        resnet50 = models.resnet50(weights = None)
        self.conv1 = nn.Conv2d(3, 64, kernel_size = 7, stride = 1, padding = 3, bias = False)
        self.bn1 = resnet50.bn1
        self.relu = resnet50.relu
        self.maxpool = resnet50.maxpool
        self.layer1 = resnet50.layer1
        self.layer2 = resnet50.layer2
        self.layer2[0].conv2.stride = (1, 1)
        self.layer2[0].downsample[0].stride = (1, 1)
        self.pool2 = nn.MaxPool2d(kernel_size = 2, stride = 2)
        self.dropout2 = nn.Dropout(0.4)
        self.pool3 = nn.MaxPool2d(kernel_size = 2, stride = 2)
        self.dropout3 = nn.Dropout(0.4)
        self.fc1 = nn.Linear(512 * 4 * 4, 1024)
        self.bn6 = nn.BatchNorm1d(1024)
        self.dropout4 = nn.Dropout(0.4)
        self.fc2 = nn.Linear(1024, 10)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.pool2(x)
        x = self.dropout2(x)
        x = self.pool3(x)
        x = self.dropout3(x)
        x = x.view(-1, 512 * 4 * 4)
        x = self.fc1(x)
        x = self.bn6(x)
        x = F.relu(x)
        x = self.dropout4(x)
        x = self.fc2(x)
        return x

test_transform = transforms.Compose([
    transforms.ToTensor(),
])

test_file_path = input("请输入 CIFAR-10 测试文件路径: ")
test_images, test_labels = load_cifar10_test_data(test_file_path)
test_dataset = CIFAR10Dataset(test_images, test_labels, transform = test_transform)
batch_size = 128
test_loader = DataLoader(test_dataset, batch_size = batch_size, shuffle = False)
model_path = 'Res_cifar10_model.pkl'
with open(model_path, 'rb') as f:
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