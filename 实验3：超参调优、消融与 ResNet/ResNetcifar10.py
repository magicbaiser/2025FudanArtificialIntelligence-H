import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, Subset
import numpy as np
import pickle
import torchvision.transforms as transforms
import simple_resnet50 as models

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
    train_images = np.concatenate(train_images, axis=0)
    train_labels = np.array(train_labels)
    train_images = train_images.reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
    return train_images, train_labels

class Cutout(object):
    def __init__(self, n_holes, length):
        self.n_holes = n_holes
        self.length = length

    def __call__(self, img):
        h, w = img.size(1), img.size(2)
        mask = torch.ones((h, w), dtype = torch.float32)

        for _ in range(self.n_holes):
            y = np.random.randint(h)
            x = np.random.randint(w)
            y1 = np.clip(y - self.length // 2, 0, h)
            y2 = np.clip(y + self.length // 2, 0, h)
            x1 = np.clip(x - self.length // 2, 0, w)
            x2 = np.clip(x + self.length // 2, 0, w)
            mask[y1:y2, x1:x2] = 0.

        mask = mask.expand_as(img)
        img = img * mask.to(img.device)
        return img

train_transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.RandomCrop(32, padding = 4),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(brightness = 0.2, contrast = 0.2, saturation = 0.2),
    transforms.ToTensor(),
    Cutout(n_holes = 1, length = 16),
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
num_epochs = 160 
eval_interval = 5
batch_size = 128
learning_rate = 0.01
weight_decay = 5e-4
momentum = 0.9
train_images, train_labels = load_cifar10_data(data_dir)
train_dataset = CIFAR10Dataset(train_images, train_labels, transform = train_transform)
val_dataset = CIFAR10Dataset(train_images, train_labels, transform = val_transform)
dataset_size = len(train_dataset)
indices = list(range(dataset_size))
np.random.shuffle(indices)
val_size = dataset_size // 4
train_size = dataset_size - val_size
train_indices = indices[:train_size]
val_indices = indices[train_size:]
train_subset = Subset(train_dataset, train_indices)
val_subset = Subset(val_dataset, val_indices)
train_loader = DataLoader(train_subset, batch_size = batch_size, shuffle = True)
val_loader = DataLoader(val_subset, batch_size = batch_size, shuffle = False)
print("Training and validating with 3/4 train and 1/4 validation split")
model = SimplifiedResNet().to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.SGD(model.parameters(), lr=learning_rate, momentum = momentum, weight_decay = weight_decay)
scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max = num_epochs)
val_accuracies = train_and_evaluate(model, train_loader, val_loader, criterion, optimizer, scheduler, num_epochs, eval_interval, is_final = False)
print(f"\nFinal Validation Accuracy (last epoch): {val_accuracies[-1]:.4f}")
print("\nTraining final model on the entire dataset")
final_train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
final_model = SimplifiedResNet().to(device)
final_criterion = nn.CrossEntropyLoss()
final_optimizer = optim.SGD(final_model.parameters(), lr = learning_rate, momentum = momentum, weight_decay = weight_decay)
final_scheduler = optim.lr_scheduler.CosineAnnealingLR(final_optimizer, T_max = num_epochs)
train_and_evaluate(final_model, final_train_loader, final_train_loader, final_criterion, final_optimizer, final_scheduler, num_epochs, eval_interval, is_final = True)
with open('Res_cifar10_model.pkl', 'wb') as f:
    pickle.dump(final_model, f)