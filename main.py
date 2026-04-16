import torch
import torch.optim as optim
import torch.nn as nn

from torchvision import datasets, transforms
from torch.utils.data import DataLoader

from src.model import CNN
from src.train import train
from src.attack import fgsm_attack
from src.utils import test

# Data
transform = transforms.ToTensor()

train_data = datasets.MNIST("./data", train=True, download=True, transform=transform)
test_data = datasets.MNIST("./data", train=False, download=True, transform=transform)

train_loader = DataLoader(train_data, batch_size=64, shuffle=True)
test_loader = DataLoader(test_data, batch_size=1000)

# Model
model = CNN()
optimizer = optim.Adam(model.parameters(), lr=0.001)
loss_fn = nn.CrossEntropyLoss()

# Train
train(model, train_loader, optimizer, loss_fn)

# Clean accuracy
clean_acc = test(model, test_loader)
print("Clean Accuracy:", clean_acc)

# FGSM Attack
epsilon = 0.2
correct = 0

for data, target in test_loader:
    data.requires_grad = True

    output = model(data)
    loss = loss_fn(output, target)

    model.zero_grad()
    loss.backward()

    data_grad = data.grad.data
    perturbed_data = fgsm_attack(data, epsilon, data_grad)

    output = model(perturbed_data)
    pred = output.argmax(dim=1)

    correct += (pred == target).sum().item()

attack_acc = correct / len(test_data)
print("Attack Accuracy:", attack_acc)