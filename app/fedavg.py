import torch, torch.nn as nn, torch.optim as optim
from copy import deepcopy

def local_train(model, loader, device, epochs, lr):
    model.to(device); model.train()
    opt = optim.SGD(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    for _ in range(epochs):
        for xb,yb in loader:
            xb,yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss_fn(model(xb), yb).backward()
            opt.step()

