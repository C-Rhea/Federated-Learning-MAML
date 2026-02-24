import torch, torch.nn as nn, torch.optim as optim

def local_train_epoch(model, loader, device="cpu", epochs=1, lr=0.01):
    model.to(device); model.train()
    opt = optim.SGD(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    for _ in range(epochs):
        for x,y in loader:
            x,y = x.to(device), y.to(device)
            opt.zero_grad()
            loss_fn(model(x), y).backward()
            opt.step()

def compute_delta(base_state, new_state):
    delta = {}
    for k in base_state.keys():
        delta[k] = (new_state[k].detach().cpu() - base_state[k].detach().cpu())
    return delta

