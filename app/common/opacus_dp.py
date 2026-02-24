# Minimal wrapper using Opacus; may require adjusting per Opacus API version.
from opacus import PrivacyEngine
import torch, torch.nn as nn, torch.optim as optim

def train_with_opacus(model, dataloader, device="cpu", epochs=1, lr=0.01, max_grad_norm=1.0, noise_multiplier=1.0):
    model.to(device)
    optimizer = optim.SGD(model.parameters(), lr=lr)
    sample_rate = dataloader.batch_size / max(1, len(dataloader.dataset))
    privacy_engine = PrivacyEngine(
        model,
        sample_rate=sample_rate,
        noise_multiplier=noise_multiplier,
        max_grad_norm=max_grad_norm,
    )
    privacy_engine.attach(optimizer)
    loss_fn = nn.CrossEntropyLoss()
    for _ in range(epochs):
        for x,y in dataloader:
            x,y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss_fn(model(x), y).backward()
            optimizer.step()
    eps, best_alpha = privacy_engine.get_privacy_spent(delta=1e-5)
    privacy_engine.detach()
    return model, eps

