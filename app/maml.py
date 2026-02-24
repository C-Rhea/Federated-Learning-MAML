import torch, torch.nn as nn
from copy import deepcopy

def inner_adapt(model, xs, ys, lr_inner, steps):
    loss_fn = nn.CrossEntropyLoss()
    adapted = deepcopy(model)
    adapted.train()
    for _ in range(steps):
        logits = adapted(xs)
        loss = loss_fn(logits, ys)
        grads = torch.autograd.grad(loss, adapted.parameters(), create_graph=False)
        with torch.no_grad():
            for p,g in zip(adapted.parameters(), grads):
                p.sub_(lr_inner * g)
    return adapted

