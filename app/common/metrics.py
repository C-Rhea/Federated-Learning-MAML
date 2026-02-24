import torch

def evaluate_model(model, test_loader=None):
    # For quick demo we use MNIST test set if loader not provided
    from .data import get_mnist
    if test_loader is None:
        _, test = get_mnist()
        test_loader = torch.utils.data.DataLoader(test, batch_size=256)
    model.eval()
    correct = 0; total = 0
    with torch.no_grad():
        for x,y in test_loader:
            logits = model(x)
            pred = logits.argmax(1)
            correct += (pred == y).sum().item()
            total += y.size(0)
    return correct/total if total>0 else 0.0

