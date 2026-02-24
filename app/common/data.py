import os, torchvision
from torchvision import transforms

def get_mnist(root=None):
    if root is None:
        root = os.environ.get("DATA_DIR", "./data")
    tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))])
    train = torchvision.datasets.MNIST(root, train=True, download=True, transform=tf)
    test = torchvision.datasets.MNIST(root, train=False, download=True, transform=tf)
    return train, test

