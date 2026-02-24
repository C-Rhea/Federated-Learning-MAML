import torch.nn as nn
import torch.nn.functional as F

class SmallMNIST(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.conv1 = nn.Conv2d(1,32,3,padding=1)
        self.conv2 = nn.Conv2d(32,64,3,padding=1)
        self.pool = nn.MaxPool2d(2)
        self.fc1 = nn.Linear(64*14*14,128)
        self.fc2 = nn.Linear(128,num_classes)
    def forward(self,x):
        x = F.relu(self.conv1(x))
        x = self.pool(F.relu(self.conv2(x)))
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        return self.fc2(x)

def make_model(dataset):
    if dataset.upper()=="MNIST":
        return SmallMNIST()
    raise ValueError("Dataset not supported in this demo")

