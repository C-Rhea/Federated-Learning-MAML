import torch
from app.common.models import make_model
def test_make_model():
    m = make_model("MNIST")
    x = torch.randn(2,1,28,28)
    y = m(x)
    assert y.shape[0]==2

