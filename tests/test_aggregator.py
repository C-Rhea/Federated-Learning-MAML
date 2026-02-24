import torch
from app.aggregator import average_states

def test_average_states_weighted():
    s1 = {"w": torch.tensor([1.0, 2.0])}
    s2 = {"w": torch.tensor([3.0, 4.0])}
    agg = average_states([s1, s2], sizes=[1, 3])
    # weighted average: (1*1 + 3*3)/(1+3) = (1+9)/4 = 2.5; (2*1 + 4*3)/4 = (2+12)/4 = 3.5
    expected = torch.tensor([2.5, 3.5])
    assert torch.allclose(agg["w"], expected, atol=1e-6)
