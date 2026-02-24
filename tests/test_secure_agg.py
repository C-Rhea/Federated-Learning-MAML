import torch
from app.common.secure_agg import mask_state_dict, unmask_aggregate

def test_secure_masks_cancel():
    # two clients, same round
    round_id = 1
    client_list = [1, 2]
    base = {"w": torch.zeros(3)}
    # client 1 update
    d1 = {"w": torch.tensor([1.0, 2.0, 3.0])}
    # client 2 update
    d2 = {"w": torch.tensor([2.0, 0.0, -1.0])}

    m1 = mask_state_dict(d1, 1, client_list, round_id)
    m2 = mask_state_dict(d2, 2, client_list, round_id)

    # server-side aggregation (weighted equally here)
    agg = {"w": (m1["w"] + m2["w"]) / 2.0}
    unmasked = unmask_aggregate(agg, client_list, round_id)

    # Expected average of original deltas
    expected = (d1["w"] + d2["w"]) / 2.0
    assert torch.allclose(unmasked["w"], expected, atol=1e-6)
