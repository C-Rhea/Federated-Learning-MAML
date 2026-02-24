import torch, random, numpy as np

def set_seed(s=42):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(s)

def tensor_to_list(state):
    out = {}
    for k,v in state.items():
        out[k] = v.detach().cpu().numpy().tolist()
    return out

def list_to_tensor(d, device="cpu"):
    import torch
    out = {}
    for k,v in d.items():
        out[k] = torch.tensor(v, device=device)
    return out

