# wrapper helpers for naive Gaussian DP (not Opacus)
import torch
def add_dp_noise_to_state(state, std=0.01):
    if std <= 0:
        return state
    noisy = {}
    for k,v in state.items():
        noisy[k] = v + torch.randn_like(v) * std
    return noisy

