import hashlib, torch

def _seed(a,b,round_id, salt="mask"):
    s = f"{a}-{b}-{round_id}-{salt}"
    h = hashlib.sha256(s.encode()).hexdigest()
    return int(h[:16],16)

def pairwise_mask(shape, a,b,round_id,device="cpu"):
    g = torch.Generator()
    g.manual_seed(_seed(a,b,round_id))
    return torch.randn(shape, generator=g, device=device)

def mask_state_dict(state, client_id, client_list, round_id, device="cpu"):
    masked = {}
    for k,v in state.items():
        acc = v.clone().to(device)
        for j in client_list:
            if j==client_id: continue
            if client_id < j:
                acc = acc + pairwise_mask(acc.shape, client_id, j, round_id, device)
            else:
                acc = acc - pairwise_mask(acc.shape, j, client_id, round_id, device)
        masked[k] = acc
    return masked

def unmask_aggregate(agg_state, client_list, round_id, device="cpu"):
    # In this deterministic scheme masks cancel; server just returns agg_state
    return agg_state

