from collections import OrderedDict
import torch

def average_states(states, sizes):
    total = sum(sizes) if sizes else len(states)
    agg = OrderedDict()
    for k in states[0].keys():
        agg[k] = sum((s[k] * (sizes[i]/total) for i,s in enumerate(states)))
    return agg

