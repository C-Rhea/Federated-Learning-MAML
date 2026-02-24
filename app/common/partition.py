import numpy as np
from torch.utils.data import Subset

def dirichlet_split(labels, num_clients, alpha=0.5, seed=0):
    np.random.seed(seed)
    labels = np.array(labels)
    n_classes = labels.max()+1
    idx_by_class = [np.where(labels==c)[0] for c in range(n_classes)]
    client_idxs = [[] for _ in range(num_clients)]
    for c, idxs in enumerate(idx_by_class):
        if len(idxs)==0: continue
        np.random.shuffle(idxs)
        props = np.random.dirichlet([alpha]*num_clients)
        splits = (np.cumsum(props) * len(idxs)).astype(int)[:-1]
        parts = np.split(idxs, splits)
        for i, part in enumerate(parts):
            client_idxs[i].extend(part.tolist())
    return client_idxs

def build_partitions(num_clients, alpha):
    from .data import get_mnist
    train, test = get_mnist()
    train_idx = dirichlet_split(train.targets, num_clients, alpha)
    test_idx = dirichlet_split(test.targets, num_clients, alpha)
    parts = []
    for i in range(num_clients):
        parts.append({"train_ds": Subset(train, train_idx[i]), "test_ds": Subset(test, test_idx[i])})
    return parts

