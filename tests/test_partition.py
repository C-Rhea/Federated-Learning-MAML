from app.common.partition import dirichlet_split
def test_partition():
    import numpy as np
    labels = np.array([0,1,0,1,2,2])
    parts = dirichlet_split(labels, num_clients=3, alpha=0.5, seed=1)
    assert len(parts)==3

