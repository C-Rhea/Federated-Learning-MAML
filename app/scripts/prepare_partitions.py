"""
Precompute partitions and save to disk (optional).
"""
import pickle, os
from common.partition import build_partitions
cfg = __import__("yaml").safe_load(open("config.yaml"))
parts = build_partitions(cfg["num_clients"], cfg["dirichlet_alpha"])
os.makedirs("data/parts", exist_ok=True)
for i,p in enumerate(parts):
    with open(f"data/parts/client_{i+1}.pkl","wb") as f:
        pickle.dump({"train_idx": p["train_ds"].indices, "test_idx": p["test_ds"].indices}, f)
print("Saved partitions to data/parts")

