from fastapi import FastAPI
from pydantic import BaseModel
import os, yaml, requests, torch
from app.common.utils import list_to_tensor, tensor_to_list, set_seed
from app.common.models import make_model
from app.common.partition import build_partitions
from app.common.algo import local_train_epoch, compute_delta
from app.common.secure_agg import mask_state_dict
import logging
from pathlib import Path
from app.maml import inner_adapt

_CFG_PATH = Path(__file__).resolve().parents[1] / "config.yaml"
cfg = yaml.safe_load(open(_CFG_PATH, "r", encoding="utf-8"))
CLIENT_ID = int(os.environ.get("CLIENT_ID", "1"))
SERVER_URL = os.environ.get("SERVER_URL", "http://localhost:8000")
set_seed(cfg.get("seed",42))

app = FastAPI(title=f"FedMAML Client {CLIENT_ID}")
logger = logging.getLogger(f"client{CLIENT_ID}")
logger.setLevel(logging.INFO)

# Build local partitions (demo: same partitioning)
parts = build_partitions(cfg["num_clients"], cfg["dirichlet_alpha"])
local_train = parts[CLIENT_ID-1]["train_ds"]

model = make_model(cfg["dataset"])

@app.on_event("startup")
def register():
    try:
        client_port = os.environ.get('CLIENT_PORT', '8000')
        requests.post(f"{SERVER_URL}/register", json={"client_id": CLIENT_ID, "url": f"http://{os.environ.get('HOSTNAME','localhost')}:{client_port}"})
        logger.info("Registered to server")
    except Exception as e:
        logger.warning(f"Register failed: {e}")

class TrainReq(BaseModel):
    model: dict
    round: int
    participants: list
    cfg: dict

@app.post("/train_round")
def train_round(req: TrainReq):
    global model
    sd = list_to_tensor(req.model)
    model.load_state_dict(sd)
    # Algorithm selection priority: request cfg > env ALGORITHM > file cfg
    algo = str(
        (getattr(req, "cfg", {}) or {}).get("algorithm", os.environ.get("ALGORITHM", cfg.get("algorithm", "fedavg")))
    ).lower()
    # Choose training path
    if algo == "fedmaml":
        # One-step (or few-step) inner adaptation on a support batch
        loader = torch.utils.data.DataLoader(local_train, batch_size=cfg["batch_size"], shuffle=True)
        try:
            xs, ys = next(iter(loader))
        except StopIteration:
            xs = ys = None
        if xs is not None:
            xs, ys = xs.to("cpu"), ys.to("cpu")
            adapted = inner_adapt(model, xs, ys, lr_inner=cfg.get("lr_inner", 0.01), steps=cfg.get("inner_steps", 1))
            model = adapted
        eps = None
    else:
        # FedAvg local epochs, with optional DP
        if cfg.get("dp", {}).get("enable", False):
            # Lazy import to avoid requiring Opacus when DP is disabled
            from app.common.opacus_dp import train_with_opacus
            model, eps = train_with_opacus(
                model,
                torch.utils.data.DataLoader(local_train, batch_size=cfg["batch_size"], shuffle=True),
                device="cpu",
                epochs=cfg["local_epochs"],
                lr=cfg["lr_local"],
                max_grad_norm=1.0,
                noise_multiplier=cfg["dp"]["noise_std"],
            )
        else:
            local_train_epoch(
                model,
                torch.utils.data.DataLoader(local_train, batch_size=cfg["batch_size"], shuffle=True),
                device="cpu",
                epochs=cfg["local_epochs"],
                lr=cfg["lr_local"],
            )
            eps = None
    new_state = model.state_dict()
    base_state = sd
    delta = compute_delta(base_state, new_state)
    if cfg.get("secure_aggregation", False):
        masked = mask_state_dict(delta, CLIENT_ID, req.participants, req.round)
        delta_send = tensor_to_list(masked)
    else:
        delta_send = tensor_to_list(delta)
    return {"delta": delta_send, "num_samples": len(local_train), "eps": eps}

