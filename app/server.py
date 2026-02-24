from fastapi import FastAPI
from pydantic import BaseModel
import yaml, os, asyncio, httpx, torch
from app.common.utils import tensor_to_list, list_to_tensor, set_seed
from app.common.partition import build_partitions
from app.common.models import make_model
from app.common.secure_agg import unmask_aggregate
from app.common.metrics import evaluate_model
import logging
from pathlib import Path

_CFG_PATH = Path(__file__).resolve().parents[1] / "config.yaml"
cfg = yaml.safe_load(open(_CFG_PATH, "r", encoding="utf-8"))
set_seed(cfg.get("seed",42))

app = FastAPI(title="FedMAML Coordinator")
logger = logging.getLogger("server")
logger.setLevel(logging.INFO)

REGISTERED = {}  # client_id -> url
GLOBAL_MODEL = make_model(cfg["dataset"])
ROUND = 0

class Register(BaseModel):
    client_id: int
    url: str

@app.post("/register")
async def register(p: Register):
    REGISTERED[p.client_id] = p.url
    logger.info(f"Registered client {p.client_id} -> {p.url}")
    return {"ok": True}

@app.get("/status")
def status():
    return {"round": ROUND, "registered": list(REGISTERED.keys())}

@app.post("/start_round")
async def start_round():
    global ROUND, GLOBAL_MODEL
    ROUND += 1
    selected = list(REGISTERED.keys())[: cfg.get("clients_per_round", 2)]
    payload = {"model": tensor_to_list(GLOBAL_MODEL.state_dict()), "round": ROUND, "participants": selected, "cfg": cfg}
    async with httpx.AsyncClient(timeout=60.0) as client:
        tasks = []
        for cid in selected:
            client_url = REGISTERED[cid]
            if not client_url.startswith('http'):
                client_url = f"http://{client_url}"
            tasks.append(client.post(f"{client_url}/train_round", json=payload))
        responses = await asyncio.gather(*tasks, return_exceptions=True)
    updates = []
    sizes = []
    for resp in responses:
        if isinstance(resp, Exception):
            logger.warning(f"client error: {resp}")
            continue
        try:
            if hasattr(resp, "status_code") and resp.status_code != 200:
                logger.warning(f"client bad status: {getattr(resp,'status_code',None)}")
                continue
            r = resp.json()
            if not isinstance(r, dict) or "delta" not in r or "num_samples" not in r:
                logger.warning("client returned invalid payload")
                continue
            updates.append(list_to_tensor(r["delta"]))
            sizes.append(int(r.get("num_samples", 1)))
        except Exception as e:
            logger.warning(f"client response parse error: {e}")
            continue
    if not updates:
        return {"applied": False, "reason": "no updates"}
    # weighted average
    total = sum(sizes)
    agg = {}
    for k in updates[0].keys():
        s = sum((updates[i][k] * (sizes[i]/total) for i in range(len(updates))))
        agg[k] = s
    if cfg.get("secure_aggregation", False):
        agg = unmask_aggregate(agg, selected, ROUND)
    sd = GLOBAL_MODEL.state_dict()
    for k in sd:
        sd[k] = sd[k].to(agg[k].device) + agg[k]
    GLOBAL_MODEL.load_state_dict(sd)
    # eval quick
    acc = evaluate_model(GLOBAL_MODEL)
    logger.info(f"Round {ROUND} applied. Global eval acc={acc:.4f}")
    return {"applied": True, "round": ROUND, "acc": acc}

