"""Resubmit the pi0.5 smoke test with the full training metadata the web form sends.

An API-created job failed after a day in the queue with no error text. Compared with a job created
from the web form, its metadata had no `policy` block and no `data_augmentation`. This resubmission sends:
  - camera roles primary + wrist (the converter rejects "front")
  - policy: LoRA r 16, batch 32, stop by iterations, max_steps / max_iterations = STEPS (short smoke test)
  - data_augmentation 1
Usage: python t10_retrain.py <dataset_uuid> [steps=2000]   (or set CYBERWAVE_DATASET_ID)
Prints the new training uuid; watch it with t09_watch_training.py <uuid> 10 <start_balance>.
"""
import json, os, sys, time
from cw_client import client, load_env, ROOT
from cyberwave.rest.models.ml_training_create_schema import MLTrainingCreateSchema

load_env()
ORG = os.environ.get("CYBERWAVE_ORG_ID", "")
WORKSPACE = os.environ.get("CYBERWAVE_WORKSPACE_ID", "")
PI05 = "9d292710-0cea-47c5-bffe-8dd688e52059"
LOG = ROOT / "docs" / "data" / "training_runs.jsonl"

DATASET = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("CYBERWAVE_DATASET_ID", "")
if not DATASET:
    sys.exit("give the dataset uuid as the first argument or set CYBERWAVE_DATASET_ID")
STEPS = int(sys.argv[2]) if len(sys.argv) > 2 else 2000

cw = client(); api = cw.environments.api
balance = float(api.src_app_api_credits_get_organization_credits(ORG).balance_credits)
metadata = {
    "project": "CAD to Policy",
    "note": os.environ.get("TRAIN_NOTE", f"smoke test rerun: 50 eps WG2, {STEPS} steps, full policy metadata"),
    "num_cameras": 2,
    "camera_config": ["primary", "wrist"],
    "camera_metadata": [
        {"role": "primary", "column": "observation.images.front", "sensor_id": "front", "twin_uuid": ""},
        {"role": "wrist", "column": "observation.images.wrist", "sensor_id": "wrist", "twin_uuid": ""},
    ],
    "data_augmentation": 1,
    "policy": {"lora_r": 16, "batch_size": 32, "max_steps": STEPS, "max_iterations": STEPS,
               "training_stop_policy": "iterations"},
}
tr = api.src_app_api_mltrainings_create_mltraining(MLTrainingCreateSchema(
    dataset_uuid=DATASET, mlmodel_uuid=PI05, workspace_uuid=WORKSPACE, metadata=metadata))
td = tr.model_dump() if hasattr(tr, "model_dump") else tr
if isinstance(td, dict) and isinstance(td.get("actual_instance"), dict):   # oneOf wrapper
    td = td["actual_instance"]
rec = {"event": "training_created_t10", "training": td, "balance": balance, "time": time.strftime("%Y-%m-%d %H:%M:%S")}
with open(LOG, "a", encoding="utf-8") as f:
    f.write(json.dumps(rec, default=str) + "\n")
print("training uuid:", td.get("uuid") if isinstance(td, dict) else td, "| start balance:", balance)
print("status:", td.get("status") if isinstance(td, dict) else "?")
