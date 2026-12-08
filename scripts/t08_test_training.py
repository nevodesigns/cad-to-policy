"""Test training: convert the WG2 smoke dataset to LeRobot v3, fine-tune pi0.5, watch credits.

Safety: cancels the training if credit spend since start exceeds CAP_CREDITS. Every poll is appended to
docs/data/training_runs.jsonl. Usage: python t08_test_training.py [dataset_key=ds_wg2_s7]
"""
import json, sys, time
from pathlib import Path
from cw_client import client, ROOT
from cyberwave.rest.models.ml_training_create_schema import MLTrainingCreateSchema

CAP_CREDITS = 10.0
import os
from cw_client import load_env
load_env()
ORG = os.environ.get("CYBERWAVE_ORG_ID", "")
WORKSPACE = os.environ.get("CYBERWAVE_WORKSPACE_ID", "")
PI05 = "9d292710-0cea-47c5-bffe-8dd688e52059"
LOG = ROOT / "docs" / "data" / "training_runs.jsonl"


def log(rec):
    rec["time"] = time.strftime("%Y-%m-%d %H:%M:%S")
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, default=str) + "\n")
    print(json.dumps(rec, default=str)[:400], flush=True)


def balance(api):
    return float(api.src_app_api_credits_get_organization_credits(ORG).balance_credits)


def main():
    key = sys.argv[1] if len(sys.argv) > 1 else "ds_wg2_s7"
    cw = client(); api = cw.environments.api
    state = json.loads((ROOT / "_private" / "state.json").read_text())
    src = state[key]
    b0 = balance(api)
    log({"event": "start", "dataset": src, "balance": b0, "cap": CAP_CREDITS})
    conv = cw.datasets.convert(src, "lerobot3", poll_interval=10, timeout=1800,
                               on_poll=lambda x: print("  convert:", str(x)[:160], flush=True))
    cd = conv.model_dump() if hasattr(conv, "model_dump") else (conv if isinstance(conv, dict) else {"repr": str(conv)})
    v3 = cd.get("uuid") or cd.get("dataset_uuid") or cd.get("output_dataset_uuid") or src
    log({"event": "converted", "result": cd if len(json.dumps(cd, default=str)) < 2000 else str(cd)[:2000], "v3_uuid": v3,
         "balance": balance(api)})
    state[key + "_v3"] = v3
    (ROOT / "_private" / "state.json").write_text(json.dumps(state, indent=2))
    tr = api.src_app_api_mltrainings_create_mltraining(MLTrainingCreateSchema(
        dataset_uuid=v3, mlmodel_uuid=PI05, workspace_uuid=WORKSPACE,
        metadata={"project": "CAD to Policy", "note": "smoke test, 50 episodes, WG2 fingers"}))
    td = tr.model_dump() if hasattr(tr, "model_dump") else tr
    tid = td.get("uuid")
    state["training_test"] = tid
    (ROOT / "_private" / "state.json").write_text(json.dumps(state, indent=2))
    log({"event": "training_created", "training": td, "balance": balance(api)})
    while True:
        time.sleep(60)
        t = api.src_app_api_mltrainings_get_mltraining(tid)
        t = t.model_dump() if hasattr(t, "model_dump") else t
        b = balance(api); spent = b0 - b
        log({"event": "poll", "status": t.get("status"), "spent": round(spent, 4), "balance": b,
             "metadata": t.get("metadata")})
        if spent > CAP_CREDITS:
            api.src_app_api_mltrainings_cancel_mltraining(tid)
            log({"event": "CANCELLED_CAP", "spent": spent})
            break
        if str(t.get("status")).lower() in ("completed", "succeeded", "failed", "cancelled", "canceled", "error"):
            log({"event": "finished", "status": t.get("status"), "spent": round(spent, 4)})
            break


if __name__ == "__main__":
    main()
