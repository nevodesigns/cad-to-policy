"""Watch an ML training job and the credit balance; cancel the job if spend exceeds the cap.

Usage: python t09_watch_training.py <training_uuid> [cap_credits=10] [start_balance]
Logs every poll to docs/data/training_runs.jsonl.
"""
import json, sys, time
from cw_client import client, ROOT

import os
from cw_client import load_env
load_env()
ORG = os.environ.get("CYBERWAVE_ORG_ID", "")
LOG = ROOT / "docs" / "data" / "training_runs.jsonl"
DONE = ("completed", "succeeded", "success", "failed", "cancelled", "canceled", "error")


def log(rec):
    rec["time"] = time.strftime("%Y-%m-%d %H:%M:%S")
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, default=str) + "\n")
    print(json.dumps(rec, default=str)[:600], flush=True)


tid = sys.argv[1]
cap = float(sys.argv[2]) if len(sys.argv) > 2 else 10.0
cw = client(); api = cw.environments.api
bal = lambda: float(api.src_app_api_credits_get_organization_credits(ORG).balance_credits)
b0 = float(sys.argv[3]) if len(sys.argv) > 3 else bal()
log({"event": "watch_start", "training": tid, "cap": cap, "start_balance": b0})
def poll_once():
    try:
        t = api.src_app_api_mltrainings_get_mltraining(tid)
        t = t.model_dump() if hasattr(t, "model_dump") else t
    except Exception:  # GET by id can 404 for API-created jobs; fall back to the list endpoint
        lst = [x.model_dump() if hasattr(x, "model_dump") else x for x in api.src_app_api_mltrainings_list_mltrainings_for_user_workspaces()]
        t = next((x for x in lst if str(x.get("uuid")) == tid), {"status": "not_found"})
    return t, bal()


while True:
    try:
        t, b = poll_once()
    except Exception as e:  # network drop (DNS, timeout): keep watching instead of dying
        log({"event": "poll_error", "error": str(e)[:200]})
        time.sleep(120); continue
    spent = b0 - b
    status = str(t.get("status"))
    log({"event": "poll", "status": status, "spent": round(spent, 4), "balance": b,
         "metadata": t.get("metadata") if len(json.dumps(t.get("metadata"), default=str)) < 3000 else "large"})
    if spent > cap:
        api.src_app_api_mltrainings_cancel_mltraining(tid)
        log({"event": "CANCELLED_CAP", "spent": spent}); break
    if status.lower() in DONE:
        log({"event": "finished", "status": status, "spent": round(spent, 4)}); break
    time.sleep(120)
