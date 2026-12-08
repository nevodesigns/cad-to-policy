"""Shared Cyberwave client loader: reads ../.env without printing secrets."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def load_env():
    env = ROOT / ".env"
    if env.exists():
        for line in env.read_text(encoding="utf-8").splitlines():
            if "=" in line and not line.strip().startswith("#"):
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip())


def client(**kw):
    load_env()
    from cyberwave import Cyberwave
    return Cyberwave(api_key=os.environ["CYBERWAVE_API_KEY"], **kw)
