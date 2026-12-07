"""Serve the API and the dashboard.

    python scripts/serve.py                        # http://127.0.0.1:8000
    python scripts/serve.py --cards claude-code    # also write evidence cards on demand
    python scripts/serve.py --cards claude-api --model claude-sonnet-5-5   # via API key

Without --cards the dashboard shows the cards that scripts/build_cards.py wrote and the evidence
pack for every other repo. With --cards a click writes a new card through the chosen backend.
`claude-code` runs on the login of the `claude` command line: use it on your own machine only. A
server that others reach must use `claude-api` with an API key.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import uvicorn  # noqa: E402

from starsentry import llm  # noqa: E402
from starsentry.api import create_app  # noqa: E402
from starsentry.service import Service  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--cards", choices=["off", "claude-code", "claude-api"], default="off")
    ap.add_argument("--model", default=llm.MODEL, help="model for new cards, e.g. claude-sonnet-5-5")
    a = ap.parse_args()
    backend = None if a.cards == "off" else {"claude-code": llm.ClaudeCode, "claude-api": llm.ClaudeAPI}[a.cards](model=a.model)
    service = Service.open(backend)
    o = service.overview()
    print(f"Alerts shown: {'StarSentry detector, held-out half' if o['detector'] else 'fixed hourly rule, all repositories'}"
          f" ({o['alerts']} alerts" + (f" on {o['held_out_repos']} held-out repositories" if o["detector"] else "") + ")", flush=True)
    uvicorn.run(create_app(service), host=a.host, port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
