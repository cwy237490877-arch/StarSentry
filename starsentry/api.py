"""The HTTP API and the dashboard, as one FastAPI app.

    GET  /api/overview                       numbers for the month, alerts per hour, detector table
    GET  /api/search?q=text                  repos whose name contains the text
    GET  /api/alerts?hour=2024-07-10T09:00Z  alerts of the online replay (one tick, or the newest)
    GET  /api/repos/{owner}/{name}           summary: stars, risk score, what each detector said
    GET  /api/repos/{owner}/{name}/timeline  every star: time and whether a lockstep account gave it
    GET  /api/repos/{owner}/{name}/graph     repos that share its stargazers
    GET  /api/repos/{owner}/{name}/evidence  the evidence pack, and the card if one was written
    POST /api/repos/{owner}/{name}/card      write a card now (only when the server allows it)

Everything else is served from the dashboard folder.
"""
import os

from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles

from .service import CardsOff, NotScored, Service

DASHBOARD = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "dashboard")


def create_app(service: Service, dashboard: str = DASHBOARD) -> FastAPI:
    app = FastAPI(title="StarSentry", version="0.1")

    def answer(call, *args):
        try:
            return call(*args)
        except NotScored as e:
            raise HTTPException(404, f"{e.args[0]} is not in the tables: it needs at least 20 stars in July 2024")

    # Plain `def` handlers run in a thread pool, so a slow query does not block the others.
    @app.get("/api/overview")
    def overview():
        return service.overview()

    @app.get("/api/search")
    def search(q: str = "", limit: int = 10):
        return service.search(q, min(max(limit, 1), 50))

    @app.get("/api/alerts")
    def alerts(hour: str | None = None, limit: int = 200):
        try:
            return service.alerts(hour, min(max(limit, 1), 1000))
        except ValueError:
            raise HTTPException(422, "hour must be a time such as 2024-07-10T09:00Z")

    @app.get("/api/repos/{owner}/{name}")
    def repo(owner: str, name: str):
        return answer(service.repo, f"{owner}/{name}")

    @app.get("/api/repos/{owner}/{name}/timeline")
    def timeline(owner: str, name: str):
        return answer(service.timeline, f"{owner}/{name}")

    @app.get("/api/repos/{owner}/{name}/compare")
    def compare(owner: str, name: str):
        return answer(service.compare, f"{owner}/{name}")

    @app.get("/api/repos/{owner}/{name}/graph")
    def graph(owner: str, name: str):
        return answer(service.graph, f"{owner}/{name}")

    @app.get("/api/repos/{owner}/{name}/evidence")
    def evidence(owner: str, name: str):
        return answer(service.evidence, f"{owner}/{name}")

    @app.post("/api/repos/{owner}/{name}/card")
    def card(owner: str, name: str):
        try:
            return answer(service.write_card, f"{owner}/{name}")
        except CardsOff:
            raise HTTPException(503, "Writing cards on demand is switched off on this server. "
                                     "Start it with --cards claude-code to allow it.")

    if os.path.isdir(dashboard):
        app.mount("/", StaticFiles(directory=dashboard, html=True), name="dashboard")
    return app
