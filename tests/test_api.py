import json
import os
import sys

import pandas as pd
import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from starsentry import evidence, llm  # noqa: E402
from starsentry.api import create_app  # noqa: E402
from starsentry.service import Service  # noqa: E402

DAY = pd.Timestamp("2024-07-10 15:00")


def feature_row(repo, n, **over):
    row = dict(repo_name=repo, n_stars=n, n_stargazers=n, n_star_days=1, first_star=DAY,
               last_star=DAY + pd.Timedelta(minutes=20), span_hours=20 / 60, p_max_1d=1.0, p_max_1h=1.0, med_gap_s=40.0,
               med_age_days=12.0, p_age_lt_30d=0.9, p_star_only=0.8, p_low_activity=0.1, med_stars_given=35.0,
               n_lockstep=n, p_lockstep=1.0, p_top_group=1.0, forks_per_star=0.0, pushes_per_star=0.1, collab_per_star=0.0)
    row.update(over)
    return row


def card_for(user):
    """A card that cites only what every pack has."""
    return {"category": "unclear", "category_evidence": [], "stars": "coordinated",
            "sentences": [{"text": "The stars arrived on 1 day.", "evidence": ["S1"]},
                          {"text": "The name is all there is.", "evidence": ["R1"]}]}


@pytest.fixture()
def client(tmp_path):
    features = pd.DataFrame([
        feature_row("scam/a", 30), feature_row("scam/b", 60),
        feature_row("lib/x", 80, n_star_days=20, span_hours=700.0, p_max_1d=0.1, p_age_lt_30d=0.02, p_star_only=0.4,
                    n_lockstep=0, p_lockstep=0.0, p_top_group=0.0)])
    risk = pd.DataFrame({"repo_name": ["scam/a", "scam/b", "lib/x"], "risk": [float("nan"), 0.97, 0.02],
                         "starscout_campaign": [False, True, False], "lockstep_rule": [False, True, False],
                         "online_alert": [True, False, False], "all_stars_within_24h": [True, True, False]})
    alerts = pd.DataFrame({"repo_name": ["scam/a"], "alert_time": [pd.Timestamp("2024-07-10 16:00")],
                           "burst_start": [DAY], "delay_hours": [1.0], "n_cohesive": [28], "n_recent": [30]})
    stars = pd.DataFrame(
        [(a, "scam/a", DAY + pd.Timedelta(seconds=a)) for a in range(30)]
        + [(a, "scam/b", DAY + pd.Timedelta(minutes=5)) for a in range(5, 65)]
        + [(a, "lib/x", DAY + pd.Timedelta(days=a % 20)) for a in range(100, 180)],
        columns=["actor_id", "repo_name", "created_at"])
    text = pd.DataFrame([("scam/a", "description", "Download Photoshop latest full version", False, DAY),
                         ("scam/b", "description", "Download Illustrator latest full version", False, DAY),
                         ("lib/x", "description", "A fast JSON parser for Rust", False, DAY)],
                        columns=["repo_name", "kind", "text", "truncated", "first_seen"])
    takedown = pd.DataFrame({"repo_name": ["scam/b"], "http_status": [404], "checked_on": ["2026-11-25"]})
    lockstep = pd.DataFrame({"actor_id": list(range(0, 20))})
    store = evidence.Store(features, risk, alerts, stars, text, takedown, lockstep)
    service = Service(store, cards_path=str(tmp_path / "cards.jsonl"), backend=llm.Canned(card_for), model="canned-model")
    service.backend.model = "canned-model"
    page = tmp_path / "dashboard"
    page.mkdir()
    (page / "index.html").write_text("<title>StarSentry</title>", encoding="utf-8")
    c = TestClient(create_app(service, str(page)))
    c.service = service
    return c


def test_search_ranks_name_starts_first_and_reports_flags(client):
    got = client.get("/api/search", params={"q": "sc"}).json()
    assert [r["repo"] for r in got] == ["scam/b", "scam/a"]           # both start with it; more stars first
    assert got[0] == {"repo": "scam/b", "n_stars": 60, "risk": 0.97, "flagged": True}
    assert got[1]["risk"] is None and got[1]["flagged"] is True       # no score, but an online alert
    assert [r["repo"] for r in client.get("/api/search", params={"q": "x"}).json()] == ["lib/x"]
    assert client.get("/api/search", params={"q": ""}).json() == []


def test_repo_summary_timeline_and_graph(client):
    a = client.get("/api/repos/scam/a").json()
    assert a["n_stars"] == 30 and a["risk"] is None and a["status"] is None
    assert a["flags"]["online_alert"] == {"alert_time": "2024-07-10T16:00:00Z", "burst_start": "2024-07-10T15:00:00Z",
                                          "delay_hours": 1.0, "n_recent": 30, "n_cohesive": 28}
    assert a["flags"]["all_stars_within_24h"] is True and a["flags"]["lockstep_rule"] is False
    measure = {m["key"]: m for m in a["measures"]}
    assert measure["p_age_lt_30d"]["value"] == 0.9 and measure["p_age_lt_30d"]["typical"] == 0.02   # lib/x is the typical repo
    b = client.get("/api/repos/scam/b").json()
    assert b["risk"] == 0.97
    assert b["status"] == {
        "state": "gone", "http_status": 404, "checked_on": "2026-11-25", "in_evaluation_sample": True
    }

    t = client.get("/api/repos/scam/a/timeline").json()
    start = int(DAY.timestamp())
    assert t["ts"] == [start + i for i in range(30)]                  # UTC epoch seconds, in order
    assert t["lockstep"] == [1] * 20 + [0] * 10

    g = client.get("/api/repos/scam/a/graph").json()
    assert [n["id"] for n in g["nodes"]] == ["scam/a", "scam/b"] and g["nodes"][0]["center"] is True
    assert g["nodes"][1]["stargazers"] == 60 and g["nodes"][1]["risk"] == 0.97
    assert g["edges"] == [{"source": "scam/a", "target": "scam/b", "shared": 25}]
    assert client.get("/api/repos/lib/x/graph").json()["edges"] == []

    missing = client.get("/api/repos/no/such")
    assert missing.status_code == 404 and "at least 20 stars" in missing.json()["detail"]


def test_evidence_card_is_written_on_demand_stored_and_served(client):
    before = client.get("/api/repos/scam/a/evidence").json()
    assert before["card"] is None and [it["id"] for it in before["items"]][:2] == ["R1", "S1"]
    assert client.get("/api/repos/scam/a").json()["cards_on_demand"] is True

    made = client.post("/api/repos/scam/a/card").json()
    assert made["card"]["stars"] == "coordinated" and made["check"]["valid"] is True
    after = client.get("/api/repos/scam/a/evidence").json()
    assert after["card"] == made["card"] and after["check"]["valid"] and after["model"] == "canned-model"
    assert client.get("/api/repos/scam/a").json()["has_card"] is True
    stored = [json.loads(line) for line in open(client.service.cards_path, encoding="utf-8")]
    assert len(stored) == 1 and stored[0]["repo"] == "scam/a" and stored[0]["pack"] == made["items"]

    client.service.backend = None                                      # a server started without --cards
    off = client.post("/api/repos/scam/b/card")
    assert off.status_code == 503 and "switched off" in off.json()["detail"]


def test_alerts_overview_and_the_dashboard_page(client):
    assert [a["repo"] for a in client.get("/api/alerts").json()] == ["scam/a"]
    assert len(client.get("/api/alerts", params={"hour": "2024-07-10T16:00:00Z"}).json()) == 1
    assert client.get("/api/alerts", params={"hour": "2024-07-10T17:00:00Z"}).json() == []
    assert client.get("/api/alerts", params={"hour": "not a time"}).status_code == 422

    o = client.get("/api/overview").json()
    assert o["repos"] == 3 and o["with_risk_score"] == 2 and o["alerts"] == 1 and o["median_delay_minutes"] == 60
    assert o["alerts_by_hour"] == {"start": "2024-07-10T16:00:00Z", "counts": [1]}
    assert o["gone_share"] is None and o["detectors"] == []          # no result files in this test
    assert "StarSentry" in client.get("/").text
