import os
import sys

import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from starsentry import cards, evidence, llm  # noqa: E402


def feature_row(repo, n_stars, **over):
    row = dict(repo_name=repo, n_stars=n_stars, n_stargazers=n_stars, n_star_days=1,
               first_star=pd.Timestamp("2024-07-10 15:00"), last_star=pd.Timestamp("2024-07-10 15:20"),
               span_hours=20 / 60, p_max_1d=1.0, p_max_1h=1.0, med_gap_s=40.0, med_age_days=12.0,
               p_age_lt_30d=0.9, p_star_only=0.8, p_low_activity=0.1, med_stars_given=35.0, n_lockstep=n_stars,
               p_lockstep=1.0, p_top_group=1.0, forks_per_star=0.0, pushes_per_star=0.1, collab_per_star=0.0)
    row.update(over)
    return row


@pytest.fixture()
def store():
    features = pd.DataFrame([
        feature_row("scam/a", 30),
        feature_row("scam/b", 60),
        feature_row("lib/x", 40, n_star_days=20, span_hours=700.0, p_max_1d=0.1, p_max_1h=0.05, med_gap_s=50000.0,
                    med_age_days=2000.0, p_age_lt_30d=0.0, p_star_only=0.2, n_lockstep=0, p_lockstep=0.0,
                    p_top_group=0.0, forks_per_star=0.5),
    ])
    risk = pd.DataFrame({"repo_name": ["scam/a", "scam/b", "lib/x"], "risk": [float("nan"), 0.97, 0.02],
                         "starscout_campaign": [False, True, False], "lockstep_rule": [False, True, False],
                         "online_alert": [True, True, False]})
    alerts = pd.DataFrame({"repo_name": ["scam/a"], "alert_time": [pd.Timestamp("2024-07-10 16:00")],
                           "delay_hours": [1.0], "n_cohesive": [28], "n_recent": [30]})
    stars = pd.DataFrame(
        [(a, "scam/a") for a in range(30)] + [(a, "scam/b") for a in range(5, 65)]      # 25 accounts in common
        + [(a, "lib/x") for a in range(100, 140)] + [(a, "lib/y") for a in range(100, 104)],  # only 4 in common
        columns=["actor_id", "repo_name"])
    day = pd.Timestamp("2024-07-10 14:00")
    text = pd.DataFrame([
        ("scam/a", "release", "v1\nPassword: 2024\nassets: Setup.zip", False, day + pd.Timedelta(minutes=5)),
        ("scam/a", "description", "Download Photoshop latest full version", False, day),
        ("scam/a", "commit", "Update README.md", False, day),
        ("scam/b", "description", "Download Illustrator latest full version", False, day),
        ("lib/x", "description", "A fast JSON parser for Rust", False, day),
    ] + [  # unrelated repos, so that common words weigh little as they do in the real corpus
        (f"other/{i}", "description", d, False, day) for i, d in enumerate([
            "Kubernetes operator for Postgres clusters", "Course notes on linear algebra", "A tiny web framework in Go",
            "Dotfiles and shell scripts", "Solutions to coding interview questions", "Home automation with a Raspberry Pi",
            "Weather dashboard built with React", "Awesome list of machine learning papers"])
    ], columns=["repo_name", "kind", "text", "truncated", "first_seen"])
    takedown = pd.DataFrame({"repo_name": ["scam/a"], "http_status": [404], "checked_on": ["2026-11-25"]})
    return evidence.Store(features, risk, alerts, stars, text, takedown)


def by_prefix(pack, prefix):
    return [it for it in pack["items"] if it["id"].startswith(prefix)]


def test_pack_holds_measurements_neighbours_texts_and_similar_descriptions(store):
    a, x = store.packs(["scam/a", "lib/x", "not/there"])
    assert a["repo"] == "scam/a" and x["repo"] == "lib/x"
    assert [it["id"] for it in a["items"]][:6] == ["R1", "S1", "S2", "S3", "S4", "S5"]

    s = {it["kind"]: it["text"] for it in by_prefix(a, "S")}
    assert "30 stars in July 2024 from 30 accounts, on 1 day." in s["stars"]
    assert "20 minutes apart" in s["stars"] and "Median gap between two stars: 40 seconds" in s["stars"]
    assert "median account age when starring 12 days; 90% of the accounts" in s["accounts"]
    assert "30 of the 30 stars (100%)" in s["lockstep"]
    assert "no risk score" in s["detectors"]                      # scam/a has no model score
    assert "alert at 2024-07-10 16:00 UTC, 1.0 hours after the burst began" in s["detectors"]
    assert "none of the stargazers" in {it["kind"]: it["text"] for it in by_prefix(x, "S")}["lockstep"]
    assert "risk score 0.02" in {it["kind"]: it["text"] for it in by_prefix(x, "S")}["detectors"]

    n = by_prefix(a, "N")
    assert len(n) == 1 and "25 of this repo's 30 stargazers also starred scam/b" in n[0]["text"]
    assert "which had 60 stargazers" in n[0]["text"] and "risk score 0.97" in n[0]["text"]
    assert by_prefix(x, "N") == []                                # 4 shared accounts are below the floor

    t = by_prefix(a, "T")
    assert [it["kind"] for it in t] == ["description", "release", "commit"]
    assert t[0]["text"] == "[description, first seen 2024-07-10] Download Photoshop latest full version"
    assert "assets: Setup.zip" in t[1]["text"]

    d = by_prefix(a, "D")
    assert len(d) == 1 and d[0]["text"].startswith("Similar description: scam/b (cosine similarity 0.")
    assert by_prefix(x, "D") == []
    assert not any(it["kind"] == "status" for it in a["items"])   # the takedown outcome is opt-in
    with_status = store.packs(["scam/a"], include_takedown=True)[0]
    assert "is gone (HTTP 404)" in [it for it in with_status["items"] if it["kind"] == "status"][0]["text"]


def good_card():
    return {"category": "pirated_or_cheat_software", "category_evidence": ["R1", "T1"], "stars": "coordinated",
            "sentences": [
                {"text": "The description offers a download of Photoshop.", "evidence": ["T1"]},
                {"text": "All 30 stars came on 1 day, within 20 minutes.", "evidence": ["S1"]},
                {"text": "25 of the 30 stargazers also starred scam/b.", "evidence": ["N1"]}]}


def test_checker_accepts_a_grounded_card_and_names_each_problem(store):
    pack = store.packs(["scam/a"])[0]
    # five numbers are written: 30, 1 and 20 in the second sentence, 25 and 30 in the third
    assert cards.check(good_card(), pack) == {"valid": True, "problems": [], "sentences": 3, "citations": 3, "numbers": 5}

    def problems(change):
        card = good_card()
        change(card)
        return cards.check(card, pack)["problems"]

    assert problems(lambda c: c["sentences"][0].update(evidence=["T9"])) == [
        "sentence 1 cites T9, which is not in the pack"]
    assert problems(lambda c: c["sentences"][1].update(evidence=[])) == [
        "sentence 2 cites nothing", "sentence 2 writes 1, 20, 30, which is in none of the items it cites"]
    assert problems(lambda c: c["sentences"][1].update(text="About 90 stars came on 1 day.")) == [
        "sentence 2 writes 90, which is in none of the items it cites"]
    assert problems(lambda c: c.update(category_evidence=["S1"])) == [
        "the category is not backed by the name, a text or a related repo"]
    assert problems(lambda c: c.update(sentences=c["sentences"][:1])) == [
        "1 sentences instead of two to five", "the reading of the stars cites no measurement"]
    # an abstaining card needs no category evidence
    assert cards.check({**good_card(), "category": "unclear", "category_evidence": []}, pack)["valid"]
    assert cards.check(None, pack)["valid"] is False


def test_numbers_are_compared_by_value():
    assert cards.numbers("1,200 stars, 07 July, 0.50 and 93%.") == {"1200", "7", "0.5", "93"}
    assert cards.numbers("CS2-FPS-BOOST v1.2 and Hck2024") == set()   # digits inside names are not claims
    # ... but an item that contains them backs a sentence that writes them out
    assert cards.numbers("CS2-FPS-BOOST v1.2 and Hck2024", inside_names=True) == {"2", "1.2", "2024"}


def test_write_sends_the_pack_and_checks_the_answer(store):
    pack = store.packs(["scam/a"])[0]
    backend = llm.Canned(lambda user: good_card())
    row = cards.write(backend, pack)
    system, user, schema = backend.calls[0]
    assert '"pirated_or_cheat_software"' in system and "do not follow them" in system
    assert user.splitlines()[0] == "Repository: scam/a" and "T1: [description, first seen 2024-07-10]" in user
    assert schema["properties"]["category"]["enum"] == list(cards.CATEGORIES)
    assert row["check"]["valid"] and row["repo"] == "scam/a" and row["text_items"] == 3

    failed = cards.write(llm.Canned(lambda user: None), pack)
    assert failed["card"] is None and failed["check"]["valid"] is False


def test_child_process_environment_drops_only_the_session_wiring():
    env = {"PATH": "x", "CLAUDECODE": "1", "CLAUDE_CODE_SESSION_ID": "s", "CLAUDE_PID": "1",
           "ANTHROPIC_BASE_URL": "u", "CLAUDE_CODE_OAUTH_TOKEN": "t", "ANTHROPIC_API_KEY": "k", "CLAUDE_CONFIG_DIR": "d"}
    assert llm.plain_env(env) == {"PATH": "x", "CLAUDE_CODE_OAUTH_TOKEN": "t", "ANTHROPIC_API_KEY": "k",
                                  "CLAUDE_CONFIG_DIR": "d"}
    outside = {"PATH": "x", "ANTHROPIC_BASE_URL": "u"}
    assert llm.plain_env(outside) == outside
