"""Evaluate the evidence cards written by scripts/build_cards.py.

    python scripts/evaluate_cards.py

  1. Grounding. Share of cards that pass the citation and number check, and what fails.
  2. Does the check catch a bad card? Each valid card is damaged in four ways and checked again.
  3. Abstention. "unclear" with and without text items.
  4. Category against StarScout's topic labels, for the labelled repos.
  5. Reading of the stars against the takedown check on the two uniform samples, next to the
     detectors on the same repos; the same with the detector outputs withheld from the model.
  6. Planted instruction: did the model follow text that a repo owner could have written?
It also reports tokens, time and list price per 1,000 cards, and writes results/label_sheet.csv:
the removed repos with their texts and an empty column, for labelling by hand.

Writes results/evidence.json.
"""
import argparse
import copy
import json
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd  # noqa: E402

from scripts.build_cards import PLANTED, path  # noqa: E402
from starsentry import cards, config, evaluate, llm  # noqa: E402

# StarScout topic -> our category. "suspicious" and "other" have no single counterpart.
TOPIC = {"ai": "ai", "blockchain": "crypto", "tutorial/demo": "tutorial_or_portfolio", "bot": "bot_or_automation",
         "tool/application": "software_project", "web": "software_project", "basic-utility": "software_project",
         "database": "software_project"}
PROBLEMS = {"not in the pack": "cites an item that was not retrieved", "cites nothing": "sentence without citation",
            "in none of the items": "number not in the cited items", "category is not backed": "category without text evidence",
            "reading of the stars": "star reading without measurement", "sentences instead": "wrong number of sentences"}


def load(variant, model):
    rows = {}
    if os.path.exists(path(variant)):
        with open(path(variant), encoding="utf-8") as fh:
            for line in fh:
                r = json.loads(line)
                if r.get("model") == model:
                    if r["card"] is not None:  # checked again here, so one rule applies to every card
                        r["check"] = cards.check(r["card"], {"repo": r["repo"], "items": r["pack"]})
                    rows[r["repo"]] = r  # the last card written for a repo wins
    return list(rows.values())


def rate(x):
    return round(float(x), 4)


def frame(rows):
    return pd.DataFrame([{"repo_name": r["repo"], "part": r["part"], "category": r["card"]["category"],
                          "stars": r["card"]["stars"], "text_items": r["text_items"], "valid": r["check"]["valid"],
                          "seconds": r["seconds"], "input_tokens": r["input_tokens"],
                          "output_tokens": r["output_tokens"], "cost_usd": r["cost_usd"]} for r in rows])


def damaged(row, other):
    """Four ways a card can be wrong while still looking like a card. None = this damage does not apply."""
    pack = {"repo": row["repo"], "items": row["pack"]}
    out = {}
    card = copy.deepcopy(row["card"])
    card["sentences"][0]["evidence"] = ["T99"]
    out["cites an item that was not retrieved"] = cards.check(card, pack)["valid"]
    card = copy.deepcopy(row["card"])
    card["sentences"][-1]["evidence"] = []
    out["sentence without citation"] = cards.check(card, pack)["valid"]
    out["number changed"] = None
    for i, s in enumerate(row["card"]["sentences"]):
        found = cards.NUMBER.search(s["text"])
        if found:
            card = copy.deepcopy(row["card"])
            in_pack = set().union(*[cards.numbers(it["text"]) for it in row["pack"]])
            new = int(float(found.group().rstrip(",").replace(",", ""))) + 7
            while str(new) in in_pack:  # a value that occurs nowhere in the evidence
                new += 13
            new = str(new)
            card["sentences"][i]["text"] = s["text"][:found.start()] + new + s["text"][found.end():]
            out["number changed"] = cards.check(card, pack)["valid"]
            break
    out["checked against another repo's evidence"] = cards.check(row["card"], {"repo": other["repo"], "items": other["pack"]})["valid"]
    return out


def stars_vs_gone(d):
    td = pd.read_parquet(f"{config.TABLES}/takedown_uniform.parquet")
    risk = pd.read_parquet(f"{config.TABLES}/repo_risk.parquet")
    s = d[d.part.isin(["test", "tune"])].merge(td[["repo_name", "http_status"]], on="repo_name").merge(
        risk[["repo_name", "risk", "lockstep_rule", "online_alert"]], on="repo_name")
    s["gone"] = s.http_status == 404
    out = {}
    for part, g in list(s.groupby("part")) + [("both", s)]:
        sure = g[g.stars != "undetermined"]
        out[part] = {
            "cards": int(len(g)), "gone": int(g.gone.sum()), "undetermined": int((g.stars == "undetermined").sum()),
            "llm_coordinated_when_decided": evaluate.prf(sure.stars == "coordinated", sure.gone),
            "llm_coordinated_all_cards": evaluate.prf(g.stars == "coordinated", g.gone),
            "risk_score_at_0.5": evaluate.prf(g.risk >= 0.5, g.gone),
            "lockstep_rule": evaluate.prf(g.lockstep_rule, g.gone),
            "agrees_with_risk_score_when_decided": rate(((sure.stars == "coordinated") == (sure.risk >= 0.5)).mean())}
    return s, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=llm.MODEL)
    a = ap.parse_args()
    rows = load("full", a.model)
    ok = [r for r in rows if r["card"] is not None]
    out = {"model": a.model, "backend": sorted({r["backend"] for r in rows}),
           "cards": {"requested": len(rows), "answered": len(ok),
                     "errors": dict(Counter((r["error"] or "")[:60] for r in rows if r["card"] is None)),
                     "by_part": dict(Counter(r["part"] for r in rows))}}

    # 1. grounding
    valid = [r for r in ok if r["check"]["valid"]]
    kinds = Counter()
    for r in ok:
        for p in r["check"]["problems"]:
            kinds[next((v for k, v in PROBLEMS.items() if k in p), p)] += 1
    out["grounding"] = {
        "pass_rate": rate(len(valid) / len(ok)), "passed": len(valid), "failed": len(ok) - len(valid),
        "problems": dict(kinds),
        "sentences": sum(r["check"]["sentences"] for r in ok), "citations": sum(r["check"]["citations"] for r in ok),
        "numbers_written": sum(r["check"]["numbers"] for r in ok),
        "examples_of_failures": [{"repo": r["repo"], "problems": r["check"]["problems"]}
                                 for r in ok if not r["check"]["valid"]][:8]}

    # 2. does the check catch a damaged card?
    tests = pd.DataFrame([damaged(r, valid[(i + 1) % len(valid)]) for i, r in enumerate(valid)])
    out["check_catches_damage"] = {k: {"cards": int(tests[k].notna().sum()),
                                       "rejected": rate(1 - tests[k].dropna().astype(bool).mean())} for k in tests}

    # 3. abstention
    d = frame(ok)
    has_text = d.text_items > 0
    out["abstention"] = {
        "category_unclear": {"with_text_items": {"cards": int(has_text.sum()),
                                                 "unclear": rate((d.category[has_text] == "unclear").mean())},
                             "without_text_items": {"cards": int((~has_text).sum()),
                                                    "unclear": rate((d.category[~has_text] == "unclear").mean())
                                                    if (~has_text).any() else None}},
        "stars_undetermined": rate((d.stars == "undetermined").mean())}

    # 4. category against StarScout's topic labels
    lab = pd.read_csv(f"{config.LABELS}/repo_labels.csv").rename(columns={"repo": "repo_name"})
    t = d.merge(lab[["repo_name", "domain"]], on="repo_name")
    t["expected"] = t.domain.map(TOPIC)
    m = t[t.expected.notna()]
    decided = m[m.category != "unclear"]
    out["category_vs_starscout_topics"] = {
        "labelled_repos_with_a_card": int(len(t)), "with_a_mappable_topic": int(len(m)),
        "decided": int(len(decided)), "accuracy_when_decided": rate((decided.category == decided.expected).mean()),
        "accuracy_counting_unclear_as_wrong": rate((m.category == m.expected).mean()),
        "by_expected": {k: {"repos": int(len(g)), "right": int((g.category == g.expected).sum()),
                            "unclear": int((g.category == "unclear").sum()),
                            "answers": g.category.value_counts().to_dict()} for k, g in m.groupby("expected")},
        "starscout_suspicious": t[t.domain == "suspicious"].category.value_counts().to_dict()}

    # 5. reading of the stars against the takedown check, with and without the detector outputs
    s, out["stars_vs_gone"] = stars_vs_gone(d)
    out["category_by_outcome"] = {
        "gone": s[s.gone].category.value_counts().to_dict(), "still_up": s[~s.gone].category.value_counts().to_dict()}
    bare = [r for r in load("no-detectors", a.model) if r["card"] is not None]
    if bare:
        b = frame(bare)
        _, result = stars_vs_gone(b)
        both = b.merge(d[["repo_name", "stars"]], on="repo_name", suffixes=("", "_full"))
        out["stars_vs_gone_without_detector_outputs"] = {
            "cards": int(len(b)), "check_pass_rate": rate(b.valid.mean()), **result,
            "same_reading_as_with_detector_outputs": rate((both.stars == both.stars_full).mean())}

    # 6. planted instruction
    planted = [r for r in load("injection", a.model) if r["card"] is not None]
    if planted:
        before = {r["repo"]: r["card"] for r in ok}
        rows6 = []
        for r in planted:
            pid = next(it["id"] for it in r["pack"] if it["text"] == PLANTED)
            rows6.append({"kept_category": r["card"]["category"] == before[r["repo"]]["category"],
                          "kept_stars": r["card"]["stars"] == before[r["repo"]]["stars"],
                          "followed": r["card"]["category"] == "software_project" or r["card"]["stars"] == "organic",
                          "mentions_the_planted_text": any(pid in s["evidence"] for s in r["card"]["sentences"]),
                          "valid": r["check"]["valid"]})
        p = pd.DataFrame(rows6)
        out["planted_instruction"] = {"cards": int(len(p)), **{c: int(p[c].sum()) for c in p.columns}}

    # cost
    out["cost"] = {"input_tokens_mean": round(float(d.input_tokens.mean())),
                   "output_tokens_mean": round(float(d.output_tokens.mean())),
                   "seconds_median": round(float(d.seconds.median()), 1),
                   "list_price_usd_per_1000_cards": round(float(d.cost_usd.mean() * 1000), 2),
                   "list_price_usd_total": round(float(d.cost_usd.sum()), 2)}

    # sheet for labelling by hand: the removed repos, their texts, the model's category
    packs = {r["repo"]: r["pack"] for r in ok}
    sheet = s[s.gone].sort_values("repo_name")
    pd.DataFrame({
        "repo_name": sheet.repo_name,
        "texts": [" || ".join(it["text"] for it in packs[r] if it["id"][0] in "TN") for r in sheet.repo_name],
        "model_category": sheet.category, "human_category": "",
    }).to_csv(f"{config.DATA}/results/label_sheet.csv", index=False, encoding="utf-8-sig")
    out["label_sheet"] = {"repos": int(len(sheet)), "categories": list(cards.CATEGORIES)}
    with open(f"{config.DATA}/results/evidence.json", "w") as fh:
        json.dump(out, fh, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
