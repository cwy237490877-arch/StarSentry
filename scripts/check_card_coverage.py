"""How many of the repositories the detector flagged have an evidence card that passed the check?

Counts valid cards in tables/evidence_cards.jsonl (the 348 reviewed cards) and
tables/evidence_cards_display.jsonl (cards written for the other flagged repositories).
Read-only. Writes results/card_coverage.json.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from starsentry import config, evidence  # noqa: E402
from build_display_cards import flagged, EVAL_PATH, PATH  # noqa: E402


def valid_cards(path):
    good, bad = set(), set()
    if os.path.exists(path):
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    row = json.loads(line)
                    ok = row.get("card") is not None and row["check"]["valid"]
                    (good if ok else bad).add(row["repo"])
    return good, bad - good


def main():
    store = evidence.Store.open()
    wanted = [r for r in dict.fromkeys(flagged(store)) if r in store.features.index]
    reviewed, reviewed_bad = valid_cards(EVAL_PATH)
    display, display_bad = valid_cards(PATH)
    w = set(wanted)
    out = {
        "flagged_repos": len(w),
        "with_valid_card": len(w & (reviewed | display)),
        "valid_card_from_reviewed_set": len(w & reviewed - display),
        "valid_card_from_display_set": len(w & display),
        "without_valid_card": sorted(w - reviewed - display),
        "of_those_failed_in_reviewed_set": sorted(w & reviewed_bad - display),
        "of_those_failed_in_display_set": sorted(w & display_bad - reviewed),
    }
    path = os.path.join(os.path.dirname(config.TABLES), "results", "card_coverage.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
