"""Paths and constants. Override the data root with the STARSENTRY_DATA environment variable."""
import os

DATA = os.environ.get("STARSENTRY_DATA", "D:/starsentry_data")
EVENTS = f"{DATA}/events"
TABLES = f"{DATA}/tables"
LABELS = f"{DATA}/labels/StarScout/data"

MONTH = "2024-07"
# StarScout thresholds (He et al., ICSE 2026): a repo counts once it has 50 suspected fake stars.
MIN_FAKE_STARS = 50

JAVA_HOME = os.environ.get("STARSENTRY_JAVA_HOME", os.environ.get("JAVA_HOME", ""))
