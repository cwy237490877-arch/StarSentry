"""Publish supplementary outputs without replacing an earlier experiment."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory


def publish_json(path, values):
    path = Path(path)
    with TemporaryDirectory(dir=path.parent) as tmp:
        staged = Path(tmp) / path.name
        staged.write_text(json.dumps(values, indent=2, allow_nan=False), encoding="utf8")
        os.link(staged, path)


def publish_table_and_summary(frame, table, summary, values, **options):
    """Stage both products; the summary becomes visible after the table is complete."""
    with TemporaryDirectory(dir=table.parent) as tmp:
        staged = Path(tmp) / table.name
        frame.to_parquet(staged, index=False, **options)
        os.link(staged, table)
        try:
            publish_json(summary, values)
        except BaseException:
            table.unlink()
            raise
