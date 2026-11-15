"""Online backup of data/papertrade.sqlite to data/backups/papertrade-YYYY-MM-DD.sqlite."""

import datetime
import sqlite3
from contextlib import closing
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def backup(root: Path = ROOT) -> Path:
    dest = root / "data" / "backups" / f"papertrade-{datetime.date.today()}.sqlite"
    dest.parent.mkdir(parents=True, exist_ok=True)
    # mode=ro: a wrong path fails instead of silently creating an empty database.
    with closing(sqlite3.connect((root / "data" / "papertrade.sqlite").as_uri() + "?mode=ro", uri=True)) as src, \
            closing(sqlite3.connect(dest)) as dst:
        src.backup(dst)
    return dest


if __name__ == "__main__":
    print(backup())
