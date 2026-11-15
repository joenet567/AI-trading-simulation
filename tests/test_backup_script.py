"""scripts/backup_db.py: copies the database into data/backups/."""

from __future__ import annotations

import importlib.util
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "backup_db.py"
spec = importlib.util.spec_from_file_location("papertrade_backup_script", SCRIPT)
backup_db = importlib.util.module_from_spec(spec)
spec.loader.exec_module(backup_db)


def test_backup_copies_the_data(tmp_path):
    (tmp_path / "data").mkdir()
    with closing(sqlite3.connect(tmp_path / "data" / "papertrade.sqlite")) as con:
        con.execute("create table t (x)")
        con.execute("insert into t values (42)")
        con.commit()
    dest = backup_db.backup(tmp_path)
    assert dest.parent == tmp_path / "data" / "backups" and dest.name.startswith("papertrade-")
    with closing(sqlite3.connect(dest)) as con:
        assert con.execute("select x from t").fetchall() == [(42,)]


def test_missing_database_is_an_error_not_an_empty_backup(tmp_path):
    with pytest.raises(sqlite3.OperationalError):
        backup_db.backup(tmp_path)
