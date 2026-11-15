"""The single-instance guard: a second scheduler must not run next to the first."""

from __future__ import annotations

import os

from papertrade.scheduler import acquire_single_instance, lock_holder
from tests.test_cli import project, run  # noqa: F401  (project is a fixture)


def test_second_acquire_fails_until_the_first_is_closed(tmp_path):
    path = tmp_path / "data" / "x.sqlite.scheduler.lock"
    first = acquire_single_instance(path)
    assert first is not None
    assert acquire_single_instance(path) is None
    assert lock_holder(path).startswith(f"pid {os.getpid()} since 20")  # readable while held
    first.close()
    again = acquire_single_instance(path)
    assert again is not None
    again.close()


def test_scheduler_command_exits_0_without_running_jobs_when_locked(project, capsys, monkeypatch):  # noqa: F811
    called = []
    monkeypatch.setattr("papertrade.scheduler.run_forever", lambda *a: called.append(a))
    held = acquire_single_instance(project / "data" / "papertrade.sqlite.scheduler.lock")
    assert held is not None
    assert run(project, "scheduler") == 0
    err = capsys.readouterr().err
    assert "another scheduler is already running (pid" in err and "this one exits" in err
    assert not called
    held.close()
    assert run(project, "scheduler") == 0
    assert called  # lock released: this one runs
