import json
from xml.etree import ElementTree
import pytest

from tools import run_v7_budget as runner


@pytest.fixture
def isolated(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    monkeypatch.setattr(runner, "require_server", lambda: None)
    monkeypatch.setattr(runner, "inputs", lambda cfg: {"fixture": "only"})

    def forbid(*args):
        raise AssertionError("Formal data touched")

    monkeypatch.setattr(runner, "load_states", forbid)
    return tmp_path


def test_smoke_chain(isolated):
    with pytest.raises((ValueError, FileNotFoundError)):
        runner.run("missing", smoke=False, smoke_id="absent")
    m = runner.run("dry", smoke=True, smoke_id=None)
    out = isolated / "dry"
    assert m["status"] == "complete"
    assert m["counts"]["risk"] == 4
    assert "synthetic" in (out / "report.html").read_text(encoding="utf8")
    for filename in ("accounts.svg", "reach.svg"):
        ElementTree.parse(out / filename)
    with pytest.raises(FileExistsError):
        runner.run("dry", smoke=True, smoke_id=None)
    runner.verify_smoke("dry", m)
    for key in ("inputs", "source", "environment"):
        with pytest.raises(ValueError):
            runner.verify_smoke("dry", dict(m, **{key: {}}))
    with pytest.raises(ValueError):
        runner.path_for("../../bad")


@pytest.mark.parametrize("name", ["risk", "stop_distribution"])
def test_lost_stops_and_forgery(isolated, name):
    m = runner.run("fixture", smoke=True, smoke_id=None)
    folder = isolated / "fixture"
    path = folder / (name + ".csv")
    rows = runner.read_csv(path)
    rows[-1]["stopped"] = "0"
    path.unlink()
    runner.table(folder, name, rows)
    m["artifacts"][path.name] = runner.digest(path)
    runner.save(folder / "manifest.json", m)
    with pytest.raises(ValueError):
        runner.verify_smoke("fixture", m)


@pytest.mark.parametrize(
    "name,field",
    [
        ("risk", "stopped"),
        ("stop_distribution", "stopped"),
        ("cash_flow", "expected_profit"),
        ("state_check", "synthetic_cents"),
    ],
)
def test_incomplete_or_corrupt_trial(isolated, name, field):
    m = runner.run("trial", smoke=True, smoke_id=None)
    folder = isolated / "trial"
    path = folder / (name + ".csv")
    rows = runner.read_csv(path)
    if field == "stopped":
        for row in rows:
            del row[field]
    else:
        rows[0][field] = "1234"
    path.unlink()
    runner.table(folder, name, rows)
    m["artifacts"][path.name] = runner.digest(path)
    runner.save(folder / "manifest.json", m)
    with pytest.raises(ValueError):
        runner.verify_smoke("trial", m)


def test_budget_and_guard(isolated):
    prior = isolated / "earlier"
    prior.mkdir()
    runner.save(prior / "manifest.json", dict(status="failed", elapsed=3600))
    with pytest.raises(RuntimeError):
        runner.run("late", smoke=True, smoke_id=None)
    assert json.loads((isolated / "late" / "manifest.json").read_bytes())["status"] == "failed"
    with pytest.raises(RuntimeError):
        runner.budget(1, 512 * 1024**2 + 1)


def test_machine(monkeypatch):
    monkeypatch.setattr("platform.node", lambda: "desktop")
    with pytest.raises(RuntimeError):
        runner.require_server()
