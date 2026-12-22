import json

import pytest

from tools import run_v6_profit as v
from tools.v6_eligibility import fixture


@pytest.fixture
def isolated(tmp_path, monkeypatch):
    monkeypatch.setattr(v, "ROOT", tmp_path)
    monkeypatch.setattr(v, "require_server", lambda: None)
    monkeypatch.setattr(v, "inputs", lambda cfg: {"only": "test"})
    return tmp_path


def test_no_candidate_and_forged():
    term = dict(fixture(), eligible=True, ticket="additional")
    result = v.screen([term], v.protocol())
    assert result[0]["eligible"] is False
    assert v.gate(False, None, None, False) == "no_candidate"
    assert v.gate(True, -1, 1, True) == "uncertain"
    assert v.gate(True, -1, 0, True) == "exclude"
    assert v.gate(True, 1, 2, False) == "risk_unknown"
    assert v.gate(True, 1, 2, True) == "risk_review"
    with pytest.raises(ValueError):
        v.gate(True, 2, 1, True)


def test_budget_and_paths():
    for t, size in [(3601, 0), (1, 512 * 1024**2 + 1)]:
        with pytest.raises(RuntimeError):
            v.budget(t, size)
    with pytest.raises(ValueError):
        v.path_for("../other")
    assert v.simulated_path([0] * 5) == (3, -396, 396, True)
    assert v.simulated_path([1, 1, 1], unsettled=370) == (0, 0, 0, True)


def test_server_guard(monkeypatch):
    monkeypatch.setattr("platform.node", lambda: "workstation")
    with pytest.raises(RuntimeError):
        v.require_server()


def test_protocol_change(tmp_path, monkeypatch):
    p = tmp_path / "changed.json"
    p.write_text("{}")
    monkeypatch.setattr(v, "CFG", p)
    with pytest.raises(ValueError):
        v.protocol()


def test_smoke_chain(isolated, monkeypatch):
    for i, s in enumerate([None, "missing"]):
        with pytest.raises((ValueError, FileNotFoundError)):
            v.run("attempt-" + str(i), smoke=False, smoke_id=s)
    m = v.run("trial", smoke=True, smoke_id=None)
    assert m["status"] == "complete"
    assert m["counts"]["states"] == 6 and m["counts"]["smoke_paths"] == 100
    with pytest.raises(FileExistsError):
        v.run("trial", smoke=True, smoke_id=None)
    v.verify_smoke("trial", m)
    for key in ("inputs", "source", "environment"):
        with pytest.raises(ValueError):
            v.verify_smoke("trial", dict(m, **{key: {}}))
    p = isolated / "trial" / "margin.csv"
    p.write_text("truncated")
    with pytest.raises(ValueError):
        v.verify_smoke("trial", m)
    m["artifacts"]["margin.csv"] = v.digest(p)
    (p.parent / "manifest.json").write_text(json.dumps(m))
    with pytest.raises(ValueError):
        v.verify_smoke("trial", m)


def test_retry_includes_previous_failure(isolated):
    (isolated / "a").mkdir()
    (isolated / "a" / "manifest.json").write_text('{"status":"failed","elapsed":3600}')
    with pytest.raises(RuntimeError):
        v.run("b", smoke=True, smoke_id=None)


def test_forged_smoke_decision(isolated):
    m = v.run("tamper", smoke=True, smoke_id=None)
    dest = isolated / "tamper"
    m["decision"]["cases"] = []
    v.save(dest / "decision.json", m["decision"])
    m["artifacts"]["decision.json"] = v.digest(dest / "decision.json")
    v.save(dest / "manifest.json", m)
    with pytest.raises(ValueError):
        v.verify_smoke("tamper", m)


def test_empty_package_manifest(isolated):
    v.save(isolated / "B.json", {})
    with pytest.raises(ValueError):
        v.check_package(isolated, "B")


def test_smoke_math(isolated):
    m = v.run("tamper-math", smoke=True, smoke_id=None)
    dest = isolated / "tamper-math"
    p = dest / "states.csv"
    p.write_text(
        p.read_text(encoding="utf8").replace(",1125", ",9999"), encoding="utf8"
    )
    assert "9999" in p.read_text(encoding="utf8")
    for child, parent in [("states.csv", "A.json"), ("A.json", "B.json")]:
        package = json.loads((dest / parent).read_bytes())
        package[child] = v.digest(dest / child)
        v.save(dest / parent, package)
    for name in m["artifacts"]:
        m["artifacts"][name] = v.digest(dest / name)
    v.save(dest / "manifest.json", m)
    with pytest.raises(ValueError):
        v.verify_smoke("tamper-math", m)
