import json

import pytest

from tools import run_v5_audit as v5
from tools import v5_baseline


@pytest.fixture
def isolated(tmp_path, monkeypatch):
    monkeypatch.setattr(v5, "ROOT", tmp_path)
    monkeypatch.setattr(v5, "require_server", lambda: None)
    monkeypatch.setattr(v5, "inputs", lambda cfg: {"synthetic": "fixture"})

    def forbid(*args, **kwargs):
        raise AssertionError("real history accessed")

    monkeypatch.setattr(v5, "lock_baseline", forbid)
    return tmp_path


def test_manifest_and_budget(isolated):
    m = v5.run("check", smoke=True, smoke_id=None)
    assert m["status"] == "complete" and m["counts"]["draws"] == 8
    assert m["counts"]["adjusted"] == 603
    assert m["threads"] == 1 and m["thread_limit"] == 4
    assert "tools/five_plus12_math.py" in m["fingerprint"]["source"]
    assert m["targets_sha256"] == m["artifacts"]["targets.json"]
    with pytest.raises(FileExistsError):
        v5.run("check", smoke=True, smoke_id=None)
    with pytest.raises(ValueError):
        v5.run("../oops", smoke=True, smoke_id=None)
    for secs, size in [(3601, 0), (0, 512*1024*1024+1)]:
        with pytest.raises(RuntimeError):
            v5.budget(secs, size)
    for key in ["draws", "adjusted", "pairs", "periods"]:
        with pytest.raises(ValueError):
            v5.check_counts(dict(m["counts"], **{key: 2860}), True)


def test_dry_run_required(isolated):
    for prev in [None, "missing"]:
        with pytest.raises((ValueError, FileNotFoundError)):
            v5.run(f"bad-{prev or 'empty'}", smoke=False, smoke_id=prev)
        assert (isolated/f"bad-{prev or 'empty'}"/"manifest.json").exists()
    v5.run("dry", smoke=True, smoke_id=None)
    (isolated / "dry" / "pairs.csv").write_bytes(b"changed")
    with pytest.raises(ValueError):
        v5.run("bad", smoke=False, smoke_id="dry")
    assert json.loads((isolated/"bad"/"manifest.json").read_bytes())["status"] == "failed"


def test_no_registration():
    for n in [None, 50, 451]:
        draft = v5.draft(n, "abc", {"S":{"sign":1}, "P":{"sign":-1}})
        assert "S=upper" in draft and "P=lower" in draft
        assert "strict_samples=0" in draft and "registered=false" in draft


def test_protocol_change(tmp_path, monkeypatch):
    bad = tmp_path/"bad.json"
    bad.write_text("{}")
    monkeypatch.setattr(v5_baseline, "CONFIG", bad)
    with pytest.raises(ValueError):
        v5_baseline.protocol()


def test_server_guard(monkeypatch):
    monkeypatch.setattr(v5.platform, "node", lambda: "local")
    with pytest.raises(RuntimeError):
        v5.require_server()


def test_retry_budget_includes_failed_runs(isolated):
    (isolated/"previous").mkdir()
    v5.write(isolated/"previous"/"manifest.json", {"status":"failed","elapsed":3600})
    with pytest.raises(RuntimeError, match="budget"):
        v5.run("retry", smoke=True, smoke_id=None)
    assert json.loads((isolated/"retry"/"manifest.json").read_bytes())["status"] == "failed"


def test_deadline():
    with pytest.raises(TimeoutError):
        v5.deadline(None, None)


def test_verify_actual_smoke_files(isolated):
    m = v5.run("valid", smoke=True, smoke_id=None)
    assert v5.prior("valid",m)["counts"]["draws"] == 8
    with pytest.raises(ValueError):
        v5.prior("valid",dict(m,fingerprint={}))
    path = isolated/"valid"/"periods.csv"
    path.write_bytes(path.read_bytes().splitlines(keepends=True)[0])
    m["artifacts"]["periods.csv"] = v5.digest(path)
    v5.write(path.parent/"manifest.json",m)
    with pytest.raises(ValueError):
        v5.prior("valid",m)
