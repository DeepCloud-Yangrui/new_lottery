import json
import pytest

from tools.run_v4_audit import init_run, check_input, check_budget, run_path


def test_off_server_rejected(monkeypatch, tmp_path):
    from tools import run_v4_audit as v

    monkeypatch.setattr(v, "ROOT", tmp_path)
    monkeypatch.setattr(v.platform, "node", lambda: "other")
    with pytest.raises(RuntimeError, match="server"):
        v.run("B", "no-local-experiment")


def test_no_overwrite(tmp_path):
    out = tmp_path / "a"
    init_run(out, "A", smoke=True)
    with pytest.raises(FileExistsError):
        init_run(out, "A", smoke=False)
    with pytest.raises(ValueError):
        run_path("../outside", "A")


def test_freeze_and_budget(tmp_path):
    with pytest.raises(FileNotFoundError):
        check_input(tmp_path / "absent", None)
    f = tmp_path / "input"
    f.write_text("changed")
    with pytest.raises(ValueError, match="SHA"):
        check_input(f, "0" * 64)
    with pytest.raises(TimeoutError):
        check_budget(1, 2, 0)
    with pytest.raises(TimeoutError):
        check_budget(60, 1, 5 * 1024**3)


def test_completed_baseline_needs_intact_evidence(tmp_path, monkeypatch):
    from tools import run_v4_audit as v

    monkeypatch.setattr(v, "ROOT", tmp_path)
    out = v.run_path("baseline", "B")
    out.mkdir(parents=True)
    for name in ["null_stats.csv", "reference.json", "diagnostics.json"]:
        (out / name).write_text("test")
    manifest = dict(
        run_id="baseline",
        package="B",
        status="complete",
        smoke=False,
        counts={"rounds": 9999},
        artifacts={p.name: v.sha(p) for p in out.iterdir()},
    )
    v.write(out / "manifest.json", manifest)
    assert v.checked_run("baseline", "B", False) == manifest
    (out / "null_stats.csv").write_text("changed")
    with pytest.raises(ValueError):
        v.checked_run("baseline", "B", False)
    manifest.update(artifacts={}, counts={"rounds": 1})
    v.write(out / "manifest.json", manifest)
    with pytest.raises(ValueError):
        v.checked_run("baseline", "B", False)


def test_protocol_cannot_silently_shrink():
    from tools import run_v4_audit as v

    cfg = json.loads(v.CONFIG.read_bytes())
    v.validate_protocol(cfg)
    for key, field in [("B", "rounds"), ("C", "stream"), ("A", "resamples")]:
        with pytest.raises(ValueError):
            v.validate_protocol({**cfg, key: {**cfg[key], field: 3}})
