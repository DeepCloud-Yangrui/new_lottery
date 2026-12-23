"""Service integration with temporary databases, no live network."""

import json

import pytest
from fastapi.testclient import TestClient

from lab import jobs, model, storage as s
from lab.api import app


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(s, "ROOT", tmp_path)
    with TestClient(app, base_url="http://localhost") as client:
        assert client.get("/api/state").status_code == 401
        assert client.get("/api/health").status_code == 401
        client.headers["Authorization"] = "Bearer " + app.state.token
        yield client


def seed(con):
    con.execute("INSERT INTO batches VALUES (1, 'now', 'fixture', 'hash', 'data','{}')")
    for idx, day in enumerate(["2026-10-31", "2026-11-02", "2026-11-04"]):
        con.execute(
            "INSERT INTO draws VALUES(?,?,?,?,?)",
            (7001 + idx, day, "[1,2,3,4,5,2,3]", 1, "{}"),
        )


def test_lightweight_health(client, monkeypatch):
    def no_database():
        raise AssertionError("health must not query history")

    monkeypatch.setattr(s, "db", no_database)
    d = client.get("/api/health").json()
    assert d == {"cutoff": "2026-10-31", "worker": False, "synthetic": False}
    (s.ROOT / "heartbeat").touch()
    assert client.get("/api/health").json()["worker"] is True


def test_access(client):
    with s.db(True) as con:
        seed(con)
    d = client.get("/api/state").json()
    assert d["draws"][0]["balls"] is None
    assert d["draws"][-1]["balls"]
    assert (
        client.post(
            "/api/draw/7003", json={}, headers={"origin": "http://elsewhere"}
        ).status_code
        == 403
    )
    assert client.post("/api/draw/7003", json={}).json()["balls"]
    after = client.get("/api/state").json()["draws"][0]
    assert after["balls"] is None and after["events"] == ["查看"]
    assert (
        client.post(
            "/api/job/train", json=dict(parent=None, params=model.DEFAULT, extra=[7002])
        ).status_code
        == 400
    )


def test_queue(client, monkeypatch):
    a = client.post("/api/job/sync", json={}).json()
    assert client.post("/api/job/sync", json={}).json() == a
    assert client.post("/api/job/sync", json=dict(full=True)).status_code == 400
    assert client.post("/api/cancel/1", json={}).status_code == 200
    assert client.post("/api/retry/1", json={}).json()["id"] == 2
    monkeypatch.setattr(s, "download", lambda *a: ([], 2, "", []))
    assert jobs.process()
    assert not jobs.process()
    assert client.get("/api/state").json()["jobs"][0]["state"] == "failed"


def test_freeze(client, monkeypatch):
    with s.db(True) as con:
        seed(con)
    monkeypatch.setattr(jobs.ev, "payouts", lambda *a: None)
    monkeypatch.setattr(jobs, "code_version", lambda: "test")
    captured = []

    def synthetic(rows, params, money, progress):
        captured.append(rows)
        return (
            dict(params=params, count=len(rows), missing_rows=0),
            {"passed": False},
            {},
        )

    monkeypatch.setattr(jobs.ev, "train", synthetic)
    base = dict(parent=None, params=model.DEFAULT, extra=[])
    assert client.post("/api/job/train", json=base).status_code == 200
    jobs.process()
    assert client.post("/api/job/train", json=base).status_code == 400
    assert (
        client.post(
            "/api/job/train", json=dict(base, parent="B0", extra=[7003])
        ).status_code
        == 200
    )
    jobs.process()
    assert len(captured[0]) == 1 and "balls" not in captured[1][1]
    assert client.get("/api/compare?left=B0&right=R2").json() == [None, None]
    assert client.post("/api/job/score", json={"version": "R2"}).status_code == 400
    assert client.post("/api/activate/R2", json={}).status_code == 200
    d = client.get("/api/state").json()
    assert d["versions"][0]["active"] and not d["versions"][1]["active"]
    assert d["draws"][0]["events"] == ["训练"]
    assert (
        json.loads((s.ROOT / "runs/1.json").read_text(encoding="utf8"))["data"]
        == captured[0]
    )
