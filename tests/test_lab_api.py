"""Service integration with temporary databases, no live network."""

import json
from datetime import date, datetime, timedelta

import numpy as np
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


@pytest.fixture
def projection(client, monkeypatch):
    from tools import predict_next_5plus12 as official

    rng = np.random.default_rng(42)
    _, prep, names = model.design(rng.normal(size=(70, 15)), model.DEFAULT)
    artifact = s.dump(
        dict(
            params=model.DEFAULT,
            prep=prep,
            names=names,
            coef=[0.0] * len(names),
            bias=0,
        )
    )
    with s.db(True) as c:
        for i in range(222):
            day = date(2026, 10, 31) + timedelta(days=i - 219)
            c.execute(
                "INSERT INTO draws VALUES(?,?,?,?,?)",
                (7001 + i, day.isoformat(), "[1,2,3,4,5,2,3]", 1, "{}"),
            )
        for v in ("A", "B"):
            c.execute(
                "INSERT INTO versions VALUES(?,?,?,?,?,?)",
                (v, s.dump(dict(id=v)), artifact, s.digest(artifact), "{}", v == "A"),
            )
    now = datetime(2026, 12, 24, 15, tzinfo=official.CST)
    monkeypatch.setattr(s, "now", lambda: now)
    monkeypatch.setattr(official, "now", lambda: now)
    data = dict(
        dlt=dict(lotteryGameNum="85", lotteryDrawNum="7222", lotteryDrawResult="drawn")
    )
    monkeypatch.setattr(official, "get", lambda url: dict(success=True, value=data))
    return data


def test_no_live_sale_requires_explicit_simulation(client, projection, monkeypatch):
    from tools import predict_next_5plus12 as official

    def state():
        return client.get("/api/state").json()

    assert client.post("/api/job/predict", json={"version": "A"}).is_success
    assert jobs.process()
    d = state()
    assert d["jobs"][0]["state"] == "failed"
    assert d["prediction"] is d["simulation"] is None
    assert not d["draws"][0]["events"]
    monkeypatch.setattr(
        official, "get", lambda *_: pytest.fail("unexpected sale lookup")
    )
    body = dict(version="A", through=7222)
    for invalid in (
        {"version": "A"},
        dict(body, through=7221),
        dict(body, version="B"),
    ):
        assert client.post("/api/job/simulate", json=invalid).status_code == 400
    for _ in range(2):
        assert client.post("/api/job/simulate", json=body).is_success
        assert jobs.process()
        d = state()
        assert d["jobs"][0]["state"] == "done"
        assert d["prediction"] is None
        result = d["simulation"]
        assert result["through"] == 7222 and result["issue"] is None
        assert len(result["p"]) == len(result["contributions"]) == 35
        assert sum(result["p"]) == pytest.approx(5)
        assert len(set(result["top"])) == 5
        assert d["draws"][0]["balls"] is None
        assert d["draws"][0]["events"] == ["模拟输入"]
    with s.db() as c:
        for table, count in (
            ("simulations", 1),
            ("forecasts", 0),
            ("scores", 0),
            ("events", 2),
            ("versions", 2),
        ):
            assert c.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0] == count
    assert client.post("/api/activate/B", json={}).is_success
    assert state()["simulation"] is None
    assert client.post("/api/activate/A", json={}).is_success
    assert state()["simulation"] == result
    with s.db(True) as c:
        c.execute(
            "INSERT INTO draws VALUES(7223,'2026-11-04','[1,2,3,4,5,2,3]',1,'{}')"
        )
    assert state()["simulation"] is None
    assert client.post("/api/job/simulate", json=body).status_code == 400


def test_simulation_rechecks_input_and_respects_revisions(client, projection):
    body = dict(version="A", through=7222)
    job = client.post("/api/job/simulate", json=body).json()["id"]
    assert client.post("/api/activate/B", json={}).is_success
    assert jobs.process()
    assert client.get("/api/state").json()["jobs"][0]["state"] == "failed"
    assert client.post(f"/api/retry/{job}", json={}).status_code == 400
    assert client.post("/api/activate/A", json={}).is_success
    assert client.post("/api/job/simulate", json=body).is_success
    assert jobs.process()
    assert client.get("/api/state").json()["simulation"]
    with s.db(True) as c:
        c.execute("INSERT INTO revisions VALUES(7221,2,'{}','{}')")
    assert client.get("/api/state").json()["simulation"] is None
    assert client.post("/api/job/simulate", json=body).status_code == 400


def test_live_sale_still_requires_valid_cutoff(client, projection, monkeypatch):
    from tools import predict_next_5plus12 as official

    projection["live"] = dict(
        lotteryGameNum="85",
        lotteryDrawNum="7223",
        lotteryDrawResult="",
        lotterySaleBeginTime="2026-12-23 21:10:00",
        lotterySaleEndtime="2026-12-26 21:00:00",
    )
    projection["dlt"]["lotteryDrawNum"] = "7223"
    assert client.post("/api/job/predict", json={"version": "A"}).is_success
    assert jobs.process()
    assert client.get("/api/state").json()["prediction"] is None
    projection["dlt"]["lotteryDrawNum"] = "7222"
    for expired in (True, False):
        if expired:
            monkeypatch.setattr(
                s, "now", lambda: datetime(2026, 12, 26, 21, tzinfo=official.CST)
            )
        else:
            monkeypatch.setattr(s, "now", official.now)
        assert client.post("/api/job/predict", json={"version": "A"}).is_success
        assert jobs.process()
        d = client.get("/api/state").json()
        assert d["simulation"] is None
        if expired:
            assert d["prediction"] is None
        else:
            assert d["prediction"]["issue"] == 7223
            assert d["prediction"]["through"] == 7222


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
