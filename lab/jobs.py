"""Durable single-worker jobs. Worker and API share only SQLite transactions."""

import json
import os
import platform
import numpy as np
import subprocess
import time
import traceback
import importlib.metadata as package

from lab import storage as s, model as m, evaluation as ev


class Cancelled(Exception):
    pass


def version(con, name):
    if not isinstance(name, str):
        raise ValueError("无效版本")
    row = con.execute("SELECT * FROM versions WHERE id=?", (name,)).fetchone()
    if not row or s.digest(row["artifact"]) != row["digest"]:
        raise ValueError("模型不存在或未通过校验")
    return json.loads(row["meta"]), json.loads(row["artifact"])


def check_simulation(con, body):
    current = con.execute(
        "SELECT id,(SELECT MAX(issue) FROM draws) FROM versions WHERE selected=1"
    ).fetchone()
    if (
        type(body["through"]) is not int
        or not current
        or tuple(current) != (body["version"], body["through"])
    ):
        raise ValueError("当前模型或最新开奖已变化，请刷新后重新确认模拟输入")
    s.ready(con)


def enqueue(con, kind, body):
    if kind == "sync" and body in ({}, {"full": True}):
        pass
    elif kind == "train" and set(body) == {"parent", "extra", "params"}:
        if body["parent"] is None:
            if (
                body["extra"]
                or body["params"] != m.DEFAULT
                or con.execute("SELECT id FROM versions").fetchone()
            ):
                raise ValueError("B0 已锁定，不能替换")
        else:
            version(con, body["parent"])
        m.config(body["params"])
        rows, _ = s.selection(con, body["extra"])
        body = dict(body, signature=s.digest(s.dump(rows)))
    elif kind == "simulate" and set(body) == {"version", "through"}:
        check_simulation(con, body)
        version(con, body["version"])
    elif kind in ("score", "predict") and set(body) == {"version"}:
        meta, _ = version(con, body["version"])
        s.ready(con)
        last = con.execute("SELECT MAX(issue) FROM draws").fetchone()[0]
        if kind == "score" and last <= meta["end"]:
            raise ValueError("没有晚于训练截止期的预留数据")
        body = dict(body, last=last)
    else:
        raise ValueError("无效的任务类型或参数")
    request = s.dump(body)
    active = con.execute(
        "SELECT id,kind,request FROM jobs WHERE state IN ('running','queued','cancel')"
    ).fetchone()
    if active:
        if (kind, request) == (active["kind"], active["request"]):
            return active["id"]
        raise ValueError("另有任务执行中，请稍后再试")
    return con.execute(
        "INSERT INTO jobs(kind,request,state,progress,stamp) VALUES(?,?,'queued','等待工作进程',?)",
        (kind, request, s.stamp()),
    ).lastrowid


def cancel(con, job):
    res = con.execute(
        """UPDATE jobs SET state=CASE WHEN state='queued' THEN 'cancelled' ELSE 'cancel' END,
                       progress='已请求取消' WHERE id=? AND state IN ('queued','running')""",
        (job,),
    )
    if not res.rowcount:
        raise ValueError("任务状态已变化")


def compare(con, models):
    scores = []
    for v in models:
        version(con, v)
        scores.append(
            {
                i: json.loads(r)
                for i, r in con.execute(
                    "SELECT issue,record FROM scores WHERE version=? ORDER BY issue",
                    (v,),
                )
            }
        )
    common = sorted(set(scores[0]).intersection(*scores[1:]))
    return [ev.summarize([d[i] for i in common]) for d in scores]


def code_version():
    if os.getenv("DLT_COMMIT"):
        return os.environ["DLT_COMMIT"]
    return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()


def build(body, progress, job):
    with s.db() as c:
        rows, extra = s.selection(c, body["extra"])
        if s.digest(s.dump(rows)) != body["signature"]:
            raise ValueError("数据清单已变化，请重建训练请求")
        money = ev.payouts(c, int(rows[-1]["issue"]))
    model, metrics, evidence = ev.train(rows, body["params"], money, progress)
    parent = body["parent"]
    name = f"R{job}" if parent else "B0"
    artifact = s.dump(model)
    meta = dict(
        id=name,
        parent=parent,
        stamp=s.stamp(),
        end=rows[-1]["issue"],
        day=rows[-1]["day"],
        extra=sorted(extra),
        signature=body["signature"],
        params=model["params"],
        commit=code_version(),
        count=model["count"],
        missing=model["missing_rows"],
        sha=s.digest(artifact),
        dependencies={
            k: package.version(k) for k in ("scikit-learn", "numpy", "scipy", "pandas")
        },
        python=platform.python_version(),
        seed=m.SEED,
    )
    report = s.dump(
        dict(data=rows, model=model, meta=meta, validation=evidence, summary=metrics)
    )
    folder = s.ROOT / "runs"
    folder.mkdir(exist_ok=True)
    with (folder / f"{job}.json").open("x", encoding="utf8") as f:
        f.write(report)
    meta.update(job=job, report_digest=s.digest(report))

    def save(c):
        c.execute(
            "INSERT INTO versions VALUES(?,?,?,?,?,?)",
            (
                name,
                s.dump(meta),
                artifact,
                meta["sha"],
                s.dump(metrics),
                int(not parent),
            ),
        )
        s.record(c, extra, "训练", name)
        return dict(version=name, passed=metrics["passed"])

    return save


def replay(body, progress):
    v = body["version"]
    pending = []
    with s.db() as c:
        meta, model = version(c, v)
        seen = {
            i for (i,) in c.execute("SELECT issue FROM scores WHERE version=?", (v,))
        }
        history = s.rows(c, meta["day"])
        # Resolve the prize ledger after forecasts are fixed.
        targets = list(
            c.execute(
                "SELECT issue,day FROM draws WHERE issue>? AND issue<=? ORDER BY issue",
                (meta["end"], body["last"]),
            )
        )
        for i, day in targets:
            if i not in seen:
                progress(f"逐期回放 {i}")
                forecast = m.prediction(model, history, i)
                # Store the prediction in memory before requesting this issue's label.
                pending.append(dict(issue=i, stamp=s.stamp(), forecast=forecast))
            balls = json.loads(
                c.execute("SELECT balls FROM draws WHERE issue=?", (i,)).fetchone()[0]
            )
            r = dict(issue=i, day=day, balls=balls)
            if i not in seen:
                rec = ev.outcome(r, np.asarray(forecast["p"]), m.encode([r])[0])
                pending[-1]["rec"] = rec
            history.append(r)
        money = ev.payouts(c, body["last"])
        for a in pending:
            ev.cash_record(a["rec"], money)

    def save(c):
        c.executemany(
            "INSERT INTO scores VALUES(?,?,?,?)",
            [(v, a["issue"], a["stamp"], s.dump(a["rec"])) for a in pending],
        )
        s.record(c, [a["issue"] for a in pending], "评估", v)
        if pending:
            s.record(
                c,
                [r["issue"] for r in history[:-1] if r["day"] > s.CUTOFF],
                "回放输入",
                v,
            )
        return dict(scored=len(pending), version=v)

    return save


def simulate(body, progress):
    progress("根据已同步开奖计算前区概率")
    v, through = body["version"], body["through"]
    with s.db() as c:
        check_simulation(c, body)
        _, model = version(c, v)
        history = s.rows(c)
    s.check_order(history)
    rec = m.simulation(model, history)

    def save(c):
        check_simulation(c, body)
        c.execute(
            "INSERT OR IGNORE INTO simulations VALUES(?,?,?,?)",
            (v, through, s.stamp(), s.dump(rec)),
        )
        s.record(c, [r["issue"] for r in history if r["day"] > s.CUTOFF], "模拟输入", v)
        return dict(version=v, through=through)

    return save


def predict(body, progress):
    from tools.predict_next_5plus12 import DIGITAL, status, sale

    progress("核对官方在售期号与时间")
    v, last = body["version"], body["last"]
    with s.db() as c:
        _, model = version(c, v)
        history = s.rows(c)
    target, proof = status(DIGITAL, last, None)
    rec = m.prediction(model, history, target)
    rec["proof"] = proof

    def save(c):
        sale(proof["row"], last, s.now(), target)
        c.execute(
            "INSERT OR IGNORE INTO forecasts VALUES(?,?,?,?)",
            (v, target, s.stamp(), s.dump(rec)),
        )
        s.record(c, [r["issue"] for r in history if r["day"] > s.CUTOFF], "预测输入", v)
        return dict(issue=target, version=v)

    return save


def process():
    with s.db(True) as c:
        row = c.execute(
            "SELECT * FROM jobs WHERE state='queued' ORDER BY id LIMIT 1"
        ).fetchone()
        if row is None:
            return False
        job, body, kind = row["id"], json.loads(row["request"]), row["kind"]
        c.execute(
            "UPDATE jobs SET state='running',progress='准备数据' WHERE id=?", (job,)
        )

    def check(c):
        if (
            c.execute("SELECT state FROM jobs WHERE id=?", (job,)).fetchone()[0]
            != "running"
        ):
            raise Cancelled()

    def progress(msg):
        with s.db(True) as c:
            check(c)
            c.execute("UPDATE jobs SET progress=? WHERE id=?", (msg, job))

    try:
        if kind == "sync":
            pages = s.download(progress, body.get("full", False))

            def finish(c):
                return s.publish(c, *pages)

        elif kind == "train":
            finish = build(body, progress, job)
        elif kind == "score":
            finish = replay(body, progress)
        elif kind == "simulate":
            finish = simulate(body, progress)
        else:
            finish = predict(body, progress)
        with s.db(True) as c:
            check(c)
            result = finish(c)
            c.execute(
                "UPDATE jobs SET state='done',progress=?,result=? WHERE id=?",
                (
                    "修订待复核" if result.get("pending") else "已完成",
                    s.dump(result),
                    job,
                ),
            )
    except Exception as exc:
        cancelled = isinstance(exc, Cancelled)
        if not cancelled:
            traceback.print_exc()
        msg = (
            str(exc)[:150]
            if isinstance(exc, ValueError)
            else {
                "sync": "未能取得完整官方记录，旧数据已保留",
                "train": "训练未完成，原模型已保留，请检查参数或服务日志",
                "predict": "在售状态核对失败，未发布预测",
                "simulate": "模拟计算失败，请检查模型和开奖历史",
                "score": "评估未完成，请检查服务日志",
            }[kind]
        )
        with s.db(True) as c:
            c.execute(
                "UPDATE jobs SET state=?,progress=? WHERE id=?",
                (
                    "cancelled" if cancelled else "failed",
                    "已取消" if cancelled else msg,
                    job,
                ),
            )
    return True


def main():
    import fcntl
    from tools.run_v5_audit import require_server

    require_server()
    os.umask(0o077)
    s.init()
    lock = (s.ROOT / "worker.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    with s.db(True) as c:
        c.execute(
            "UPDATE jobs SET state='failed',progress='工作进程中断，请重试' WHERE state IN ('running','cancel')"
        )
    while True:
        (s.ROOT / "heartbeat").touch()
        if not process():
            time.sleep(1)


if __name__ == "__main__":
    main()
