"""Serve a compiled SPA on one loopback origin. The worker is a separate process."""

import json
import secrets
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.gzip import GZipMiddleware

from lab import storage as s, jobs, model as m


@asynccontextmanager
async def lifespan(app):
    s.init()
    key = s.ROOT / "access.key"
    if not key.exists():
        with key.open("x") as f:
            f.write(secrets.token_urlsafe(32))
        key.chmod(0o600)
    app.state.token = key.read_text().strip()
    if len(app.state.token) < 32:
        raise RuntimeError("无效访问密钥")
    yield


app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
app.add_middleware(GZipMiddleware, minimum_size=1024, compresslevel=4)


@app.middleware("http")
async def protect(request: Request, call_next):
    if request.url.hostname not in ("127.0.0.1", "localhost"):
        return JSONResponse({}, 403)
    if request.url.path.startswith("/api/"):
        if not secrets.compare_digest(
            request.headers.get("authorization", "").encode(),
            ("Bearer " + app.state.token).encode(),
        ):
            return JSONResponse({"detail": "请先连接研究台"}, 401)
        if request.method != "GET":
            origin = request.headers.get("origin")
            if origin and origin != "http://" + request.headers["host"]:
                return JSONResponse({}, 403)
            if request.headers.get("content-type") != "application/json":
                return JSONResponse({}, 415)
    response = await call_next(request)
    response.headers["Cache-Control"] = "no-store"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["Content-Security-Policy"] = (
        "default-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; object-src 'none'; base-uri 'none'"
    )
    return response


@app.exception_handler(ValueError)
async def invalid(request, exc):
    return JSONResponse({"detail": str(exc)}, 400)


def health_summary():
    heartbeat = s.ROOT / "heartbeat"
    return {
        "worker": heartbeat.exists() and time.time() - heartbeat.stat().st_mtime < 180,
        "cutoff": s.CUTOFF,
        "synthetic": s.API.startswith("合成"),
    }


@app.get("/api/health")
def health():
    """Check authentication and worker availability without loading draw history."""
    return health_summary()


@app.get("/api/state")
def state():
    with s.db() as c:
        events = {}
        for i, kind in c.execute("SELECT DISTINCT issue,kind FROM events"):
            events.setdefault(i, []).append(kind)
        draws = [
            dict(
                issue=i,
                day=d,
                balls=json.loads(b) if d <= s.CUTOFF else None,
                batch=batch,
                events=events.get(i, []),
            )
            for i, d, b, batch in c.execute(
                "SELECT issue,day,CASE WHEN day<=? THEN balls END,batch FROM draws ORDER BY issue DESC",
                (s.CUTOFF,),
            )
        ]
        versions = [
            dict(
                **json.loads(meta),
                metrics=json.loads(metrics),
                active=bool(active),
                scored=cnt
            )
            for meta, metrics, active, cnt in c.execute(
                """SELECT meta,metrics,selected,(SELECT COUNT(*) FROM scores WHERE version=v.id)
                           FROM versions v ORDER BY rowid DESC"""
            )
        ]
        tasks = [
            dict(
                id=i,
                kind=k,
                state=status,
                progress=msg,
                stamp=when,
                result=json.loads(raw or "{}"),
            )
            for i, k, status, msg, when, raw in c.execute(
                "SELECT id,kind,state,progress,stamp,result FROM jobs ORDER BY id DESC LIMIT 8"
            )
        ]
        batch = c.execute(
            "SELECT stamp,summary FROM batches ORDER BY id DESC LIMIT 1"
        ).fetchone()
        success = c.execute(
            "SELECT stamp FROM batches WHERE json_array_length(summary,'$.pending')=0 ORDER BY id DESC LIMIT 1"
        ).fetchone()
        rev = [i for (i,) in c.execute("SELECT DISTINCT issue FROM revisions")]
        pred = c.execute(
            """SELECT f.version,f.stamp,f.record FROM forecasts f JOIN versions v
                         ON f.version=v.id WHERE v.selected=1 AND f.issue>(SELECT MAX(issue) FROM draws)
                         ORDER BY f.issue DESC LIMIT 1"""
        ).fetchone()
        sim = c.execute(
            """SELECT f.version,f.stamp,f.record FROM simulations f JOIN versions v
               ON f.version=v.id WHERE v.selected=1 AND f.through=(SELECT MAX(issue) FROM draws)
               AND NOT EXISTS (SELECT 1 FROM revisions)"""
        ).fetchone()
        return dict(
            draws=draws,
            simulation=(
                dict(version=sim[0], stamp=sim[1], **json.loads(sim[2])) if sim else None
            ),
            versions=versions,
            jobs=tasks,
            **health_summary(),
            defaults=m.DEFAULT,
            ids=m.IDS,
            names=m.LABELS,
            pairs=m.PAIRS,
            pending=rev,
            sync=json.loads(batch[1]) if batch else {},
            success=success[0] if success else None,
            prediction=(
                None
                if not pred
                else dict(version=pred[0], stamp=pred[1], **json.loads(pred[2]))
            ),
        )


@app.post("/api/draw/{issue}")
def reveal(issue: int):
    with s.db(True) as c:
        r = c.execute(
            """SELECT day,balls,b.stamp,b.digest,b.source FROM draws d
                         JOIN batches b ON b.id=d.batch WHERE issue=?""",
            (issue,),
        ).fetchone()
        if r is None:
            raise HTTPException(404)
        if r["day"] > s.CUTOFF:
            s.record(c, [issue], "查看", "history")
        return dict(
            issue=issue,
            day=r["day"],
            balls=json.loads(r["balls"]),
            stamp=r["stamp"],
            source=r["source"],
            digest=r["digest"],
            revisions=[
                i
                for (i,) in c.execute(
                    "SELECT batch FROM revisions WHERE issue=?", (issue,)
                )
            ],
        )


@app.post("/api/job/{kind}")
def submit(kind: str, body: dict):
    with s.db(True) as c:
        return {"id": jobs.enqueue(c, kind, body)}


@app.post("/api/cancel/{job}")
def stop(job: int):
    with s.db(True) as c:
        jobs.cancel(c, job)
    return {}


@app.post("/api/retry/{job}")
def retry(job: int):
    with s.db(True) as c:
        row = c.execute(
            "SELECT kind,request FROM jobs WHERE id=? AND state IN ('failed','cancelled')",
            (job,),
        ).fetchone()
        if row and row[0] == "simulate":
            raise ValueError("请在研究概览重新确认模拟输入")
        if not row or row[0] == "score":
            raise ValueError("评估需要重新确认")
        return {
            "id": jobs.enqueue(
                c,
                row[0],
                {
                    k: v
                    for k, v in json.loads(row[1]).items()
                    if k not in ("last", "signature")
                },
            )
        }


@app.post("/api/activate/{name}")
def activate(name: str):
    with s.db(True) as c:
        jobs.version(c, name)
        c.execute("UPDATE versions SET selected=(id=?)", (name,))
    return {}


@app.get("/api/compare")
def compare(left: str, right: str):
    with s.db() as c:
        return jobs.compare(c, [left, right])


@app.get("/api/manifest/{name}")
def manifest(name: str):
    with s.db() as c:
        meta, model = jobs.version(c, name)
        return dict(
            meta=meta,
            targets=model["targets"],
            names=model["names"],
            coefficients=model["coef"],
            iterations=model["steps"],
        )


app.mount(
    "/", StaticFiles(directory="web/dist", html=True, check_dir=False), name="static"
)
