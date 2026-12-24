"""SQLite snapshots. Raw results are never returned by the public state endpoint."""

import csv
import hashlib
import json
import os
import sqlite3
import time
from contextlib import contextmanager
from datetime import date
from pathlib import Path

from tools.fetch_official_dlt import fetch_page, API
from tools.predict_next_5plus12 import check_balls, continuous, now, get, DIGITAL

ROOT = Path(os.environ.get("DLT_HOME", "outputs/lab"))
CUTOFF = "2026-10-31"
BASE = Path("outputs/2026-10-13_5plus12_v3_bonus/data")
SCHEMA = """
CREATE TABLE IF NOT EXISTS batches(
 id INTEGER PRIMARY KEY, stamp TEXT, source TEXT, digest TEXT, raw BLOB, summary TEXT);
CREATE TABLE IF NOT EXISTS draws(
 issue INTEGER PRIMARY KEY, day TEXT NOT NULL UNIQUE, balls TEXT, batch INTEGER, detail TEXT);
CREATE TABLE IF NOT EXISTS revisions(
 issue INTEGER, batch INTEGER, old TEXT, proposed TEXT, UNIQUE(issue,batch));
CREATE TABLE IF NOT EXISTS events(issue INTEGER, kind TEXT, stamp TEXT, ref TEXT,
 PRIMARY KEY(issue,kind,ref));
CREATE TABLE IF NOT EXISTS jobs(
 id INTEGER PRIMARY KEY, kind TEXT, request TEXT, state TEXT, progress TEXT, stamp TEXT, result TEXT);
CREATE UNIQUE INDEX IF NOT EXISTS busy ON jobs((1)) WHERE state IN ('queued','running','cancel');
CREATE TABLE IF NOT EXISTS versions(
 id TEXT PRIMARY KEY, meta TEXT, artifact TEXT, digest TEXT, metrics TEXT, selected INTEGER);
CREATE TABLE IF NOT EXISTS scores(
 version TEXT, issue INTEGER, stamp TEXT, record TEXT, PRIMARY KEY(version,issue));
CREATE TABLE IF NOT EXISTS forecasts(
 version TEXT, issue INTEGER, stamp TEXT, record TEXT, PRIMARY KEY(version,issue));
CREATE TABLE IF NOT EXISTS simulations(
 version TEXT, through INTEGER, stamp TEXT, record TEXT, PRIMARY KEY(version,through));
"""


def dump(o):
    return json.dumps(
        o, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    )


def digest(s):
    return hashlib.sha256(s.encode() if isinstance(s, str) else s).hexdigest()


def stamp():
    return now().isoformat(timespec="seconds")


@contextmanager
def db(write=False):
    conn = sqlite3.connect(ROOT / "lab.sqlite", timeout=15)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("BEGIN IMMEDIATE" if write else "BEGIN")
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init():
    ROOT.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(ROOT / "lab.sqlite")
    try:
        con.execute("PRAGMA journal_mode=WAL")
        con.executescript(SCHEMA)
    finally:
        con.close()


def rows(con, cutoff=None):
    sql = "SELECT issue,day,balls FROM draws WHERE day<=? ORDER BY issue"
    return [
        dict(issue=i, day=d, balls=json.loads(b))
        for i, d, b in con.execute(sql, (cutoff or "9999",))
    ]


def unpack(it):
    if str(it.get("lotteryGameNum")) != "85":
        raise ValueError("非大乐透数据")
    issue = int(it["lotteryDrawNum"])
    day = date.fromisoformat(str(it["lotteryDrawTime"])[:10])
    if day > now().date() or day.year % 100 != issue // 1000 or issue % 1000 == 0:
        raise ValueError(f"日期与期号不符 {issue}")
    balls = check_balls(list(map(int, it["lotteryDrawResult"].split())))
    return dict(issue=issue, day=str(day), balls=balls)


def check_order(data):
    continuous([r["issue"] for r in data])
    if not data or any(a["day"] >= b["day"] for a, b in zip(data, data[1:])):
        raise ValueError("开奖日期乱序或为空")


def anchor():
    p = BASE / "official_dlt_draws.csv"
    if (
        digest(p.read_bytes())
        != json.loads(Path("configs/research_inputs.json").read_text())[p.as_posix()]
    ):
        raise ValueError("校验快照不一致")
    with p.open(encoding="utf-8-sig") as f:
        return [
            dict(
                issue=int(r["issue"]),
                day=r["draw_date"],
                balls=[
                    int(r[k])
                    for k in (
                        "front_1",
                        "front_2",
                        "front_3",
                        "front_4",
                        "front_5",
                        "back_1",
                        "back_2",
                    )
                ],
            )
            for r in csv.DictReader(f)
        ]


def publish(con, items, total, payload, expected):
    parsed = [unpack(it) for it in items]
    if len({row["issue"] for row in parsed}) != len(items):
        raise ValueError("分页中存在重复期次，请重试")
    previous = {r["issue"]: r for r in rows(con)}
    old = {r["issue"]: r for r in expected}
    if any(i in previous and previous[i] != r for i, r in old.items()):
        raise ValueError("库内记录与冻结快照不一致")
    old.update(previous)
    incoming = {r["issue"]: r for r in parsed}
    combined = previous | incoming
    if len(combined) != total or min(combined, default=0) != 7001:
        raise ValueError("分页数或历史起点不符，请完整同步")
    if not set(old) <= set(combined):
        raise ValueError("缺少历史锚点")
    changes = [r for r in parsed if r["issue"] in old and old[r["issue"]] != r]
    batch = con.execute(
        "INSERT INTO batches(stamp,source,digest,raw) VALUES(?,?,?,?)",
        (stamp(), API, digest(payload), payload),
    ).lastrowid
    fresh = [r for r in parsed if r["issue"] not in previous]
    if changes:
        for r in changes:
            con.execute(
                "INSERT INTO revisions VALUES(?,?,?,?)",
                (r["issue"], batch, dump(old[r["issue"]]), dump(r)),
            )
        fresh = []
    else:
        check_order([combined[i] for i in sorted(combined)])
        for it, r in zip(items, parsed):
            if r["issue"] not in previous:
                con.execute(
                    "INSERT INTO draws VALUES(?,?,?,?,?)",
                    (r["issue"], r["day"], dump(r["balls"]), batch, dump(it)),
                )
    summary = dict(
        added=len(fresh),
        repeated=len(set(previous) & set(incoming))
        - sum(r["issue"] in previous for r in changes),
        pending=[r["issue"] for r in changes],
        reserved=sum(r["day"] > CUTOFF for r in fresh),
        batch=batch,
        digest=digest(payload),
    )
    con.execute("UPDATE batches SET summary=? WHERE id=?", (dump(summary), batch))
    return summary


def download(progress, full=False):
    with db() as con:
        count = con.execute("SELECT count(*) FROM draws").fetchone()[0]
    pages, items = [], []
    for page in range(1, 201):
        progress(f"正在获取官方数据，第 {page} 页")
        obj = fetch_page(page, 100, timeout=15, retries=2)
        v = obj["value"]
        if not obj.get("success") or int(v["pageNo"]) != page:
            raise ValueError("官方接口未确认当前页面")
        if page == 1:
            total, last = int(v["total"]), int(v["pages"])
        if (
            last > 200
            or int(v["total"]) != total
            or int(v["pages"]) != last
            or not v["list"]
        ):
            raise ValueError("抓取期间分页已变化")
        pages.append(obj)
        items.extend(v["list"])
        if page == last or (not full and count and len(items) >= total - count + 30):
            break
        time.sleep(0.35)
    progress("核对日期、号码、期次与旧快照")
    current = get(DIGITAL)
    last = current["value"]["dlt"]
    newest = unpack(max(items, key=lambda it: int(it["lotteryDrawNum"])))
    if (
        int(last["lotteryDrawNum"]) != newest["issue"]
        or check_balls(list(map(int, last["lotteryDrawResult"].split())))
        != newest["balls"]
    ):
        raise ValueError("最新开奖与独立接口不一致，未发布本批次")
    return items, total, dump(dict(history=pages, latest=current)).encode(), anchor()


def record(con, issues, kind, ref):
    con.executemany(
        "INSERT OR IGNORE INTO events VALUES(?,?,?,?)",
        [(i, kind, stamp(), ref) for i in issues],
    )


def ready(con):
    if con.execute("SELECT count(*) FROM revisions").fetchone()[0]:
        raise ValueError("有待复核的历史修订，已锁定建模")
    base = rows(con, CUTOFF)
    # 2026-10-31 was a scheduled Saturday draw. Verify the actual official row.
    if not base or base[-1]["day"] != CUTOFF or base[0]["issue"] != 7001:
        raise ValueError("缺少截至 2026-10-31 的完整官方历史")
    check_order(base)
    return base


def selection(con, extra):
    base = ready(con)
    if (
        type(extra) is not list
        or any(type(i) is not int for i in extra)
        or len(set(extra)) != len(extra)
    ):
        raise ValueError("期次必须为不重复的整数")
    ids = {r[0] for r in con.execute("SELECT issue FROM draws WHERE day>?", (CUTOFF,))}
    if not set(extra) <= ids:
        raise ValueError("只能加入已同步的预留期次")
    if not extra:
        return base, set()
    # Fetch only authorised labels. Gaps retain dates and never carry balls.
    added = set(extra)
    for i, day in con.execute(
        "SELECT issue,day FROM draws WHERE day>? AND issue<=? ORDER BY issue",
        (CUTOFF, max(extra)),
    ):
        r = dict(issue=i, day=day)
        if i in added:
            r["balls"] = json.loads(
                con.execute("SELECT balls FROM draws WHERE issue=?", (i,)).fetchone()[0]
            )
        base.append(r)
    return base, added
