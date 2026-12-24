"""Ephemeral end-to-end test process. No external I/O or production database."""

import datetime as dt
import json
import random
import sys
import tempfile
import threading
import time
from pathlib import Path

import uvicorn

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from lab import jobs, storage as st
from lab.api import app


def mock_download(progress, full):
    rng = random.Random(2)
    d = dt.date(2007, 5, 30)
    items = []
    while d <= dt.date(2026, 11, 21):
        if d.weekday() in (0, 2, 5):
            i = (
                items[-1]["lotteryDrawNum"] + 1
                if items and items[-1]["lotteryDrawNum"] // 1000 == d.year % 100
                else d.year % 100 * 1000 + 1
            )
            a = sorted(rng.sample(range(1, 36), 5)) + sorted(
                rng.sample(range(1, 13), 2)
            )
            items.append(
                dict(
                    lotteryGameNum=85,
                    lotteryDrawNum=i,
                    lotteryDrawTime=str(d),
                    lotteryDrawResult=" ".join(map(str, a)),
                )
            )
        d += dt.timedelta(days=1)
    return items, len(items), b"fixture", []


def work():
    while True:
        (st.ROOT / "heartbeat").touch()
        if not jobs.process():
            time.sleep(0.2)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        st.ROOT = Path(tmp)
        st.API = "合成数据，仅供测试"
        st.download = mock_download
        jobs.ev.payouts = lambda *_: lambda i, k: 5.0
        jobs.code_version = lambda: "synthetic"
        jobs.predict = lambda *_: (_ for _ in ()).throw(
            ValueError("无覆盖当前时刻且与最新开奖一致的双源公告日程")
        )
        st.init()
        (st.ROOT / "access.key").write_text("synthetic-fixture-only-" * 2)
        threading.Thread(target=work, daemon=True).start()
        uvicorn.run(app, host="127.0.0.1", port=int(sys.argv[1]), log_level="error")
