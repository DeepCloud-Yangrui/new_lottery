"""Maintain a private instance without displaying any numbers or secrets."""

import argparse
import json
import os
from pathlib import Path
import sqlite3
import time

from lab import storage as s, jobs, model


def verify_inputs(base):
    pins = json.loads(Path("configs/research_inputs.json").read_text(encoding="utf8"))
    for name, expected in pins.items():
        source = base / name
        if s.digest(source.read_bytes()) != expected:
            raise RuntimeError("快照校验失败 " + name)
        target = Path(name)
        if target.exists():
            if s.digest(target.read_bytes()) != expected:
                raise RuntimeError("拒绝替换已有文件 " + name)
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("xb") as f:
                f.write(source.read_bytes())
    print(f"核对通过 {len(pins)} 个输入")


def backup():
    out = s.ROOT / "backups"
    out.mkdir(exist_ok=True)
    target = out / f"{time.time_ns()}.sqlite"
    with sqlite3.connect(s.ROOT / "lab.sqlite") as src, sqlite3.connect(target) as dst:
        src.backup(dst)
        if dst.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
            raise RuntimeError("备份不完整")
    print(target.name, s.digest(target.read_bytes()))


def status():
    with s.db() as c:
        print(
            "开奖期数 / 最后日期",
            tuple(c.execute("SELECT count(*),max(day) FROM draws").fetchone()),
        )
        print(
            "预留期数",
            c.execute("SELECT count(*) FROM draws WHERE day>?", (s.CUTOFF,)).fetchone()[
                0
            ],
        )
        print(
            "查看/训练/评估记录",
            [
                tuple(row)
                for row in c.execute("SELECT kind,count(*) FROM events GROUP BY kind")
            ],
        )
        print(
            "任务",
            [
                tuple(row)
                for row in c.execute(
                    "SELECT id,kind,state,progress FROM jobs ORDER BY id DESC LIMIT 5"
                )
            ],
        )
        for meta, metrics in c.execute(
            "SELECT meta,metrics FROM versions ORDER BY rowid DESC LIMIT 3"
        ):
            data = json.loads(meta)
            print(
                s.dump(
                    {
                        k: data[k]
                        for k in ("id", "end", "count", "signature", "sha", "job")
                    }
                )
            )
            print(s.dump(json.loads(metrics)["model"]))


def main():
    os.umask(0o077)
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["inputs", "status", "backup", "sync", "B0"])
    p.add_argument("--from-repo", type=Path, default=Path("."))
    args = p.parse_args()
    if args.action == "inputs":
        return verify_inputs(args.from_repo)
    if args.action in ("sync", "B0"):
        from tools.run_v5_audit import require_server

        require_server()
    if args.action == "backup" and not (s.ROOT / "lab.sqlite").is_file():
        raise RuntimeError("没有可备份的数据库")
    s.init()
    if args.action == "status":
        return status()
    if args.action == "backup":
        return backup()
    with s.db(True) as c:
        if args.action == "sync":
            print("同步任务", jobs.enqueue(c, "sync", {}))
        else:
            print(
                "首训任务",
                jobs.enqueue(
                    c, "train", dict(parent=None, extra=[], params=model.DEFAULT)
                ),
            )


if __name__ == "__main__":
    main()
