"""V10: share the unstarted suffix among idle cards, A1 retains the prefix."""

import os, sys, subprocess, json, time, signal, shutil, hashlib
from pathlib import Path
from datetime import datetime, timezone

root = Path("outputs/v10")
a = root / "A1"
d = root / "A2"


def read(p):
    return json.loads(p.read_bytes())


def key(i):
    return f"round{i:03}.json"


def checkold():
    m = read(a / "manifest.json")
    if m["status"] != "started":
        raise RuntimeError("A1 stopped")
    return m


def frontier(m):
    keys = {int(k[5:8]) for k in m["completed"] if k.startswith("round")}
    if keys != set(range(len(keys))):
        raise RuntimeError("A1 gap")
    return max(keys)


def idle():
    def query(args):
        return subprocess.check_output(
            ["nvidia-smi", args, "--format=csv,noheader,nounits"], text=True
        ).splitlines()

    busy = {line.strip() for line in query("--query-compute-apps=gpu_uuid")}
    for line in query("--query-gpu=index,uuid,memory.free"):
        g, uid, free = map(str.strip, line.split(","))
        if g in ("5", "6", "7") and uid not in busy and int(free) > 23000:
            yield g


def age(m):
    return (datetime.now(timezone.utc) - datetime.fromisoformat(m["start"])).total_seconds()


def validate_pid(pid):
    p = Path("/proc") / str(pid)
    if (
        p.stat().st_uid != os.getuid()
        or (p / "cwd").resolve() != Path.cwd()
        or (p / "cmdline").read_bytes().split(b"\0")[:-1]
        != [b"python", b"-u", b"-m", b"tools.run_v10_audit", b"A1"]
        or int((p / "stat").read_text().split()[3]) != int(Path("../job.pid").read_text())
    ):
        raise RuntimeError("A1 PID mismatch")


def worker(g):
    from tools.run_v10_audit import pins, check_point, save, replay, require_server, digest

    require_server()
    if g != os.environ["CUDA_VISIBLE_DEVICES"] or g not in set(idle()):
        raise RuntimeError("device busy")
    m = checkold()
    f = pins()
    if dict(f, gpu="4") != m["freeze"]:
        raise ValueError("Model inputs differ")
    for i in range(199, 0, -1):
        if i <= frontier(checkold()) + 3:
            break
        try:
            (d / f"claim{i:03}").mkdir()
        except FileExistsError:
            continue
        start = time.monotonic()
        print(g, "start", i, flush=True)
        r = replay(i)
        r.update(seconds=time.monotonic() - start, gpu=g)
        check_point(r, i, False)
        save(d / key(i), r)
        save(d / f"sha{i:03}.json", dict(hash=digest(d / key(i)), gpu=g))
        print(g, "done", i, r["seconds"], flush=True)
    if f != pins():
        raise RuntimeError("Source drift")


def main():
    from tools.run_v10_audit import (
        pins,
        check_point,
        save,
        require_server,
        digest,
        verify,
        stamp,
        decision,
        sensitivity,
        table,
    )

    require_server()
    pid = int(sys.argv[1])
    validate_pid(pid)
    old = checkold()
    if pins() != old["freeze"]:
        raise ValueError("A1 differs")
    cards = list(idle())
    if not cards:
        raise RuntimeError("No free GPUs")
    d.mkdir()
    start = time.monotonic()
    m = dict(
        status="started",
        start=stamp(),
        freeze=old["freeze"],
        cards=["4"] + cards,
        launcher=digest(__file__),
        prior="A1",
        completed={},
    )

    def update():
        save(d / "manifest.json", m)

    update()
    jobs = []
    try:
        for g in cards:
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=g)
            jobs.append(subprocess.Popen([sys.executable, "-u", __file__, "worker", g], env=env))
        while True:
            old = checkold()
            if any(p.poll() not in (None, 0) for p in jobs):
                raise RuntimeError("Worker failed")
            n = frontier(old)
            done = list(d.glob("sha*.json"))
            if len(done) + n >= 199 and all(p.poll() == 0 for p in jobs):
                break
            if age(old) + len(cards) * (time.monotonic() - start) > 57500:
                raise TimeoutError("Device hours")
            if sum(p.stat().st_size for p in root.rglob("*") if p.is_file()) > 5 * 1024**3:
                raise RuntimeError("Storage")
            time.sleep(4)
        if n + len(done) != 199:
            raise ValueError("Overlap")
        obs = read(a / key(0))
        rows = []
        for i in range(1, 200):
            path = (a if i <= n else d) / key(i)
            verify(
                path, old["completed"][key(i)] if i <= n else read(d / f"sha{i:03}.json")["hash"]
            )
            row = read(path)
            check_point(row, i, False)
            rows.append(row)
        if len({r["features"] for r in rows}) != 199 or pins() != m["freeze"]:
            raise ValueError("Duplicate or changed input")
        # Only after 199 validated rows, end the original loop before it repeats the suffix.
        validate_pid(pid)
        if frontier(checkold()) != n:
            raise RuntimeError("A1 advanced")
        os.kill(pid, signal.SIGINT)
        for _ in range(120):
            if read(a / "manifest.json")["status"] != "started":
                break
            time.sleep(1)
        for k in [
            *old["completed"],
            "accounts.csv",
            "environment.csv",
            "daily.csv",
            "limits.csv",
            "stress.csv",
        ]:
            if k in old["completed"]:
                verify(a / k, old["completed"][k])
            shutil.copyfile(a / k, d / k)
        m["completed"] = {
            p.name: digest(p) for p in [*d.glob("round???.json"), *d.glob("trial???.json")]
        }
        if len(m["completed"]) != 203:
            raise ValueError("partial")
        gate = decision(
            [r["T"] for r in rows],
            sum(v > 0 for v in obs["fold_delta"]),
            sum(v > 0 for v in obs["seed_delta"]),
        )
        gate.update(H0_ge19=sum(r["counts"][0] >= 19 for r in rows), sensitivity=sensitivity())
        table(
            d,
            "rounds",
            [
                dict(
                    i=r["index"],
                    gpu=r.get("gpu", "4"),
                    **{f"H{j}": k for j, k in enumerate(r["counts"])},
                    T=r["T"],
                    winner=r["winner"],
                    seconds=r["seconds"],
                )
                for r in rows
            ],
        )
        save(d / "gate.json", gate)
        m.update(
            status="complete",
            prefix=n,
            handoff="A1 stopped after full combined coverage",
            extension="eligible" if gate["advance"] else "closed",
            skipped=[] if gate["advance"] else ["10.3", "10.4"],
        )
        print(gate, flush=True)
    except BaseException as exc:
        for p in jobs:
            if p.poll() is None:
                p.terminate()
        m.update(status="failed", error=str(exc))
        raise
    finally:
        m.update(
            end=stamp(),
            elapsed=time.monotonic() - start,
            artifacts={
                p.name: digest(p) for p in d.iterdir() if p.is_file() and p.name != "manifest.json"
            },
        )
        update()


if __name__ == "__main__":
    if sys.argv[1] == "worker":
        worker(sys.argv[2])
    else:
        main()
