"""V10 stages 0-2. Each retry gets a new ID, reusing verified completed rounds only."""

from pathlib import Path
import argparse, json, os, time, sys, signal, platform, re
import torch
from tools.v10_replay import CFG, replay, decision, sensitivity, forecast, stat
from tools.v9_null import freeze, save, stamp, digest, verify, require_server
from tools.run_v9_factors import checked
from tools.run_v6_profit import table
from tools.v5_baseline import read_csv

ROOT = Path("outputs/v10")


def pins():
    verify(
        Path("configs/v10_replay.json"),
        "bce46318f1de30a860a32aff469aecef84e001b251c21ca7edc989df22f7fc04",
    )
    for p, h in CFG["pins"].items():
        verify(Path(p), h)
    m = freeze()
    for key in ("M1", "S2"):
        checked(key, m)
    for f in [Path("configs/v10_replay.json"), *Path("tests").glob("test_v10*.py")]:
        m["source"][str(f)] = digest(f)
    m["inputs"].update(CFG["pins"])
    m.update(
        torch=str(torch.__version__),
        gpu=os.environ["CUDA_VISIBLE_DEVICES"],
        device=torch.cuda.get_device_name(0),
        cuda=torch.version.cuda,
        platform=platform.platform(),
    )
    return m


def load(p):
    return json.loads(p.read_bytes())


def check_point(row, i, trial):
    if (row["index"], row["trial"]) != (i, trial) or not row["seconds"] > 0:
        raise ValueError("Checkpoint mismatch")
    h = [sum(t[0] for t in a["ensemble"]) for a in row["details"]]
    if h != row["counts"] or stat(h) != (row["T"], row["winner"]):
        raise ValueError("Wrong summary")


def run(name, parent):
    require_server()
    if (
        not all(re.fullmatch("[a-zA-Z0-9-]{1,40}", x) for x in [name, parent or "none"])
        or torch.cuda.device_count() != 1
    ):
        raise ValueError("Environment")
    start = time.monotonic()
    d = ROOT / name
    d.mkdir(parents=True, exist_ok=False)
    m = dict(
        status="started", command=sys.argv, start=stamp(), elapsed=0, completed={}, skipped=[]
    )

    def update():
        m["elapsed"] = time.monotonic() - start
        save(d / "manifest.json", m)

    def timeout(*args):
        raise TimeoutError("V10 resource cap")

    update()
    try:
        oldtime = 0
        for path in ROOT.glob("*/manifest.json"):
            if path.parent == d:
                continue
            prior = load(path)
            if prior["status"] == "started":
                raise RuntimeError("Unfinished run")
            oldtime += prior["elapsed"]
        m["prior_seconds"] = oldtime
        remaining = CFG["gpu_seconds"] - oldtime
        if remaining <= 0:
            timeout()
        signal.signal(signal.SIGALRM, timeout)
        signal.setitimer(signal.ITIMER_REAL, remaining)
        m["freeze"] = pins()
        reuse = None
        if parent:
            reuse = load(ROOT / parent / "manifest.json")
            if reuse["freeze"] != m["freeze"] or reuse["status"] != "failed":
                raise ValueError("Cannot resume")
            m["prior_hash"] = digest(ROOT / parent / "manifest.json")
        update()

        def one(i, trial=False):
            key = ("trial" if trial else "round") + f"{i:03}.json"
            path = d / key
            t = time.monotonic()
            if i and reuse and key in reuse["completed"]:
                src = ROOT / parent / key
                verify(src, reuse["completed"][key])
                r = load(src)
            else:
                r = replay(i, trial, d)
                r["seconds"] = time.monotonic() - t
            check_point(r, i, trial)
            save(path, r)
            m["completed"][key] = digest(path)
            if sum(p.stat().st_size for p in ROOT.rglob("*") if p.is_file()) > 5 * 1024**3:
                timeout()
            update()
            print(stamp(), key, round(r["seconds"], 2), flush=True)
            return r

        obs = one(0)
        trials = [one(i, True)["seconds"] for i in range(1, 4)]
        m["estimate"] = max(trials) * 199 * 1.2
        m["sensitivity"] = sensitivity()
        todo = sum(
            not reuse or f"round{i:03}.json" not in reuse["completed"] for i in range(1, 200)
        )
        if not forecast(trials, todo, remaining - m["elapsed"]):
            raise RuntimeError("Insufficient GPU budget")
        rows = [one(i) for i in range(1, 200)]
        if len({r["features"] for r in rows}) != 199:
            raise ValueError("Duplicate draw history")
        gate = decision(
            [r["T"] for r in rows],
            sum(a > 0 for a in obs["fold_delta"]),
            sum(a > 0 for a in obs["seed_delta"]),
        )
        gate["H0_ge19"] = sum(r["counts"][0] >= 19 for r in rows)
        gate["sensitivity"] = m["sensitivity"]
        table(
            d,
            "rounds",
            [
                dict(
                    i=r["index"],
                    **{f"H{j}": k for j, k in enumerate(r["counts"])},
                    T=r["T"],
                    winner=r["winner"],
                    seconds=r["seconds"],
                )
                for r in rows
            ],
        )
        save(d / "gate.json", gate)
        if pins() != m["freeze"]:
            raise RuntimeError("Input drift")
        m["status"] = "complete"
        m["extension"] = "eligible" if gate["advance"] else "closed"
        if not gate["advance"]:
            m["skipped"] = ["10.3", "10.4"]
        print(gate, flush=True)
    except BaseException as exc:
        m.update(status="failed", error=str(exc))
        raise
    finally:
        signal.alarm(0)
        m["end"] = stamp()
        m["artifacts"] = {
            p.name: digest(p) for p in d.iterdir() if p.name != "manifest.json" and p.is_file()
        }
        update()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name")
    parser.add_argument("--resume")
    opt = parser.parse_args()
    run(opt.name, opt.resume)
