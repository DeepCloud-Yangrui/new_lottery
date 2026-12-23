"""Server-only, auditable V7 risk computation. No simulation of floating prizes."""

import argparse
import json
import os
import platform
import re
import signal
import sys
import time
from fractions import Fraction as F
from importlib.metadata import version
from pathlib import Path

from tools.run_v5_audit import require_server, stamp
from tools.run_v6_profit import table, save
from tools.v5_baseline import digest, verify, read_csv
from tools.v7_states import CFG, protocol, inputs, load_states
from tools.v7_budget_dp import account_distribution, enumerate_short
from tools.v7_expectation import scenarios, expected_cash
from tools.v7_charts import publish

ROOT = Path("outputs/v7")
STOP_FIELDS = ("t", "reach", "first_stop", "stopped", "cannot_next", "touch", "over")
ARTIFACTS = {
    "state_check.csv",
    "risk.csv",
    "stop_distribution.csv",
    "cash_flow.csv",
    "accounts.svg",
    "reach.svg",
    "report.html",
    "exact.json",
    "checks.json",
}


def path_for(name):
    if not name or not re.fullmatch("[a-z0-9][a-z0-9-]{0,60}", name) or (ROOT / name).is_symlink():
        raise ValueError("Invalid V7 run ID")
    return ROOT / name


def provenance():
    files = [
        CFG,
        Path("config.py"),
        Path("prize_rules.py"),
        Path("requirements-research.lock.txt"),
        Path("feature_engineering.py"),
    ]
    files += list(Path("tools").glob("*.py")) + list(Path("tests").glob("test_v7*.py"))
    return {p.as_posix(): digest(p) for p in files}


def budget(t, size):
    if not 0 <= t <= 3600 or not 0 <= size <= 512 * 1024**2:
        raise RuntimeError("V7 budget exceeded")


def display(row):
    return {k: float(v) if isinstance(v, F) else v for k, v in row.items()}


def fixture():
    pay = (500, 500, 11500, 67500, 1420000, 18000000)
    return [pay] * 4


def synthetic_states():
    return [
        dict(step=i + 1, k=k, synthetic_cents=v)
        for i, p in enumerate(fixture())
        for k, v in enumerate(p)
    ]


def skip(t):
    return dict(
        scenario="skip",
        t=t,
        basis="none",
        account="skip",
        break_even_float=None,
        **expected_cash([0] * t, [0] * t),
    )


def check_trial_tables(out):
    rows = [enumerate_short(fixture()[:t]) for t in range(1, 5)]
    points = [1, 3, 4]
    cash = scenarios("fixture", rows, {"fixed": fixture()}, points) + [skip(t) for t in points]
    for key, expected in (("state_check", synthetic_states()), ("cash_flow", cash)):
        serialized = [
            {k: "" if v is None else str(v) for k, v in display(r).items()} for r in expected
        ]
        if read_csv(out / (key + ".csv")) != serialized:
            raise ValueError("Incorrect synthetic " + key)


def validate(out, m):
    if set(m["artifacts"]) != ARTIFACTS:
        raise ValueError("V7 artifacts incomplete")
    for name, h in m["artifacts"].items():
        verify(out / name, h)
    smoke = m["smoke"]
    lengths = {"fixture": 4} if smoke else dict(history=103, A=30, B=30, C=30, D=30)
    n = sum(lengths.values())
    counts = dict(
        state_check=24 if smoke else 618, risk=n, stop_distribution=n, cash_flow=9 if smoke else 70
    )
    if counts != m["counts"] or any(
        len(read_csv(out / f"{k}.csv")) != v for k, v in counts.items()
    ):
        raise ValueError("Partial output")
    raw = json.loads((out / "exact.json").read_bytes())
    risk = read_csv(out / "risk.csv")
    stops = read_csv(out / "stop_distribution.csv")
    if set(raw) != set(lengths):
        raise ValueError("Missing scenarios")
    if smoke:
        check_trial_tables(out)
    risk_fields = set(enumerate_short(fixture()[:1]))
    offset = 0
    for key, size in lengths.items():
        if len(raw[key]) != size:
            raise ValueError("Truncated curve")
        prior = F(0)
        stopped = F(0)
        for t, record in enumerate(raw[key], 1):
            if set(record) != risk_fields:
                raise ValueError("Incomplete probability fields")
            row = {k: F(v) for k, v in record.items()}
            if (
                row["t"] != t
                or row["profit"] + row["tie"] + row["loss"] != 1
                or row["reach"] + row["stopped"] != 1
                or row["over"]
                or row["stopped"] != prior
                or row["first_stop"] != prior - stopped
                or not prior <= row["cannot_next"] <= row["loss"]
            ):
                raise ValueError("Invalid probability/stop history")
            for data, required in ((risk[offset], risk_fields), (stops[offset], STOP_FIELDS)):
                if (
                    set(data) != set(required) | {"scenario"}
                    or data["scenario"] != key
                    or any(float(data[k]) != float(row[k]) for k in required)
                ):
                    raise ValueError("Export mismatch")
            if smoke and row != enumerate_short(fixture()[:t]):
                raise ValueError("Smoke result not synthetic")
            offset += 1
            stopped, prior = prior, row["cannot_next"]


def verify_smoke(name, current):
    out = path_for(name)
    m = json.loads((out / "manifest.json").read_bytes())
    if (
        m["run_id"] != name
        or m["smoke"] is not True
        or m["status"] != "complete"
        or any(m[k] != current[k] for k in ("inputs", "source", "environment"))
    ):
        raise ValueError("Incompatible trial")
    validate(out, m)


def execute(out, m, cfg, guard):
    smoke = m["smoke"]
    if smoke:
        schedules = {"fixture": fixture()}
        checks = synthetic_states()
    else:
        state = load_states(cfg)
        checks = state["checks"]
        schedules = {"history": state["fixed"]}
        for label in cfg["scenarios"][1:]:
            schedules[label] = [state["representatives"][label]] * cfg["checkpoints"][-1]
    table(out, "state_check", checks)
    guard()
    series = {}
    cash = []
    compared = []
    curve = []
    stops = []
    for label, schedule in schedules.items():
        rows = account_distribution(schedule, cfg["limit_cents"])["risk"]
        series[label] = rows
        for t in (1, 3, 4):
            if rows[t - 1] != enumerate_short(schedule[:t]):
                raise ArithmeticError("Exhaustive check failed")
            compared.append([label, t])
        points = [1, 3, 4] if smoke else cfg["checkpoints"].copy()
        amounts = {"fixed": schedule}
        if label == "history":
            points.append(len(schedule))
            amounts["published_reference"] = state["reference"]
        cash.extend(scenarios(label, rows, amounts, points))
        for r in rows:
            d = display(r)
            curve.append(dict(scenario=label, **d))
            stops.append(dict(scenario=label, **{k: d[k] for k in STOP_FIELDS}))
        guard()
    for t in [1, 3, 4] if smoke else cfg["checkpoints"] + [cfg["horizon"]]:
        cash.append(skip(t))
    event = None
    if not smoke:
        t = next(i for i, r in enumerate(checks[::6], 1) if r["issue"] == cfg["event_issue"])
        event = dict(issue=cfg["event_issue"], t=t, reach=series["history"][t - 1]["reach"])
        # Compress a second time using only the 30-opportunity horizon.
        first = account_distribution(schedules["history"][:30])["risk"]
        if first != series["history"][:30]:
            raise ArithmeticError("Prefix depends on future")
    save(out / "exact.json", series)
    save(
        out / "checks.json",
        dict(
            exhaustive=compared,
            prefix=not smoke,
            money_units=dict(state_check="cents", cash_flow="yuan"),
            event=event,
            status="synthetic" if smoke else "conditional_only",
            no_candidate=True,
        ),
    )
    table(out, "risk", curve)
    table(out, "stop_distribution", stops)
    table(out, "cash_flow", list(map(display, cash)))
    publish(out, series, smoke)
    m["artifacts"] = {p.name: digest(p) for p in out.iterdir() if p.name != "manifest.json"}
    m["counts"] = {p.stem: len(read_csv(p)) for p in out.glob("*.csv")}
    validate(out, m)


def timeout(*args):
    raise TimeoutError("V7 time limit")


def run(run_id, *, smoke, smoke_id):
    require_server()
    start = time.monotonic()
    out = path_for(run_id)
    out.mkdir(parents=True, exist_ok=False)
    m = dict(
        run_id=run_id,
        smoke=smoke,
        previous=smoke_id,
        status="running",
        start=stamp(),
        command=sys.argv,
        cpu_threads=1,
        gpu=False,
        exclusions=[],
        incomplete=["A", "B", "C", "D"],
    )
    save(out / "manifest.json", m)
    original = None

    def guard():
        m["elapsed"] = time.monotonic() - start
        m["bytes_bound"] = sum(p.stat().st_size for p in ROOT.rglob("*") if p.is_file()) + 131072
        budget(m["elapsed"] + m["previous_seconds"], m["bytes_bound"])

    try:
        m["previous_seconds"] = 0.0
        for p in ROOT.glob("*/manifest.json"):
            if p.parent == out:
                continue
            prior = json.loads(p.read_bytes())
            if prior["status"] not in ("failed", "complete"):
                raise RuntimeError("Unfinished prior run")
            budget(prior["elapsed"], 0)
            m["previous_seconds"] += prior["elapsed"]
        guard()
        if hasattr(signal, "SIGALRM"):
            original = signal.signal(signal.SIGALRM, timeout)
            signal.setitimer(
                signal.ITIMER_REAL, max(0.001, 3600 - m["elapsed"] - m["previous_seconds"])
            )
        cfg = protocol()
        m.update(
            inputs=inputs(cfg),
            source=provenance(),
            environment=dict(
                host=platform.node(),
                python=platform.python_version(),
                os=platform.platform(),
                versions={
                    k: version(k) for k in ("numpy", "scipy", "pandas", "pytest", "threadpoolctl")
                },
            ),
        )
        if smoke and smoke_id is not None:
            raise ValueError("Ambiguous mode")
        if not smoke:
            verify_smoke(smoke_id, m)
            m["previous_sha256"] = digest(path_for(smoke_id) / "manifest.json")
        from threadpoolctl import threadpool_limits

        with threadpool_limits(limits=1):
            execute(out, m, cfg, guard)
        if inputs(cfg) != m["inputs"] or provenance() != m["source"]:
            raise ValueError("Changed source")
        guard()
        m.update(status="complete", incomplete=[])
    except BaseException as exc:
        m.update(status="failed", error=str(exc))
        raise
    finally:
        if original is not None:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, original)
        m.update(elapsed=time.monotonic() - start, end=stamp())
        save(out / "manifest.json", m)
    return m


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--smoke-id")
    args = parser.parse_args()
    for key in (
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OMP_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[key] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    r = run(args.run_id, smoke=args.smoke, smoke_id=args.smoke_id)
    print(r["status"], r["counts"], r["elapsed"])
