"""Frozen national V6 audit. No live queries or predictions in this process."""

import argparse
import csv
import hashlib
import json
import os
import platform
import re
import signal
import sys
import time
from decimal import Decimal
from importlib.metadata import version
from pathlib import Path

from tools.run_v5_audit import require_server, stamp
from tools.v5_baseline import read_csv, digest, verify
from tools.v6_eligibility import fixture, review, load_sources
from tools.v6_margin import audit, history, synthetic, settlement_grid, pa

ROOT = Path("outputs/v6")
CFG = Path("configs/v6_profit.json")
TERMS = Path("configs/v6_sources.csv")
ARCHIVE = Path("outputs/v6_sources_20261219")
TABLES = ("margin", "states", "sensitivity", "eligibility", "excluded")
REQUIRED = {f"{name}.csv" for name in TABLES} | {
    "reconciliation.json",
    "decision.json",
    "A.json",
    "B.json",
}
PACKAGES = {
    "A": {"margin.csv", "states.csv", "sensitivity.csv", "reconciliation.json"},
    "B": {"A.json", "eligibility.csv", "excluded.csv"},
}
GATES = ["no_candidate", "exclude", "uncertain", "risk_unknown", "risk_review"]


def budget(t, size):
    if not 0 <= t <= 3600 or not 0 <= size <= 512 * 1024**2:
        raise RuntimeError("V6 budget exceeded")


def protocol():
    raw = CFG.read_bytes().replace(b"\r\n", b"\n")
    if (
        hashlib.sha256(raw).hexdigest()
        != "d5929aeff575bb3e14a938c01c059ae72ea92fb7c2cf40e0fc6035a0131ca05f"
    ):
        raise ValueError("Changed V6 protocol")
    return json.loads(raw)


def historical_files():
    src = json.loads(Path("configs/v4_audit.json").read_bytes())["inputs"]
    return {k: src[k] for k in ("draws", "levels", "activity")}


def inputs(cfg):
    files = dict(cfg["inputs"])
    files[str(TERMS)] = (
        "57b5e3127bfe38ade98d22372fd3288391199704faebb32de0ce30d7d5e06924"
    )
    logs = {
        "access": "30af4f3d841a551c3b53933e44c185123ca3b5df83bafe178803962cce4989da",
        "tax_access": "9cd9d6e5d646a20caed9d0da8a05dbbb7bdb59ea19ae2fc1e11f9195650a5722",
        "search": "1384ca6a1c404e5a043c74647020ec8a36fa3efa3b1feb1946fd8f1549df5075",
    }
    for name, sha in logs.items():
        p = ARCHIVE / f"{name}.json"
        verify(p, sha)
        files[str(p)] = sha
        entries = json.loads(p.read_bytes())
        if name == "search":
            if [x["query"] for x in entries] != cfg["queries"]:
                raise ValueError("Unregistered query")
        else:
            for row in entries:
                if "sha256" in row:
                    files[str(ARCHIVE / (row["id"] + ".html"))] = row["sha256"]
    for p, sha in files.items():
        verify(p, sha)
    for p, sha in historical_files().values():
        verify(p, sha)
        files[p] = sha
    return files


def provenance():
    src = [
        CFG,
        Path("requirements-research.lock.txt"),
        Path("prize_rules.py"),
        Path("feature_engineering.py"),
        Path("config.py"),
    ]
    src += list(Path("tools").glob("*.py")) + list(Path("tests").glob("test_v6*.py"))
    return {str(p): digest(p) for p in src}


def path_for(name):
    if (
        not name
        or not re.fullmatch("[a-z0-9][a-z0-9-]{0,60}", name)
        or (ROOT / name).is_symlink()
    ):
        raise ValueError("Invalid run id")
    return ROOT / name


def save(path, obj):
    raw = json.dumps(obj, ensure_ascii=False, indent=2, default=str, allow_nan=False)
    temp = path.with_suffix(".tmp")
    temp.write_text(raw + "\n", encoding="utf8")
    temp.replace(path)


def table(out, name, rows, columns=None):
    with (out / (name + ".csv")).open("x", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def screen(terms, cfg):
    return review(terms, cfg)


def gate(eligible, lower, upper, distribution):
    if not eligible:
        return "no_candidate"
    if lower is not None and upper is not None and lower > upper:
        raise ValueError("Invalid interval")
    if upper is not None and upper <= 0:
        return "exclude"
    if lower is None or lower <= 0:
        return "uncertain"
    return "risk_review" if distribution else "risk_unknown"


def simulated_path(rewards, unsettled=0):
    """Synthetic smoke only. No actual candidate distributions are inferred."""
    cash = peak = drawdown = count = 0
    for reward in rewards:
        if -cash + unsettled + 132 > 500:
            return count, cash, drawdown, True
        count += 1
        cash += reward - 132
        peak = max(peak, cash)
        drawdown = max(drawdown, peak - cash)
    return count, cash, drawdown, False


def synthetic_checks(out, cfg):
    import numpy as np

    cases = [
        (False, None, None, False),
        (True, -1, 0, False),
        (True, -1, 1, True),
        (True, 1, 2, False),
        (True, 1, 2, True),
    ]
    decisions = [gate(*args) for args in cases]
    if decisions != GATES:
        raise ArithmeticError("Synthetic gates")
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([cfg["seed"], 0])))
    paths = []
    for i, rewards in enumerate(
        rng.integers(0, 2, size=(cfg["smoke_paths"], 30)) * 300
    ):
        count, cash, dd, stop = simulated_path(rewards.tolist())
        paths.append(dict(synthetic=i, plays=count, cash=cash, drawdown=dd, stop=stop))
    table(out, "smoke_paths", paths)
    return decisions


def checkpoint(out, name, files):
    save(out / f"{name}.json", {p: digest(out / p) for p in files})


def check_package(out, name):
    package = json.loads((out / f"{name}.json").read_bytes())
    if set(package) != PACKAGES[name]:
        raise ValueError("Invalid package inventory")
    for p, h in package.items():
        verify(out / p, h)


def validate(out, m):
    smoke = m["smoke"]
    expected = REQUIRED | ({"smoke_paths.csv"} if smoke else set())
    if set(m["artifacts"]) != expected:
        raise ValueError("Missing artifacts")
    for p, h in m["artifacts"].items():
        verify(out / p, h)
    for package in ("A", "B"):
        check_package(out, package)
    n = 1 if smoke else 103
    count = 2 if smoke else len(read_csv(TERMS))
    totals = dict(
        margin=n,
        states=n * 6,
        sensitivity=n,
        eligibility=count,
        excluded=count - int(smoke),
    )
    if smoke:
        snap, levels = synthetic()
        expected_rows = settlement_grid(26050, snap, levels, pa.TAX_2024_MERGED)
        expected_states = [{k: str(v) for k, v in row.items()} for row in expected_rows]
        if read_csv(out / "states.csv") != expected_states:
            raise ValueError("Altered smoke payouts")
        totals["smoke_paths"] = 100
    if m["counts"] != totals or any(
        len(read_csv(out / f"{k}.csv")) != v for k, v in totals.items()
    ):
        raise ValueError("Partial run")
    decision = json.loads((out / "decision.json").read_bytes())
    if decision != m["decision"] or decision["candidates"] != int(smoke):
        raise ValueError("Invalid gate")
    eligible = read_csv(out / "eligibility.csv")
    if [r for r in eligible if r["eligible"] == "False"] != read_csv(
        out / "excluded.csv"
    ) or sum(r["eligible"] == "True" for r in eligible) != int(smoke):
        raise ValueError("Eligibility mismatch")
    if smoke:
        if (
            read_csv(out / "margin.csv")[0]["cell"] != "C"
            or decision["status"] != "synthetic"
            or decision.get("cases") != GATES
        ):
            raise ValueError("Invalid fixture")
    elif decision["status"] != "no_candidate":
        raise ValueError("Unverified promotion")


def verify_smoke(name, current):
    out = path_for(name)
    prev = json.loads((out / "manifest.json").read_bytes())
    if (
        prev["run_id"] != name
        or prev["status"] != "complete"
        or prev["smoke"] is not True
        or any(prev[k] != current[k] for k in ("inputs", "source", "environment"))
    ):
        raise ValueError("Incompatible smoke")
    validate(out, prev)


def execute(out, m, cfg, guard):
    smoke = m["smoke"]
    if smoke:
        snap, levels = synthetic()
        groups = [("C", settlement_grid(26050, snap, levels, pa.TAX_2024_MERGED))]
    else:
        groups = history({k: v[0] for k, v in historical_files().items()}, cfg)
    margins, states, gains, cells = audit(groups, cfg, smoke)
    for name, rows in zip(TABLES[:3], (margins, states, gains), strict=True):
        table(out, name, rows)
    save(out / "reconciliation.json", cells)
    checkpoint(
        out, "A", ["margin.csv", "states.csv", "sensitivity.csv", "reconciliation.json"]
    )
    guard()
    check_package(out, "A")
    terms = (
        [fixture(), dict(fixture(), id="expired", end="2026-12-05")]
        if smoke
        else load_sources(TERMS, ARCHIVE, cfg)
    )
    reviewed = screen(terms, cfg)
    eligible = [r for r in reviewed if r["eligible"]]
    table(out, "eligibility", reviewed)
    table(
        out, "excluded", [r for r in reviewed if not r["eligible"]], list(reviewed[0])
    )
    checkpoint(out, "B", ["A.json", "eligibility.csv", "excluded.csv"])
    guard()
    check_package(out, "B")
    if smoke:
        decision = dict(
            status="synthetic",
            candidates=len(eligible),
            cases=synthetic_checks(out, cfg),
        )
    elif not eligible:
        decision = dict(
            status=gate(False, None, None, False),
            candidates=0,
            C="skipped_no_qualified_evidence",
            D="skipped_no_positive_lower_bound",
            opportunities=0,
            calendar_net=0,
            per_group=None,
            roi=None,
            no_participation_net=0,
            cash_spent=0,
        )
    else:
        raise ValueError(
            "New verified terms require evidence-specific C valuation before sign-off"
        )
    m["decision"] = decision
    save(out / "decision.json", decision)
    m["artifacts"] = {
        p.name: digest(p) for p in out.iterdir() if p.name != "manifest.json"
    }
    m["counts"] = {p.stem: len(read_csv(p)) for p in out.glob("*.csv")}
    validate(out, m)


def timeout(*args):
    raise TimeoutError("V6 wall clock limit")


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
    )
    save(out / "manifest.json", m)
    original = None

    def guard():
        m["elapsed"] = time.monotonic() - start
        m["bytes_bound"] = (
            sum(p.stat().st_size for p in ROOT.rglob("*") if p.is_file()) + 131072
        )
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
                signal.ITIMER_REAL,
                max(0.001, 3600 - m["elapsed"] - m["previous_seconds"]),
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
                    k: version(k)
                    for k in ("numpy", "scipy", "pandas", "pytest", "threadpoolctl")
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
        if m["inputs"] != inputs(cfg) or m["source"] != provenance():
            raise ValueError("Inputs changed")
        guard()
        m["status"] = "complete"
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
    result = run(args.run_id, smoke=args.smoke, smoke_id=args.smoke_id)
    print(result["status"], result["counts"], result["elapsed"], result["decision"])
