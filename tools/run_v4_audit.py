"""Offline V4 runner. One immutable output per attempt."""

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import re
import signal
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path("outputs/v4")
CONFIG = Path("configs/v4_audit.json")
FROZEN_PROTOCOL = "5c549344d395641478098f5f0937767424b744ce0abed41570423534484bad62"


def validate_protocol(config):
    if hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest() != FROZEN_PROTOCOL:
        raise ValueError("unapproved V4 protocol change")


def validate_outputs(out, m):
    smoke = m["smoke"]
    package = m["package"]
    required = {
        "A": {"ledger.csv", "diff.csv", "summary.json", "unresolved.json"},
        "B": {"null_stats.csv", "diagnostics.json", "reference.json"},
        "C": {"historical.json", "replays.csv"} | (set() if smoke else {"replay_summary.json"}),
        "D": {"read_only_inputs.json", "forecast_summary.json"},
    }[package]
    counts = {
        "A": dict.fromkeys("UFLRN", 6 if smoke else 800),
        "B": {"rounds": 10 if smoke else 9999},
        "C": {"rounds": 1 if smoke else 99, "units": 20 if smoke else 1980},
    }
    if package in counts and m["counts"] != counts[package]:
        raise ValueError("partial V4 run")
    if set(m["artifacts"]) != required:
        raise ValueError("missing V4 evidence")
    for name in required:
        check_input(out / name, m["artifacts"][name])


def checked_run(run_id, package, smoke):
    out = run_path(run_id, package)
    m = json.loads((out / "manifest.json").read_bytes())
    if (
        m["status"] != ("smoke_passed" if smoke else "complete")
        or m["package"] != package
        or m["run_id"] != run_id
        or m["smoke"] != smoke
    ):
        raise ValueError("invalid prerequisite")
    validate_outputs(out, m)
    return m


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, data):
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, default=str, allow_nan=False),
        encoding="utf-8",
    )


def check_input(path, expected):
    actual = sha(path)
    if expected and actual != expected:
        raise ValueError(f"SHA mismatch: {path}")
    return actual


def run_path(run_id, package):
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,79}", run_id) or package not in list("ABCD"):
        raise ValueError("unsafe output")
    path = ROOT / run_id / package
    if not path.resolve().is_relative_to(ROOT.resolve()):
        raise ValueError("outside output root")
    return path


def init_run(out, package, *, smoke):
    out.mkdir(parents=True, exist_ok=False)
    write(out / "manifest.json", dict(package=package, smoke=smoke, status="blocked"))
    return out


def check_budget(limit, elapsed, size):
    if elapsed >= limit or size >= 5 * 1024**3:
        raise TimeoutError("V4 resource ceiling")


def now():
    return datetime.now(timezone.utc).isoformat()


def sources():
    files = [Path(p) for p in ["feature_engineering.py", "prize_rules.py", "forecast_dashboard.py"]]
    return {str(p): sha(p) for p in sorted(files + list(Path("tools").glob("*.py")))}


def run(package, run_id, smoke=False, previous=None, baseline=None):
    if (
        __import__("hashlib").sha256(platform.node().split(".")[0].lower().encode()).hexdigest() != "a79f6b674bd50bbc5f513961a10ad4a0166c4f48a425633c4853ad59589616c8"
        or platform.system() != "Linux"
        or platform.python_version_tuple()[:2] != ("3", "11")
    ):
        raise RuntimeError("V4 runs require the designated research server and Python 3.11")
    config = json.loads(CONFIG.read_bytes())
    validate_protocol(config)
    start = time.monotonic()
    out = init_run(run_path(run_id, package), package, smoke=smoke)
    manifest = dict(
        package=package,
        run_id=run_id,
        smoke=smoke,
        previous=previous,
        baseline=baseline,
        start=now(),
        config=sha(CONFIG),
        seed=config["seed"],
        platform=platform.platform(),
        python=platform.python_version(),
        inputs={},
        status="blocked",
        exclusions=[],
        counts={},
    )
    limit = config["limits_seconds"][package]

    def guard():
        size = sum(p.stat().st_size for p in ROOT.rglob("*") if p.is_file())
        manifest["peak_storage_bytes"] = max(size, manifest.get("peak_storage_bytes", 0))
        check_budget(limit, time.monotonic() - start, size)

    def deadline(signum, frame):
        raise TimeoutError("V4 wall-clock limit")

    original = signal.signal(signal.SIGALRM, deadline)
    try:
        manifest["commit"] = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip()
        manifest["source"] = sources()
        manifest["versions"] = {
            name: importlib.metadata.version(name)
            for name in ("numpy", "pandas", "scipy", "scikit-learn", "pytest", "torch")
        }
        for var in (
            "OMP_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "MKL_NUM_THREADS",
            "NUMEXPR_NUM_THREADS",
            "F1_CPU_THREADS",
        ):
            os.environ[var] = str(config["threads"])
        inputs = {}
        for name in config["requires"][package]:
            path, expected = config["inputs"][name]
            inputs[name] = Path(path)
            manifest["inputs"][name] = check_input(inputs[name], expected)
        if not smoke:
            if not previous:
                raise ValueError("provide --smoke-id")
            prior = checked_run(previous, package, True)
            if prior["status"] != "smoke_passed" or any(
                prior[k] != manifest[k]
                for k in ("package", "config", "source", "inputs", "versions", "python", "baseline")
            ):
                raise ValueError("smoke mismatch")
            limit -= prior["elapsed"]
            if package == "C" and prior["elapsed"] * 99 > limit:
                raise TimeoutError("projected runtime exceeds cap")
        if package == "C":
            if not baseline:
                raise ValueError("C requires --baseline-id of completed B")
            b = checked_run(baseline, "B", False)
            if (
                b["status"] != "complete"
                or b["config"] != manifest["config"]
                or b["source"] != manifest["source"]
            ):
                raise ValueError("B prerequisite")
        write(out / "manifest.json", manifest)
        guard()
        signal.setitimer(signal.ITIMER_REAL, max(0.001, limit - (time.monotonic() - start)))
        if package == "A":
            from tools.v4_reconcile import execute
        elif package == "B":
            from tools.v4_null import execute
        elif package == "C":
            from tools.v4_replay import execute
        else:
            from tools.forecast_summary import execute
        execute(config, inputs, out, manifest, guard)
        guard()
        if sha(CONFIG) != manifest["config"] or sources() != manifest["source"]:
            raise ValueError("configuration or code changed during run")
        for name, path in inputs.items():
            check_input(path, manifest["inputs"][name])
        manifest["artifacts"] = {
            p.name: sha(p) for p in out.iterdir() if p.is_file() and p.name != "manifest.json"
        }
        validate_outputs(out, manifest)
        guard()
        manifest["status"] = "smoke_passed" if smoke else "complete"
    except BaseException as error:
        if isinstance(error, TimeoutError):
            manifest["status"] = "budget_exceeded"
        elif not isinstance(error, (FileNotFoundError, ValueError)):
            manifest["status"] = "failed"
        manifest["reason"] = repr(error)
        raise
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, original)
        manifest.update(
            end=now(),
            elapsed=time.monotonic() - start,
            artifacts={
                p.name: sha(p) for p in out.iterdir() if p.is_file() and p.name != "manifest.json"
            },
        )
        write(out / "manifest.json", manifest)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", required=True, choices=list("ABCD"))
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--smoke-id", dest="previous")
    parser.add_argument("--baseline-id", dest="baseline")
    print(run(**vars(parser.parse_args())))
