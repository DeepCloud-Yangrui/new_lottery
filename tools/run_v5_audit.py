"""V5 offline audit. Formal runs consume one verified, synthetic smoke run."""
import argparse
import csv
import json
import os
import platform
import re
import signal
import sys
import time
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

from tools.v5_baseline import (CONFIG, digest, inputs, lock_baseline, protocol,
                               read_csv, summarize, verify)


ROOT = Path("outputs/v5")
ARTIFACTS = {"baseline.json", "targets.json", "design.json", "power.csv",
             "preregistration_draft.md", "pairs.csv", "periods.csv", "adjusted.csv"}


def require_server():
    if (__import__("hashlib").sha256(platform.node().split(".")[0].lower().encode()).hexdigest() != "a79f6b674bd50bbc5f513961a10ad4a0166c4f48a425633c4853ad59589616c8"
            or platform.system() != "Linux" or sys.version_info[:2] != (3, 11)):
        raise RuntimeError("Designated research server with Python 3.11 required")


def run_path(name):
    if not name or not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,60}", name):
        raise ValueError("Invalid run ID")
    path = ROOT/name
    if path.is_symlink():
        raise ValueError("Symlink run directory")
    return path


def stamp():
    return datetime.now(timezone.utc).isoformat()


def write(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False)+"\n", encoding="utf-8")


def table(path, rows):
    with path.open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    if len(read_csv(path)) != len(rows):
        raise ValueError("Truncated table")


def budget(elapsed, size):
    if not 0 <= elapsed <= 3600 or not 0 <= size <= 512*1024**2:
        raise RuntimeError("V5 budget exceeded")


def check_counts(counts, smoke):
    expected = dict(draws=8 if smoke else 2860, pairs=595, periods=8, adjusted=603)
    if counts != expected:
        raise ValueError("Invalid V5 counts")


def fingerprint():
    files = [CONFIG, Path("requirements-research.lock.txt"), Path("feature_engineering.py"),
             Path("tools/v4_null.py"), Path("tools/run_v4_audit.py"), Path(__file__).relative_to(Path.cwd())]
    files += list(Path("tools").glob("v5_*.py")) + list(Path("tests").glob("test_v5_*.py"))
    files += [Path("tools/five_plus12_math.py"), Path("tools/__init__.py")]
    return dict(source={p.as_posix(): digest(p) for p in files}, python=platform.python_version(),
                host=platform.node(), platform=platform.platform(),
                versions={k:version(k) for k in ("numpy","scipy","pandas","pytest")})


def prior(smoke_id, current):
    path = run_path(smoke_id)
    prev = json.loads((path/"manifest.json").read_bytes())
    if (prev["run_id"] != smoke_id or prev["smoke"] is not True or prev["status"] != "complete"
            or prev["fingerprint"] != current["fingerprint"] or prev["inputs"] != current["inputs"]
            or set(prev["artifacts"]) != ARTIFACTS):
        raise ValueError("Missing or incompatible smoke evidence")
    check_counts(prev["counts"], True)
    for name, sha in prev["artifacts"].items():
        verify(path/name, sha)
    baseline = json.loads((path/"baseline.json").read_bytes())
    check_counts(dict(draws=baseline["draws"], **{
        name: len(read_csv(path/f"{name}.csv")) for name in ("pairs","periods","adjusted")
    }), True)
    fixture = synthetic()
    if (baseline["observed"] != fixture["observed"] or baseline["tails"] is not None
            or prev["targets_sha256"] != prev["artifacts"]["targets.json"]
            or prev["registered"] is not False or prev["strict_samples"] != 0
            or json.loads((path/"targets.json").read_bytes()) != fixture["targets"]):
        raise ValueError("Wrong smoke targets")
    budget(prev["elapsed"], prev["size"])
    return prev


def synthetic():
    rows = [(7001+i, f"2007-06-{i+1:02d}", tuple(range(start, start+5)), (1,2))
            for i, start in enumerate((1,6,11,16,21,26,31,1))]
    return summarize(rows)


def draft(n, sha, targets):
    return f"""# V5 preregistration draft only

registered=false
strict_samples=0
targets_sha256={sha}
primary_common_n={n}
S={"upper" if targets["S"]["sign"] == 1 else "lower"}
P={"upper" if targets["P"]["sign"] == 1 else "lower"}

No collection authorized. If N is missing or above 450, archive.
Separate approval required before freezing the first issue, protocol, code
and fixed S/P identities and directions with independent pre-sale time evidence.
Take exactly N consecutive official draws starting with the approved first issue.
Recover missing draws in place. Pause on conflicts. No replacement, peeking or extension.
An incomplete sample is insufficient for a conclusion.
At completion only, report both signed deviations and exact directional binomial
tests (S 1/7, P 2/119, each one-sided alpha .025, 97.5% one-sided exact limits).
Only same-direction p <= .025 counts for that endpoint. P measures raw co-occurrence.
"""


def execute(out, m, cfg, guard):
    from tools.v5_pairs import pair_table
    from tools.v5_periods import adjust_family, periods
    from tools.v5_power import design

    base = synthetic() if m["smoke"] else lock_baseline(cfg)
    target_path = out/"targets.json"
    write(target_path, base["targets"])
    sha = m["targets_sha256"] = digest(target_path)
    write(out/"baseline.json", dict(observed=base["observed"], tails=base.get("tails"),
                                   draws=len(base["rows"]), singles=sum(base["single"].values()),
                                   pairs=sum(base["pair"].values())))
    guard()
    power = design(json.loads(target_path.read_bytes()), frozen=base["targets"])
    table(out/"power.csv", power.pop("rows"))
    write(out/"design.json", power)
    (out/"preregistration_draft.md").write_text(
        draft(power["primary_n"], sha, base["targets"]), encoding="utf-8")
    guard()
    verify(target_path, sha)
    pairs = pair_table(base)
    table(out/"pairs.csv", pairs)
    guard()
    verify(target_path, sha)
    blocks = periods(base)
    adjusted = adjust_family(pairs, blocks)
    table(out/"periods.csv", blocks)
    table(out/"adjusted.csv", adjusted)
    m["counts"] = dict(draws=len(base["rows"]), pairs=len(pairs), periods=len(blocks),
                       adjusted=len(adjusted))
    check_counts(m["counts"], m["smoke"])
    verify(target_path, sha)
    m["artifacts"] = {name:digest(out/name) for name in sorted(ARTIFACTS)}
    m["triggers"] = dict(pairs=sum(r["triggered"] for r in adjusted[:595]),
                         periods=sum(r["triggered"] for r in adjusted[595:]))
    m["decision"] = ("synthetic" if m["smoke"] else "archive" if not power["within_cap"]
                     else "review_sources" if any(m["triggers"].values()) else "review_only")


def deadline(signum, frame):
    raise TimeoutError("V5 wall-clock budget exceeded")


def previous_time(out):
    total = 0.
    for path in ROOT.glob("*/manifest.json"):
        if path.parent == out:
            continue
        prev = json.loads(path.read_bytes())
        if prev.get("status") not in ("complete", "failed") or "elapsed" not in prev:
            raise RuntimeError("Unfinished attempt, reconcile budget before retry")
        budget(prev["elapsed"], 0)
        total += prev["elapsed"]
    return total


def run(run_id: str, *, smoke: bool, smoke_id: str | None) -> dict:
    require_server()
    start = time.monotonic()
    out = run_path(run_id)
    out.mkdir(parents=True, exist_ok=False)
    m = dict(run_id=run_id, smoke=smoke, previous=smoke_id, status="running", start=stamp(),
             command=sys.argv, exclusions=[], registered=False, strict_samples=0, threads=1,
             thread_limit=4, gpu=False)
    write(out/"manifest.json", m)
    original = None

    def guard():
        m["elapsed"] = time.monotonic()-start
        m["size"] = sum(p.stat().st_size for p in out.iterdir()) + 65536
        m["cumulative_bytes_bound"] = sum(p.stat().st_size for p in ROOT.rglob("*") if p.is_file()) + 65536
        budget(m["previous_seconds"]+m["elapsed"], m["cumulative_bytes_bound"])

    try:
        m["previous_seconds"] = previous_time(out)
        guard()
        if hasattr(signal, "SIGALRM"):
            original = signal.signal(signal.SIGALRM, deadline)
            signal.setitimer(signal.ITIMER_REAL, max(.001, 3600-m["previous_seconds"]-m["elapsed"]))
        cfg = protocol()
        m.update(fingerprint=fingerprint(), inputs=inputs(cfg))
        if smoke and smoke_id is not None:
            raise ValueError("Ambiguous smoke mode")
        if not smoke:
            prior(smoke_id, m)
            m["previous_sha256"] = digest(run_path(smoke_id)/"manifest.json")
        guard()
        from threadpoolctl import threadpool_limits
        from tools import v5_periods  # Load numerical libraries before limiting pools.
        with threadpool_limits(limits=1):
            execute(out, m, cfg, guard)
        if inputs(cfg) != m["inputs"] or fingerprint() != m["fingerprint"]:
            raise ValueError("Inputs or code changed")
        guard()
        m["status"] = "complete"
    except BaseException as exc:
        m["status"] = "failed"
        m["error"] = str(exc)
        raise
    finally:
        if original is not None:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, original)
        m.update(end=stamp(), elapsed=time.monotonic()-start)
        write(out/"manifest.json", m)
    return m


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--smoke", action="store_true")
    modes.add_argument("--smoke-id")
    args = parser.parse_args()
    for name in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
        os.environ[name] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    result = run(args.run_id, smoke=args.smoke, smoke_id=args.smoke_id)
    print(result["status"], result["counts"], result["elapsed"])
