"""Reconstruct V4 counts independently. Keep identifiers in internal evidence only."""
import csv
import hashlib
import json
import math
from collections import Counter
from datetime import date
from itertools import combinations
from pathlib import Path


CONFIG = Path("configs/v5_audit.json")
B = Path("outputs/v4/v4-b-01/B")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify(path, expected):
    if digest(path) != expected:
        raise ValueError(f"Digest mismatch: {path}")


def protocol():
    # Pin canonical bytes even in a CRLF checkout.
    raw = CONFIG.read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(raw).hexdigest() != "3c03d9c3044fc26ade644be0fba54921ef74e23a8fb890eb6358bec37135bc72":
        raise ValueError("Protocol changed")
    return json.loads(raw)


def inputs(config):
    v4 = Path("configs/v4_audit.json")
    manifest = B / "manifest.json"
    files = {str(v4): config["v4_config_sha256"], str(manifest): config["v4_manifest_sha256"]}
    for path, sha in files.items():
        verify(path, sha)
    src = json.loads(v4.read_bytes())["inputs"]
    info = json.loads(manifest.read_bytes())
    files.update(src[k] for k in ("history", "draws"))
    files.update({str(B / name): sha for name, sha in info["artifacts"].items()})
    for path, sha in files.items():
        verify(path, sha)
    return files


def read_csv(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def align(config):
    src = json.loads(Path("configs/v4_audit.json").read_bytes())["inputs"]
    start, stop, size = config["periods"]
    history = read_csv(src["history"][0])
    official = [r for r in read_csv(src["draws"][0]) if start <= int(r["issue"]) <= stop]
    lookup = {int(r["issue"]): r for r in official}
    if len(history) != size or len(official) != size or len(lookup) != size:
        raise ValueError("Unexpected history length or duplicate official issue")
    rows = []
    for r in history:
        issue = int(r["期数"])
        if issue not in lookup:
            raise ValueError("Missing official issue")
        other = lookup[issue]
        zones = []
        for local, wide, count in (("红球", "front", 5), ("蓝球", "back", 2)):
            zone = tuple(int(r[f"{local}_{j}"]) for j in range(1, count+1))
            if zone != tuple(int(other[f"{wide}_{j}"]) for j in range(1, count+1)):
                raise ValueError("Official mismatch")
            zones.append(zone)
        rows.append((issue, other["draw_date"], *zones))
    if min(lookup) != start or max(lookup) != stop:
        raise ValueError("Issue bounds")
    return rows


def summarize(rows):
    rows = sorted(rows)
    n = len(rows)
    if n < 2:
        raise ValueError("Too few rows")
    single = Counter(dict.fromkeys(combinations(range(1, 36), 1), 0))
    pair = Counter(dict.fromkeys(combinations(range(1, 36), 2), 0))
    overlap = 0
    for index, (issue, day, front, back) in enumerate(rows):
        date.fromisoformat(day)
        if index:
            prev, prior, balls, _ = rows[index-1]
            rollover = issue == (prev//1000+1)*1000+1
            if day <= prior or (issue != prev+1 and not rollover):
                raise ValueError("Duplicate or missing issue/date")
            overlap += len(set(front).intersection(balls))
        for zone, k, limit in ((front, 5, 35), (back, 2, 12)):
            if len(zone) != k or tuple(sorted(set(zone))) != zone or min(zone) < 1 or max(zone) > limit:
                raise ValueError("Invalid balls")
        single.update(combinations(front, 1))
        pair.update(combinations(front, 2))
    if sum(single.values()) != 5*n or sum(pair.values()) != 10*n or any(
        sum(c for key, c in pair.items() if i in key) != 4*count for (i,), count in single.items()
    ):
        raise ValueError("Broken count identity")

    targets = {}
    for tag, counts, num, den in (("S", single, 1, 7), ("P", pair, 2, 119)):
        deviations = {key: abs(den*c-num*n) for key, c in counts.items()}
        maximum = max(deviations.values())
        ties = sorted(key for key, dev in deviations.items() if dev == maximum)
        ids = ties[0]
        delta = counts[ids]/n - num/den
        targets[tag] = dict(ids=list(ids), ties=len(ties), count=counts[ids], n=n,
                            sign=1 if delta > 0 else -1, delta=delta)
    observed = [abs(targets[k]["delta"]) for k in ("S", "P")] + [abs(overlap/(n-1)-5/7)]
    return dict(rows=rows, single=single, pair=pair, observed=observed, targets=targets)


def check_null(rows, observed, rounds):
    if [int(r["replicate"]) for r in rows] != list(range(1, rounds+1)):
        raise ValueError("Missing or duplicate replicate")
    tails = []
    for key, threshold in zip(("frequency", "pair", "overlap"), observed, strict=True):
        values = [float(row[key]) for row in rows]
        if not all(map(math.isfinite, values)):
            raise ValueError("Nonfinite null")
        tails.append(sum(abs(x) >= threshold for x in values))
    return tails


def lock_baseline(config: dict) -> dict:
    inputs(config)
    result = summarize(align(config))
    report = json.loads((B / "diagnostics.json").read_bytes())
    observed = result["observed"]
    if any(abs(a-b) > 1e-12 for a, b in zip(observed, report["observed"], strict=True)):
        raise ValueError("Observed mismatch")
    tails = check_null(read_csv(B / "null_stats.csv"), observed, config["rounds"])
    if tails != report["b"] or tails != config["tail_counts"]:
        raise ValueError("Tail mismatch")
    return dict(result, tails=tails)
