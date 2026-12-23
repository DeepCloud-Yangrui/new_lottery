"""Independent check of the frozen server artifacts, run from the isolated repository."""

import json
import hashlib
import csv
import platform
import sys
from pathlib import Path
from fractions import Fraction as F
from itertools import combinations
from collections import Counter
from decimal import Decimal as D
from urllib.parse import urlsplit

assert (
    __debug__ and __import__("hashlib").sha256(platform.node().lower().split(".")[0].encode()).hexdigest() == "a79f6b674bd50bbc5f513961a10ad4a0166c4f48a425633c4853ad59589616c8"
)
sys.path.insert(0, str(Path.cwd()))
import prize_rules as pr


def rows(p):
    with p.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


root = Path("outputs/v6")
out = root / sys.argv[1]
m = json.loads((out / "manifest.json").read_bytes())
prev = root / m["previous"]
assert (
    m["status"] == "complete"
    and not m["smoke"]
    and sha(prev / "manifest.json") == m["previous_sha256"]
)
for folder in (prev, out):
    record = json.loads((folder / "manifest.json").read_bytes())
    for file, expected in (record["inputs"] | record["source"]).items():
        assert sha(Path(file)) == expected
    for file, expected in record["artifacts"].items():
        assert sha(folder / file) == expected
    assert record["status"] == "complete" and record["source"] == m["source"]
    assert record["inputs"] == m["inputs"] and record["environment"] == m["environment"]
assert m["previous_seconds"] + m["elapsed"] < 3600
data = Path("outputs/2026-10-13_5plus12_v3_bonus/data")
wide = data / "official_dlt_draws.csv"
snap = pr.OfficialSnapshot(wide, data / "official_dlt_prize_levels.csv")
draw = {int(r["issue"]): r for r in rows(wide)}
active = {l for l in pr.LEVEL_CONDITIONS["era3"] if l not in ("一等奖", "二等奖")}
# Count full front and back sample spaces without using the runner's weights.
weights = Counter(sum(x < 5 for x in f) for f in combinations(range(35), 5))
back = Counter(sum(x < 2 for x in f) for f in combinations(range(12), 2))
assert back == {2: 1, 1: 20, 0: 45} and sum(weights.values()) == 324632
margins = rows(out / "margin.csv")
assert [int(r["issue"]) for r in margins] == list(range(26014, 26117))
states = {(int(r["issue"]), int(r["k"])): r for r in rows(out / "states.csv")}
assert len(states) == 618
gains = rows(out / "sensitivity.csv")
assert len(gains) == 103
totals = {k: [] for k in "ABCD"}
compared = []
unknown = []


def after(cash):
    return cash * F(4, 5) if cash > 10000 else cash


for r, g in zip(margins, gains):
    i = int(r["issue"])
    high = D(draw[i - 1]["pool_after"]) >= 800000000
    bonus = 26050 <= i <= 26066
    cell = "ABCD"[int(high) + 2 * int(bonus)]
    assert cell == r["cell"] == g["cell"]
    t = pr.get_prize_table(
        i,
        mode="official",
        snapshot=snap,
        exact=True,
        active_bonus_levels=active if bonus else set(),
    )
    missing = any(
        int(D(draw[i]["cnt_" + name] or "0")) == 0 for name in ("一等奖", "二等奖")
    )
    amounts = [F(0)] * 6
    fixed = F(0)
    for k in range(6):
        s = states[i, k]
        assert weights[k] == int(s["weight"])
        subtotal = sum(back[b] * F(t.get((k, b), 0)) for b in back if k != 5 or b == 0)
        fixed += after(subtotal) * weights[k]
        if k == 5 and missing:
            assert not s["gross"] and not r["profit"]
            continue
        gross = sum(back[b] * F(t.get((k, b), 0)) for b in back)
        amounts[k] = gross
        assert F(s["gross"]) == gross and F(s["net"]) == after(gross)
        assert F(s["fixed_net"]) + F(s["bonus_net"]) + F(s["floating_net"]) == after(
            gross
        )
    assert F(r["break_even"]) == (132 * 324632 - fixed) * F(5, 4)
    if missing:
        unknown.append(i)
        continue
    for l, hits in pr.LEVEL_CONDITIONS["era3"].items():
        delta = (
            sum(
                weights[k]
                * (
                    after(amounts[k] + sum(back[b] for a, b in hits if a == k))
                    - after(amounts[k])
                )
                for k in weights
            )
            / 324632
        )
        assert abs(float(delta) - float(g[l])) < 1e-12
    net = sum(weights[k] * after(amounts[k]) for k in weights) / 324632 - 132
    assert abs(net - F(r["profit"])) < F(1, 10**20) and abs(
        net / 132 - F(r["roi"])
    ) < F(1, 10**20)
    totals[cell].append(net)
    compared.append((net, i))
sources = rows(out / "eligibility.csv")
assert sources == rows(out / "excluded.csv") and all(
    r["eligible"] == "False" for r in sources
)
assert all(r["reason"] for r in sources)
for r in sources:
    archived = Path("outputs/v6_sources_20261219") / r["archive"]
    assert sha(archived) == r["sha256"]
    if r["scope"] == "index_entry":
        assert urlsplit(r["url"]).path in archived.read_text(encoding="utf8")
assert json.loads((out / "decision.json").read_bytes())["status"] == "no_candidate"
best = max(compared)
print(
    json.dumps(
        dict(
            identified=len(compared),
            unknown=unknown,
            best_issue=best[1],
            best=float(best[0]),
            mean=float(sum(x for x, _ in compared) / len(compared)),
            avg_roi=float(sum(x for x, _ in compared) / len(compared) / 132),
            means={k: float(sum(v) / len(v)) if v else None for k, v in totals.items()},
            cells={k: len(v) for k, v in totals.items()},
            sources=Counter(r["status"] for r in sources),
            states=len(states),
            weight_total=sum(weights.values()),
            status="verified",
        ),
        indent=2,
    )
)
