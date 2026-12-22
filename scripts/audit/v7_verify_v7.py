"""Independent check using integer walks: all paths and paths never above zero."""

from pathlib import Path
from collections import Counter, defaultdict
from fractions import Fraction as F
from itertools import combinations, product
from math import prod
import sys, csv, platform, json, hashlib

assert __debug__ and __import__("hashlib").sha256(platform.node().lower().split(".")[0].encode()).hexdigest() == "a79f6b674bd50bbc5f513961a10ad4a0166c4f48a425633c4853ad59589616c8"
root = Path("outputs/v7")
out = root / sys.argv[1]


def read(p):
    with p.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load(p):
    return json.loads(p.read_bytes())


m = load(out / "manifest.json")
assert m["status"] == "complete" and not m["smoke"]
assert sha(root / m["previous"] / "manifest.json") == m["previous_sha256"]
for folder in [out, root / m["previous"]]:
    mr = load(folder / "manifest.json")
    assert mr["status"] == "complete"
    for k in ("inputs", "source", "environment"):
        assert mr[k] == m[k]
    for p, h in mr["artifacts"].items():
        assert sha(folder / p) == h
for p, h in (m["source"] | m["inputs"]).items():
    assert sha(p) == h
weights = Counter(sum(x < 5 for x in ticket) for ticket in combinations(range(35), 5))
N = sum(weights.values())
old = read(Path("outputs/v6/v6-01/states.csv"))
check = read(out / "state_check.csv")
assert len(check) == len(old) == 618
tables = defaultdict(list)
mu = defaultdict(list)
for start in range(0, len(old), 6):
    rows = old[start : start + 6]
    cell = check[start]["cell"]
    amounts = [int(F(r["fixed_total_net"]) * 100) for r in rows]
    assert min(amounts[4:]) > 103 * 13200
    tables["history"].append(amounts)
    for key in ("fixed_total_net", "net"):
        unit = sum(weights[i] * F(r[key]) for i, r in enumerate(rows)) / N - 132
        b = "fixed" if key == "fixed_total_net" else "published_reference"
        mu["history", b].append(unit)
        if b == "fixed" and not tables[cell]:
            tables[cell] = [amounts] * 30
            mu[cell, b] = [unit] * 30
risk = load(out / "exact.json")
assert set(risk) == set(tables)
reach = {}
for name, rows in risk.items():
    schedule = tables[name]
    assert len(rows) == len(schedule)
    # Keep exhausted balances in the ledger. Use a constant absorbing threshold
    # independent of the primary algorithm's remaining-horizon criterion.
    all_paths = {0: 1}
    never = {0: 1}
    q = []
    cap = 13200 * len(rows) + 1
    for t, (r, pay) in enumerate(zip(rows, schedule), 1):
        last_stop = sum(w for b, w in all_paths.items() if b < -36800)
        q.append(1 - F(last_stop, N ** (t - 1)))
        transitions = Counter()
        for j, a in enumerate(pay):
            transitions[a - 13200] += weights[j]

        def advance(state, nonpos):
            dest = defaultdict(int)
            for cash, mass in state.items():
                if cash < -36800 or cash == cap:
                    dest[cash] += mass * N
                else:
                    for delta, w in transitions.items():
                        end = cash + delta
                        if not nonpos or end <= 0:
                            dest[min(cap, end)] += mass * w
            return dest

        all_paths = advance(all_paths, False)
        never = advance(never, True)
        den = N**t
        assert sum(all_paths.values()) == den and min(all_paths) >= -50000
        profit = sum(w for x, w in all_paths.items() if x > 0)
        loss = sum(w for x, w in all_paths.items() if x < 0)
        stats = dict(
            profit=profit,
            loss=loss,
            tie=all_paths.get(0, 0),
            ever=den - sum(never.values()),
            ever_loss=loss - sum(w for x, w in never.items() if x < 0),
            touch=all_paths.get(-50000, 0),
            over=0,
            cannot_next=sum(w for x, w in all_paths.items() if x < -36800),
            loss300=sum(w for x, w in all_paths.items() if x <= -30000),
            loss400=sum(w for x, w in all_paths.items() if x <= -40000),
        )
        for k, v in stats.items():
            assert F(v, den) == F(r[k]), (name, t, k)
        assert q[-1] == F(r["reach"]) and sum(q) == F(r["mean_plays"])
        assert F(r["first_stop"]) == (q[-2] if t > 1 else 1) - q[-1]
        assert int(r["median_plays"]) == sum(2 * p > 1 for p in q)
        if t in (1, 3, 4):
            wins = 0
            for seq in product(range(6), repeat=t):
                balance = 50000
                for j, k in enumerate(seq):
                    if balance < 13200:
                        break
                    balance += schedule[j][k] - 13200
                wins += prod(weights[k] for k in seq) * (balance > 50000)
            assert wins == profit
    reach[name] = q
cash = read(out / "cash_flow.csv")
for r in cash:
    n = int(r["t"])
    if r["account"] == "skip":
        assert float(r["expected_profit"]) == 0 and not r["roi"]
        continue
    s = r["scenario"]
    mult = reach[s][:n] if r["account"] == "limited" else [1] * n
    unit = mu[s, r["basis"]][:n]
    # Sum prefix expectations weighted by the distribution of the play count.
    # This summation by parts makes no assumption of independent stopping times.
    mass = [x - y for x, y in zip(mult, mult[1:] + [0])]
    assert sum(mass) == 1 and min(mass) >= 0
    plays = sum(i * w for i, w in enumerate(mass, 1))
    profit = sum(sum(unit[:i]) * w for i, w in enumerate(mass, 1))
    cost = plays * 132
    for k, v in dict(
        plays=plays,
        expected_cost=cost,
        expected_net_return=profit + cost,
        expected_profit=profit,
        per_play=profit / plays,
        roi=profit / cost,
    ).items():
        assert float(r[k]) == float(v), (s, k, v)
    if r["basis"] == "fixed":
        assert float(r["break_even_float"]) == float(-profit / plays * N * 5 / 4)
event = load(out / "checks.json")["event"]
assert event["issue"] == 26050 and event["t"] == 37 and F(event["reach"]) == reach["history"][36]
print(
    json.dumps(
        dict(
            status="verified",
            states=len(check),
            curves=sum(map(len, risk.values())),
            cash=len(cash),
            scenarios=len(risk),
            front=N,
            brute_force=15,
        )
    )
)
