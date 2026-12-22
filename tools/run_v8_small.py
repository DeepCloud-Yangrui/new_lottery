"""Frozen V8 audit. Server-only, no model fitting."""

import argparse, json, math, os, platform, re, time, signal
from decimal import Decimal
from fractions import Fraction as F
from pathlib import Path
import numpy as np
from scipy.stats import binomtest
import prize_rules as pr
from tools import profit_accounting as pa
from tools.v7_states import protocol, inputs, paths, load_states, cents, WEIGHTS, DEN
from tools.v7_budget_dp import enumerate_short
from tools.v4_reconcile import check_f1, read_activity
from tools.f1_earnings_diagnostic import load_predictions
from tools.front_probability_models import top5_from_probabilities
from tools.run_v5_audit import require_server, stamp
from tools.run_v6_profit import save, table
from tools.v5_baseline import verify, read_csv, digest
from tools.v8_small import budget, cut, edge, control, structure, holm, describe
from backtest_plus import generate_3x5_from_n9_pool

ROOT = Path("outputs/v8")
PRED = Path("outputs/f1_front_probability_20261014_1cbb4d7/predictions.jsonl")
LEDGER = Path("outputs/v4/v4-a-01/A/ledger.csv")
RISK = Path("outputs/v7/v7-01/risk.csv")
PLAN = Path("docs/superpowers/plans/2026-12-19-5plus12-v8-small.md")


def hashes():
    pins = {
        **inputs(protocol()),
        str(PRED): "66abae59ce173ed6c97e51865fa2a230047a6ee28d5351524b11e480f4e4540b",
        str(LEDGER): "05fde776f205c67d481201973e0afc5f029bc584c71c3e4a201d8c08fcdae65c",
        str(RISK): "fc027d0769b3950bcfbed471bc190bebea26ad50e534a0fa83fc9798b455500a",
    }
    for p, h in pins.items():
        verify(Path(p), h)
    src = [
        PLAN,
        *Path("tools").glob("*.py"),
        *Path("tests").glob("test_v8*.py"),
        Path("configs/v7_budget.json"),
    ]
    src.extend(
        map(
            Path,
            [
                "backtest_plus.py",
                "inference_plus.py",
                "feature_engineering.py",
                "config.py",
                "prize_rules.py",
            ],
        )
    )
    return dict(
        inputs=pins,
        source={str(p): digest(p) for p in src},
        host=platform.node(),
        python=platform.python_version(),
        numpy=np.__version__,
    )


def group_stats(pay, pool, actual, groups):
    overlap, covered = structure(groups, pool)
    hits = [len(actual.intersection(g)) for g in groups]
    return dict(
        overlap=overlap,
        covered=covered,
        net=sum(pay[k] for k in hits) / 100 - 396,
        any23=int(any(k in (2, 3) for k in hits)),
        hits="".join(map(str, hits)),
    )


def observe(r, pay, actual):
    p = r["p"]
    if len(p) != 35 or abs(sum(p) - 5) > 1e-6 or not all(0 <= v <= 1 for v in p):
        raise ValueError("Scores")
    rank = top5_from_probabilities(p, r["issue"], top_k=9)
    if set(rank[:5]) != set(r["top5"]) or r["y"] != [int(i in actual) for i in range(1, 36)]:
        raise ValueError("Ranking or outcome")
    k = len(set(rank[:5]) & actual)
    pool = set(rank)
    h = len(pool & actual)
    row = dict(
        model=r["candidate"], issue=r["issue"], fold=r["fold"], k=k, net=pay[k] / 100 - 132, h=h
    )
    row.update({f"pay{i}": v for i, v in enumerate(pay)})
    for tag, n, m in [("c1", 35, 5), ("c2", 9, h)]:
        for field, val in zip(("net", "var", "any23"), control(pay, n, m)):
            row[tag + "_" + field] = val
    for tag, groups in [
        ("greedy", generate_3x5_from_n9_pool(rank)["groups"]),
        ("dense", [rank[:4] + [v] for v in rank[4:7]]),
    ]:
        row.update(
            {
                tag + "_" + key: value
                for key, value in group_stats(pay, pool, actual, groups).items()
            }
        )
    return row


def archive():
    files = {k: v[0] for k, v in paths().items()}
    snap = pr.OfficialSnapshot(files["draws"], files["levels"])
    active = read_activity(Path(files["activity"]), snap)
    issues = [i for i in snap.issues if 20129 <= i <= 26042]
    records = load_predictions(str(PRED.parent))
    check_f1(records, issues)
    actual = {
        int(r.issue): {int(getattr(r, f"front_{j}")) for j in range(1, 6)}
        for r in snap.draws.itertuples()
    }
    old = {(r["model"], int(r["issue"])): r for r in read_csv(LEDGER)}
    if len(old) != 4000 or not snap.ok or len(actual) != len(snap.draws):
        raise ValueError("Bad snapshot")
    pays = {}
    for i in issues:
        policy, certainty, _ = pa.resolve_tax_policy(i, snap)
        if certainty == "unknown":
            raise ValueError("Missing dates")
        awards = [
            pa.settle_period_exact(
                i, [k], snapshot=snap, active_bonus_levels=active[i], tax_policy=policy
            )
            for k in range(4)
        ]
        if any(a["tax"] or a["net"] <= 0 for a in awards):
            raise ValueError("Settlement")
        pays[i] = cut([cents(a["net"]) for a in awards] + [0, 0])
    data = {}
    for m in "UFLRN":
        rows = data[m] = []
        for rec in records[m]:
            i = rec["issue"]
            r = observe(rec, pays[i], actual[i])
            prior = old[m, i]
            if int(prior["hits"]) != r["k"] or (
                r["k"] <= 3 and Decimal(prior["profit"]) != Decimal(str(r["net"]))
            ):
                raise ValueError("V4 mismatch")
            rows.append(r)
    return data


def interval(x):
    n = len(x)
    starts = np.random.default_rng(20261219).integers(n, size=(4999, n // 20))
    block = sum(np.roll(x, -j) for j in range(20))
    return np.quantile(block[starts].sum(axis=1) / n, [0.025, 0.975]).tolist()


def summarize(data):
    models = []
    pools = []
    tests = []
    folds = []
    for m, rows in data.items():

        def col(k):
            return np.array([r[k] for r in rows])

        x = col("net")
        base = col("c1_net") / 3
        k = col("k")
        counts = {f"k{i}": int(sum(k == i)) for i in range(6)}
        for j in [0, 2, 3]:
            p = WEIGHTS[j] / DEN
            b = counts[f"k{j}"]
            tests.append(
                dict(
                    model=m,
                    k=j,
                    count=b,
                    rate=b / len(x),
                    null=p,
                    p=binomtest(b, len(x), p, alternative="less" if j == 0 else "greater").pvalue,
                )
            )
        for j in range(4):
            idx = col("fold") == j
            folds.append(
                dict(
                    model=m,
                    fold=j,
                    **describe(x[idx].tolist(), 132),
                    **{f"k{i}": int(sum(k[idx] == i)) for i in range(6)},
                )
            )
        played = []
        for v in x:
            if sum(played) < -368:
                break
            played.append(float(v))
        models.append(
            dict(
                model=m,
                **counts,
                **describe(x.tolist(), 132),
                base=base.mean(),
                gain=(x - base).mean(),
                net_ci=interval(x),
                gain_ci=interval(x - base),
                limited_n=len(played),
                limited_net=sum(played),
            )
        )
        for tag in ["greedy", "dense", "c1", "c2"]:
            net = col(tag + "_net")
            random = tag.startswith("c")
            var = net.var() + (col(tag + "_var").mean() if random else 0)
            item = dict(
                model=m,
                method=tag,
                pool_hits=col("h").mean(),
                pool_ge2=(col("h") >= 2).mean(),
                pool_ge3=(col("h") >= 3).mean(),
                any23=col(tag + "_any23").mean(),
                mean=net.mean(),
                total=net.sum(),
                roi=net.mean() / 396,
                sd=math.sqrt(var),
                overlap=None if random else col(tag + "_overlap").mean(),
                covered=None if random else col(tag + "_covered").mean(),
            )
            for ref in ["c1", "c2"]:
                d = net - col(ref + "_net")
                item[ref + "_gain"] = d.mean()
                item[ref + "_ci"] = interval(d)
            pools.append(item)
    for row, p in zip(tests, holm([r["p"] for r in tests])):
        row["adjusted"] = p
    return models, pools, tests, folds


def risks(schedules, prior):
    risks = []
    lines = []
    exact = {}
    for key, seq in schedules.items():
        rows = exact[key] = budget(seq)
        for t in (1, 3, 4):
            expected = enumerate_short(list(map(cut, seq[:t])))
            if any(rows[t - 1][k] != v for k, v in expected.items()):
                raise ValueError("Short check")
        if key == "history" and rows[:30] != budget(seq[:30]):
            raise ValueError("Prefix")
        for r, p in zip(rows, seq):
            t = r["t"]
            old = prior.get((key, t), {})
            risks.append(
                dict(
                    scenario=key,
                    **{k: float(v) if isinstance(v, F) else v for k, v in r.items()},
                    v7_profit=old.get("profit"),
                )
            )
            lines.append(dict(scenario=key, t=t, **edge(p)))
    return risks, lines, exact


def execute(folder, smoke):
    if smoke:
        rank = top5_from_probabilities([1 / 7] * 35, 1)
        rec = dict(
            p=[1 / 7] * 35, issue=1, top5=rank, y=[1] * 5 + [0] * 30, candidate="fixture", fold=0
        )
        pay = (500, 500, 11500, 67500, 0, 0)
        row = observe(rec, pay, set(range(1, 6)))
        data = {"fixture": [dict(row, fold=i // 20) for i in range(80)]}
        seq = {"fixture": [pay] * 4}
        prior = {}
    else:
        s = load_states(protocol())
        seq = {"history": s["fixed"], **{k: [s["representatives"][k]] * 30 for k in "ABCD"}}
        prior = {(r["scenario"], int(r["t"])): r for r in read_csv(RISK)}
        if len(prior) != 223:
            raise ValueError("Missing V7")
        data = archive()
    risk, lines, exact = risks(seq, prior)
    save(folder / "exact.json", exact)
    outputs = dict(risk=risk, lines=lines, ledger=[r for group in data.values() for r in group])
    outputs.update(zip(["models", "pools", "tests", "folds"], summarize(data)))
    counts = {k: len(v) for k, v in outputs.items()}
    if list(counts.values()) != (
        [4, 4, 80, 1, 4, 3, 4] if smoke else [223, 223, 4000, 5, 20, 15, 20]
    ):
        raise ValueError("Incomplete")
    for k, v in outputs.items():
        table(folder, k, v)
    return counts


def run(name, trial):
    require_server()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "" or not all(
        re.fullmatch("[a-z0-9-]{1,40}", s) for s in [name, trial or "smoke"]
    ):
        raise ValueError("Environment or ID")
    out = ROOT / name
    out.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    m = dict(start=stamp(), trial=trial, name=name, status="failed")

    def timeout(*args):
        raise TimeoutError("Time budget")

    signal.signal(signal.SIGALRM, timeout)
    signal.alarm(3600)
    try:
        m["freeze"] = hashes()
        if trial:
            prev = ROOT / trial
            old = json.loads((prev / "manifest.json").read_bytes())
            if (
                old["status"] != "complete"
                or old["trial"]
                or old["freeze"] != m["freeze"]
                or old["name"] != trial
                or len(old["artifacts"]) != 8
            ):
                raise ValueError("Invalid smoke")
            for k, h in old["artifacts"].items():
                verify(prev / k, h)
            m["smoke_sha"] = digest(prev / "manifest.json")
        save(out / "manifest.json", m)
        m["counts"] = execute(out, not trial)
        if (
            hashes() != m["freeze"]
            or sum(p.stat().st_size for p in ROOT.rglob("*") if p.is_file()) > 512 * 1024**2
        ):
            raise RuntimeError("Inputs changed or size limit")
        m["artifacts"] = {p.name: digest(p) for p in out.iterdir() if p.name != "manifest.json"}
        m["status"] = "complete"
    except BaseException as e:
        m["error"] = str(e)
        raise
    finally:
        signal.alarm(0)
        m.update(end=stamp(), seconds=time.monotonic() - start)
        save(out / "manifest.json", m)
    print(m["status"], m["seconds"], m["counts"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--trial")
    args = parser.parse_args()
    run(args.name, args.trial)
