from decimal import Decimal
from pathlib import Path

import pytest
import prize_rules as pr
from tools import profit_accounting as pa

DATA = Path("outputs/2026-10-13_5plus12_v3_bonus/data")


@pytest.fixture(scope="module")
def snap():
    return pr.OfficialSnapshot(
        DATA / "official_dlt_draws.csv", DATA / "official_dlt_prize_levels.csv"
    )


def test_exact(snap):
    t = pr.get_prize_table(
        25038, snapshot=snap, exact=True, active_bonus_levels=frozenset({"九等奖"})
    )
    assert t[0, 2] == Decimal("7.5")
    assert t[3, 2] == Decimal("200")
    assert isinstance(t[3, 2], Decimal)
    for args in ({}, dict(snapshot=snap), dict(snapshot=snap, active_bonus_levels={"无效"})):
        with pytest.raises(ValueError):
            pr.get_prize_table(25038, exact=True, **args)
    with pytest.raises(ValueError):
        pr.get_prize_table(30001, snapshot=snap, exact=True, active_bonus_levels=set())


def test_settle(snap):
    def settle(hits, levels):
        return pa.settle_period_exact(
            25038, hits, snapshot=snap, active_bonus_levels=levels, tax_policy=pa.TAX_2024_MERGED
        )

    assert settle([0], set())["gross"] == 5
    assert settle([2], {"九等奖"})["gross_by_level"]["九等奖"] == 150
    assert settle([0] * 2000, set())["tax"] == 0
    assert pa.exact_tax(Decimal("10000.50"), pa.TAX_2024_MERGED) == Decimal("2000.10")
    assert settle([0], {"九等奖"})["profit"] == Decimal("-124.5")
    with pytest.raises(ValueError):
        settle([6], set())


def test_activity(snap):
    from tools.v4_reconcile import read_activity

    active = read_activity(Path("configs/v4_bonus_levels.csv"), snap)
    assert not any(active[i] for i in (21039, 22040, 23039, 24030, 25037, 25058, 26049, 26067))
    assert len(active[25038]) == len(active[25055]) == 9
    assert active[25056] == active[25057] == {"一等奖", "二等奖"}
    assert len(active[26050]) == len(active[26066]) == 5
    assert pr.era_of(26013) != pr.era_of(26014)
    assert pr.base_table(26014, 800000000)[3, 2] == 200


def test_reconcile(snap):
    from tools.v4_reconcile import read_activity, reconcile, describe

    active = read_activity(Path("configs/v4_bonus_levels.csv"), snap)
    y = [
        int(
            i
            in snap.draws.set_index("issue").loc[25038, [f"front_{j}" for j in range(1, 6)]].values
        )
        for i in range(1, 36)
    ]
    record = dict(
        issue=25038, train_end=25037, y=y, top5=[i + 1 for i, v in enumerate(y) if not v][:5]
    )
    rows = reconcile({"N": [record]}, snap, active)["N"]
    assert rows[0]["gross"] == Decimal("7.5")
    assert describe(rows, [1], 5)["max_drawdown"] == Decimal("124.5")
    with pytest.raises(ValueError):
        reconcile({"N": [dict(record, train_end=25038)]}, snap, active)


def test_missing_amount(tmp_path):
    d, l = tmp_path / "d", tmp_path / "l"
    d.write_text("issue,amt_一等奖,pool_after,draw_date\n25038,0,1,2025-04-01\n", encoding="utf8")
    for amt, count in [("", "1"), ("5", "0")]:
        l.write_text(
            f"issue,level,stake_amount,stake_count,total_amount\n25038,九等奖,{amt},{count},0\n",
            encoding="utf8",
        )
        with pytest.raises(ValueError):
            pa.settle_period_exact(
                25038,
                [0],
                snapshot=pr.OfficialSnapshot(d, l),
                active_bonus_levels=set(),
                tax_policy=pa.TAX_2024_MERGED,
            )


@pytest.mark.parametrize(
    "pool,bonus,target",
    [
        (799999999, False, 675),
        (800000000, False, 875),
        (799999999, True, 1125),
        (800000000, True, 1470),
    ],
)
def test_exact_pool(snap, pool, bonus, target, monkeypatch):
    from tools.v4_reconcile import validate_pool

    i = 26050
    monkeypatch.setitem(snap.pool_after, 26049, pool)
    amounts = pr.ERA3_HIGH_AMOUNT if pool >= 800000000 else pr.BASIC_AMOUNT["era3"]
    active = set()
    for level, amount in amounts.items():
        if amount is None:
            continue
        monkeypatch.setitem(snap.exact_amounts, (i, level), Decimal(amount))
        if bonus:
            active.add(level)
            extra = Decimal(amount) / (1 if level == "七等奖" else 2)
            monkeypatch.setitem(snap.exact_amounts, (i, pr.BONUS_LEVELS[level]), extra)
    validate_pool(snap, i)
    cash = pa.settle_period_exact(
        i, [3], snapshot=snap, active_bonus_levels=active, tax_policy=pa.TAX_2024_MERGED
    )
    assert cash["gross"] == target
    monkeypatch.setitem(snap.pool_after, 26049, 0 if pool >= 800000000 else 800000000)
    with pytest.raises(ValueError, match="tier"):
        validate_pool(snap, i)
