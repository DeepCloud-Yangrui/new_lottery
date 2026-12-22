"""Read-only offline checks. No independent timestamp service is configured."""

import csv
import hashlib
import json
import math
import re
from collections import defaultdict
from datetime import datetime, timezone, timedelta
from pathlib import Path

MODELS = "NFRU"
CST = timezone(timedelta(hours=8))


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def numbers(values):
    require(
        len(values) == 5
        and all(type(x) is int and 1 <= x <= 35 for x in values)
        and len(set(values)) == 5,
        "前区号码无效",
    )
    return set(values)


def snapshot_path(root, ref):
    path = Path(ref)
    if not path.is_absolute():
        # Paths from the predictor are relative to the repository root.
        path = root / path.name if path.parent == Path("outputs/next_5plus12") else root / path
    f = (path / "history.csv").resolve()
    require(f.is_relative_to(root.resolve()), "快照目录越界")
    return f


def verify(root, issue):
    pred = json.loads((root / f"{issue}.json").read_bytes())
    require(pred["issue"] == issue and pred["train_end"] < issue, "期号或训练截止错误")
    last = pred["train_end"]
    require(
        issue == last + 1 or (issue // 1000 == last // 1000 + 1 and issue % 1000 == 1),
        "训练截止与目标期不连续",
    )
    require(
        re.fullmatch("[a-f0-9]{40}", pred["code"])
        and re.fullmatch("[a-f0-9]{64}", pred["config_hash"]),
        "版本缺失",
    )
    stamp = datetime.fromisoformat(pred["created"])
    require(stamp.tzinfo is not None, "无时区")
    ends = []
    retrieved = []
    for key in ("sale_before", "sale_after"):
        row = pred[key]["row"]
        require(
            str(row["lotteryGameNum"]) == "85"
            and int(row["lotteryDrawNum"]) == issue
            and row.get("lotteryDrawResult") in ("", None),
            "销售期号或状态不符",
        )
        start, end = [
            datetime.strptime(row[k], "%Y-%m-%d %H:%M:%S").replace(tzinfo=CST)
            for k in ("lotterySaleBeginTime", "lotterySaleEndtime")
        ]
        require(start <= stamp < end, "预测不在销售窗口")
        t = datetime.fromisoformat(pred[key]["retrieved"])
        require(t.tzinfo is not None and start <= t <= stamp, "销售凭据时间无效")
        retrieved.append(t)
        ends.append(end)
    require(ends[0] == ends[1], "停售时间变更")
    require(retrieved[0] <= retrieved[1], "销售采集时间倒置")
    src = snapshot_path(root, pred["snapshot"])
    require(hashlib.sha256(src.read_bytes()).hexdigest() == pred["snapshot_hash"], "快照哈希不符")
    with src.open(encoding="utf-8-sig") as f:
        ids = [int(row["期数"]) for row in csv.DictReader(f)]
    require(ids and ids == sorted(set(ids)) and ids[-1] == pred["train_end"], "训练快照截止异常")
    require(
        pred["back"] == list(range(1, 13))
        and numbers(pred["front"]) == numbers(pred["records"]["N"]["top5"]),
        "主记录不符",
    )
    for model in MODELS:
        r = pred["records"][model]
        require(r["model_id"] == model, "模型身份不一致")
        numbers(r["top5"])
        p = r["p"]
        require(
            r["issue"] == issue
            and len(p) == 35
            and abs(sum(p) - 5) <= 1e-6
            and all(math.isfinite(x) and 0 <= x <= 1 for x in p),
            "概率或模型期号异常",
        )
    file = root / f"{issue}.result.json"
    if not file.exists():
        return None
    result = json.loads(file.read_bytes())
    require(result["issue"] == issue, "结果期号错误")
    front = numbers(result["front"])
    with snapshot_path(root, result["snapshot"]).open(encoding="utf-8-sig") as f:
        rows = [row for row in csv.DictReader(f) if int(row["期数"]) == issue]
    require(
        len(rows) == 1 and {int(rows[0][f"红球_{j}"]) for j in range(1, 6)} == front,
        "开奖结果不一致",
    )
    scores = {}
    for model in MODELS:
        r = pred["records"][model]
        hits = len(front.intersection(r["top5"]))
        loss = sum((v - int(j in front)) ** 2 for j, v in enumerate(r["p"], 1)) / 35
        saved = result["scores"][model]
        require(hits == saved["hits"] and abs(loss - saved["brier"]) <= 1e-10, "评分复核失败")
        scores[model] = (hits, loss)
    return pred["code"] + "/" + pred["config_hash"], scores


def summarize_forecasts(root: Path) -> dict:
    paths = defaultdict(list)
    results = defaultdict(list)
    for p in root.glob("*.json"):
        if p.stem.isdecimal():
            paths[int(p.stem)].append(p)
        elif p.stem.endswith(".result") and p.stem[:-7].isdecimal():
            issue = int(p.stem[:-7])
            paths.setdefault(issue, [])
            results[issue].append(p)
    counts = dict(verified=0, local=0, pending=0, invalid=0)
    groups, excluded = {}, []
    for issue, files in sorted(paths.items()):
        try:
            require(len(files) == 1 and files[0].stem == str(issue), "重复期号或缺预测")
            require(
                not results[issue] or results[issue] == [root / f"{issue}.result.json"],
                "重复或异常结果文件名",
            )
            pair = verify(root, issue)
        except (
            OSError,
            ValueError,
            KeyError,
            TypeError,
            IndexError,
            AttributeError,
            OverflowError,
        ) as exc:
            counts["invalid"] += 1
            excluded.append(dict(issue=issue, reason=str(exc)))
            continue
        if pair is None:
            counts["pending"] += 1
            excluded.append(dict(issue=issue, reason="待评分"))
            continue
        version, scores = pair
        counts["local"] += 1
        group = groups.setdefault(version, [])
        row = {"issue": issue, "n": len(group) + 1}
        for m, (hits, loss) in scores.items():
            last = group[-1][m] if group else dict(distribution=[0] * 6, brier=0, mean_hits=0)
            dist = last["distribution"].copy()
            dist[hits] += 1
            row[m] = dict(
                mean_hits=(last["mean_hits"] * len(group) + hits) / row["n"],
                brier=(last["brier"] * len(group) + loss) / row["n"],
                distribution=dist,
            )
        for m in MODELS:
            row[m]["gain"] = row["U"]["brier"] - row[m]["brier"]
        group.append(row)
    return dict(counts=counts, groups=groups, exclusions=excluded)


def execute(config, inputs, out, manifest, guard):
    from tools.run_v4_audit import sha, write

    root = Path(config["D"]["root"])
    if not root.is_dir():
        raise FileNotFoundError(root)

    def fingerprints():
        return {
            str(p.relative_to(root)): sha(p)
            for p in [*root.glob("*.json"), *root.glob("*/history.csv")]
        }

    before = fingerprints()
    summary = summarize_forecasts(root)
    guard()
    require(before == fingerprints(), "预测文件在汇总期间变化")
    write(out / "read_only_inputs.json", before)
    write(out / "forecast_summary.json", summary)
    manifest.update(counts=summary["counts"], exclusions=summary["exclusions"])
