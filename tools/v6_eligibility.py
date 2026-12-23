"""Classify reviewed official terms, with no live lookup in the decision path."""

from datetime import date
from decimal import Decimal, InvalidOperation
from urllib.parse import urlsplit

from tools.v5_baseline import read_csv, verify


def fixture():
    return dict(
        id="synthetic",
        offer="offer1",
        coverage="verified",
        split_bound="verified",
        published="2026-12-01",
        start="2026-12-02",
        end="2026-12-31",
        ticket="basic_5plus12",
        region="national",
        benefit="cash",
        repeat="periodic",
        funds="confirmed",
        limit="one_per_issue",
        stack="verified",
        presale="verified",
        net="1.00",
        status="verified",
        payout="per_issue",
        tax="net",
        expiry="2026-12-31",
    )


def classify(terms, as_of, seen=None):
    t = terms
    reasons = []
    for attr, expected in dict(
        ticket="basic_5plus12",
        region="national",
        repeat="periodic",
        status="verified",
        presale="verified",
        funds="confirmed",
        stack="verified",
    ).items():
        if t.get(attr) != expected:
            reasons.append(attr)
    for attr in ("limit", "payout", "tax", "expiry", "id", "offer"):
        if t.get(attr) in (None, "", "unknown", "none"):
            reasons.append(attr)
    try:
        day = date.fromisoformat(as_of)
        pub = date.fromisoformat(t["published"][:10])
        if date.fromisoformat(t["expiry"]) < day:
            reasons.append("expired")
        if not (
            pub < day
            and date.fromisoformat(t["start"]) <= day <= date.fromisoformat(t["end"])
        ):
            reasons.append("time")
    except (ValueError, TypeError, KeyError):
        reasons.append("unverified_dates")
    if t.get("benefit") not in {"cash", "fixed_bonus", "split_data"}:
        reasons.append("benefit")
    if t.get("benefit") == "split_data" and any(
        t.get(k) != "verified" for k in ("coverage", "split_bound")
    ):
        reasons.append("missing_split_information")
    if t.get("benefit") == "cash":
        try:
            amount = Decimal(t.get("net", "unknown"))
            if not amount.is_finite() or amount <= 0:
                reasons.append("net")
        except (InvalidOperation, TypeError):
            reasons.append("net")
    if seen is not None and not reasons:
        if t["offer"] in seen:
            reasons.append("duplicate")
        else:
            seen.add(t["offer"])
    return dict(eligible=not reasons, rejected_fields="|".join(reasons))


def review(terms, cfg):
    seen = set()
    if not terms or len(terms) > cfg["max_announcements"]:
        raise ValueError("Source ledger incomplete or over limit")
    return [dict(row, **classify(row, cfg["through"], seen)) for row in terms]


def load_sources(path, archive, cfg):
    terms = read_csv(path)
    order = sorted(
        sorted(terms, key=lambda t: t["url"]),
        key=lambda t: t["published"][:10],
        reverse=True,
    )
    if order != terms or len({r["url"] for r in terms}) != len(terms):
        raise ValueError("Unexpected source order or duplicates")
    for t in terms:
        u = urlsplit(t["url"])
        if u.scheme != "https" or not any(
            u.hostname == d or u.hostname.endswith("." + d) for d in cfg["domains"]
        ):
            raise ValueError("Unapproved source")
        if "/" in t["archive"] or not t["archive"].endswith(".html"):
            raise ValueError("Invalid source path")
        verify(archive / t["archive"], t["sha256"])
        if t["status"] == "verified" and t["scope"] != "document":
            raise ValueError("Index is insufficient evidence")
    return terms
