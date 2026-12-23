import pytest
from tools.v6_eligibility import classify, fixture


@pytest.mark.parametrize(
    "change",
    [
        {"ticket": "package"},
        {"ticket": "additional"},
        {"benefit": "lottery"},
        {"repeat": "once"},
        {"end": "2026-12-01"},
        {"funds": "exhausted"},
        {"limit": "unknown"},
        {"published": "2026-12-20"},
        {"stack": "unknown"},
        {"region": "local"},
        {"benefit": "sales_total"},
        {"net": "unknown"},
        {"status": "unverified"},
        {"presale": "unknown"},
        {"benefit": "voucher"},
        {"status": "previously_reviewed"},
        {"published": "2026-12-19"},
        {"expiry": "2026-12-03"},
        {"benefit": "split_data", "coverage": "unknown"},
        {"benefit": "split_data", "split_bound": "unverified"},
    ],
)
def test_terms(change):
    assert not classify(dict(fixture(), **change), "2026-12-19")["eligible"]


def test_valid_and_duplicate():
    seen = set()
    assert classify(fixture(), "2026-12-19", seen)["eligible"]
    assert not classify(fixture(), "2026-12-19", seen)["eligible"]
    assert not classify(dict(fixture(), id="same-offer-new-url"), "2026-12-19", seen)[
        "eligible"
    ]
    assert classify(dict(fixture(), benefit="split_data"), "2026-12-19")["eligible"]
