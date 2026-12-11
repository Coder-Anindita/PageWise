"""Tests for scripts/ingest.py. Run from backend/:  python -m pytest"""

import pytest

from scripts.ingest import parse_strategy


@pytest.mark.parametrize("strategy, expected", [("fixed_500", (500, 0)), ("fixed_1000_150", (1000, 150))])
def test_parse_strategy(strategy, expected):
    assert parse_strategy(strategy) == expected


@pytest.mark.parametrize("bad", ["recursive_500", "fixed", "fixed_1_2_3"])
def test_parse_strategy_rejects_unknown(bad):
    with pytest.raises(ValueError):
        parse_strategy(bad)
