"""Only aggregate statistics and publication parity. No model runtime required."""

import json
import re

import pytest
from cyclic_summary import SOURCE, loss_bounds, report


def test_report_matches_reported_margins() -> None:
    assert report().splitlines() == [
        "Reported case only: 3/6 = 50% above reference",
        "Diffusers only: difference in medians | closure change (pp) | closed to open (bounds)",
        "Head-to-tail: +42 | 0 | 0..0",
        "Disulfide: +111.5 | -37.5 | 6..10",
        "Isopeptide: +59.5 | -25 | 4..5",
    ]


def test_bounds_match_every_possible_small_paired_table() -> None:
    for n in range(1, 8):
        for a in range(n + 1):
            for b in range(n + 1):
                possible = [
                    a - both for both in range(n + 1) if both <= min(a, b) and a + b - both <= n
                ]
                assert loss_bounds(n, a, b) == (min(possible), max(possible))


@pytest.mark.parametrize("counts", [(0, 0, 0), (6, -1, 2), (6, 1, 7), (6, 1.5, 2)])
def test_impossible_counts(counts: tuple[int, int, int]) -> None:
    with pytest.raises(ValueError):
        loss_bounds(*counts)


@pytest.mark.parametrize("name", ["template.html", "index.html"])
def test_reader_uses_separate_aggregate_fixture(name: str) -> None:
    viewer = SOURCE.parents[1] / "viz" / "denovo_design" / name
    page = viewer.read_text("utf-8")
    match = re.search(r'id="cyclic-summary">(.*?)</script>', page, re.S)
    assert match
    assert json.loads(match[1]) == json.loads(SOURCE.read_text("utf-8"))
    trajectory = re.search(r'id="rfd4-data">(.*?)</script>', page, re.S)
    assert trajectory
    assert "reported_above_reference" not in trajectory[1]
    assert "paired_seeds_per_group" not in trajectory[1]
