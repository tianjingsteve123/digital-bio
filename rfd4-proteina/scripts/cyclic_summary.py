"""Recompute descriptive statistics from two separate published/reported summaries."""

from __future__ import annotations

import json
from pathlib import Path

SOURCE = Path(__file__).resolve().parents[1] / "docs" / "cyclic-summary.json"


def check_counts(n: int, *counts: int) -> None:
    if type(n) is not int or n <= 0 or any(type(x) is not int or not 0 <= x <= n for x in counts):
        raise ValueError("Expected integer counts in [0, n] with n > 0")


def loss_bounds(n: int, before: int, after: int) -> tuple[int, int]:
    """Sharp bounds for the number changing from yes to no in the same n units."""
    check_counts(n, before, after)
    return max(0, before - after), min(before, n - after)


def report() -> str:
    data = json.loads(SOURCE.read_text(encoding="utf-8"))
    case, public = data["case"], data["diffusers"]
    improved, tested = case["reported_above_reference"], case["selected_tested"]
    check_counts(tested, improved)
    lines = [
        f"Reported case only: {improved}/{tested} = {improved / tested:.0%} above reference",
        "Diffusers only: difference in medians | closure change (pp) | closed to open (bounds)",
    ]
    n = public["paired_seeds_per_group"]
    for row in public["groups"]:
        first, last = row["median_contacts"]
        a, b = row["closed"]
        lo, hi = loss_bounds(n, a, b)
        lines.append(f"{row['name']}: {last - first:+g} | {(b - a) * 100 / n:g} | {lo}..{hi}")
    return "\n".join(lines)


if __name__ == "__main__":
    print(report())
