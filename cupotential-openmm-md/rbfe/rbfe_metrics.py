"""Local RBFE postprocessing for directed edge estimates. All energies are kcal/mol."""

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
from statistics import mean, stdev

import numpy as np
from scipy.stats import t

ENGINES = ("off", "on")
MARGIN = 0.5
BOOTSTRAP_DRAWS = 10_000
MIN_BOOTSTRAP_SEEDS = 5


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


def _plan(values, name, minimum):
    values = tuple(values)
    if not values or any(type(v) is not int or v < minimum for v in values):
        raise ValueError(f"Invalid {name}")
    if len(set(values)) != len(values):
        raise ValueError(f"Duplicate {name}")
    return values


def _group(rows, seeds, lengths):
    groups = defaultdict(dict)
    seen = set()
    references = {}
    for row in rows:
        target, a, b = row["target"], row["a"], row["b"]
        engine, ps, seed = row["engine"], row["ps"], row["seed"]
        if not all(isinstance(v, str) and v.strip() for v in (target, a, b)) or a == b:
            raise ValueError("Invalid directed edge")
        if engine not in ENGINES or type(ps) is not int or ps not in lengths:
            raise ValueError("Unknown engine or sampling budget")
        if type(seed) is not int or seed not in seeds:
            raise ValueError("Unexpected seed")

        key = (target, ps, a, b, engine)
        if (key, seed) in seen:
            raise ValueError(f"Duplicate seed {seed} for {key}")
        seen.add((key, seed))
        group = groups[key]
        if row.get("valid") is not True or row.get("simulated") is not False:
            continue
        if not all(_number(row.get(k)) for k in ("ddg", "experimental")):
            raise ValueError("Expected finite ddg and experimental values")
        edge = (target, a, b)
        if references.setdefault(edge, row["experimental"]) != row["experimental"]:
            raise ValueError(f"Inconsistent experimental reference for {edge}")
        group[seed] = row["ddg"]
    return groups, references


def _paired(on, off, seeds):
    differences = [on[seed] - off[seed] for seed in seeds]
    delta = mean(differences)
    interval = None
    inside = None
    if len(seeds) > 1 and (sd := stdev(differences)) > 0:
        half_width = float(t.ppf(0.975, len(seeds) - 1)) * sd / math.sqrt(len(seeds))
        interval = [delta - half_width, delta + half_width]
        inside = interval[0] > -MARGIN and interval[1] < MARGIN
    return dict(n=len(seeds), mean_on_minus_off=delta, ci95=interval, within_margin=inside)


def _rmse(errors):
    return math.sqrt(mean(error**2 for error in errors))


def _rmse_delta_ci(groups, references, target, ps, common, seeds):
    """Resample whole seed blocks across both engines and every fixed edge."""
    n = len(seeds)
    if not common or n < MIN_BOOTSTRAP_SEEDS:
        return None
    rng = np.random.default_rng(0)
    # One count vector per replicate, shared across engines and edges.
    weights = rng.multinomial(n, [1 / n] * n, size=BOOTSTRAP_DRAWS) / n
    replicate_rmse = {}
    for engine in ENGINES:
        errors = np.array([
            [groups[target, ps, a, b, engine][seed] - references[target, a, b]
             for a, b in common]
            for seed in sorted(seeds)
        ])
        estimates = weights @ errors
        replicate_rmse[engine] = np.sqrt(np.mean(estimates**2, axis=1))
    differences = replicate_rmse["on"] - replicate_rmse["off"]
    low, high = np.quantile(differences, [0.025, 0.975])
    if math.isclose(low, high, abs_tol=1e-12):
        return None
    return [float(low), float(high)]


def _cycles(cycles, lengths, means):
    for cycle in cycles:
        nodes = cycle["nodes"]
        target = cycle["target"]
        if len(nodes) < 3 or len(set(nodes)) != len(nodes):
            raise ValueError("A cycle needs at least three distinct nodes, without a repeated start")
        for engine in ENGINES:
            for ps in lengths:
                terms = []
                for a, b in zip(nodes, nodes[1:] + nodes[:1]):
                    forward = (target, ps, a, b, engine)
                    reverse = (target, ps, b, a, engine)
                    if forward in means:
                        terms.append(means[forward])
                    elif reverse in means:
                        terms.append(-means[reverse])
                    else:
                        break
                else:
                    yield dict(target=target, nodes=nodes, engine=engine, ps=ps,
                               residual=math.fsum(terms))


def analyze(rows, cycles, seeds, lengths):
    """Summarize complete groups. Use matched_rmse for engine comparisons."""
    seeds = _plan(seeds, "seeds", 0)
    lengths = _plan(lengths, "lengths", 1)
    groups, references = _group(rows, seeds, lengths)
    edges, excluded, means = [], [], {}
    errors = defaultdict(dict)
    observed = defaultdict(set)
    for key, values in sorted(groups.items()):
        target, ps, a, b, engine = key
        observed[target, ps].add((a, b))
        fields = dict(target=target, ps=ps, a=a, b=b, engine=engine)
        missing = sorted(set(seeds).difference(values))
        if missing:
            excluded.append(dict(**fields, missing_valid_seeds=missing))
            continue
        estimate = mean(values.values())
        means[key] = estimate
        error = estimate - references[target, a, b]
        errors[target, ps, engine][a, b] = error
        sd = stdev(values.values()) if len(seeds) > 1 else None
        sem = sd / math.sqrt(len(seeds)) if sd is not None else None
        edges.append(dict(**fields, mean=estimate, sd=sd, sem=sem, error=error))

    rmse = [
        dict(target=target, engine=engine, ps=ps, n=len(group), rmse=_rmse(group.values()))
        for (target, ps, engine), group in sorted(errors.items())
    ]
    matched_rmse, paired_edges = [], []
    for (target, ps), seen_edges in sorted(observed.items()):
        off = errors[target, ps, "off"]
        on = errors[target, ps, "on"]
        common = sorted(off.keys() & on.keys())
        rmse_off = _rmse(off[edge] for edge in common) if common else None
        rmse_on = _rmse(on[edge] for edge in common) if common else None
        matched_rmse.append(dict(
            target=target, ps=ps, n=len(common), observed_edges=len(seen_edges),
            off=rmse_off, on=rmse_on,
            delta_on_minus_off=rmse_on - rmse_off if common else None,
            delta_ci95=_rmse_delta_ci(groups, references, target, ps, common, seeds),
        ))
        for a, b in common:
            paired = _paired(groups[target, ps, a, b, "on"], groups[target, ps, a, b, "off"], seeds)
            paired_edges.append(dict(target=target, ps=ps, a=a, b=b, **paired))

    return dict(edges=edges, rmse=rmse, cycles=list(_cycles(cycles, lengths, means)),
                excluded=excluded, matched_rmse=matched_rmse, paired_edges=paired_edges)


def convergence_gate(check):
    """Apply proposed engineering gates to externally computed worst-case diagnostics."""
    missing = []
    failed = []
    for name in ("complete", "hamiltonian_ok"):
        if type(check.get(name)) is not bool:
            missing.append(name)
        elif not check[name]:
            failed.append(name)

    tests = {
        "min_overlap": lambda value: 0.03 <= value <= 1,
        "min_ess": lambda value: value >= 50,
        "max_abs_change": lambda value: value <= 0.5,
        "max_sem": lambda value: value <= 0.5,
        "max_abs_closure": lambda value: value <= 1,
        "max_abs_ci95": lambda value: value < MARGIN,
    }
    for name, test in tests.items():
        value = check.get(name)
        if not _number(value) or value < 0:
            missing.append(name)
        elif not test(value):
            failed.append(name)
    return dict(passed=not missing and not failed, missing=missing, failed=failed)


def first_passing_budget(checkpoints):
    """Return the first observed pass and its cumulative end-to-end elapsed time."""
    ordered = sorted(checkpoints, key=lambda check: check["ps"])
    if ordered:
        _plan([check["ps"] for check in ordered], "checkpoint budgets", 1)
    previous = 0
    first = None
    for check in ordered:
        elapsed = check.get("elapsed_s")
        if elapsed is not None:
            if not _number(elapsed) or elapsed <= previous:
                raise ValueError("Cumulative elapsed_s must be positive and increasing")
            previous = elapsed
        if first is None and convergence_gate(check)["passed"]:
            first = dict(status="reached" if elapsed is not None else "missing_time",
                         ps=check["ps"], elapsed_s=elapsed)
    return first or dict(status="no_observed_pass", ps=None, elapsed_s=None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    data = json.loads(args.input.read_text(encoding="utf-8"))
    result = analyze(data["rows"], data["cycles"], data["seeds"], data["lengths"])
    if "checkpoints" in data:
        checks = data["checkpoints"]
        result["gates"] = [dict(ps=c["ps"], **convergence_gate(c)) for c in checks]
        result["first_passing_budget"] = first_passing_budget(checks)
    payload = json.dumps(result, indent=2, allow_nan=False)
    with args.output.open("x", encoding="utf-8") as stream:
        stream.write(payload + "\n")


if __name__ == "__main__":
    main()
