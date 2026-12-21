"""Read completed paired leg estimates using a locally supplied reference manifest."""

import argparse
import json
import math
from pathlib import Path


LEGS = ("complex", "solvent")
ENGINES = ("off", "on")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def number(value):
    require(type(value) in (float, int) and math.isfinite(value), "Expected a finite number")
    return value


def consistent(value, expected):
    require(math.isclose(number(value), expected, rel_tol=1e-10, abs_tol=1e-9),
            "Inconsistent energy or duration")


def check_metadata(doc, reference, seed, ps, leg):
    require(doc["leg"] == leg and doc["stage"] == "complete" and doc["run_id"] and
            doc["kind"] == "fep_on_off", "Incomplete or incorrect leg")
    require(doc["system_source_files"] == reference["inputs"][leg] and
            doc["system_source_files"] and all(doc["system_source_files"].values()),
            "Input identity differs from the local manifest")
    settings = doc["settings"]
    env = doc["environment"]
    require(settings["simulate"] is env["simulated"] is False and settings["quick"] is False,
            "Only production records are eligible")
    require(settings["seed"] == seed and type(settings["seed"]) is int and
            settings["prod_ps"] == doc["production_ps"] == ps and
            settings["edge"] == doc["edge_id"] == reference["edge_id"] and
            settings["legs"] == list(LEGS) and settings["engines"] == list(ENGINES),
            "Run does not match the declared plan")
    consistent(doc["production_ps_actual"], ps)
    schedule = [number(x) for x in doc["lambdas"]]
    count = len(schedule)
    require(count == settings["windows"] == doc["n_windows"] and count >= 2 and
            schedule[0] == 0 and schedule[-1] == 1 and all(a < b for a, b in zip(schedule, schedule[1:])),
            "Invalid lambda schedule")
    require(settings["contexts"] == doc["contexts"] and settings["n_samples"] > 0 and
            settings["sample_ps"] == doc["sample_ps"] and settings["equil_ps"] == doc["equilibration_ps"],
            "Invalid sampling plan")
    consistent(number(settings["sample_steps"]) * number(doc["timestep_fs"]) * settings["n_samples"],
               ps * 1000)
    require(doc["hamiltonian_check_ok"] is True and not doc.get("hamiltonian_check_errors") and
            doc["recorded_problems"] == [] and doc["quiet_wait_budget_exhausted"] is False,
            "Failed quality checks")
    method = settings["method"]
    require(doc["hamiltonian_check_method"] == doc["on_method"] == method, "Method mismatch")
    for lam, check in zip(schedule, doc["hamiltonian_check"], strict=True):
        require(check["lambda"] == lam and check[method]["within_limits"] is True,
                "Failed Hamiltonian state")
    comparison = doc["comparison"]
    require(comparison["windows_excluded"] == [] and comparison["windows_used"] == list(range(count))
            and comparison["n_windows_quiet_check_unavailable"] == 0 and not comparison.get("void_reason")
            and not (comparison.get("time_to_solution") or {}).get("void_reason"), "Flagged comparison")
    require(set(doc["engines"]) == set(ENGINES), "Both engines are required")
    for arm in doc["engines"].values():
        require(arm["contexts"] == doc["contexts"] and arm["gpu_throttled"] is False and
                arm["disturbed_windows"] == arm["quiet_check_unavailable_windows"] == 0,
                "Flagged engine")
        for lam, window in zip(schedule, arm["windows"], strict=True):
            require(window["lambda"] == lam and window["finite"] is True and
                    window["disturbed"] is False and window["n_samples"] == settings["n_samples"]
                    and window["contexts"] == doc["contexts"], "Incomplete or flagged window")
    # Match the recorded settings and software across the grid. Run-specific values can vary.
    config = {k: v for k, v in settings.items() if k not in ("seed", "prod_ps", "n_samples", "reproduce")}
    software = {key: env[key] for key in ("platform", "precision", "openmm", "plugin", "packages", "code")}
    return config, software, schedule, doc["temperature_k"], doc["pressure_bar"], doc["timestep_fs"]


def read_pair(directory, reference, seed, ps):
    require(not (directory / "demo3_fep.running").exists(), "Run in progress")
    binding = read(directory / "demo3_fep_binding.json")
    names = {leg: f"demo3_fep_{leg}.json" for leg in LEGS}
    require(binding["kind"] == "fep_binding" and binding["legs"] == names and
            binding["legs_differ_in"] == [] and set(binding["engines"]) == set(ENGINES)
            and binding["environment"]["simulated"] is False, "Invalid binding record")
    edge = binding["edge"]
    require(edge["target"] == reference["target"] and edge["ligand_a"]["name"] == reference["a"]
            and edge["ligand_b"]["name"] == reference["b"] and edge["mapping"]
            and edge["mapping"] == reference["mapping"], "Unexpected transformation")
    experimental = number(reference["experimental"])
    consistent(binding["experiment"]["ddg_bind_kcal_mol"], experimental)
    consistent(number(edge["ligand_b"]["exp_dg_kcal_mol"]) - number(edge["ligand_a"]["exp_dg_kcal_mol"]),
               experimental)
    legs = {leg: read(directory / name) for leg, name in names.items()}
    protocols = [check_metadata(doc, reference, seed, ps, leg) for leg, doc in legs.items()]
    require(protocols[0] == protocols[1] and legs["complex"]["run_id"] == legs["solvent"]["run_id"],
            "Mismatched legs")
    require(all(binding["environment"][k] == v for k, v in protocols[0][1].items()),
            "Mismatched binding environment")
    rows = []
    for engine in ENGINES:
        summary = binding["engines"][engine]
        for leg, doc in legs.items():
            arm = doc["engines"][engine]
            consistent(summary[f"dg_{leg}_kcal_mol"], number(arm["dg_kcal_mol"]))
            require(number(arm["ddg_kcal_mol"]) >= 0, "Negative uncertainty")
            consistent(summary[f"dg_{leg}_sigma"], arm["ddg_kcal_mol"])
        ddg = summary["dg_complex_kcal_mol"] - summary["dg_solvent_kcal_mol"]
        consistent(summary["ddg_bind_kcal_mol"], ddg)
        consistent(summary["ddg_bind_sigma"], math.hypot(summary["dg_complex_sigma"],
                                                         summary["dg_solvent_sigma"]))
        rows.append(dict(target=reference["target"], a=reference["a"], b=reference["b"],
                         engine=engine, seed=seed, ps=ps, ddg=ddg, experimental=experimental,
                         valid=True, simulated=False))
    return rows, protocols[0]


def normalize(root, reference, seeds, lengths):
    for plan, minimum in ((seeds, 0), (lengths, 1)):
        require(plan and len(set(plan)) == len(plan) and all(type(n) is int and n >= minimum for n in plan),
                "Declare unique nonnegative seeds and positive budgets")
    rows, protocol = [], None
    for seed in seeds:
        for ps in lengths:
            try:
                pair, current = read_pair(root / f"seed_{seed}" / f"{ps}ps", reference, seed, ps)
            except (KeyError, TypeError, AttributeError, ValueError, OSError, OverflowError) as exc:
                raise ValueError(f"Rejected seed {seed}, {ps} ps ({exc})") from exc
            require(protocol is None or current == protocol, "Mixed protocols across runs")
            protocol = current
            rows.extend(pair)
    return dict(seeds=seeds, lengths=lengths, rows=rows, cycles=[])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seeds", nargs="+", type=int, required=True)
    parser.add_argument("--lengths", nargs="+", type=int, required=True)
    args = parser.parse_args()
    payload = normalize(args.root, read(args.reference), args.seeds, args.lengths)
    with args.output.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(payload, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
