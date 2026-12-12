# OpenMM × cuPotential · RBFE validation

[Explore the study and sampling calculator](https://tianjingsteve123.github.io/digital-biology/rbfe/) · [Download the standalone page](protocol.html) · [Single-edge sampler](../demo3_fep_on_off.py)

**Status** — The analysis and paired importer have synthetic CPU tests. New ligand maps, the general OpenFE complex builder, multi-edge scheduling and GPU validation remain pending. This directory contains no measured cuPotential results. Keep all real inputs, outputs and reports private. See the [project disclosure rules](../README.md#licence).

## What the study measures

1. **Numerical correctness.** Compare energies and forces at matched coordinates for each edge and λ state. Retain the original Hamiltonian checks. Estimate the paired ON − OFF difference in relative binding free energy (RBFE).
2. **Scientific accuracy.** Estimate both legs with MBAR. Use ΔΔG(A → B) = ΔG(complex) − ΔG(solvent) and the experimental convention G(B) − G(A). Report RMSE against experiment on the same complete edges, uncertainty across seeds and signed cycle residuals. Systematic error can cancel around a cycle.
3. **Time to solution.** Measure sampling time from Context setup through JIT, warm-up, dynamics and energy re-evaluation. Track full elapsed time from system preparation through equilibration, MBAR, retries and reporting. Separately report cumulative elapsed time to the first qualifying budget. Prespecify the experimental accuracy target and convergence rules before comparing engines. Treat an unmet target as censored.

### Study design

Keep **TYK2 ejm_31 → ejm_42** as the frozen regression. Preserve the starting coordinates, charges, mapping and experimental references. Keep independent windows, shared Contexts, per-window controls, interference checks and window-level restart. Validate any rebuilt system against this baseline separately.

Before inspecting predictions, register 6–8 charge-preserving TYK2 edges from [OpenFE Benchmarks](https://github.com/OpenFreeEnergy/openfe-benchmarks) with at least two independent cycles. Record ligand IDs, input fingerprints, atom maps, signed references, seeds and exclusion criteria. Validate the new complex and solvent builder before expanding to CDK2 and then PTP1B. Use a separate protocol for the [OpenFF 2.3.0 and OPC3 reference](https://zenodo.org/records/22753610).

| Proposed stage | Edges | Seeds | λ windows | ns per window |
| --- | ---: | ---: | ---: | ---: |
| Smoke test | 1 | 1 | 11 | 0.1 |
| Pilot | 6 | 3 | 11 | 1 |
| Convergence I | 6 | 3 | 11 | 5 |
| Convergence II | 6 | 3 | 11 | 10 |
| Extended | 6 | 5 | 11 | 20 |
| Cross-target | 24 | 5 | 11–22 | 10–20 |

The 5 ns plan has 6 × 3 × 11 × 2 legs × 2 engines = **792 window jobs** or **3.96 µs of production sampling**. This excludes equilibration and retries. Measure GPU wall time separately. Use a fresh directory per budget. Window checkpoints resume interrupted runs at the original budget. They cannot extend a 5 ns trajectory to 10 ns. If overlap is poor, reassess the λ schedule and report any protocol change.

## Local regression

The proposed Linux x86-64 baseline uses Python 3.12, OpenMM 8.4.x, nv-openmm-plugin 0.3.5, mixed precision, Sage 2.2.1 and TIP3P. Check the [installation requirements](https://docs.nvidia.com/cuda/cupotential/install) and [plugin changelog](https://docs.nvidia.com/cuda/cupotential/changelog/openmm). Record the exact OpenFE and PyMBAR versions and verify compatibility before sampling.

From the parent project directory, check the environment. The optional simulator smoke test uses benzene → toluene. The simulator lacks the expression tail correction needed by the TYK2 ON path.

```bash
nvidia-smi
python check_env.py
python -m pip check
python -m pip show nv-openmm-plugin openmm openfe pymbar
python demo3_fep_on_off.py --edge benzene_toluene --simulate --quick
```

On a compatible GPU, the following example runs the existing single-edge regression at 1 ns per window. Use a dedicated private directory. Keep the same seed list for paired comparisons. Inspect any nonzero exit status before continuing.

```bash
umask 077
root="$HOME/results_rbfe_private/tyk2"
for seed in 101 202 303; do
  python demo3_fep_on_off.py --edge tyk2 --legs complex,solvent \
    --engines off,on --contexts shared --windows 11 --equil-ps 100 \
    --prod-ps 1000 --sample-ps 1 --seed "$seed" \
    --out "$root/seed_${seed}/1000ps" || break
done
```

## Local statistics

This module summarizes directed relative binding free energy estimates computed elsewhere. It runs locally with Python 3.10+, NumPy and SciPy. The tests use synthetic fixtures. Keep real inputs and outputs in a private directory outside the checkout.

## Run the analysis

From this directory, install SciPy in the analysis environment, run the CPU tests, then supply a normalized input file. The output path must be new.

```bash
python -m pip install numpy scipy
python -B -m unittest -v
umask 077
python rbfe_metrics.py /private/path/input.json /private/path/summary.json
```

From the parent directory, run `python -B -m unittest discover -s rbfe -v` or `python -m pytest rbfe` if pytest is installed.

## Input contract

Use one JSON object per protocol. Prepare one row per edge, engine, sampling budget and seed after estimating both legs. The caller computes ΔΔG(A→B) as ΔG(complex) − ΔG(solvent), aligns the experimental sign and assigns quality flags. For the frozen TYK2 edge, use the importer below on completed leg and binding summaries. Other protocols need their own normalization.

| Key | Required content |
| --- | --- |
| `seeds` | Unique nonnegative integers expected for every group |
| `lengths` | Unique positive integers in ps of production per window |
| `rows` | Array of objects with the fields below |
| `cycles` | Array of objects with `target` and ordered `nodes`, e.g. `["A","B","C"]`. The closing edge is implicit. Use an empty array to skip cycles. |
| `checkpoints` | Optional array of externally aggregated diagnostics for one predefined comparison, described below |

Each row requires string identifiers `target`, `a`, `b`, an `engine` of `"on"` or `"off"`, integers `ps` and `seed`, numeric `ddg` and `experimental` in kcal/mol, and Boolean `valid` and `simulated`. Only explicit `valid=true` and `simulated=false` qualify. Duplicate identities, inconsistent reference values and unexpected seeds or lengths raise errors. Supply the same directed edge orientation for both engines.

### Import one paired regression

The importer reads completed local summaries for one directed edge and a single protocol. Prepare a private reference manifest before evaluating the runs. Use independently verified ligand identities, signed experimental ΔΔG, a mapping from A to B and the expected source fingerprints for each leg. Keep it outside the repository. These example values are synthetic.

```json
{
  "target": "example",
  "edge_id": "toy",
  "a": "A",
  "b": "B",
  "experimental": 1,
  "mapping": {"0": 0},
  "inputs": {
    "complex": {"x": "first"},
    "solvent": {"y": "second"}
  }
}
```

Each `inputs` entry must match the corresponding `system_source_files` dictionary. Use the sampler's edge identifier for `edge_id`. From the analysis directory, run the following commands with a verified local manifest and new output paths.

```bash
umask 077
root="$HOME/results_rbfe_private/tyk2"
python paired_input.py "$root" "$root/reference.json" "$root/input.json" --seeds 101 202 303 --lengths 1000
python rbfe_metrics.py "$root/input.json" "$root/summary.json"
```

For every declared seed and budget, the importer expects `demo3_fep_binding.json`, `demo3_fep_complex.json` and `demo3_fep_solvent.json` under `seed_<seed>/<ps>ps/`. Use complex then solvent and OFF then ON in the same invocation. Analyze shared and per-window Contexts in separate batches.

The importer checks the local reference, recorded settings, window coverage, Hamiltonian and interference flags, and the binding estimate against both legs. It rejects a grid with a missing or inconsistent record. It relies on recorded metadata and does not rerun MBAR. Tests use synthetic data. A single edge cannot establish cycle closure.

## Interpretation

The Python entry point remains `analyze(rows, cycles, seeds, lengths)`.

- `edges` contains complete groups, sample SD, SEM and signed error. A single seed yields null SD and SEM. `excluded` lists missing valid seeds in observed groups.
- `rmse` summarizes each engine independently. Compare engines with `matched_rmse`, which weights each shared, complete edge equally. Check `n` against the preregistered network. A wholly absent edge cannot be recovered from the rows.
- `paired_edges` reports mean ON − OFF and a two-sided 95% Student t interval over matched seed differences. `within_margin` requires the entire interval strictly inside ±0.5 kcal/mol. A single pair or zero sample variance yields null for both interval and decision. This descriptive check assumes independent, approximately normal paired differences. It provides no network-wide multiplicity adjustment or experimental uncertainty propagation.
- `cycles` sums directed edge means. Traversing a stored edge in reverse changes its sign. Missing edges suppress the cycle. Compare closure residuals alongside experimental errors.

### Paired RMSE uncertainty

For each target and budget, `matched_rmse.delta_on_minus_off` is RMSE(ON) − RMSE(OFF). A negative estimate favors ON. The conditional 95% percentile interval `delta_ci95` uses 10,000 bootstrap draws with NumPy RNG seed 0. Each draw samples whole seed blocks with replacement, using the same multiplicities for all edges and both engines. It recomputes edge means and both RMSEs while holding the matched network and experimental references fixed.

This requires independent, exchangeable seed blocks and meaningful pairing across engines. A shared seed label alone cannot establish that design. The interval addresses replicate variability on these edges only. It excludes uncertainty about experimental values and generalization to other ligands. Fewer than five blocks, an empty intersection or a degenerate interval yields null. Five is a reporting floor for this tool. Small-sample intervals remain exploratory.

## Optional convergence screen

Each checkpoint includes `ps` and cumulative `elapsed_s` from the start of the workflow, including preparation and retries. Use one record per increasing budget. Independent runs require accounting for the cost of earlier runs. Supply the following proposed engineering thresholds across the full comparison set.

| Diagnostic | Passing condition |
| --- | --- |
| `complete` | All planned edges, engines, seeds, cycles and checks present |
| `hamiltonian_ok` | All Hamiltonian checks passed |
| `min_overlap` | Minimum adjacent-state overlap ≥ 0.03 |
| `min_ess` | Minimum effective sample count per state ≥ 50 |
| `max_abs_change` | Maximum absolute ΔΔG change since the preceding budget ≤ 0.5 kcal/mol |
| `max_sem` | Maximum edge SEM ≤ 0.5 kcal/mol |
| `max_abs_closure` | Maximum absolute cycle residual ≤ 1 kcal/mol |
| `max_abs_ci95` | Largest absolute endpoint across all paired intervals < 0.5 kcal/mol |

Use Boolean values for the first two fields and nonnegative numbers for the rest. Supply null if any required contributing measurement is missing, including a previous budget or a paired interval. `convergence_gate(check)` flags missing and failed checks separately. `first_passing_budget(checkpoints)` returns the earliest observed pass. A missing clock produces `missing_time`. A series without a pass produces `no_observed_pass` and a null elapsed time. The module relies on caller-supplied diagnostics and cannot certify convergence from edge means alone.
