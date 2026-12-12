"""Synthetic JSON fixtures for the paired input parser. No simulation or GPU access."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

if __package__:
    from . import paired_input as adapter
    from .rbfe_metrics import analyze
else:
    import paired_input as adapter
    from rbfe_metrics import analyze


REFERENCE = dict(target="example", edge_id="toy", a="A", b="B", experimental=1,
                 mapping={"0": 0}, inputs={"complex": {"x": "first"}, "solvent": {"y": "second"}})


def fixture(seed=101, ps=1000):
    env = dict(simulated=False, platform="test", precision="test", plugin="test",
               openmm="test", code={"test": "test"}, packages={"test": "test"})
    settings = dict(simulate=False, quick=False, seed=seed, edge="toy", legs=["complex", "solvent"],
                    engines=["off", "on"], contexts="shared", windows=3, prod_ps=ps, equil_ps=100,
                    sample_ps=1, n_samples=ps, sample_steps=250, method="test")
    schedule = [0, 0.5, 1]
    plan = dict(n_windows=3, production_ps_actual=ps, contexts="shared")
    edge = dict(target="example", ligand_a=dict(name="A", exp_dg_kcal_mol=0),
                ligand_b=dict(name="B", exp_dg_kcal_mol=1), mapping=REFERENCE["mapping"])
    binding = dict(kind="fep_binding", environment=env, edge=edge,
                   legs={k: f"demo3_fep_{k}.json" for k in adapter.LEGS},
                   experiment=dict(ddg_bind_kcal_mol=1), legs_differ_in=[],
                   engines={k: dict(dg_complex_kcal_mol=3, dg_solvent_kcal_mol=4, dg_complex_sigma=0,
                                    dg_solvent_sigma=0, ddg_bind_kcal_mol=-1, ddg_bind_sigma=0)
                            for k in adapter.ENGINES})
    docs = {"binding": binding}
    for leg in adapter.LEGS:
        arms = {}
        for engine in adapter.ENGINES:
            windows = [dict(finite=True, disturbed=False, n_samples=ps, contexts="shared", **{"lambda": x})
                       for x in schedule]
            arms[engine] = dict(windows=windows, gpu_throttled=False, contexts="shared",
                                disturbed_windows=0, quiet_check_unavailable_windows=0,
                                dg_kcal_mol=3 if leg == "complex" else 4, ddg_kcal_mol=0)
        docs[leg] = dict(**plan, kind="fep_on_off", edge_id="toy", leg=leg, stage="complete",
                         run_id=f"test-{seed}-{ps}", environment=env, settings=settings, engines=arms,
                         system_source_files=REFERENCE["inputs"][leg],
                         temperature_k=300, pressure_bar=1, timestep_fs=4, production_ps=ps,
                         equilibration_ps=100, sample_ps=1, quiet_wait_budget_exhausted=False,
                         recorded_problems=[], lambdas=schedule, on_method="test",
                         comparison=dict(windows_excluded=[], n_windows_used=3, windows_used=list(range(3)),
                                         n_windows_quiet_check_unavailable=0),
                         hamiltonian_check_ok=True, hamiltonian_check_method="test",
                         hamiltonian_check=[{"lambda": x, "test": {"within_limits": True}} for x in schedule])
    return json.loads(json.dumps(docs))


def write_docs(root, docs, seed=101, ps=1000):
    run = root / f"seed_{seed}" / f"{ps}ps"
    run.mkdir(parents=True, exist_ok=True)
    for name, obj in docs.items():
        (run / f"demo3_fep_{name}.json").write_text(json.dumps(obj), encoding="utf-8")
    return run


class AdapterTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_matched_grid(self):
        for seed in [101, 202]:
            for ps in [1000, 5000]:
                write_docs(self.root, fixture(seed, ps), seed, ps)
        data = adapter.normalize(self.root, REFERENCE, [101, 202], [1000, 5000])
        self.assertEqual(len(data["rows"]), 8)
        self.assertNotIn(str(self.root), json.dumps(data))
        result = analyze(**data)
        self.assertEqual(len(result["paired_edges"]), 2)
        self.assertEqual(result["edges"][0]["mean"], -1)
        self.assertEqual(result["cycles"], [])

    def test_reject_inconsistent_or_incomplete_records(self):
        for path, value in [
            (["binding", "environment", "simulated"], True),
            (["complex", "environment", "simulated"], None),
            (["solvent", "settings", "simulate"], True),
            (["binding", "edge", "mapping"], {}),
            (["binding", "edge", "ligand_a", "name"], "B"),
            (["binding", "experiment", "ddg_bind_kcal_mol"], -1),
            (["binding", "engines", "on", "ddg_bind_kcal_mol"], 1),
            (["binding", "legs_differ_in"], ["settings.seed"]),
            (["solvent", "stage"], "sampling"),
            (["complex", "system_source_files"], {}),
            (["complex", "recorded_problems"], ["refused"]),
            (["solvent", "run_id"], "other"),
            (["complex", "hamiltonian_check_ok"], False),
            (["complex", "hamiltonian_check", 1, "test", "within_limits"], False),
            (["solvent", "engines", "off", "windows", 0, "disturbed"], True),
            (["complex", "engines", "off", "dg_kcal_mol"], float("nan")),
            (["complex", "engines", "on", "windows"], []),
            (["complex", "engines", "on", "gpu_throttled"], True),
            (["solvent", "settings", "seed"], 202),
            (["solvent", "production_ps_actual"], 5000),
        ]:
            with self.subTest(path=path):
                docs = fixture()
                obj = docs
                for key in path[:-1]:
                    obj = obj[key]
                obj[path[-1]] = value
                write_docs(self.root, docs)
                with self.assertRaises(ValueError):
                    adapter.normalize(self.root, REFERENCE, [101], [1000])

    def test_require_declared_grid_and_both_engines(self):
        docs = fixture()
        write_docs(self.root, docs)
        for seeds, lengths in [([101, 101], [1000]), ([101, 202], [1000]), ([101], [1000, 5000])]:
            with self.assertRaises(ValueError):
                adapter.normalize(self.root, REFERENCE, seeds, lengths)
        del docs["complex"]["engines"]["on"]
        write_docs(self.root, docs)
        with self.assertRaises(ValueError):
            adapter.normalize(self.root, REFERENCE, [101], [1000])

    def test_mixed_protocol_and_reference_rejected(self):
        write_docs(self.root, fixture())
        other = fixture(202)
        for leg in adapter.LEGS:
            other[leg]["temperature_k"] = 301
        write_docs(self.root, other, 202)
        with self.assertRaisesRegex(ValueError, "Mixed protocols"):
            adapter.normalize(self.root, REFERENCE, [101, 202], [1000])
        with self.assertRaisesRegex(ValueError, "Inconsistent energy"):
            adapter.normalize(self.root, dict(REFERENCE, experimental=-1), [101], [1000])
