"""Synthetic fixtures for testing the analysis logic on a CPU."""

import math
import unittest

if __package__:
    from .rbfe_metrics import analyze, convergence_gate, first_passing_budget
else:
    from rbfe_metrics import analyze, convergence_gate, first_passing_budget


SEEDS = [101, 202, 303]
CYCLE = [{"target": "T", "nodes": ["A", "B", "C"]}]


def rows(seeds=SEEDS):
    return [
        dict(target="T", a=a, b=b, engine=engine, ps=100, seed=seed,
             ddg=value, experimental=value, valid=True, simulated=False)
        for a, b, value in [("A", "B", 1), ("B", "C", 2), ("A", "C", 3)]
        for engine in ("off", "on")
        for seed in seeds
    ]


def check(**changes):
    base = dict(ps=5000, elapsed_s=90, complete=True, hamiltonian_ok=True,
                min_overlap=0.03, min_ess=50, max_abs_change=0.5, max_sem=0.5,
                max_abs_closure=1.0, max_abs_ci95=0.49)
    return {**base, **changes}


class StatisticsTests(unittest.TestCase):
    def test_original_off_only_cycle(self):
        data = [row for row in rows() if row["engine"] == "off"]
        result = analyze(data, CYCLE, SEEDS, [100])
        self.assertEqual(result["cycles"][0]["residual"], 0)
        self.assertEqual(result["rmse"][0]["rmse"], 0)
        self.assertEqual(result["matched_rmse"][0]["n"], 0)
        self.assertIsNone(result["matched_rmse"][0]["off"])
        data[0]["simulated"] = True
        self.assertEqual(analyze(data, CYCLE, SEEDS, [100])["cycles"], [])

    def test_signed_reverse_cycle(self):
        data = rows()
        for row in data:
            if row["a"] == "A" and row["b"] == "C":
                row["ddg"] = 3.25
        reverse = {"target": "T", "nodes": ["A", "C", "B"]}
        out = analyze(data, CYCLE + [reverse], SEEDS, [100])
        self.assertEqual([c["residual"] for c in out["cycles"]], [-0.25, -0.25, 0.25, 0.25])

    def test_seed_alignment_and_student_t(self):
        data = rows()[:6]
        for r, value in zip(data, [1, 10, 100, 1.0, 10.1, 100.2]):
            r["ddg"] = value
        data[3:] = reversed(data[3:])
        pair = analyze(data, [], SEEDS, [100])["paired_edges"][0]
        self.assertAlmostEqual(pair["mean_on_minus_off"], 0.1)
        half_width = 4.30265273 * 0.1 / math.sqrt(3)
        self.assertAlmostEqual(pair["ci95"][0], 0.1 - half_width)
        self.assertAlmostEqual(pair["ci95"][1], 0.1 + half_width)
        self.assertTrue(pair["within_margin"])

    def test_incomplete_pair_cannot_change_matched_rmse(self):
        data = rows()
        data[0]["ddg"] = 30
        data[3]["valid"] = False
        data[6]["simulated"] = True
        data[-1]["ddg"] += 3
        out = analyze(data, CYCLE, SEEDS, [100])
        self.assertEqual(len(out["excluded"]), 2)
        self.assertEqual(len(out["paired_edges"]), 1)
        self.assertFalse(out["paired_edges"][0]["within_margin"])
        paired = out["matched_rmse"][0]
        self.assertEqual((paired["n"], paired["observed_edges"]), (1, 3))
        self.assertEqual((paired["on"], paired["off"]), (1, 0))
        self.assertEqual(out["cycles"], [])

    def test_single_seed_and_zero_variance(self):
        data = [row for row in rows() if row["seed"] == 101]
        out = analyze(data, CYCLE, [101], [100])
        self.assertIsNone(out["edges"][0]["sd"])
        self.assertIsNone(out["edges"][0]["sem"])
        self.assertIsNone(out["paired_edges"][0]["ci95"])
        self.assertIsNone(analyze(rows(), [], SEEDS, [100])["paired_edges"][0]["within_margin"])

    def test_bootstrap_fixed_edges_and_direction(self):
        seeds = [1, 2, 3, 4, 5]
        data = rows(seeds)
        for row in data:
            if row["engine"] == "on":
                row["ddg"] += row["seed"]
        result = analyze(data, [], seeds, [100])["matched_rmse"][0]
        self.assertEqual(result["delta_on_minus_off"], 3)
        low, high = result["delta_ci95"]
        self.assertTrue(1 <= low < 3 < high <= 5)
        # One incomplete edge is excluded. Duplicating a perfectly correlated
        # edge adds no independent information to the bootstrap distribution.
        data[0]["valid"] = False
        data[1]["ddg"] = 100
        smaller = analyze(data[::-1], [], seeds[::-1], [100])["matched_rmse"][0]
        self.assertEqual(smaller["n"], 2)
        for previous, current in zip(result["delta_ci95"], smaller["delta_ci95"]):
            self.assertAlmostEqual(previous, current)
        for row in data:
            row["engine"] = "off" if row["engine"] == "on" else "on"
        reverse = analyze(data, [], seeds, [100])["matched_rmse"][0]
        self.assertAlmostEqual(reverse["delta_ci95"][0], -high)
        self.assertAlmostEqual(reverse["delta_ci95"][1], -low)

    def test_bootstrap_preserves_seed_blocks_and_handles_degeneracy(self):
        seeds = [1, 2, 3, 4, 5]
        data = rows(seeds)
        for row in data:
            # Each paired replicate swaps the errors of AB and BC between
            # engines. Their RMSEs remain identical under joint resampling.
            if row["b"] == "B" and row["engine"] == "on":
                row["ddg"] += row["seed"]
            if row["a"] == "B" and row["engine"] == "off":
                row["ddg"] += row["seed"]
        result = analyze(data, [], seeds, [100])["matched_rmse"][0]
        self.assertEqual(result["delta_on_minus_off"], 0)
        self.assertIsNone(result["delta_ci95"])
        pilot = rows()
        pilot[0]["ddg"] += 1
        self.assertIsNone(analyze(pilot, [], SEEDS, [100])["matched_rmse"][0]["delta_ci95"])

    def test_missing_or_invalid_data(self):
        out = analyze(rows()[1:], [], SEEDS, [100])
        self.assertEqual(out["excluded"][0]["missing_valid_seeds"], [101])
        for change in (dict(ddg=float("nan")), dict(experimental=4), dict(seed=8),
                       dict(engine="unknown"), dict(ps=200), dict(ddg=True)):
            data = rows()
            data[3].update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                analyze(data, [], SEEDS, [100])

    def test_duplicates_fail_even_if_flagged(self):
        data = rows()
        data.insert(0, dict(data[0], simulated=True))
        with self.assertRaises(ValueError):
            analyze(data, [], SEEDS, [100])
        with self.assertRaises(ValueError):
            analyze(rows(), [], SEEDS + [101], [100])


class GateTests(unittest.TestCase):
    def test_limits_and_missing_values(self):
        self.assertTrue(convergence_gate(check())["passed"])
        for key, value in dict(min_overlap=0.029, min_ess=49, max_abs_change=0.51,
                               max_abs_ci95=0.5, max_abs_closure=1.01, max_sem=0.501,
                               hamiltonian_ok=False, complete=False).items():
            with self.subTest(key=key):
                self.assertEqual(convergence_gate(check(**{key: value}))["failed"], [key])
                self.assertEqual(convergence_gate(check(**{key: None}))["missing"], [key])

    def test_time_to_first_observed_pass(self):
        stage1 = check(ps=1000, elapsed_s=18, max_abs_change=None)
        stage3 = check(ps=10000, elapsed_s=240)
        self.assertEqual(first_passing_budget([stage3, stage1, check()]),
                         dict(status="reached", ps=5000, elapsed_s=90))
        self.assertIsNone(first_passing_budget([stage1])["elapsed_s"])
        self.assertEqual(first_passing_budget([])["status"], "no_observed_pass")
        self.assertEqual(first_passing_budget([check(elapsed_s=None), stage3])["status"],
                         "missing_time")
        with self.assertRaises(ValueError):
            first_passing_budget([stage1, check(elapsed_s=11)])
        with self.assertRaises(ValueError):
            first_passing_budget([check(), check()])


if __name__ == "__main__":
    unittest.main()
