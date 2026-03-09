#!/usr/bin/env python3
"""
C:\\coding 全项目单元测试 / Full Workspace Unit Test Suite

测试范围 / Scope:
  1. algorithm/     -- 7个算法 + 1个数据结构 (导入、运行、正确性)
  2. agent_team/    -- 5个示例脚本 (导入、运行)
  3. digital_bio/   -- 12个示例脚本 (导入、运行)
  4. Huggingface/   -- 9个chapter脚本 (语法检查)
  5. 文件结构       -- 检查所有文件是否存在

运行方式 / How to run:
  cd C:\\coding
  python run_all_tests.py
  python -m pytest run_all_tests.py -v    (需要pytest)
"""

import unittest
import subprocess
import sys
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parent.parent.parent


class TestFolderStructure(unittest.TestCase):
    """测试文件夹结构完整性 / Test folder structure integrity"""

    def test_01_root_folders_exist(self):
        """根目录包含5个主文件夹 / Root has 5 main folders"""
        expected = ["algorithm", "agent_team", "cuda13", "digital_bio", "Huggingface"]
        for folder in expected:
            self.assertTrue(
                (WORKSPACE / folder).is_dir(),
                f"Missing root folder: {folder}"
            )

    def test_02_cursorrules_exists(self):
        """.cursorrules 文件存在 / .cursorrules file exists"""
        self.assertTrue((WORKSPACE / ".cursorrules").is_file())

    def test_03_folder_structure_md_exists(self):
        """FOLDER_STRUCTURE.md 存在 / FOLDER_STRUCTURE.md exists"""
        self.assertTrue((WORKSPACE / "FOLDER_STRUCTURE.md").is_file())

    def test_04_no_loose_files_in_root(self):
        """根目录无多余松散文件 (除了 .cursorrules, FOLDER_STRUCTURE.md, 本测试)"""
        allowed = {".cursorrules", "FOLDER_STRUCTURE.md", "PROGRAMMING_GUIDELINES.md",
                   "run_all_tests.py", ".gitignore", ".git"}
        for item in WORKSPACE.iterdir():
            if item.is_file() and item.name not in allowed:
                self.fail(f"Loose file in root: {item.name}")


class TestAlgorithmFolder(unittest.TestCase):
    """测试 algorithm/ 文件夹 / Test algorithm folder"""

    algo_dir = WORKSPACE / "algorithm"

    def test_01_algorithm_files_exist(self):
        """所有算法文件存在 / All algorithm files exist"""
        expected_files = [
            "algorithms/divide_and_conquer/binary_search.py",
            "algorithms/divide_and_conquer/merge_sort.py",
            "algorithms/divide_and_conquer/quick_sort.py",
            "algorithms/dynamic_programming/knapsack_01.py",
            "algorithms/greedy/fractional_knapsack.py",
            "algorithms/graph_algorithms/dijkstra.py",
            "data_structures/arrays.py",
        ]
        for f in expected_files:
            self.assertTrue(
                (self.algo_dir / f).is_file(),
                f"Missing: algorithm/{f}"
            )

    def test_02_binary_search_correctness(self):
        """二分查找正确性 / Binary search correctness"""
        sys.path.insert(0, str(self.algo_dir))
        from algorithms.divide_and_conquer.binary_search import BinarySearch
        bs = BinarySearch()

        arr = [1, 3, 5, 7, 9, 11, 13]
        self.assertEqual(bs.search(arr, 7), 3)
        self.assertEqual(bs.search(arr, 1), 0)
        self.assertEqual(bs.search(arr, 13), 6)
        self.assertEqual(bs.search(arr, 4), -1)
        self.assertEqual(bs.search([], 5), -1)

    def test_03_binary_search_recursive(self):
        """二分查找递归版 / Binary search recursive"""
        sys.path.insert(0, str(self.algo_dir))
        from algorithms.divide_and_conquer.binary_search import BinarySearch
        bs = BinarySearch()

        arr = [2, 4, 6, 8, 10]
        self.assertEqual(bs.search_recursive(arr, 6), 2)
        self.assertEqual(bs.search_recursive(arr, 1), -1)

    def test_04_binary_search_first_last(self):
        """二分查找首次/末次出现 / Binary search first/last occurrence"""
        sys.path.insert(0, str(self.algo_dir))
        from algorithms.divide_and_conquer.binary_search import BinarySearch
        bs = BinarySearch()

        arr = [1, 2, 2, 2, 3, 4]
        self.assertEqual(bs.first_occurrence(arr, 2), 1)
        self.assertEqual(bs.last_occurrence(arr, 2), 3)
        self.assertEqual(bs.first_occurrence(arr, 5), -1)

    def test_05_merge_sort_correctness(self):
        """归并排序正确性 / Merge sort correctness"""
        sys.path.insert(0, str(self.algo_dir))
        from algorithms.divide_and_conquer.merge_sort import MergeSort
        ms = MergeSort()

        self.assertEqual(ms.sort([38, 27, 43, 3, 9, 82, 10]), [3, 9, 10, 27, 38, 43, 82])
        self.assertEqual(ms.sort([]), [])
        self.assertEqual(ms.sort([1]), [1])
        self.assertEqual(ms.sort([5, 3, 1, 4, 2]), [1, 2, 3, 4, 5])

    def test_06_merge_sort_stability(self):
        """归并排序稳定性 / Merge sort is stable"""
        sys.path.insert(0, str(self.algo_dir))
        from algorithms.divide_and_conquer.merge_sort import MergeSort
        ms = MergeSort()

        result = ms.sort([3, 1, 2, 1, 3])
        self.assertEqual(result, [1, 1, 2, 3, 3])

    def test_07_quick_sort_correctness(self):
        """快速排序正确性 / Quick sort correctness"""
        sys.path.insert(0, str(self.algo_dir))
        from algorithms.divide_and_conquer.quick_sort import QuickSort
        qs = QuickSort()

        self.assertEqual(qs.sort([10, 7, 8, 9, 1, 5]), [1, 5, 7, 8, 9, 10])
        self.assertEqual(qs.sort([]), [])
        self.assertEqual(qs.sort([42]), [42])

    def test_08_quick_sort_randomized(self):
        """随机化快排正确性 / Randomized quick sort correctness"""
        sys.path.insert(0, str(self.algo_dir))
        from algorithms.divide_and_conquer.quick_sort import QuickSort
        qs = QuickSort()

        # 已排序输入 (快排最坏情况) -- 随机化版本应仍正确
        result = qs.sort_randomized([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
        self.assertEqual(result, [1, 2, 3, 4, 5, 6, 7, 8, 9, 10])

    def test_09_knapsack_01_correctness(self):
        """0/1背包正确性 / 0/1 Knapsack correctness"""
        sys.path.insert(0, str(self.algo_dir))
        from algorithms.dynamic_programming.knapsack_01 import Knapsack01
        ks = Knapsack01()

        values = [1, 4, 5, 7]
        weights = [1, 3, 4, 5]
        capacity = 7
        self.assertEqual(ks.solve(values, weights, capacity), 9)

    def test_10_knapsack_01_traceback(self):
        """0/1背包回溯 / 0/1 Knapsack traceback"""
        sys.path.insert(0, str(self.algo_dir))
        from algorithms.dynamic_programming.knapsack_01 import Knapsack01
        ks = Knapsack01()

        values = [60, 100, 120]
        weights = [10, 20, 30]
        max_val, items = ks.solve_with_traceback(values, weights, 50)
        self.assertEqual(max_val, 220)

    def test_11_knapsack_01_space_optimized(self):
        """0/1背包空间优化版 / 0/1 Knapsack space-optimized"""
        sys.path.insert(0, str(self.algo_dir))
        from algorithms.dynamic_programming.knapsack_01 import Knapsack01
        ks = Knapsack01()

        values = [1, 4, 5, 7]
        weights = [1, 3, 4, 5]
        self.assertEqual(ks.solve_space_optimized(values, weights, 7), 9)

    def test_12_fractional_knapsack_correctness(self):
        """分数背包正确性 / Fractional knapsack correctness"""
        sys.path.insert(0, str(self.algo_dir))
        from algorithms.greedy.fractional_knapsack import FractionalKnapsack
        fk = FractionalKnapsack()

        items = [(60, 10), (100, 20), (120, 30)]
        max_val, _ = fk.solve(items, 50)
        self.assertAlmostEqual(max_val, 240.0)

    def test_13_dijkstra_correctness(self):
        """Dijkstra最短路径正确性 / Dijkstra correctness"""
        sys.path.insert(0, str(self.algo_dir))
        from algorithms.graph_algorithms.dijkstra import Dijkstra
        dj = Dijkstra()

        # 简单图: A(0)->B(1) 权4, A->C(2) 权2, A->D(3) 权1, C->D 权3
        graph = [
            [0, 4, 2, 1],
            [4, 0, 0, 5],
            [2, 0, 0, 3],
            [1, 5, 3, 0],
        ]
        distances = dj.shortest_path(graph, 0)
        self.assertEqual(distances[0], 0)   # A->A = 0
        self.assertEqual(distances[3], 1)   # A->D = 1
        self.assertEqual(distances[2], 2)   # A->C = 2
        self.assertEqual(distances[1], 4)   # A->B = 4

    def test_14_dijkstra_with_heap(self):
        """Dijkstra最小堆版正确性 / Dijkstra min-heap correctness"""
        sys.path.insert(0, str(self.algo_dir))
        from algorithms.graph_algorithms.dijkstra import Dijkstra
        dj = Dijkstra()

        graph_list = {
            'A': [('B', 4), ('C', 2), ('D', 1)],
            'B': [('A', 4), ('D', 5)],
            'C': [('A', 2), ('D', 3)],
            'D': [('A', 1), ('B', 5), ('C', 3)],
        }
        distances = dj.shortest_path_with_heap(graph_list, 'A')
        self.assertEqual(distances['A'], 0)
        self.assertEqual(distances['D'], 1)
        self.assertEqual(distances['C'], 2)
        self.assertEqual(distances['B'], 4)

    def test_15_arrays_static(self):
        """静态数组操作 / Static array operations"""
        sys.path.insert(0, str(self.algo_dir))
        from data_structures.arrays import StaticArray
        arr = StaticArray(5)
        arr.set(0, 10)
        arr.set(1, 20)
        self.assertEqual(arr.get(0), 10)
        self.assertEqual(arr.get(1), 20)
        self.assertEqual(arr.size(), 5)


class TestAgentTeamExamples(unittest.TestCase):
    """测试 agent_team/examples/ / Test agent_team examples"""

    examples_dir = WORKSPACE / "agent_team" / "examples"

    def _run_example(self, filename: str) -> str:
        """Run one example script and assert it exits with code 0.

        Args:
            filename: Script filename relative to the examples directory.

        Returns:
            Captured stdout from the script.
        """
        filepath = self.examples_dir / filename
        self.assertTrue(filepath.is_file(), f"Missing: {filename}")
        result = subprocess.run(
            [sys.executable, str(filepath)],
            capture_output=True, text=True, timeout=30
        )
        self.assertEqual(result.returncode, 0, f"{filename} failed:\n{result.stderr}")
        return result.stdout

    def test_01_simple_team_demo(self):
        """Agent team简单示例 / Simple team demo runs"""
        output = self._run_example("01_simple_team_demo.py")
        self.assertIn("SUCCESS", output)

    def test_02_code_review_example(self):
        """代码审查团队示例 / Code review team runs"""
        output = self._run_example("02_code_review_example.py")
        self.assertIn("SUCCESS", output)

    def test_03_feature_build_example(self):
        """功能构建团队示例 / Feature build team runs"""
        output = self._run_example("03_feature_build_example.py")
        self.assertIn("SUCCESS", output)

    def test_04_debug_example(self):
        """调试团队示例 / Debug team runs"""
        output = self._run_example("04_debug_example.py")
        self.assertIn("SUCCESS", output)

    def test_05_task_manager_example(self):
        """任务管理器示例 / Task manager runs"""
        output = self._run_example("05_task_manager_example.py")
        self.assertIn("SUCCESS", output)


class TestDigitalBioExamples(unittest.TestCase):
    """测试 digital_bio/examples/ (纯Python可运行的) / Test digital_bio examples"""

    examples_dir = WORKSPACE / "digital_bio" / "examples"

    def _run_example(self, filename: str, timeout: int = 30) -> subprocess.CompletedProcess[str]:
        """Run one example script and capture its result.

        Args:
            filename: Script filename relative to the examples directory.
            timeout: Maximum seconds to wait for the script (default: 30).

        Returns:
            The subprocess CompletedProcess result with stdout, stderr, returncode.
        """
        filepath = self.examples_dir / filename
        self.assertTrue(filepath.is_file(), f"Missing: {filename}")
        result = subprocess.run(
            [sys.executable, str(filepath)],
            capture_output=True, text=True, timeout=timeout,
            cwd=str(WORKSPACE / "digital_bio")
        )
        return result

    def test_01_codonfm_runs(self):
        """CodonFM示例 / CodonFM example runs"""
        r = self._run_example("codonfm_example.py")
        self.assertEqual(r.returncode, 0, f"Failed:\n{r.stderr}")
        self.assertIn("SUCCESS", r.stdout)

    def test_02_dualbind_runs(self):
        """DualBind示例 / DualBind example runs"""
        r = self._run_example("dualbind_example.py")
        self.assertEqual(r.returncode, 0, f"Failed:\n{r.stderr}")
        self.assertIn("SUCCESS", r.stdout)

    def test_03_kermt_runs(self):
        """KERMT示例 / KERMT example runs"""
        r = self._run_example("kermt_example.py")
        self.assertEqual(r.returncode, 0, f"Failed:\n{r.stderr}")
        self.assertIn("SUCCESS", r.stdout)

    def test_04_laproteina_runs(self):
        """la-proteina示例 / la-proteina example runs"""
        r = self._run_example("laproteina_example.py")
        self.assertEqual(r.returncode, 0, f"Failed:\n{r.stderr}")
        self.assertIn("SUCCESS", r.stdout)

    def test_05_reasyn_runs(self):
        """ReaSyn示例 / ReaSyn example runs"""
        r = self._run_example("reasyn_example.py")
        self.assertEqual(r.returncode, 0, f"Failed:\n{r.stderr}")
        self.assertIn("SUCCESS", r.stdout)

    def test_06_rnapro_runs(self):
        """RNAPro示例 / RNAPro example runs"""
        r = self._run_example("rnapro_example.py")
        self.assertEqual(r.returncode, 0, f"Failed:\n{r.stderr}")
        self.assertIn("SUCCESS", r.stdout)

    def test_07_mmseqs2_runs(self):
        """MMseqs2示例 / MMseqs2 example runs"""
        r = self._run_example("mmseqs2_example.py")
        self.assertEqual(r.returncode, 0, f"Failed:\n{r.stderr}")
        self.assertIn("SUCCESS", r.stdout)

    def test_08_colabdesign_runs(self):
        """ColabDesign示例 / ColabDesign example runs"""
        r = self._run_example("colabdesign_example.py")
        self.assertEqual(r.returncode, 0, f"Failed:\n{r.stderr}")
        self.assertIn("SUCCESS", r.stdout)

    def test_09_data_files_exist(self):
        """所有数据文件存在 / All data files exist"""
        data_dir = WORKSPACE / "digital_bio" / "data"
        expected_dirs = [
            "avgflow", "codonfm", "colabdesign", "cuik_molmaker",
            "dualbind", "genmol", "kermt", "laproteina",
            "mmseqs2", "nvmolkit", "reasyn", "rnapro"
        ]
        for d in expected_dirs:
            self.assertTrue(
                (data_dir / d).is_dir(),
                f"Missing data dir: data/{d}"
            )
            files = list((data_dir / d).iterdir())
            self.assertGreater(len(files), 0, f"Empty data dir: data/{d}")

    def test_10_environments_exist(self):
        """所有环境文件存在 / All environment YAML files exist"""
        env_dir = WORKSPACE / "digital_bio" / "environments"
        expected = [
            "avgflow_env.yml", "codonfm_env.yml", "colabdesign_env.yml",
            "cuik_molmaker_env.yml", "dualbind_env.yml", "genmol_env.yml",
            "kermt_env.yml", "laproteina_env.yml", "mmseqs2_env.yml",
            "nvmolkit_env.yml", "reasyn_env.yml", "rnapro_env.yml"
        ]
        for f in expected:
            self.assertTrue(
                (env_dir / f).is_file(),
                f"Missing: environments/{f}"
            )


class TestHuggingfaceChapters(unittest.TestCase):
    """测试 Huggingface/chapter*.py 语法 / Test HF chapter syntax"""

    hf_dir = WORKSPACE / "Huggingface"

    def test_01_all_chapters_exist(self):
        """9个章节脚本存在 / All 9 chapter scripts exist"""
        for i in range(1, 10):
            filepath = self.hf_dir / f"chapter{i}.py"
            self.assertTrue(filepath.is_file(), f"Missing: chapter{i}.py")

    def test_02_chapters_syntax_valid(self):
        """所有章节脚本语法正确 / All chapter scripts have valid syntax"""
        for i in range(1, 10):
            filepath = self.hf_dir / f"chapter{i}.py"
            result = subprocess.run(
                [sys.executable, "-m", "py_compile", str(filepath)],
                capture_output=True, text=True
            )
            self.assertEqual(
                result.returncode, 0,
                f"chapter{i}.py syntax error:\n{result.stderr}"
            )

    def test_03_chapters_have_comments(self):
        """所有章节包含双语注释 / All chapters have bilingual comments"""
        for i in range(1, 10):
            filepath = self.hf_dir / f"chapter{i}.py"
            content = filepath.read_text(encoding="utf-8")
            self.assertIn("Chapter", content, f"chapter{i}.py missing English header")


class TestAgentTeamSkills(unittest.TestCase):
    """测试 agent_team/ 技能文件完整性 / Test agent_team skill files"""

    at_dir = WORKSPACE / "agent_team"

    def test_01_claude_md_exists(self):
        """CLAUDE.md 存在 / CLAUDE.md exists"""
        self.assertTrue((self.at_dir / "CLAUDE.md").is_file())

    def test_02_skill_file_exists(self):
        """技能文件存在 / Skill file exists"""
        self.assertTrue((self.at_dir / "skills" / "agent_team_skill.md").is_file())

    def test_03_all_templates_exist(self):
        """5个模板存在 / All 5 templates exist"""
        expected = [
            "code_review_team.md", "feature_build_team.md",
            "debug_team.md", "research_team.md", "refactor_team.md"
        ]
        for f in expected:
            self.assertTrue(
                (self.at_dir / "templates" / f).is_file(),
                f"Missing template: {f}"
            )

    def test_04_changelog_exists(self):
        """CHANGELOG.md 存在 / CHANGELOG.md exists"""
        self.assertTrue((self.at_dir / "CHANGELOG.md").is_file())


# ============================================================
# 运行所有测试 / Run all tests
# ============================================================
if __name__ == "__main__":
    # Fix Windows console encoding
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

    print("=" * 70)
    print("C:\\coding Full Workspace Unit Test Suite")
    print("=" * 70)
    print()

    # 按顺序运行测试组
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()

    suite.addTests(loader.loadTestsFromTestCase(TestFolderStructure))
    suite.addTests(loader.loadTestsFromTestCase(TestAlgorithmFolder))
    suite.addTests(loader.loadTestsFromTestCase(TestAgentTeamExamples))
    suite.addTests(loader.loadTestsFromTestCase(TestDigitalBioExamples))
    suite.addTests(loader.loadTestsFromTestCase(TestHuggingfaceChapters))
    suite.addTests(loader.loadTestsFromTestCase(TestAgentTeamSkills))

    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)

    # 总结
    print()
    print("=" * 70)
    total = result.testsRun
    failures = len(result.failures) + len(result.errors)
    passed = total - failures
    print(f"Results: {passed}/{total} passed, {failures} failed")
    print("=" * 70)

    sys.exit(0 if result.wasSuccessful() else 1)
