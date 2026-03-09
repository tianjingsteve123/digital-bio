#!/usr/bin/env python3
"""
Run All digital_bio Example Scripts.

Creates conda environments (if missing) and runs every example script
with live output streaming. Produces a summary table at the end.

Usage:
    python run_all_examples.py                # run everything
    python run_all_examples.py --skip-envs    # skip env creation, run scripts only
    python run_all_examples.py --create-only  # only create envs, don't run scripts
"""

import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import TypedDict

ROOT = Path(__file__).resolve().parent
EXAMPLES_DIR = ROOT / "examples"
ENVS_DIR = ROOT / "environments"

class ScriptConfig(TypedDict):
    """Configuration for one example script."""

    env: str
    yml: str
    needs_conda: bool


class RunResult(TypedDict):
    """Execution result for one example script run."""

    script: str
    status: str
    duration: float
    output_tail: str


# Script -> environment mapping.
# needs_conda=False means the script uses only stdlib and can run without
# activating its dedicated conda environment.
SCRIPTS: dict[str, ScriptConfig] = {
    "codonfm_example.py":           {"env": "codonfm",       "yml": "codonfm_env.yml",       "needs_conda": False},
    "colabdesign_example.py":       {"env": "colabdesign",   "yml": "colabdesign_env.yml",   "needs_conda": False},
    "dualbind_example.py":          {"env": "dualbind",      "yml": "dualbind_env.yml",      "needs_conda": False},
    "kermt_example.py":             {"env": "kermt",         "yml": "kermt_env.yml",         "needs_conda": False},
    "laproteina_example.py":        {"env": "laproteina",    "yml": "laproteina_env.yml",    "needs_conda": False},
    "mmseqs2_example.py":           {"env": "mmseqs2",       "yml": "mmseqs2_env.yml",       "needs_conda": False},
    "rnapro_example.py":            {"env": "rnapro",        "yml": "rnapro_env.yml",        "needs_conda": False},
    "avgflow_conformer_example.py": {"env": "avgflow",       "yml": "avgflow_env.yml",       "needs_conda": True},
    "cuik_molmaker_example.py":     {"env": "cuik_molmaker", "yml": "cuik_molmaker_env.yml", "needs_conda": True},
    "genmol_denovo_example.py":     {"env": "genmol",        "yml": "genmol_env.yml",        "needs_conda": True},
    "nvmolkit_example.py":          {"env": "nvmolkit",      "yml": "nvmolkit_env.yml",      "needs_conda": True},
    "reasyn_example.py":            {"env": "reasyn",        "yml": "reasyn_env.yml",        "needs_conda": True},
}


# ---------------------------------------------------------------------------
# Runtime checks
# ---------------------------------------------------------------------------

def detect_runtime() -> tuple[str, bool]:
    """Return detected distro label and whether we are inside WSL.

    Returns:
        Tuple of (distro_label, is_wsl).
    """
    distro = "unknown"
    os_release = Path("/etc/os-release")
    if os_release.exists():
        for line in os_release.read_text(encoding="utf-8").splitlines():
            if line.startswith("PRETTY_NAME="):
                distro = line.split("=", 1)[1].strip().strip('"')
                break

    is_wsl = False
    if os.environ.get("WSL_DISTRO_NAME"):
        is_wsl = True
    else:
        proc_version = Path("/proc/version")
        if proc_version.exists():
            text = proc_version.read_text(encoding="utf-8", errors="ignore").lower()
            is_wsl = "microsoft" in text

    return distro, is_wsl


def ensure_linux_runtime() -> bool:
    """Ensure this script is run from Linux/Ubuntu (native or WSL).

    Returns:
        True if running on Linux, False otherwise (e.g. Windows).
    """
    if sys.platform != "linux":
        print("[ERROR] This script must run in Linux (Ubuntu/WSL).", flush=True)
        print("        Open this folder in Cursor [WSL: Ubuntu] or SSH: wsl-ubuntu.", flush=True)
        return False

    distro, is_wsl = detect_runtime()
    runtime = "WSL" if is_wsl else "Linux"
    print(f"  Runtime       : {runtime} ({distro})", flush=True)

    if "ubuntu" not in distro.lower():
        print("  [WARN] Ubuntu not detected; env files are tested on Ubuntu.", flush=True)
    return True


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _header(msg: str) -> None:
    """Print a formatted section header.

    Args:
        msg: Text to display in the section header.

    Returns:
        None.
    """
    print(flush=True)
    print("=" * 70, flush=True)
    print(f"  {msg}", flush=True)
    print("=" * 70, flush=True)


def find_conda() -> str | None:
    """Return the path to the conda executable, or None.

    Returns:
        Path to conda if found in PATH, otherwise None.
    """
    return shutil.which("conda")


def get_existing_envs(conda: str) -> set[str]:
    """Return conda environment names found in the local envs directory.

    Args:
        conda: Path to the conda executable.

    Returns:
        Set of environment names under the conda installation.
    """
    try:
        conda_path = Path(conda).resolve()
        envs_dir = conda_path.parent.parent / "envs"
        names: set[str] = set()
        if envs_dir.exists():
            for d in envs_dir.iterdir():
                if d.is_dir() and (d / "bin" / "python").exists():
                    names.add(d.name)
        return names
    except OSError:
        return set()


def create_env(conda: str, yml_path: Path, env_name: str) -> bool:
    """Create one conda environment from a YAML spec.

    Args:
        conda: Path to the conda executable.
        yml_path: Environment YAML path.
        env_name: Name of the target environment.

    Returns:
        True if environment creation succeeds, otherwise False.
    """
    print(f"\n  [ENV] Creating '{env_name}' from {yml_path.name} ...", flush=True)
    try:
        proc = subprocess.Popen(
            [conda, "env", "create", "-f", str(yml_path), "-y"],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, bufsize=1, cwd=str(ROOT),
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            print(f"        {line.rstrip()}", flush=True)
        proc.wait(timeout=1800)
        if proc.returncode == 0:
            print(f"  [ENV] '{env_name}' created successfully.", flush=True)
            return True
        print(f"  [ENV] FAILED to create '{env_name}' (exit {proc.returncode}).", flush=True)
        return False
    except subprocess.TimeoutExpired:
        print(f"  [ENV] TIMEOUT creating '{env_name}' (>30 min).", flush=True)
        proc.kill()
        return False
    except Exception as exc:
        print(f"  [ENV] ERROR: {exc}", flush=True)
        return False


def run_script(
    script_path: Path,
    conda: str | None,
    env_name: str | None,
    needs_conda: bool,
) -> RunResult:
    """Run one example script with streamed output and a timeout.

    Args:
        script_path: Path to the script to execute.
        conda: Path to conda executable when available.
        env_name: Conda environment name if using `conda run`.
        needs_conda: Whether this execution should use `conda run`.

    Returns:
        A structured dictionary containing status, runtime, and tail output.
    """
    name = script_path.name
    t0 = time.time()
    output_lines: list[str] = []
    proc: subprocess.Popen[str] | None = None

    try:
        if needs_conda and conda and env_name:
            cmd = [conda, "run", "-n", env_name, "python", str(script_path)]
        else:
            cmd = [sys.executable, str(script_path)]

        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, bufsize=1, cwd=str(ROOT),
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            stripped = line.rstrip()
            print(stripped, flush=True)
            output_lines.append(stripped)
        proc.wait(timeout=300)

        duration = time.time() - t0
        tail = "\n".join(output_lines[-5:])
        status = "PASS" if proc.returncode == 0 else "FAIL"
    except subprocess.TimeoutExpired:
        duration = time.time() - t0
        status = "TIMEOUT"
        tail = "(exceeded 5 min timeout)"
        if proc is not None:
            proc.kill()
    except Exception as exc:
        duration = time.time() - t0
        status = "ERROR"
        tail = str(exc)

    return {"script": name, "status": status, "duration": duration, "output_tail": tail}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    """Create conda envs (if needed), run all example scripts, and print summary.

    Returns:
        Exit code: 0 if all scripts pass, 1 if any fail, 2 if not running on Linux.
    """
    parser = argparse.ArgumentParser(description="Run all digital_bio example scripts")
    parser.add_argument("--skip-envs", action="store_true", help="Skip conda environment creation")
    parser.add_argument("--create-only", action="store_true", help="Only create envs, don't run scripts")
    args = parser.parse_args()

    if not ensure_linux_runtime():
        return 2

    _header("digital_bio - Automated Example Runner")
    print(f"  Root directory : {ROOT}", flush=True)
    print(f"  Total scripts  : {len(SCRIPTS)}", flush=True)

    conda = find_conda()
    if conda:
        print(f"  Conda found    : {conda}", flush=True)
    else:
        print("  Conda          : NOT FOUND (will use current Python for all scripts)", flush=True)

    stdlib_scripts = {k: v for k, v in SCRIPTS.items() if not v["needs_conda"]}
    conda_scripts = {k: v for k, v in SCRIPTS.items() if v["needs_conda"]}
    print(f"  Stdlib-only    : {len(stdlib_scripts)} scripts (no env needed)", flush=True)
    print(f"  Needs conda env: {len(conda_scripts)} scripts", flush=True)

    # -- Phase 1: Create conda environments --------------------------------
    env_status: dict[str, bool] = {}
    existing_envs: set[str] = get_existing_envs(conda) if conda else set()

    if not args.skip_envs and conda and conda_scripts:
        _header("Phase 1: Creating Conda Environments")
        print(f"  Existing envs: {sorted(existing_envs) or '(none)'}", flush=True)

        for info in conda_scripts.values():
            env_name = info["env"]
            yml_path = ENVS_DIR / info["yml"]
            if env_name in existing_envs:
                print(f"\n  [ENV] '{env_name}' already exists, skipping.", flush=True)
                env_status[env_name] = True
            elif not yml_path.exists():
                print(f"\n  [ENV] '{yml_path}' not found, skipping.", flush=True)
                env_status[env_name] = False
            else:
                created = create_env(conda, yml_path, env_name)
                env_status[env_name] = created
                if created:
                    existing_envs.add(env_name)
    elif args.skip_envs:
        print("\n  (Skipping environment creation as requested)", flush=True)
        if conda and conda_scripts:
            print(f"  Existing envs: {sorted(existing_envs) or '(none)'}", flush=True)
            for info in conda_scripts.values():
                env_name = info["env"]
                env_status[env_name] = env_name in existing_envs

    if args.create_only:
        _header("Done (--create-only mode)")
        return 0

    # -- Phase 2a: stdlib-only scripts -------------------------------------
    results: list[RunResult] = []

    _header("Phase 2a: Running stdlib-only scripts")
    for script_name in sorted(stdlib_scripts):
        script_path = EXAMPLES_DIR / script_name
        if not script_path.exists():
            results.append({"script": script_name, "status": "MISSING", "duration": 0, "output_tail": ""})
            continue
        print(f"\n  >>> {script_name}", flush=True)
        print("-" * 70, flush=True)
        r = run_script(script_path, conda=None, env_name=None, needs_conda=False)
        results.append(r)
        print("-" * 70, flush=True)
        print(f"  <<< {r['status']}  ({r['duration']:.1f}s)", flush=True)

    # -- Phase 2b: conda-dependent scripts ---------------------------------
    _header("Phase 2b: Running conda-env scripts")
    for script_name, info in sorted(conda_scripts.items()):
        script_path = EXAMPLES_DIR / script_name
        env_name = info["env"]
        if not script_path.exists():
            results.append({"script": script_name, "status": "MISSING", "duration": 0, "output_tail": ""})
            continue

        env_ok = env_status.get(env_name, False)
        if not conda:
            label = f"{script_name} (no conda, fallback)"
            use_conda = False
        elif env_ok:
            label = f"{script_name} [env: {env_name}]"
            use_conda = True
        else:
            label = f"{script_name} (env '{env_name}' not ready, fallback)"
            use_conda = False

        print(f"\n  >>> {label}", flush=True)
        print("-" * 70, flush=True)
        r = run_script(
            script_path,
            conda=conda if use_conda else None,
            env_name=env_name if use_conda else None,
            needs_conda=use_conda,
        )
        results.append(r)
        print("-" * 70, flush=True)
        print(f"  <<< {r['status']}  ({r['duration']:.1f}s)", flush=True)

    # -- Summary -----------------------------------------------------------
    _header("Summary")
    passed = sum(1 for r in results if r["status"] == "PASS")
    failed = sum(1 for r in results if r["status"] == "FAIL")
    errors = sum(1 for r in results if r["status"] in ("ERROR", "TIMEOUT", "MISSING"))
    total_t = sum(r["duration"] for r in results)

    print(f"\n  {'Script':<40s} {'Status':<10s} {'Time':>8s}", flush=True)
    print(f"  {'-' * 40} {'-' * 10} {'-' * 8}", flush=True)
    for r in results:
        marker = "[OK]" if r["status"] == "PASS" else "[!!]"
        print(f"  {r['script']:<40s} {marker} {r['status']:<6s} {r['duration']:.1f}s", flush=True)

    print(f"\n  Total: {len(results)} | PASS: {passed} | FAIL: {failed} | ERROR: {errors} | {total_t:.1f}s", flush=True)

    if failed + errors > 0:
        print("\n  Failed script details:", flush=True)
        for r in results:
            if r["status"] != "PASS":
                print(f"\n  --- {r['script']} ({r['status']}) ---", flush=True)
                print(f"  {r['output_tail']}", flush=True)

    print(flush=True)
    return 1 if (failed + errors) > 0 else 0


if __name__ == "__main__":
    sys.exit(main())
