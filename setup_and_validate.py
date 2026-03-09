#!/usr/bin/env python3
"""
Setup and Validation Script for NVIDIA Digital Biology Projects.

Clones missing project repositories and validates the installation state
of all 10 projects, their dependencies, and GPU availability.

Usage:
    python setup_and_validate.py                  # clone + validate
    python setup_and_validate.py --phase clone    # clone missing repos only
    python setup_and_validate.py --phase validate # validate only
"""

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

BASE = Path(__file__).resolve().parent

REPOS: dict[str, str] = {
    "01-nvMolKit":      "https://github.com/NVIDIA-Digital-Bio/nvMolKit",
    "02-genmol":        "https://github.com/NVIDIA-Digital-Bio/genmol",
    "03-ReaSyn":        "https://github.com/NVIDIA-Digital-Bio/ReaSyn",
    "04-la-proteina":   "https://github.com/NVIDIA-Digital-Bio/la-proteina",
    "05-RNAPro":        "https://github.com/NVIDIA-Digital-Bio/RNAPro",
    "06-CodonFM":       "https://github.com/NVIDIA-Digital-Bio/CodonFM",
    "07-KERMT":         "https://github.com/NVIDIA-Digital-Bio/KERMT",
    "08-avgflow":       "https://github.com/NVIDIA-Digital-Bio/avgflow",
    "09-dualbind":      "https://github.com/NVIDIA-Digital-Bio/dualbind",
    "10-cuik-molmaker": "https://github.com/NVIDIA-Digital-Bio/cuik-molmaker",
}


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
    """Ensure this script runs in Linux/Ubuntu (native or WSL).

    Returns:
        True if running on Linux, False otherwise (e.g. Windows).
    """
    if sys.platform != "linux":
        print("[ERROR] This script must run in Linux (Ubuntu/WSL).")
        print("        Open this folder in Cursor [WSL: Ubuntu] or SSH: wsl-ubuntu.")
        return False

    distro, is_wsl = detect_runtime()
    runtime = "WSL" if is_wsl else "Linux"
    print(f"Runtime: {runtime} ({distro})")
    if "ubuntu" not in distro.lower():
        print("[WARN] Ubuntu not detected; environment specs are tested on Ubuntu.")
    return True


def run_cmd(command: list[str], cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
    """Run a command and capture output.

    Args:
        command: Command token list, e.g. ``["git", "status"]``.
        cwd: Optional working directory.

    Returns:
        Completed process object with captured stdout/stderr.
    """
    print(f"  > {' '.join(command)}")
    return subprocess.run(
        command,
        cwd=str(cwd) if cwd else None,
        capture_output=True,
        text=True,
        check=False,
    )


def _copy_tree(src: Path, dest: Path) -> None:
    """Copy a directory tree while skipping Git metadata.

    Args:
        src: Source directory path.
        dest: Destination directory path.

    Returns:
        None.
    """
    for item in src.iterdir():
        if item.name == ".git":
            continue
        target = dest / item.name
        if item.is_dir():
            shutil.copytree(item, target, dirs_exist_ok=True)
        else:
            shutil.copy2(item, target)


def phase_clone() -> None:
    """Clone any missing project repositories into projects/.

    Iterates over REPOS, clones each via git (or ZIP fallback if clone fails),
    and copies contents into digital_bio/projects/. Preserves existing NOTES.md.

    Returns:
        None.
    """
    print("=" * 60)
    print("Phase 1: Clone Missing Repositories")
    print("=" * 60)

    for folder, url in REPOS.items():
        target = BASE / "projects" / folder
        print(f"\n--- {folder} ---")

        if target.exists():
            contents = [
                f for f in target.iterdir()
                if f.name != "NOTES.md" and not f.name.startswith(".")
            ]
            if len(contents) > 0:
                print(f"  [SKIP] Already has {len(contents)} items")
                continue

        # Preserve NOTES.md if it exists
        notes_path = target / "NOTES.md"
        notes_backup = None
        if notes_path.exists():
            notes_backup = notes_path.read_text(encoding="utf-8")

        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir_path = Path(tmpdir)
            tmp_clone = tmpdir_path / "repo"
            result = run_cmd(["git", "clone", "--depth", "1", f"{url}.git", str(tmp_clone)])

            if result.returncode == 0:
                target.mkdir(parents=True, exist_ok=True)
                _copy_tree(tmp_clone, target)
                if notes_backup:
                    notes_path.write_text(notes_backup, encoding="utf-8")
                print(f"  [OK] {folder} cloned successfully")
            else:
                print("  Git clone failed, trying ZIP download...")
                zip_url = f"{url}/archive/refs/heads/main.zip"
                try:
                    zip_path = tmpdir_path / "repo.zip"
                    urllib.request.urlretrieve(zip_url, str(zip_path))
                    with zipfile.ZipFile(zip_path, "r") as zf:
                        zf.extractall(tmpdir)
                    extracted = [
                        d for d in tmpdir_path.iterdir()
                        if d.is_dir() and d.name != "repo"
                    ]
                    if extracted:
                        target.mkdir(parents=True, exist_ok=True)
                        _copy_tree(extracted[0], target)
                        if notes_backup:
                            notes_path.write_text(notes_backup, encoding="utf-8")
                        print(f"  [OK] {folder} downloaded via ZIP")
                    else:
                        print("  [FAIL] ZIP download completed but no extracted folder was found.")
                except (urllib.error.URLError, OSError, zipfile.BadZipFile) as exc:
                    print(f"  [FAIL] {exc}")


def phase_validate() -> None:
    """Validate project directories, key dependencies, and GPU availability.

    Prints status of each project folder, core Python packages (torch,
    transformers, rdkit, lightning, jax), CUDA GPU detection, and conda/mamba.

    Returns:
        None.
    """
    print("=" * 60)
    print("Validation Summary")
    print("=" * 60)

    # Check project directories
    print("\nProject Directories:")
    for folder in REPOS:
        path = BASE / "projects" / folder
        if path.exists():
            items = [
                f for f in path.iterdir()
                if f.name != "NOTES.md" and not f.name.startswith(".")
            ]
            status = "CLONED" if len(items) > 2 else "PLACEHOLDER"
            print(f"  {folder:<20s} {status} ({len(items)} items)")
        else:
            print(f"  {folder:<20s} MISSING")

    # Check core dependencies
    print("\nCore Dependencies:")
    for dep in ["torch", "transformers", "rdkit", "lightning", "jax"]:
        try:
            m = __import__(dep)
            version = getattr(m, "__version__", "unknown")
            print(f"  [OK]   {dep} {version}")
        except ImportError:
            print(f"  [MISS] {dep}")

    # Check GPU
    print("\nGPU:")
    try:
        import torch
        if torch.cuda.is_available():
            print(f"  [OK]   {torch.cuda.get_device_name(0)}")
        else:
            print("  [WARN] No CUDA GPU detected")
    except ImportError:
        print("  [SKIP] PyTorch not installed")

    # Check conda/mamba
    conda = shutil.which("conda") or shutil.which("mamba")
    print(f"\nConda: {conda or 'NOT FOUND (install Miniconda or Miniforge)'}")

    # Check environment specs
    envs_dir = BASE / "environments"
    if envs_dir.exists():
        yml_files = sorted(envs_dir.glob("*_env.yml"))
        print(f"\nEnvironment specs: {len(yml_files)} found in environments/")
    else:
        print("\nEnvironment specs: environments/ directory not found")


def main() -> int:
    """Parse CLI flags and run the requested setup/validation phases.

    Returns:
        Exit code: 0 on success, 2 if not running in Linux.
    """
    parser = argparse.ArgumentParser(
        description="NVIDIA Digital Biology - Setup and Validation"
    )
    parser.add_argument(
        "--phase",
        choices=["clone", "validate", "all"],
        default="all",
        help="Which phase to run (default: all)",
    )
    args = parser.parse_args()

    if not ensure_linux_runtime():
        return 2

    if args.phase in ("clone", "all"):
        phase_clone()
    if args.phase in ("validate", "all"):
        phase_validate()

    print("\nDone.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
