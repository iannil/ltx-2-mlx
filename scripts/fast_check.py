#!/usr/bin/env python3
"""Fast local verification runner for ltx-2-mlx.

Modes:
  default (incremental): ruff + ty + pytest --testmon-forceselect in parallel (~0.6-1.0s on warm cache; ~100x faster than sequential full suite)
  --full:                ruff + ty + pytest -n 8 --dist worksteal (parallel full suite)
  --z3:                  pure-Z3 formal invariant proofs only (~0.12s, no Metal needed)
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VENV_BIN = ROOT / ".venv" / "bin"


def _run(label: str, cmd: list[str], *, capture: bool = False) -> tuple[str, int, float, str]:
    t0 = time.perf_counter()
    res = subprocess.run(
        cmd,
        cwd=ROOT,
        stdout=subprocess.PIPE if capture else None,
        stderr=subprocess.STDOUT if capture else None,
        text=capture,
    )
    dt = time.perf_counter() - t0
    out = res.stdout if capture else ""
    return label, res.returncode, dt, out


def _print_result(label: str, rc: int, dt: float, out: str = "") -> None:
    if out:
        sys.stdout.write(out)
        if not out.endswith("\n"):
            sys.stdout.write("\n")
    status = "OK" if rc == 0 else f"FAIL ({rc})"
    print(f"[{label}] {status} in {dt:.2f}s", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Fast local lint, typecheck, and test runner.")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--full", action="store_true", help="Run full non-slow test suite in parallel (-n 8).")
    group.add_argument("--z3", action="store_true", help="Run pure-Z3 formal invariant proofs only.")
    parser.add_argument("--no-ty", action="store_true", help="Skip ty typecheck.")
    args = parser.parse_args()

    t_total = time.perf_counter()
    if args.z3:
        label, rc, dt, _ = _run("z3-invariants", [str(VENV_BIN / "pytest"), "tests/test_invariants_z3.py", "-q"])
        _print_result(label, rc, dt)
        print(f"[total] {time.perf_counter() - t_total:.2f}s")
        return rc

    ruff_cmd = [str(VENV_BIN / "ruff"), "check", "packages", "tests", "scripts"]
    ty_cmd = [str(VENV_BIN / "ty"), "check"]

    if args.full:
        pytest_label = "pytest-full-parallel"
        pytest_cmd = [
            str(VENV_BIN / "pytest"),
            "-n",
            "8",
            "--dist",
            "worksteal",
            "tests/",
            "-m",
            "not slow",
            "-q",
        ]
    else:
        # --testmon-forceselect is required whenever -m is passed; plain --testmon
        # silently disables incremental selection when combined with -m.
        pytest_label = "pytest-incremental"
        pytest_cmd = [
            str(VENV_BIN / "pytest"),
            "--testmon-forceselect",
            "tests/",
            "-m",
            "not slow",
            "-q",
        ]

    jobs: list[tuple[str, list[str]]] = [("ruff", ruff_cmd)]
    if not args.no_ty:
        jobs.append(("ty", ty_cmd))
    jobs.append((pytest_label, pytest_cmd))

    exit_code = 0
    with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
        futures = [pool.submit(_run, label, cmd, capture=True) for label, cmd in jobs]
        for fut in futures:
            label, rc, dt, out = fut.result()
            _print_result(label, rc, dt, out)
            if rc != 0 and exit_code == 0:
                exit_code = rc

    print(f"[total] {time.perf_counter() - t_total:.2f}s")
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
