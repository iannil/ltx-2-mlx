"""Shared test fixtures and helpers."""

import os
from collections.abc import Callable, Mapping
from pathlib import Path

# G28 (2026-12-10): pin MLX's reduced-precision float32 matmul off for the whole test session.
#
# MLX routes float32 matmul-family ops through the NAX (Apple matrix / tensor-core) kernels on Apple GPU
# generations >= 17 (M5 and later, macOS 26.2+), where they run at TF32 precision instead of float32 -- and
# MLX_ENABLE_TF32 defaults to 1. On older GPUs (and on the CPU backend) NAX does not exist, so float32 stays
# exact. That made every numeric contract in this suite depend on the GPU generation: the same commit is green
# on CI's macos-15 runner and red on an M5 Max.
#
# Measured on an M5 Max (MLX 0.32.2), float32 256x256 GEMM against a float64 reference: max abs error
# 5.9e-2 with the default, 2.4e-5 with MLX_ENABLE_TF32=0 (the CPU backend gives 4.4e-5). The variable is read
# once when MLX is imported, so it has to be set here, before any test module imports ``mlx``. An explicit
# value in the environment wins -- setting it back to 1 opts the session out of the float32 contracts, which
# then fail on NAX hardware by design.
os.environ.setdefault("MLX_ENABLE_TF32", "0")

_HUB_DIR = Path.home() / ".cache/huggingface/hub"

#: HuggingFace repo id hosting a converted LTX-2.3 q8 pack (``<account>/ltx-2.3-mlx-q8``).
_Q8_HUB_REPO_ENV = "LTX23_Q8_HUB_REPO"


def q8_snapshot_dirs(hub_dir: Path, env: Mapping[str, str]) -> list[Path]:
    """Snapshot directories to probe for a converted LTX-2.3 q8 pack.

    ``LTX23_Q8_HUB_REPO`` names one repo and is probed first; every cached
    ``models--*--ltx-2.3-mlx-q8`` under ``hub_dir`` follows in name order, so a
    pack fetched from any account is found without configuration. The env and
    the hub directory are injected so the lookup is unit-testable. With neither
    a usable candidate nor a cached repo the 2.3 weight-gated tests skip.
    """
    dirs: list[Path] = []
    repo = env.get(_Q8_HUB_REPO_ENV, "")
    if repo:
        dirs.append(hub_dir / f"models--{repo.replace('/', '--')}" / "snapshots")
    if hub_dir.is_dir():
        dirs += sorted(hub_dir.glob("models--*--ltx-2.3-mlx-q8/snapshots"))
    return dirs


_Q8_CANDIDATES = q8_snapshot_dirs(_HUB_DIR, os.environ)

# A snapshot without this file cannot serve the weight-gated tests.
_REQUIRED_WEIGHT = "transformer-distilled.safetensors"


def find_q8_model_dir() -> Path | None:
    """Find a complete q8 model snapshot, or None if none is usable.

    The hub keeps one snapshot directory per revision, and a revision only
    symlinks the files that were fetched at it -- so a cache can hold a dozen
    partial snapshots (a lone ``config.json``, say) beside the complete ones.
    Any download that resolves a new revision adds another.

    Every candidate is therefore checked and the most recently modified
    *complete* one wins. Picking by name alone silently selects a partial
    snapshot as soon as one sorts last, which skips every weight-gated test
    while the suite still exits 0.
    """
    complete: list[Path] = []
    for candidate in _Q8_CANDIDATES:
        if not candidate.exists():
            continue
        complete += [d for d in candidate.iterdir() if (d / _REQUIRED_WEIGHT).exists()]
    if not complete:
        return None
    return max(complete, key=lambda d: d.stat().st_mtime)


MODEL_DIR = find_q8_model_dir()


#: Environment override for the local LTX-2.5 pack used by the 2.5 contract tests.
LTX25_Q8_ENV = "LTX25_Q8_DIR"

#: A directory without this file is not a converted pack and cannot serve the gated tests.
_REQUIRED_PACK_FILE = "embedded_config.json"

#: Repo root, derived from this file's own location (never from the CWD).
_REPO_ROOT = Path(__file__).resolve().parent.parent

#: Pack name looked up under ``<repo>/models`` and ``~/Work/mlx/models``.
_LTX25_PACK_NAME = "ltx-2.5-mlx-q8"


def _has_embedded_config(candidate: Path) -> bool:
    """Whether ``candidate`` holds the file that marks a converted pack."""
    return (candidate / _REQUIRED_PACK_FILE).exists()


def resolve_ltx25_pack_dir(
    env: Mapping[str, str],
    home: Path,
    repo_root: Path,
    is_pack: Callable[[Path], bool] = _has_embedded_config,
) -> Path | None:
    """Resolve the local LTX-2.5 pack directory, or None when no candidate is a pack.

    Candidates are tried in precedence order and the first one that ``is_pack``
    accepts wins:

    1. the ``LTX25_Q8_DIR`` environment variable (an explicit override; an
       empty value is ignored),
    2. ``<repo_root>/models/ltx-2.5-mlx-q8`` (a pack checked out beside the
       sources),
    3. ``<home>/Work/mlx/models/ltx-2.5-mlx-q8`` (the original hardcoded
       location).

    ``is_pack`` is injected so the precedence is unit-testable without a real
    pack on disk; the default checks for ``embedded_config.json``.
    """
    candidates = []
    override = env.get(LTX25_Q8_ENV)
    if override:
        candidates.append(Path(override))
    candidates.append(repo_root / "models" / _LTX25_PACK_NAME)
    candidates.append(home / "Work/mlx/models" / _LTX25_PACK_NAME)
    for candidate in candidates:
        if is_pack(candidate):
            return candidate
    return None


LTX25_Q8_DIR = resolve_ltx25_pack_dir(os.environ, Path.home(), _REPO_ROOT)
