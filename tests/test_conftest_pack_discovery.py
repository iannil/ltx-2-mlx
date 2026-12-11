"""Discovery of the local LTX-2.5 pack used by the weight-gated 2.5 tests.

The gated tests need a converted ``ltx-2.5-mlx-q8`` pack. It used to be found
in one hardcoded place (``~/Work/mlx/models``), so on any other machine -- and
in CI -- every 2.5 test silently skipped while the suite still exited 0. The
lookup now takes an environment override first and the repository-local
``models/`` directory second; these tests pin the precedence and the
"is this really a pack?" check without needing a pack on disk.

The 2.3 q8 snapshot lookup is pinned the same way: ``LTX23_Q8_HUB_REPO``
first, then every cached ``models--*--ltx-2.3-mlx-q8`` in the HuggingFace hub
directory, so a pack fetched from any account is found without configuration.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from tests.conftest import (
    _Q8_HUB_REPO_ENV,
    LTX25_Q8_ENV,
    _has_embedded_config,
    q8_snapshot_dirs,
    resolve_ltx25_pack_dir,
)


def _accepting(*paths: Path) -> Callable[[Path], bool]:
    """A pack predicate that accepts exactly ``paths``."""
    accepted = set(paths)
    return lambda candidate: candidate in accepted


def test_env_override_wins_over_the_repo_local_and_home_candidates(tmp_path):
    repo_root = tmp_path / "repo"
    home = tmp_path / "home"
    override = tmp_path / "elsewhere"
    resolved = resolve_ltx25_pack_dir(
        {LTX25_Q8_ENV: str(override)},
        home,
        repo_root,
        is_pack=_accepting(override, repo_root / "models" / "ltx-2.5-mlx-q8", home / "Work/mlx/models/ltx-2.5-mlx-q8"),
    )
    assert resolved == override


def test_repo_local_pack_is_used_when_the_env_is_unset(tmp_path):
    repo_root = tmp_path / "repo"
    home = tmp_path / "home"
    repo_local = repo_root / "models" / "ltx-2.5-mlx-q8"
    resolved = resolve_ltx25_pack_dir(
        {},
        home,
        repo_root,
        is_pack=_accepting(repo_local, home / "Work/mlx/models/ltx-2.5-mlx-q8"),
    )
    assert resolved == repo_local


def test_home_fallback_is_used_when_nothing_earlier_matches(tmp_path):
    repo_root = tmp_path / "repo"
    home = tmp_path / "home"
    fallback = home / "Work/mlx/models/ltx-2.5-mlx-q8"
    resolved = resolve_ltx25_pack_dir({}, home, repo_root, is_pack=_accepting(fallback))
    assert resolved == fallback


def test_an_empty_env_override_is_ignored(tmp_path):
    repo_root = tmp_path / "repo"
    home = tmp_path / "home"
    repo_local = repo_root / "models" / "ltx-2.5-mlx-q8"
    resolved = resolve_ltx25_pack_dir(
        {LTX25_Q8_ENV: ""},
        home,
        repo_root,
        is_pack=_accepting(repo_local),
    )
    assert resolved == repo_local


def test_a_candidate_without_the_pack_file_is_rejected(tmp_path):
    repo_root = tmp_path / "repo"
    home = tmp_path / "home"
    incomplete = repo_root / "models" / "ltx-2.5-mlx-q8"
    incomplete.mkdir(parents=True)
    resolved = resolve_ltx25_pack_dir({}, home, repo_root, is_pack=_has_embedded_config)
    assert resolved is None


def test_none_is_returned_when_no_candidate_is_a_pack(tmp_path):
    assert resolve_ltx25_pack_dir({}, tmp_path / "home", tmp_path / "repo", is_pack=_accepting()) is None


def test_the_default_predicate_requires_embedded_config(tmp_path):
    pack = tmp_path / "ltx-2.5-mlx-q8"
    pack.mkdir()
    assert _has_embedded_config(pack) is False
    (pack / "embedded_config.json").write_text("{}")
    assert _has_embedded_config(pack) is True


# --- LTX-2.3 q8 snapshot lookup ---------------------------------------------------------------


def test_q8_env_repo_is_probed_before_the_cached_repos(tmp_path):
    hub = tmp_path / "hub"
    named = hub / "models--acme--ltx-2.3-mlx-q8" / "snapshots"
    other = hub / "models--someone--ltx-2.3-mlx-q8" / "snapshots"
    named.mkdir(parents=True)
    other.mkdir(parents=True)
    dirs = q8_snapshot_dirs(hub, {_Q8_HUB_REPO_ENV: "acme/ltx-2.3-mlx-q8"})
    assert dirs[0] == named
    assert other in dirs


def test_q8_cached_repo_of_any_account_is_found_without_the_env(tmp_path):
    hub = tmp_path / "hub"
    cached = hub / "models--someone--ltx-2.3-mlx-q8" / "snapshots"
    cached.mkdir(parents=True)
    (hub / "models--someone--ltx-2.5-mlx-q8" / "snapshots").mkdir(parents=True)
    (hub / "models--someone--ltx-2.3-mlx" / "snapshots").mkdir(parents=True)
    assert q8_snapshot_dirs(hub, {}) == [cached]


def test_q8_env_repo_is_a_candidate_even_when_not_cached(tmp_path):
    hub = tmp_path / "hub"
    hub.mkdir()
    assert q8_snapshot_dirs(hub, {_Q8_HUB_REPO_ENV: "acme/ltx-2.3-mlx-q8"}) == [
        hub / "models--acme--ltx-2.3-mlx-q8" / "snapshots"
    ]


def test_q8_no_candidates_without_a_hub_directory(tmp_path):
    assert q8_snapshot_dirs(tmp_path / "missing", {}) == []
