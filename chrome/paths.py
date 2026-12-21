"""Adaptive dual-root path resolution for Chrome-10B across Host and Pod mounts.

Supports seamless bidirectional path compatibility across environments:
  - Public storage root:
      Host:     /mnt/data04/480634/public/...
      Pod:      /public/...
      Override: CHROME_PUBLIC_ROOT=/custom/public
  - User storage root (jsfeng):
      Host:     /mnt/data04/480634/728342682@qq.com/...
      Pod:      /jsfeng/...
      Override: CHROME_USER_ROOT=/custom/user

Active root detection is performed once per process and cached, so the fast path
(when exactly one mount root exists on the machine) performs pure string prefix
remapping with zero per-row filesystem stat() overhead.

Canonical path keys normalize both storage roots to their legacy host prefixes
(/mnt/data04/480634/public and /mnt/data04/480634/728342682@qq.com) so existing
Arrow indexes, config fingerprints, holdout hashes, sampler resume states, and
text embedding caches remain bit-for-bit compatible between Host and Pod.

Executable self-check commands:

    cd /mnt/data04/480634/728342682@qq.com/1_CODE/AUDIO/PreTrain/Chrome-10B
    # (or in Pod: cd /jsfeng/1_CODE/AUDIO/PreTrain/Chrome-10B)
    python3 chrome/paths.py /mnt/data04/480634/public/2_CKPT/3_PreTRAINED/MiniMax-H3 /jsfeng/1_CODE/H3/DiffSynth-Studio
    CHROME_PUBLIC_ROOT=/public CHROME_USER_ROOT=/jsfeng python3 chrome/paths.py \
        /mnt/data04/480634/public/0_DATA/1_AUDIO/SPEECH/WorldSpeech/data/en_us/train-00000.arrow#42 \
        /mnt/data04/480634/728342682@qq.com/1_CODE/AUDIO/PreTrain/VR-Foley-5.5B
"""

from __future__ import annotations

import os
import re
import sys
from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path

ENV_PUBLIC_ROOT = "CHROME_PUBLIC_ROOT"
ENV_USER_ROOT = "CHROME_USER_ROOT"

HOST_PUBLIC_ROOT = Path("/mnt/data04/480634/public")
POD_PUBLIC_ROOT = Path("/public")

HOST_USER_ROOT = Path("/mnt/data04/480634/728342682@qq.com")
POD_USER_ROOT = Path("/jsfeng")

CANONICAL_PUBLIC_ROOT = str(HOST_PUBLIC_ROOT)
CANONICAL_USER_ROOT = str(HOST_USER_ROOT)

KNOWN_PUBLIC_ROOTS: tuple[str, ...] = (
    str(HOST_PUBLIC_ROOT),
    str(POD_PUBLIC_ROOT),
)
KNOWN_USER_ROOTS: tuple[str, ...] = (
    str(HOST_USER_ROOT),
    str(POD_USER_ROOT),
)

_BLOB_REF_RE = re.compile(r"^(?P<file>.+\.arrow)#(?P<row>\d+)$")


def _clean_root(root: str) -> str:
    cleaned = os.path.expanduser(os.path.expandvars(root)).rstrip("/")
    return cleaned or "/"


def _env_root(env_var: str) -> str | None:
    raw = os.environ.get(env_var, "").strip()
    if not raw:
        return None
    return _clean_root(raw)


def _is_pod_env() -> bool:
    """Heuristic for preferring Pod mount roots when both Pod and Host paths exist."""
    try:
        cwd = os.getcwd()
        if cwd == str(POD_USER_ROOT) or cwd.startswith(f"{POD_USER_ROOT}/"):
            return True
    except OSError:
        pass
    if os.environ.get("KUBERNETES_SERVICE_HOST"):
        return True
    return os.path.exists("/.dockerenv") or os.path.exists("/run/.containerenv")


def _ordered_roots(host_root: str, pod_root: str) -> tuple[str, str]:
    return (pod_root, host_root) if _is_pod_env() else (host_root, pod_root)


@lru_cache(maxsize=1)
def _probe_existing_public_roots() -> tuple[str, ...]:
    existing = []
    for root in _ordered_roots(str(HOST_PUBLIC_ROOT), str(POD_PUBLIC_ROOT)):
        try:
            if os.path.isdir(root):
                existing.append(root)
        except OSError:
            continue
    return tuple(existing)


@lru_cache(maxsize=1)
def _probe_existing_user_roots() -> tuple[str, ...]:
    existing = []
    for root in _ordered_roots(str(HOST_USER_ROOT), str(POD_USER_ROOT)):
        try:
            if os.path.isdir(root):
                existing.append(root)
        except OSError:
            continue
    return tuple(existing)


def clear_root_cache() -> None:
    """Clear cached root-directory probing (primarily for tests)."""
    _probe_existing_public_roots.cache_clear()
    _probe_existing_user_roots.cache_clear()


def _candidate_roots(known: Sequence[str], env_var: str) -> tuple[str, ...]:
    roots: list[str] = []
    env_root = _env_root(env_var)
    if env_root:
        roots.append(env_root)
    for root in known:
        if root not in roots:
            roots.append(root)
    # Match longest prefix first so nested roots never shadow each other.
    roots.sort(key=len, reverse=True)
    return tuple(roots)


def _split_subpath(path_str: str, roots: Sequence[str]) -> tuple[str, str] | None:
    for root in roots:
        if path_str == root:
            return root, ""
        prefix = "/" if root == "/" else root + "/"
        if path_str.startswith(prefix):
            return root, path_str[len(prefix) :]
    return None


def _join_root_str(root: str, rel: str) -> str:
    if not rel:
        return root
    return f"/{rel}" if root == "/" else f"{root}/{rel}"


def _path_exists_for_probe(candidate: str) -> bool:
    match = _BLOB_REF_RE.match(candidate)
    target = match["file"] if match else candidate
    try:
        return os.path.exists(target)
    except OSError:
        return False


def detect_public_root() -> Path:
    """Return the active public storage root for the current environment."""
    env_root = _env_root(ENV_PUBLIC_ROOT)
    if env_root:
        return Path(env_root)
    existing = _probe_existing_public_roots()
    if existing:
        return Path(existing[0])
    return POD_PUBLIC_ROOT if _is_pod_env() else HOST_PUBLIC_ROOT


def detect_user_root() -> Path:
    """Return the active user (jsfeng) storage root for the current environment."""
    env_root = _env_root(ENV_USER_ROOT)
    if env_root:
        return Path(env_root)
    existing = _probe_existing_user_roots()
    if existing:
        return Path(existing[0])
    return POD_USER_ROOT if _is_pod_env() else HOST_USER_ROOT


def public_path(*parts: str | Path) -> Path:
    """Build a path under the active public storage root."""
    return detect_public_root().joinpath(*parts)


def user_path(*parts: str | Path) -> Path:
    """Build a path under the active user (jsfeng) storage root."""
    return detect_user_root().joinpath(*parts)


def _resolve_in_group(
    raw: str,
    *,
    known: Sequence[str],
    env_var: str,
    probe_fn,
) -> str | None:
    split = _split_subpath(raw, _candidate_roots(known, env_var))
    if split is None:
        return None
    _matched_root, rel = split
    env_root = _env_root(env_var)
    if env_root:
        return _join_root_str(env_root, rel)

    existing = probe_fn()
    if len(existing) == 1:
        return _join_root_str(existing[0], rel)
    if len(existing) > 1:
        if _path_exists_for_probe(raw):
            return raw
        for root in existing:
            candidate = _join_root_str(root, rel)
            if _path_exists_for_probe(candidate):
                return candidate
        return _join_root_str(existing[0], rel)
    return raw


def resolve_path_str(
    path: str | Path,
    *,
    base_dir: str | Path | None = None,
) -> str:
    """Adaptively resolve a path (or `<file>.arrow#<row>` ref) across Host and Pod mounts.

    Fast path: when a single mount root exists on the machine, prefix remapping is pure
    string work with zero per-call stat().
    """
    raw = os.path.expanduser(os.path.expandvars(str(path)))
    remapped = _resolve_in_group(
        raw,
        known=KNOWN_PUBLIC_ROOTS,
        env_var=ENV_PUBLIC_ROOT,
        probe_fn=_probe_existing_public_roots,
    )
    if remapped is not None:
        return remapped

    remapped = _resolve_in_group(
        raw,
        known=KNOWN_USER_ROOTS,
        env_var=ENV_USER_ROOT,
        probe_fn=_probe_existing_user_roots,
    )
    if remapped is not None:
        return remapped

    candidate = Path(raw)
    if not candidate.is_absolute() and base_dir is not None:
        return str(resolve_path(base_dir) / candidate)
    return raw


def resolve_path(
    path: str | Path,
    *,
    base_dir: str | Path | None = None,
) -> Path:
    """Pathlib variant of resolve_path_str()."""
    return Path(resolve_path_str(path, base_dir=base_dir))


def remap_known_path(value: str) -> str:
    """Remap only strings that begin with a known public or user storage root.

    Unlike resolve_path_str(), non-path strings (captions, relative paths, env-var
    literals without known prefixes) are returned untouched without expandvars.
    """
    if not value or not value.startswith("/"):
        return value
    remapped = _resolve_in_group(
        value,
        known=KNOWN_PUBLIC_ROOTS,
        env_var=ENV_PUBLIC_ROOT,
        probe_fn=_probe_existing_public_roots,
    )
    if remapped is not None:
        return remapped
    remapped = _resolve_in_group(
        value,
        known=KNOWN_USER_ROOTS,
        env_var=ENV_USER_ROOT,
        probe_fn=_probe_existing_user_roots,
    )
    if remapped is not None:
        return remapped
    return value


def canonical_path_key(path: str | Path) -> str:
    """Normalize any known public/user mount prefix to the legacy canonical host root.

    Keeps Arrow index fingerprints, path_key() hashes, manifest stamps, bad-audio/exclude
    lookups, and text-cache fingerprints invariant across Host and Pod environments.
    """
    raw = str(path)
    split = _split_subpath(raw, _candidate_roots(KNOWN_PUBLIC_ROOTS, ENV_PUBLIC_ROOT))
    if split is not None:
        _matched_root, rel = split
        return _join_root_str(CANONICAL_PUBLIC_ROOT, rel)
    split = _split_subpath(raw, _candidate_roots(KNOWN_USER_ROOTS, ENV_USER_ROOT))
    if split is not None:
        _matched_root, rel = split
        return _join_root_str(CANONICAL_USER_ROOT, rel)
    return raw


def remap_config_paths(cfg) -> None:
    """In-place remap of known storage-root string values inside a resolved OmegaConf tree."""
    from omegaconf import DictConfig, ListConfig

    if isinstance(cfg, DictConfig):
        for key in list(cfg.keys()):
            val = cfg._get_node(key)
            if val is None or val._is_none() or val._is_missing():
                continue
            item = cfg[key]
            if isinstance(item, str):
                mapped = remap_known_path(item)
                if mapped != item:
                    cfg[key] = mapped
            elif isinstance(item, (DictConfig, ListConfig)):
                remap_config_paths(item)
    elif isinstance(cfg, ListConfig):
        for idx in range(len(cfg)):
            item = cfg[idx]
            if isinstance(item, str):
                mapped = remap_known_path(item)
                if mapped != item:
                    cfg[idx] = mapped
            elif isinstance(item, (DictConfig, ListConfig)):
                remap_config_paths(item)


if __name__ == "__main__":
    print(f"active_public_root={detect_public_root()}")
    print(f"active_user_root={detect_user_root()}")
    print(f"is_pod_env={_is_pod_env()}")
    for arg in sys.argv[1:]:
        print(f"input={arg}")
        print(f"  resolved={resolve_path_str(arg)}")
        print(f"  canonical={canonical_path_key(arg)}")
