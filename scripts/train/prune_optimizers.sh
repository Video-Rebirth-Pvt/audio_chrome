#!/usr/bin/env bash
# Prune redundant optimizer.pt files under outputs/train/**/checkpoints/step_*/.
# Keeps all ema.safetensors, model.safetensors, and trainer.pt untouched so inference,
# evaluation, and warm-start (init_from) remain fully functional.
#
# Default protected checkpoints (optimizer.pt kept for seamless resume):
#   - outputs/train/t2a_10b_s20_v8_ref_clean/20261210_130633/checkpoints/step_0006000
#   - outputs/train/t2a_10b_s20_v7_ref_multilang/20261209_072818/checkpoints/step_0007000
#
# Executable commands (from anywhere):
#   # 1. Dry-run preview (default, deletes nothing)
#   bash scripts/train/prune_optimizers.sh
#
#   # 2. Delete only turbo_ops-owned optimizer.pt files (~412.8 GB, no sudo needed)
#   bash scripts/train/prune_optimizers.sh --scope turbo_ops --execute
#
#   # 3. Delete all 24 redundant optimizer.pt files (~1.82 TB, run with sudo or inside root Pod)
#   sudo bash scripts/train/prune_optimizers.sh --execute
#
#   # 4. Dry-run with extra protected checkpoints
#   bash scripts/train/prune_optimizers.sh --keep "v6_ref_allmodal/20261207_125233/checkpoints/step_0011000"
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/../.."

exec python3 - "$@" <<'PY'
from __future__ import annotations

import argparse
import os
import pwd
import sys
from pathlib import Path

DEFAULT_KEEP = [
    "t2a_10b_s20_v8_ref_clean/20261210_130633/checkpoints/step_0006000",
    "t2a_10b_s20_v7_ref_multilang/20261209_072818/checkpoints/step_0007000",
]


def fmt_size(num_bytes: int) -> str:
    gb = num_bytes / (1024 ** 3)
    if gb >= 1024:
        return f"{gb / 1024:.2f} TB ({gb:.1f} GB)"
    return f"{gb:.1f} GB"


def owner_name(uid: int) -> str:
    try:
        return pwd.getpwuid(uid).pw_name
    except KeyError:
        return str(uid)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Prune redundant optimizer.pt files while keeping all model/EMA weights intact."
    )
    p.add_argument(
        "--root",
        default="outputs/train",
        help="Root training output directory (default: outputs/train).",
    )
    p.add_argument(
        "--keep",
        action="append",
        default=[],
        help="Extra path substring to protect (can be passed multiple times).",
    )
    p.add_argument(
        "--no-default-keep",
        action="store_true",
        help="Disable the default protected list (v8/step_0006000 and v7/step_0007000).",
    )
    p.add_argument(
        "--scope",
        choices=["all", "turbo_ops", "root"],
        default="all",
        help="Filter candidate optimizer.pt files by directory owner (default: all).",
    )
    p.add_argument(
        "--execute",
        action="store_true",
        help="Actually delete candidate optimizer.pt files. Omit for dry-run preview.",
    )
    return p.parse_args()


def main() -> int:
    args = parse_args()
    root = Path(args.root)
    if not root.is_dir():
        print(f"[ERROR] Root directory not found: {root}", file=sys.stderr)
        return 1

    keep_patterns = ([] if args.no_default_keep else list(DEFAULT_KEEP)) + list(args.keep)
    candidates: list[Path] = []
    for dirpath, _, filenames in os.walk(root):
        p = Path(dirpath)
        if p.name.startswith("step_") and "checkpoints" in p.parts and "optimizer.pt" in filenames:
            candidates.append(p / "optimizer.pt")
    candidates.sort()

    if not candidates:
        print(f"[INFO] No optimizer.pt files found under {root}")
        return 0

    kept: list[tuple[Path, int, str]] = []
    skipped_scope: list[tuple[Path, int, str]] = []
    skipped_unsafe: list[tuple[Path, int, str]] = []
    targets: list[tuple[Path, int, str, bool]] = []

    for opt_path in candidates:
        ckpt_dir = opt_path.parent
        rel_dir = ckpt_dir.as_posix()
        size = opt_path.stat().st_size
        dir_owner = owner_name(ckpt_dir.stat().st_uid)

        if any(pat in rel_dir for pat in keep_patterns):
            kept.append((opt_path, size, dir_owner))
            continue

        if args.scope != "all" and dir_owner != args.scope:
            skipped_scope.append((opt_path, size, dir_owner))
            continue

        has_weights = (ckpt_dir / "ema.safetensors").is_file() or (ckpt_dir / "model.safetensors").is_file()
        if not has_weights:
            skipped_unsafe.append((opt_path, size, dir_owner))
            continue

        writable = os.access(ckpt_dir, os.W_OK)
        targets.append((opt_path, size, dir_owner, writable))

    mode = "EXECUTE" if args.execute else "DRY-RUN"
    print(f"=== prune_optimizers ({mode}) | root={root} | scope={args.scope} ===")
    print()

    print(f"[PROTECTED] Keeping {len(kept)} optimizer.pt file(s):")
    for p, sz, own in kept:
        print(f"  KEEP   {sz / 1024**3:6.1f} GB  ({own:<9})  {p}")
    print()

    if skipped_unsafe:
        print(f"[WARNING] Skipped {len(skipped_unsafe)} checkpoint(s) missing ema/model safetensors:")
        for p, sz, own in skipped_unsafe:
            print(f"  UNSAFE {sz / 1024**3:6.1f} GB  ({own:<9})  {p}")
        print()

    if skipped_scope:
        print(f"[INFO] Excluded by --scope={args.scope}: {len(skipped_scope)} file(s), "
              f"{fmt_size(sum(x[1] for x in skipped_scope))}")
        print()

    print(f"[TARGETS] {len(targets)} optimizer.pt file(s) scheduled for removal:")
    freed = 0
    deleted_count = 0
    denied: list[tuple[Path, int, str]] = []

    for p, sz, own, writable in targets:
        if not args.execute:
            perm_note = "ok" if writable else "needs sudo/root"
            print(f"  WOULD DELETE  {sz / 1024**3:6.1f} GB  ({own:<9} | {perm_note:<15})  {p}")
            freed += sz
        else:
            if not writable:
                print(f"  DENIED        {sz / 1024**3:6.1f} GB  ({own:<9} | needs sudo/root)  {p}")
                denied.append((p, sz, own))
                continue
            try:
                p.unlink()
                print(f"  DELETED       {sz / 1024**3:6.1f} GB  ({own:<9})  {p}")
                freed += sz
                deleted_count += 1
            except PermissionError:
                print(f"  DENIED        {sz / 1024**3:6.1f} GB  ({own:<9} | permission denied)  {p}")
                denied.append((p, sz, own))

    print()
    print("-" * 80)
    print(f"Protected : {len(kept)} file(s), {fmt_size(sum(x[1] for x in kept))}")
    if not args.execute:
        need_root = sum(1 for _, _, _, w in targets if not w)
        print(f"Reclaim   : {len(targets)} file(s), {fmt_size(freed)} (DRY-RUN: nothing deleted)")
        if need_root:
            print(f"Notice    : {need_root} target file(s) require root privileges.")
            print("            Run `bash scripts/train/prune_optimizers.sh --scope turbo_ops --execute` now,")
            print("            or `sudo bash scripts/train/prune_optimizers.sh --execute` (or inside root Pod) for all.")
    else:
        print(f"Deleted   : {deleted_count} file(s), freed {fmt_size(freed)}")
        if denied:
            print(f"Denied    : {len(denied)} file(s), {fmt_size(sum(x[1] for x in denied))} "
                  "(re-run with `sudo bash scripts/train/prune_optimizers.sh --execute` or inside root Pod)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
PY
