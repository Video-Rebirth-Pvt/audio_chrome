"""Rebuild ws_* indexes from the exported JSONL and compare them with the indexes training uses.

Each named source keeps its config (keep filters, max_records, sample_seed, lengths) except that it reads
``<jsonl>/worldspeech_<locale>.jsonl`` with ``keep.set = train`` instead of ``qa_sidecar/<locale>/*train-*.parquet``.
The rebuilt index goes to a scratch dir; every column must equal the current one row for row (sorted by key).

    python scripts/data/check_worldspeech_jsonl.py ws_ar_bh ws_en_us
    python scripts/data/check_worldspeech_jsonl.py ws_zh_tw --config configs/train/t2a_10b_s20_ws_cv.yaml
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import pyarrow as pa

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from omegaconf import OmegaConf  # noqa: E402

from chrome.config import load_config  # noqa: E402
from chrome.data.index import INDEX_FILE, SourceSpec, build_source  # noqa: E402
from chrome.paths import public_path, resolve_path  # noqa: E402

DEFAULT_JSONL = public_path("0_DATA/1_AUDIO/SPEECH/WorldSpeech/jsonl_chrome")


def jsonl_source(source: dict, jsonl: Path) -> dict:
    locale = Path(source["paths"][0]).name
    manifest = jsonl / f"worldspeech_{locale}.jsonl"
    if not manifest.is_file():
        raise SystemExit(f"no {manifest}; run: bash scripts/data/export_worldspeech_jsonl.sh --locales {locale}")
    columns = {**(source.get("columns") or {}), "audio": "path"}
    # set first: test rows then drop as keep:set, and the other drop counts match the parquet build.
    keep = {"set": "train", **(source.get("keep") or {})}
    out = {k: v for k, v in source.items() if k not in ("include", "blobs", "sidecar")}
    return {**out, "paths": [str(manifest)], "columns": columns, "keep": keep}


def sorted_table(path: Path) -> pa.Table:
    table = pa.ipc.open_file(pa.memory_map(str(path))).read_all()
    return table.take(pa.array(np.argsort(table["key"].to_numpy(), kind="stable")))


def compare(name: str, old: Path, new: Path, tolerance: float) -> bool:
    """Same rows (paths, keys, holdout) and equal columns; float columns may differ by ``tolerance``."""
    a, b = sorted_table(old), sorted_table(new)
    print(f"[check] {name}: index_s20 {a.num_rows} rows, from JSONL {b.num_rows} rows")
    if a.schema.names != b.schema.names:
        print(f"[check] {name}: columns {a.schema.names} vs {b.schema.names}")
        return False
    if a.num_rows != b.num_rows or not a["path"].equals(b["path"]):
        gone, added = set(a["path"].to_pylist()), set(b["path"].to_pylist())
        print(f"[check] {name}: {len(gone - added)} rows only in index_s20, {len(added - gone)} only from JSONL, "
              f"e.g. {sorted(gone ^ added)[:2]}")
        print(f"[check] {name}: DIFFERENT")
        return False
    ok = exact = True
    for column in a.schema.names:
        if a[column].equals(b[column]):
            continue
        exact = False
        x, y = a[column].to_numpy(zero_copy_only=False), b[column].to_numpy(zero_copy_only=False)
        if np.issubdtype(x.dtype, np.floating):
            gap = np.abs(x.astype(np.float64) - y.astype(np.float64))
            print(f"[check] {name}: {column} differs in {int((gap > 0).sum())} rows, max {gap.max():.2e}")
            ok &= bool(gap.max() <= tolerance)
        else:
            row = int(np.flatnonzero(x != y)[0])
            print(f"[check] {name}: {column} differs in {int((x != y).sum())} rows, e.g. {x[row]!r} vs {y[row]!r}")
            ok = False
    old_meta = json.loads((old.parent / "meta.json").read_text())
    new_meta = json.loads((new.parent / "meta.json").read_text())
    for key in ("train_rows", "holdout_rows", "drops"):
        if old_meta.get(key) != new_meta.get(key):
            print(f"[check] {name}: meta {key} {old_meta.get(key)} vs {new_meta.get(key)}")
    print(f"[check] {name}: {'IDENTICAL' if exact else 'SAME ROWS (floats within tolerance)' if ok else 'DIFFERENT'}")
    return ok


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("sources", nargs="+", help="ws_* source names, e.g. ws_ar_bh")
    parser.add_argument("--config", default="configs/train/t2a_1b_s20_ws_cv.yaml")
    parser.add_argument("--jsonl", type=Path, default=DEFAULT_JSONL)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--keep-scratch", action="store_true")
    parser.add_argument("--tolerance", type=float, default=5e-4, help="max float gap, e.g. duration rounded to 3 places")
    args = parser.parse_args()
    args.jsonl = resolve_path(args.jsonl)

    cfg = load_config(ROOT / args.config, [])
    data = cfg["data"]
    sources = {s["name"]: s for s in OmegaConf.to_container(data["sources"], resolve=True)}
    defaults = OmegaConf.to_container(data["source_defaults"], resolve=True) if data.get("source_defaults") else {}
    index_root = Path(data["index_root"])
    scratch = Path(tempfile.mkdtemp(prefix="ws_jsonl_check_"))
    OmegaConf.update(cfg, "data.index_root", str(scratch))
    ok = True
    try:
        for name in args.sources:
            if name not in sources:
                raise SystemExit(f"unknown source {name} in {args.config}")
            spec = SourceSpec.from_config(jsonl_source(sources[name], args.jsonl), defaults)
            build_source(spec, cfg, workers=args.workers, force=True)
            ok &= compare(name, index_root / name / INDEX_FILE, scratch / name / INDEX_FILE, args.tolerance)
    finally:
        if args.keep_scratch:
            print(f"[check] scratch indexes kept in {scratch}")
        else:
            shutil.rmtree(scratch, ignore_errors=True)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
