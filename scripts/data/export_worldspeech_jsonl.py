"""WorldSpeech as one CommonVoice-style JSONL manifest per locale, audio left in the repacked Arrow blobs.

Each row of ``qa_sidecar/<locale>/<split>-NNNNN.parquet`` becomes one line whose ``path`` is the blob ref
``<blobs>/<locale>/<split>-NNNNN.arrow#<row>``: the exact string the parquet manifest yields at index time
(``chrome/data/manifest.py``), so path hashes, the holdout split and sample_seed subsets stay the same.
Every shard is checked against its blob (row count, segment_id); rows whose blob audio is null are skipped.

Fields follow ``ASR/jsonl_chrome/commonvoice_*.jsonl``: ``path, resp, set, subset, text, duration, language,
dialect, locale, uid`` first (``language`` / ``dialect`` are the full names of the two resp tags; ``set`` is
train or test from the shard name, ``subset`` its source prefix such as committee or in_hi_rj, else null),
then the other sidecar columns as they are. The sidecar's language code becomes ``lang_code`` and
``text_norm`` becomes ``text``. ``set == train`` selects exactly the shards of ``include: "*train-*.parquet"``.
Float fields are rounded to ``--decimals`` (3) places, ``duration`` too (≤ 0.5 ms off).

    python scripts/data/export_worldspeech_jsonl.py
    python scripts/data/export_worldspeech_jsonl.py --locales en_us zh_tw --workers 16
    python scripts/data/export_worldspeech_jsonl.py --out /tmp/ws_jsonl --locales ar_bh

Output: <out>/worldspeech_<locale>.jsonl and <out>/report.json.
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path

import orjson

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from chrome.data.blobs import blob_path, blob_ref, check_blob_rows, null_audio_rows  # noqa: E402
from chrome.paths import public_path, resolve_path  # noqa: E402

DATA = public_path("0_DATA/1_AUDIO/SPEECH/WorldSpeech")
# [<subset>-]<split>-<rest>: train-00003-c02, train-c9-00001, committee-train-00000, in_hi_rj-test-00001.
SHARD_RE = re.compile(r"^(?:(?P<subset>.+?)-)?(?P<split>train|test)-")
TAGS_RE = re.compile(r"^\[SPEECH\]: <d>\[(?P<language>[^\]]*)\]\[(?P<dialect>[^\]]*)\]")
RENAMED = {"language": "lang_code", "text_norm": "text"}
LEADING = ("path", "resp", "set", "subset", "text", "duration", "language", "dialect", "locale", "uid")


def shard_split(file: Path) -> tuple[str, str | None]:
    """(train | test, source prefix or None); set == train selects what ``include: "*train-*.parquet"`` does."""
    match = SHARD_RE.match(file.name)
    if match is None:
        raise ValueError(f"cannot tell train / test from shard name {file.name}")
    return match["split"], match["subset"]


def rounded(value, decimals: int | None):
    if decimals is None or not isinstance(value, float) or not math.isfinite(value):
        return value
    return round(value, decimals)


def convert(row: dict, ref: str, locale: str, split: str, subset: str | None, decimals: int | None = None) -> dict:
    row = {k: rounded(v, decimals) for k, v in row.items()}
    tags = TAGS_RE.match(row.get("resp") or "")
    extra = {RENAMED.get(k, k): v for k, v in row.items()}
    head = {
        "path": ref,
        "resp": row.get("resp"),
        "set": split,
        "subset": subset,
        "text": row.get("text_norm"),
        "duration": row.get("duration"),
        "language": tags["language"] if tags else None,
        "dialect": tags["dialect"] if tags else None,
        "locale": locale,
        "uid": row.get("segment_id"),
    }
    return {**head, **{k: v for k, v in extra.items() if k not in LEADING}}


def export_shard(job: tuple[str, str, str, int | None]) -> dict:
    """One sidecar shard → JSONL bytes (in row order) plus its counts; errors are reported, not raised."""
    import pyarrow.parquet as pq

    sidecar, blobs, locale, decimals = job
    file = Path(sidecar)
    result = {"locale": locale, "file": sidecar, "set": None, "rows": 0, "written": 0, "null_audio": 0,
              "untagged": 0, "tags": Counter(), "data": b""}
    try:
        split, subset = shard_split(file)
        result["set"] = split if subset is None else f"{subset}-{split}"
        rows = pq.read_table(file).to_pylist()
        blob = blob_path(blobs, file)
        segments = [r.get("segment_id") for r in rows]
        check_blob_rows(blob, len(rows), 0, {"segment_id": segments} if all(s is not None for s in segments) else None)
        empty = set(null_audio_rows(blob, 0, len(rows)))
        lines = []
        for i, row in enumerate(rows):
            if i in empty:
                continue
            line = convert(row, blob_ref(blob, i), locale, split, subset, decimals)
            if line["language"] is None:
                result["untagged"] += 1
            else:
                result["tags"][f"[{line['language']}][{line['dialect']}]"] += 1
            lines.append(orjson.dumps(line, option=orjson.OPT_SERIALIZE_NUMPY))
        result.update(rows=len(rows), written=len(lines), null_audio=len(empty),
                      data=b"\n".join(lines) + (b"\n" if lines else b""))
    except Exception as error:  # one bad shard must not stop the export; it is reported and its locale kept partial
        result["error"] = f"{type(error).__name__}: {error}"
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sidecar", type=Path, default=DATA / "qa_sidecar")
    parser.add_argument("--blobs", type=Path, default=DATA / "data")
    parser.add_argument("--out", type=Path, default=DATA / "jsonl_chrome")
    parser.add_argument("--locales", nargs="*", help="default: every locale dir under --sidecar")
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--decimals", type=int, default=3, help="round float fields; -1 keeps full precision")
    args = parser.parse_args()
    args.sidecar = resolve_path(args.sidecar)
    args.blobs = resolve_path(args.blobs)
    args.out = resolve_path(args.out)
    decimals = None if args.decimals < 0 else args.decimals

    locales = args.locales or sorted(p.name for p in args.sidecar.iterdir() if p.is_dir())
    missing = [loc for loc in locales if not (args.sidecar / loc).is_dir()]
    if missing:
        raise SystemExit(f"no sidecar dir for {missing}")
    jobs = [(str(f), str(args.blobs), loc, decimals) for loc in locales for f in sorted((args.sidecar / loc).glob("*.parquet"))]
    remaining = Counter(job[2] for job in jobs)
    args.out.mkdir(parents=True, exist_ok=True)
    report_path = args.out / "report.json"
    report = json.loads(report_path.read_text()) if report_path.is_file() else {}

    writers: dict[str, object] = {}
    stats: dict[str, dict] = {}
    started = last = time.monotonic()
    done = 0
    print(f"[ws-jsonl] {len(locales)} locales, {len(jobs)} shards → {args.out}", flush=True)
    with mp.get_context("fork").Pool(max(1, min(args.workers, len(jobs)))) as pool:
        # imap keeps shard order, so each locale file lists its shards in sorted order.
        for result in pool.imap(export_shard, jobs, chunksize=1):
            loc = result["locale"]
            if loc not in writers:
                writers[loc] = (args.out / f"worldspeech_{loc}.jsonl.partial").open("wb")
                stats[loc] = {"files": 0, "rows": 0, "written": 0, "null_audio": 0, "untagged": 0,
                              "sets": Counter(), "tags": Counter(), "errors": []}
            entry = stats[loc]
            entry["files"] += 1
            if "error" in result:
                entry["errors"].append(f"{Path(result['file']).name}: {result['error']}")
                print(f"[ws-jsonl] FAILED {result['file']}: {result['error']}", flush=True)
            else:
                writers[loc].write(result["data"])
                for key in ("rows", "written", "null_audio", "untagged"):
                    entry[key] += result[key]
                entry["sets"][result["set"]] += result["written"]
                entry["tags"].update(result["tags"])
            remaining[loc] -= 1
            if remaining[loc] == 0:
                writers.pop(loc).close()
                partial = args.out / f"worldspeech_{loc}.jsonl.partial"
                os.replace(partial, args.out / f"worldspeech_{loc}.jsonl")
                report[loc] = {**entry, "sets": dict(entry["sets"].most_common()), "tags": dict(entry["tags"].most_common())}
                print(f"[ws-jsonl] {loc}: {entry['written']} rows ({entry['null_audio']} null audio, "
                      f"{len(entry['errors'])} failed shards) {dict(entry['sets'])}", flush=True)
            done += 1
            if time.monotonic() - last > 30:
                last = time.monotonic()
                print(f"[ws-jsonl] {done}/{len(jobs)} shards, {int(last - started)}s", flush=True)
    report_path.write_text(json.dumps(dict(sorted(report.items())), indent=2, ensure_ascii=False) + "\n")
    failed = sum(len(stats[loc]["errors"]) for loc in stats)
    total = sum(stats[loc]["written"] for loc in stats)
    print(f"[ws-jsonl] wrote {total} rows for {len(stats)} locales in {time.monotonic() - started:.0f}s, "
          f"{failed} failed shards → {args.out}", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
