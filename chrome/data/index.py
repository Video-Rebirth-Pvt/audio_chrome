"""Per-source training index: manifests scanned once in parallel, stored as a memory-mapped Arrow file.

Layout under ``data.index_root``::

    <source>/index.arrow   path, caption, duration, seconds, sample_rate, text_tokens, key, holdout
    <source>/meta.json     fingerprints, drop counts, hours, length and caption histograms

Every row is already a training clip: ``seconds`` is the whole-second length it is cut or padded to.
"""

from __future__ import annotations

import hashlib
import json
import math
import multiprocessing as mp
import os
import shutil
import time
from collections import Counter
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pyarrow as pa
from omegaconf import OmegaConf

from chrome.data.manifest import Columns, first_value, iter_rows, keep_check, manifest_stamp, plan_chunks
from chrome.paths import canonical_path_key, resolve_path

INDEX_VERSION = 1
INDEX_FILE = "index.arrow"
META_FILE = "meta.json"
HOLDOUT_SCALE = 1_000_000

SCHEMA = pa.schema(
    [
        ("path", pa.large_string()),
        ("caption", pa.large_string()),
        ("duration", pa.float32()),
        ("seconds", pa.uint8()),
        ("sample_rate", pa.int32()),
        ("text_tokens", pa.int32()),
        ("key", pa.uint64()),
    ]
)


@dataclass(frozen=True)
class LengthPolicy:
    """Whole-second clip lengths in [min_seconds, max_seconds].

    An overrun of less than ``slack`` past a whole second is cropped off. Otherwise ``fit: pad`` rounds up
    and zero-pads (at most one second; speech and events keep their endings) and ``fit: crop`` rounds down
    and takes a random window (music). Longer than ``max + slack``: ``long: drop`` or ``long: crop``.
    """

    min_seconds: int
    max_seconds: int
    slack: float = 0.1

    def seconds_for(self, duration: float, fit: str, long: str) -> int | str:
        if duration < self.min_seconds - 1e-3:
            return "too_short"
        if duration >= self.max_seconds + self.slack:
            return self.max_seconds if long == "crop" else "too_long"
        whole = math.floor(duration + 1e-6)
        seconds = whole if (duration - whole < self.slack or fit == "crop") else whole + 1
        return min(max(seconds, self.min_seconds), self.max_seconds)


@dataclass(frozen=True)
class SourceSpec:
    name: str
    paths: tuple[str, ...]
    task: str = "misc"
    # Sources sharing a group count as one for validation (data.val.per_source clips, split evenly over
    # their tasks) and log loss as <group>/<task> plus <group>. None: the source is its own group.
    group: str | None = None
    # None: loader mixes this source in proportion to its train rows (after max_records).
    weight: float | None = None
    columns: Columns = field(default_factory=Columns)
    keep: Mapping = field(default_factory=dict)
    fit: str = "pad"
    long: str = "drop"
    caption_prefix: str = ""
    max_records: int | None = None
    # Train rows up to this many hours of clips (the `seconds` column, as inspect reports), in hash order.
    max_hours: float | None = None
    # Reorders the train rows before max_records / max_hours cut them, so another seed keeps another random
    # subset. None: the path-hash order. The holdout split does not depend on it.
    sample_seed: int | None = None
    # When True, take the tail of the sample_seed order (prioritizing rows dropped by a prior cap).
    sample_reverse: bool = False
    # Shortest clip in seconds for this source; None: audio.min_seconds.
    min_seconds: int | None = None
    holdout_ppm: int = 500
    # Glob on manifest file names inside a directory path, e.g. "train-*.parquet".
    include: str | None = None
    # Parquet joined row by row: <sidecar>/<parent dir of the manifest>/<manifest file name>.
    sidecar: str | None = None
    # Audio as Arrow: <blobs>/<parent dir>/<stem>.arrow, repacked from embedded parquet audio
    # (scripts/data/repack_audio.sh) or migrated next to the shard (scripts/data/migrate_audio.sh).
    blobs: str | None = None

    @classmethod
    def from_config(cls, source, defaults) -> "SourceSpec":
        merged = {**_plain(defaults), **_plain(source)}
        paths = merged.get("paths") or ([merged["path"]] if merged.get("path") else [])
        if not merged.get("name") or not paths:
            raise ValueError(f"every source needs a name and paths: {merged}")
        spec = cls(
            name=str(merged["name"]),
            paths=tuple(str(p) for p in paths),
            task=str(merged.get("task", "misc")),
            group=_optional_str(merged.get("group")),
            weight=_optional_float(merged.get("weight")),
            columns=Columns.from_config(merged.get("columns")),
            keep=merged.get("keep") or {},
            fit=str(merged.get("fit", "pad")),
            long=str(merged.get("long", "drop")),
            caption_prefix=str(merged.get("caption_prefix") or ""),
            max_records=None if merged.get("max_records") in (None, "") else int(merged["max_records"]),
            max_hours=_optional_float(merged.get("max_hours")),
            sample_seed=None if merged.get("sample_seed") in (None, "") else int(merged["sample_seed"]),
            sample_reverse=bool(merged.get("sample_reverse", False)),
            min_seconds=None if merged.get("min_seconds") in (None, "") else int(merged["min_seconds"]),
            holdout_ppm=int(merged.get("holdout_ppm", 500)),
            include=_optional_str(merged.get("include")),
            sidecar=_optional_str(merged.get("sidecar")),
            blobs=_optional_str(merged.get("blobs")),
        )
        if spec.fit not in ("pad", "crop") or spec.long not in ("drop", "crop"):
            raise ValueError(f"{spec.name}: fit must be pad|crop and long drop|crop")
        if spec.weight is not None and spec.weight < 0:
            raise ValueError(f"{spec.name}: weight must be >= 0")
        if spec.max_records is not None and spec.max_records < 0:
            raise ValueError(f"{spec.name}: max_records must be >= 0")
        if spec.max_hours is not None and spec.max_hours < 0:
            raise ValueError(f"{spec.name}: max_hours must be >= 0")
        if spec.min_seconds is not None and spec.min_seconds < 1:
            raise ValueError(f"{spec.name}: min_seconds must be >= 1")
        if spec.sample_seed is not None and spec.sample_seed < 0:
            raise ValueError(f"{spec.name}: sample_seed must be >= 0")
        return spec

    def content(self) -> dict:
        """Fields that change the index contents (weight, task, group do not; min_seconds goes in via the policy)."""
        data = asdict(self)
        data.pop("weight")
        data.pop("task")
        data.pop("group")
        data.pop("min_seconds")
        data["paths"] = tuple(canonical_path_key(p) for p in data["paths"])
        for key in ("include", "sidecar", "blobs", "max_hours"):
            if data[key] is None:
                # Indexes built before these keys existed keep their fingerprint.
                data.pop(key)
        for key in ("sidecar", "blobs"):
            if key in data:
                data[key] = canonical_path_key(data[key])
        if data["sample_seed"] is None or (self.max_records is None and self.max_hours is None):
            # Without a cap every train row is kept whatever the order.
            data.pop("sample_seed")
        if not data["sample_reverse"] or (self.max_records is None and self.max_hours is None):
            # Keep fingerprints of existing indexes invariant when sample_reverse is unused or no cap applies.
            data.pop("sample_reverse")
        # Keep fingerprints of existing indexes invariant when optional ref/emotion columns are unused.
        cols = data.get("columns")
        if isinstance(cols, dict):
            for opt_key in ("ref_audio", "ref_duration", "ref_start", "ref_end", "caption_emo", "caption_emo_style"):
                if not cols.get(opt_key):
                    cols.pop(opt_key, None)
        return data

    def stamps(self) -> list[tuple[str, int, int]]:
        return manifest_stamp(self.paths, self.include, self.sidecar, self.blobs)

    @property
    def val_group(self) -> str:
        return self.group or self.name

    @property
    def metric(self) -> str:
        """Loss metric name: the source name, or <group>/<task> inside a group."""
        return self.name if self.group is None else f"{self.group}/{self.task}"


def _optional_float(value) -> float | None:
    if value in (None, ""):
        return None
    return float(value)


def _optional_str(value) -> str | None:
    if value in (None, ""):
        return None
    return str(value)


def mixture_weight(spec: "SourceSpec", n_rows: int) -> float:
    """Sampling weight: an explicit ``weight``, otherwise the number of train rows kept."""
    return float(n_rows) if spec.weight is None else float(spec.weight)


def _plain(value) -> dict:
    if value is None:
        return {}
    if OmegaConf.is_config(value):
        return OmegaConf.to_container(value, resolve=True)
    return dict(value)


def source_specs(cfg) -> list[SourceSpec]:
    data = cfg["data"]
    specs = [SourceSpec.from_config(s, data.get("source_defaults")) for s in data["sources"]]
    names = [s.name for s in specs]
    if len(set(names)) != len(names):
        raise ValueError(f"source names must be unique: {names}")
    return specs


def length_policy(cfg, spec: SourceSpec | None = None) -> LengthPolicy:
    """The run's policy, with ``spec.min_seconds`` in place of ``audio.min_seconds`` when the source sets it."""
    audio, data = cfg["audio"], cfg["data"]
    lo, hi = int(audio["min_seconds"]), int(audio["max_seconds"])
    if spec is not None and spec.min_seconds is not None:
        lo = spec.min_seconds
        if lo > hi:
            raise ValueError(f"{spec.name}: min_seconds {lo} > audio.max_seconds {hi}")
    return LengthPolicy(lo, hi, float(data["slack_seconds"]))


def path_key(path: str) -> int:
    canonical = canonical_path_key(path)
    return int.from_bytes(hashlib.blake2b(canonical.encode("utf-8"), digest_size=8).digest(), "little")


def sample_order(keys: np.ndarray, seed: int | None) -> np.ndarray:
    """Sort keys for the cap: the path keys themselves, or a splitmix64 mix of key and seed."""
    if seed is None:
        return keys
    with np.errstate(over="ignore"):
        z = keys.astype(np.uint64) + np.uint64(seed + 1) * np.uint64(0x9E3779B97F4A7C15)
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        return z ^ (z >> np.uint64(31))


def read_path_list(path: str | Path) -> set[str]:
    """Paths from a preview-style JSON list (``audio`` / ``ref_audio`` fields) or a text file (first tab field per line)."""
    path = resolve_path(path)
    if not path.is_file():
        return set()
    if path.suffix == ".json":
        items = json.loads(path.read_text(encoding="utf-8"))
        paths: set[str] = set()
        for i in items:
            if isinstance(i, Mapping):
                for key in ("audio", "ref_audio"):
                    val = i.get(key)
                    if val:
                        paths.add(str(val))
            elif i:
                paths.add(str(i))
        return paths
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    return {line.split("\t", 1)[0].strip() for line in lines if line.strip()}


def _paths_from(lists) -> set[str]:
    found: set[str] = set()
    for item in lists or []:
        found |= read_path_list(item)
    return found


def _norm_stamps(stamps) -> list[list]:
    return [[canonical_path_key(s[0]), int(s[1]), int(s[2])] for s in (stamps or [])]


def config_fingerprint(spec: SourceSpec, cfg) -> str:
    data = cfg["data"]
    payload = {
        "version": INDEX_VERSION,
        "source": spec.content(),
        "policy": asdict(length_policy(cfg, spec)),
        "max_text_tokens": int(data["max_text_tokens"]),
        "tokenizer": canonical_path_key(str(data["tokenizer"])),
        "exclude": sorted({canonical_path_key(p) for p in _paths_from(data.get("exclude"))}),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()[:16]


# ---------------------------------------------------------------- build (worker side)

_WORKER: dict = {}


def _init_worker(tokenizer_dir: str, exclude: set[str], bad: set[str]) -> None:
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    from chrome.data.captions import load_caption_tokenizer

    _WORKER.update(tokenizer=load_caption_tokenizer(tokenizer_dir), exclude=exclude, bad=bad)


def probe_duration(path: str) -> float | None:
    from chrome.data.audio_io import audio_source

    try:
        source = audio_source(path)
    except Exception:
        return None
    try:
        import soundfile as sf

        info = sf.info(source())
        if info.frames > 0 and info.samplerate > 0:
            return info.frames / info.samplerate
    except Exception:
        pass
    try:
        import torchaudio

        info = torchaudio.info(source())
        if info.num_frames > 0 and info.sample_rate > 0:
            return info.num_frames / info.sample_rate
    except Exception:
        pass
    return None


def _number(value, cast):
    try:
        return cast(float(value))
    except (TypeError, ValueError):
        return None


def _scan_chunk(job: dict) -> dict:
    from chrome.data.captions import caption_lengths

    spec: SourceSpec = job["spec"]
    policy: LengthPolicy = job["policy"]
    exclude, bad = _WORKER["exclude"], _WORKER["bad"]
    drops: Counter = Counter()
    # Rows that passed a keep range only because that field was missing (null, "" or NaN).
    keep_missing: Counter = Counter()
    scanned = 0
    has_ref = bool(spec.columns.ref_audio)
    has_ref_span = has_ref and bool(spec.columns.ref_start or spec.columns.ref_end)
    has_emo = bool(spec.columns.caption_emo)
    has_emo_style = bool(spec.columns.caption_emo_style)
    cols = {name: [] for name in ("path", "caption", "duration", "seconds", "sample_rate")}
    if has_ref:
        cols["ref_path"] = []
        cols["ref_duration"] = []
    if has_ref_span:
        cols["ref_start"] = []
        cols["ref_end"] = []
    if has_emo:
        cols["caption_emo"] = []
    if has_emo_style:
        cols["caption_emo_style"] = []
    for row in iter_rows(job["chunk"]):
        scanned += 1
        if row is None:
            drops["bad_json"] += 1
            continue
        path = first_value(row, spec.columns.audio)
        if not path:
            drops["no_audio"] += 1
            continue
        if spec.keep:
            failed, missing = keep_check(row, spec.keep)
            if failed is not None:
                drops[f"keep:{failed}"] += 1
                continue
            keep_missing.update(missing)
        path = str(path)
        canonical = canonical_path_key(path)
        caption = str(first_value(row, spec.columns.caption) or "").strip()
        if not caption:
            drops["no_caption"] += 1
            continue
        if canonical in exclude:
            drops["excluded"] += 1
            continue
        if canonical in bad:
            drops["bad_audio"] += 1
            continue
        duration = _number(first_value(row, spec.columns.duration), float)
        if not duration or duration <= 0:
            duration = probe_duration(path)
            if duration is None:
                drops["probe_failed"] += 1
                continue
        seconds = policy.seconds_for(duration, spec.fit, spec.long)
        if isinstance(seconds, str):
            drops[seconds] += 1
            continue
        cols["path"].append(path)
        cols["caption"].append(spec.caption_prefix + caption)
        cols["duration"].append(duration)
        cols["seconds"].append(seconds)
        cols["sample_rate"].append(_number(first_value(row, spec.columns.sample_rate), int) or 0)
        if has_ref:
            raw_ref = first_value(row, spec.columns.ref_audio)
            ref_path = str(raw_ref).strip() if raw_ref else ""
            if ref_path and canonical_path_key(ref_path) in bad:
                ref_path = ""
            ref_dur = _number(first_value(row, spec.columns.ref_duration), float) if (ref_path and spec.columns.ref_duration) else None
            if ref_path and (ref_dur is None or ref_dur <= 0):
                ref_dur = probe_duration(ref_path) or 0.0
            if not ref_path or (ref_dur or 0.0) <= 0:
                ref_path, ref_dur = "", 0.0
            cols["ref_path"].append(ref_path)
            cols["ref_duration"].append(float(ref_dur))
            if has_ref_span:
                rs = _number(first_value(row, spec.columns.ref_start), float) if (ref_path and spec.columns.ref_start) else None
                re_ = _number(first_value(row, spec.columns.ref_end), float) if (ref_path and spec.columns.ref_end) else None
                if ref_path and rs is not None and re_ is not None and re_ > rs >= 0.0:
                    rs_f = max(0.0, min(float(rs), float(ref_dur)))
                    re_f = max(rs_f, min(float(re_), float(ref_dur)))
                else:
                    rs_f, re_f = 0.0, 0.0
                cols["ref_start"].append(rs_f)
                cols["ref_end"].append(re_f)
        if has_emo:
            emo_cap = str(first_value(row, spec.columns.caption_emo) or "").strip()
            cols["caption_emo"].append((spec.caption_prefix + emo_cap) if emo_cap else "")
        if has_emo_style:
            style_cap = str(first_value(row, spec.columns.caption_emo_style) or "").strip()
            cols["caption_emo_style"].append((spec.caption_prefix + style_cap) if style_cap else "")

    tokens = np.asarray(caption_lengths(_WORKER["tokenizer"], cols["caption"]), dtype=np.int32)
    if has_emo:
        emo_tokens = np.asarray(caption_lengths(_WORKER["tokenizer"], cols["caption_emo"]), dtype=np.int32)
        tokens = np.maximum(tokens, emo_tokens)
    if has_emo_style:
        style_tokens = np.asarray(caption_lengths(_WORKER["tokenizer"], cols["caption_emo_style"]), dtype=np.int32)
        tokens = np.maximum(tokens, style_tokens)
    fits = tokens <= job["max_text_tokens"]
    drops["caption_too_long"] += int((~fits).sum())
    keep = np.flatnonzero(fits)
    fields = list(SCHEMA)
    arrays = {
        "path": pa.array([cols["path"][i] for i in keep], pa.large_string()),
        "caption": pa.array([cols["caption"][i] for i in keep], pa.large_string()),
        "duration": pa.array(np.asarray(cols["duration"], np.float32)[keep]),
        "seconds": pa.array(np.asarray(cols["seconds"], np.uint8)[keep]),
        "sample_rate": pa.array(np.asarray(cols["sample_rate"], np.int32)[keep]),
        "text_tokens": pa.array(tokens[keep]),
        "key": pa.array(np.asarray([path_key(cols["path"][i]) for i in keep], np.uint64)),
    }
    if has_ref:
        fields.extend([pa.field("ref_path", pa.large_string()), pa.field("ref_duration", pa.float32())])
        arrays["ref_path"] = pa.array([cols["ref_path"][i] for i in keep], pa.large_string())
        arrays["ref_duration"] = pa.array(np.asarray(cols["ref_duration"], np.float32)[keep])
    if has_ref_span:
        fields.extend([pa.field("ref_start", pa.float32()), pa.field("ref_end", pa.float32())])
        arrays["ref_start"] = pa.array(np.asarray(cols["ref_start"], np.float32)[keep])
        arrays["ref_end"] = pa.array(np.asarray(cols["ref_end"], np.float32)[keep])
    if has_emo:
        fields.append(pa.field("caption_emo", pa.large_string()))
        arrays["caption_emo"] = pa.array([cols["caption_emo"][i] for i in keep], pa.large_string())
    if has_emo_style:
        fields.append(pa.field("caption_emo_style", pa.large_string()))
        arrays["caption_emo_style"] = pa.array([cols["caption_emo_style"][i] for i in keep], pa.large_string())
    chunk_schema = pa.schema(fields)
    table = pa.table(arrays, schema=chunk_schema)
    with pa.OSFile(job["dest"], "wb") as sink, pa.ipc.new_file(sink, chunk_schema) as writer:
        writer.write_table(table)
    return {"scanned": scanned, "kept": table.num_rows, "drops": dict(drops), "keep_missing": dict(keep_missing)}


# ---------------------------------------------------------------- build (parent side)


def _histogram(values: np.ndarray) -> dict[str, int]:
    keys, counts = np.unique(values, return_counts=True)
    return {str(int(k)): int(c) for k, c in zip(keys, counts)}


def _stats(table: pa.Table, train: np.ndarray) -> dict:
    seconds = table["seconds"].to_numpy()[train].astype(np.int64)
    duration = table["duration"].to_numpy()[train].astype(np.float64)
    tokens = table["text_tokens"].to_numpy()[train]
    rates = table["sample_rate"].to_numpy()[train]
    if seconds.size == 0:
        return {"clip_hours": 0.0, "source_hours": 0.0}
    return {
        "clip_hours": float(seconds.sum() / 3600),
        "source_hours": float(duration.sum() / 3600),
        "mean_seconds": float(seconds.mean()),
        "seconds_hist": _histogram(seconds),
        "padded_rows": int((duration < seconds).sum()),
        "cropped_rows": int((duration > seconds + 1e-3).sum()),
        "text_tokens": {
            "mean": float(tokens.mean()),
            "p50": int(np.percentile(tokens, 50)),
            "p95": int(np.percentile(tokens, 95)),
            "p99": int(np.percentile(tokens, 99)),
            "max": int(tokens.max()),
        },
        "sample_rate_hist": _histogram(rates),
    }


def build_source(spec: SourceSpec, cfg, workers: int, force: bool = False, log=print) -> dict:
    data = cfg["data"]
    out = Path(data["index_root"]) / spec.name
    meta_path = out / META_FILE
    config_fp = config_fingerprint(spec, cfg)
    stamps = spec.stamps()
    if not force and meta_path.is_file():
        meta = json.loads(meta_path.read_text())
        if meta.get("config_fingerprint") == config_fp and _norm_stamps(meta.get("manifests")) == _norm_stamps(stamps):
            log(f"[index] {spec.name}: up to date ({meta['train_rows']} train rows), skipped")
            return meta

    started = time.monotonic()
    chunks = plan_chunks(
        spec.paths, max(1, int(float(data["build"]["chunk_mb"]) * (1 << 20))), spec.include, spec.sidecar, spec.blobs
    )
    tmp = out / f".tmp-{os.getpid()}"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    policy = length_policy(cfg, spec)
    jobs = [
        {
            "spec": spec,
            "policy": policy,
            "chunk": chunk,
            "max_text_tokens": int(data["max_text_tokens"]),
            "dest": str(tmp / f"{i:06d}.arrow"),
        }
        for i, chunk in enumerate(chunks)
    ]
    exclude = {canonical_path_key(p) for p in _paths_from(data.get("exclude"))}
    bad = {canonical_path_key(p) for p in _paths_from([data["bad_list"], *(data.get("extra_bad_lists") or [])])}
    drops: Counter = Counter()
    keep_missing: Counter = Counter()
    scanned = kept = 0
    log(f"[index] {spec.name}: {len(chunks)} chunks from {len(stamps)} manifest file(s), {workers} workers")
    last = time.monotonic()
    context = mp.get_context("fork")
    try:
        with context.Pool(
            min(workers, len(jobs)), initializer=_init_worker, initargs=(str(data["tokenizer"]), exclude, bad)
        ) as pool:
            for done, result in enumerate(pool.imap_unordered(_scan_chunk, jobs), start=1):
                scanned += result["scanned"]
                kept += result["kept"]
                drops.update(result["drops"])
                keep_missing.update(result["keep_missing"])
                if time.monotonic() - last > 10 or done == len(jobs):
                    last = time.monotonic()
                    log(
                        f"[index] {spec.name}: {done}/{len(jobs)} chunks, scanned {scanned}, kept {kept}, "
                        f"{int(last - started)}s"
                    )

        tables = [pa.ipc.open_file(pa.memory_map(job["dest"])).read_all() for job in jobs]
        table = pa.concat_tables(tables)
        keys = table["key"].to_numpy()
        _, first = np.unique(keys, return_index=True)
        if first.size < table.num_rows:
            drops["duplicate"] += table.num_rows - first.size
            table = table.take(pa.array(np.sort(first)))
            keys = table["key"].to_numpy()
        holdout = (keys % HOLDOUT_SCALE) < spec.holdout_ppm
        train = ~holdout
        # Hash order (mixed with sample_seed) is a fixed random order, so both caps are stable across rebuilds,
        # and raising one only adds rows.
        rows = np.flatnonzero(train)
        rows = rows[np.argsort(sample_order(keys[rows], spec.sample_seed), kind="stable")]
        if spec.sample_reverse:
            rows = rows[::-1]
        cut = rows.size
        if spec.max_records is not None and cut > spec.max_records:
            drops["max_records"] += cut - spec.max_records
            cut = spec.max_records
        if spec.max_hours is not None:
            within = int(np.searchsorted(np.cumsum(table["seconds"].to_numpy()[rows[:cut]]), spec.max_hours * 3600,
                                         side="right"))
            drops["max_hours"] += cut - within
            cut = within
        if cut < rows.size:
            selected = holdout.copy()
            selected[rows[:cut]] = True
            table = table.filter(pa.array(selected))
            holdout = holdout[selected]
            train = ~holdout
        table = table.append_column("holdout", pa.array(holdout))

        out.mkdir(parents=True, exist_ok=True)
        partial = out / (INDEX_FILE + ".partial")
        with pa.OSFile(str(partial), "wb") as sink, pa.ipc.new_file(sink, table.schema) as writer:
            writer.write_table(table, max_chunksize=1 << 20)
        os.replace(partial, out / INDEX_FILE)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    meta = {
        "version": INDEX_VERSION,
        "name": spec.name,
        "config_fingerprint": config_fp,
        "manifests": [list(s) for s in stamps],
        "source": spec.content(),
        "scanned": scanned,
        "rows": table.num_rows,
        "train_rows": int(train.sum()),
        "holdout_rows": int(holdout.sum()),
        "drops": dict(sorted(drops.items(), key=lambda kv: -kv[1])),
        "keep_missing": dict(sorted(keep_missing.items())),
        "train": _stats(table, train),
        "build_seconds": round(time.monotonic() - started, 1),
    }
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n")
    log(
        f"[index] {spec.name}: {meta['train_rows']} train + {meta['holdout_rows']} holdout rows, "
        f"{meta['train']['clip_hours']:.0f} h, {meta['build_seconds']}s"
    )
    return meta


# ---------------------------------------------------------------- read


class SourceIndex:
    """One source's index. Arrays the sampler needs are loaded eagerly; strings are read per row from the map."""

    def __init__(self, root: str | Path):
        self.root = Path(root)
        meta_path = self.root / META_FILE
        if not meta_path.is_file():
            raise FileNotFoundError(f"no index at {self.root}; run scripts/data/build_index.sh")
        self.meta = json.loads(meta_path.read_text())
        self._table: pa.Table | None = None
        self._pid = -1
        table = self.table
        self.seconds = table["seconds"].to_numpy()
        self.text_tokens = table["text_tokens"].to_numpy()
        self.holdout = table["holdout"].to_numpy(zero_copy_only=False)
        self.has_ref = "ref_path" in table.column_names and "ref_duration" in table.column_names
        self.ref_duration = table["ref_duration"].to_numpy() if self.has_ref else None
        self.has_ref_span = self.has_ref and "ref_start" in table.column_names and "ref_end" in table.column_names
        if self.has_ref_span:
            self.ref_start = table["ref_start"].to_numpy()
            self.ref_end = table["ref_end"].to_numpy()
            span_len = self.ref_end - self.ref_start
            self.ref_effective_duration = np.where(span_len > 1e-3, span_len, self.ref_duration)
        else:
            self.ref_start = None
            self.ref_end = None
            self.ref_effective_duration = self.ref_duration
        self.has_caption_emo = "caption_emo" in table.column_names
        self.has_caption_emo_style = "caption_emo_style" in table.column_names

    @property
    def name(self) -> str:
        return self.meta["name"]

    @property
    def table(self) -> pa.Table:
        # Re-open after fork so every DataLoader worker owns its file handle; the pages stay shared.
        if self._table is None or self._pid != os.getpid():
            self._table = pa.ipc.open_file(pa.memory_map(str(self.root / INDEX_FILE))).read_all()
            self._pid = os.getpid()
        return self._table

    def __len__(self) -> int:
        return len(self.seconds)

    def row(self, index: int) -> tuple[str, str, float]:
        table = self.table
        return table["path"][index].as_py(), table["caption"][index].as_py(), float(table["duration"][index].as_py())

    def ref_row(self, index: int) -> tuple[str, float]:
        if not self.has_ref:
            return "", 0.0
        table = self.table
        return table["ref_path"][index].as_py() or "", float(table["ref_duration"][index].as_py() or 0.0)

    def ref_span(self, index: int) -> tuple[float, float]:
        """Return ``(ref_start, ref_end)`` in seconds if a pure single-speaker span is indexed, else ``(0.0, 0.0)``."""
        if not self.has_ref_span:
            return 0.0, 0.0
        rs = float(self.ref_start[index])
        re_ = float(self.ref_end[index])
        return (rs, re_) if re_ > rs >= 0.0 else (0.0, 0.0)

    def caption_variants(self, index: int) -> tuple[str, str, str]:
        """Return ``(plain, coarse_emo, emo_style)`` captions for row ``index``."""
        table = self.table
        plain = table["caption"][index].as_py() or ""
        emo = (table["caption_emo"][index].as_py() or "") if self.has_caption_emo else ""
        style = (table["caption_emo_style"][index].as_py() or "") if self.has_caption_emo_style else ""
        return plain, emo, style

    def keys(self) -> np.ndarray:
        return self.table["key"].to_numpy()

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_table"] = None
        return state


def check_index(spec: SourceSpec, index: SourceIndex, cfg, log=print) -> None:
    """Config changes that alter the rows must rebuild; a touched manifest only warns."""
    if index.meta.get("config_fingerprint") != config_fingerprint(spec, cfg):
        raise RuntimeError(
            f"index for source {spec.name!r} was built from a different config; "
            f"rerun: bash scripts/data/build_index.sh data.only=[{spec.name}]"
        )
    if _norm_stamps(index.meta.get("manifests")) != _norm_stamps(spec.stamps()):
        log(f"[data] warning: manifests of {spec.name!r} changed since the index was built")
