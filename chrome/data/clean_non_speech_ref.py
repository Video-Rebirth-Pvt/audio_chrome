"""Two-phase acoustic similarity scoring & dual-threshold filtering for non-speech Ref datasets.

Addresses two opposite failure modes discovered in v6/v7 non-speech Ref pools:
  - ``freesound_ref``: >50% upper-tail stationary near-duplicate pairs (shortcut copying, suppresses new text events).
  - ``music_ref``:     ~19% lower-tail cross-movement/compilation bleed pairs (unrelated timbres paired together).

Phase 1 extracts 40-dim MFCC (mean + std of c1..c20, loudness-invariant), RMS (dB), and dynamic range
(P95-P20 dB) once per unique audio file using multiprocessing with atomic shard caching (``--resume``).
Phase 2 applies global Z-score centering (zero-mean calibrated cosine against random negatives), writes
scored + dual-threshold cleaned JSONLs, and emits a detailed audit JSON report.

Run directly:
    source scripts/env.sh && "${PYTHON}" -m chrome.data.clean_non_speech_ref --help
Or via wrapper:
    bash scripts/data/clean_non_speech_ref.sh freesound
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import soundfile as sf

from chrome.paths import resolve_path_str


def extract_acoustic_stats(path: str, max_seconds: float = 8.0) -> tuple[np.ndarray, float, float, bool]:
    """Extract loudness-invariant 40-dim MFCC stats (mean+std of c1..c20), RMS dB, and dynamic range dB.

    Returns ``(feat[40] float32, rms_db, dyn_db, ok)``.
    """
    zero = np.zeros(40, dtype=np.float32)
    try:
        resolved = resolve_path_str(path)
        info = sf.info(resolved)
        sr = int(info.samplerate)
        if sr < 4000:
            return zero, -80.0, 0.0, False
        max_frames = int(max_seconds * sr)
        x, sr = sf.read(resolved, frames=max_frames, dtype="float32", always_2d=False)
        if x.ndim == 2:
            x = x.mean(axis=1)
        if len(x) < max(sr // 2, 1024):
            return zero, -80.0, 0.0, False

        # 20 Hz RMS envelope for loudness and burstiness / dynamic range (P95 - P20 dB)
        rms_db = float(20.0 * math.log10(float(np.sqrt(np.mean(x * x) + 1e-10))))
        hop_env = max(1, sr // 20)
        n_env = len(x) // hop_env
        if n_env >= 4:
            env = np.sqrt(np.mean(x[: n_env * hop_env].reshape(n_env, hop_env) ** 2, axis=1) + 1e-10)
            env_db = 20.0 * np.log10(env + 1e-8)
            dyn_db = float(np.percentile(env_db, 95) - np.percentile(env_db, 20))
        else:
            dyn_db = 0.0

        # STFT -> 40 log-spaced frequency bands -> Type-II DCT (c1..c20, dropping c0 energy)
        n_fft = 1024 if sr >= 16000 else 512
        hop = n_fft // 2
        n_f = (len(x) - n_fft) // hop + 1
        if n_f < 6:
            return zero, rms_db, dyn_db, False

        frames = np.lib.stride_tricks.as_strided(
            x,
            shape=(n_f, n_fft),
            strides=(x.strides[0] * hop, x.strides[0]),
        )
        win = np.hanning(n_fft).astype(np.float32)
        spec = np.abs(np.fft.rfft(frames * win, axis=1)) ** 2 + 1e-10
        edges = np.unique(np.geomspace(1, spec.shape[1], 41).astype(int))
        bands = np.stack(
            [spec[:, edges[i] : max(edges[i] + 1, edges[i + 1])].mean(axis=1) for i in range(len(edges) - 1)],
            axis=1,
        )
        logm = np.log(bands)
        m = logm.shape[1]
        k = np.arange(1, 21, dtype=np.float32)[:, None]
        n = np.arange(m, dtype=np.float32)[None, :]
        dct = np.cos(math.pi * (n + 0.5) * k / m) * math.sqrt(2.0 / m)
        mfcc = logm @ dct.T  # [T, 20]
        feat = np.concatenate([mfcc.mean(axis=0), mfcc.std(axis=0)]).astype(np.float32)
        if not np.all(np.isfinite(feat)):
            return zero, rms_db, dyn_db, False
        return feat, rms_db, dyn_db, True
    except Exception:
        return zero, -80.0, 0.0, False


def _worker_batch(args: tuple[list[str], float]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    paths, max_seconds = args
    n = len(paths)
    feats = np.zeros((n, 40), dtype=np.float32)
    rms = np.full(n, -80.0, dtype=np.float32)
    dyn = np.zeros(n, dtype=np.float32)
    valid = np.zeros(n, dtype=np.bool_)
    for i, p in enumerate(paths):
        f, r, d, ok = extract_acoustic_stats(p, max_seconds=max_seconds)
        feats[i] = f
        rms[i] = r
        dyn[i] = d
        valid[i] = ok
    return feats, rms, dyn, valid


def _collect_unique_paths(input_jsonl: Path, path_key: str, ref_key: str) -> tuple[list[str], int]:
    """Scan JSONL once and return deterministically sorted unique audio paths plus total row count."""
    seen: set[str] = set()
    total = 0
    with input_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            total += 1
            p = r.get(path_key)
            rp = r.get(ref_key)
            if p:
                seen.add(str(p))
            if rp:
                seen.add(str(rp))
    return sorted(seen), total


def _shard_path(cache_dir: Path, shard_idx: int) -> Path:
    return cache_dir / f"shard_{shard_idx:05d}.npz"


def extract_features_cached(
    unique_paths: list[str],
    cache_dir: Path,
    *,
    workers: int = 32,
    shard_size: int = 50000,
    chunk_size: int = 256,
    max_seconds: float = 8.0,
    resume: bool = True,
    log=print,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Phase 1: extract & shard-cache acoustic features for all unique audio paths."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    n_total = len(unique_paths)
    n_shards = max(1, math.ceil(n_total / shard_size))

    # Persist path index for safety checks on resume
    index_meta = cache_dir / "paths_meta.json"
    meta = {"num_paths": n_total, "shard_size": shard_size, "first": unique_paths[0] if n_total else "", "last": unique_paths[-1] if n_total else ""}
    if resume and index_meta.is_file():
        old = json.loads(index_meta.read_text(encoding="utf-8"))
        if old != meta:
            log("[clean_ref] cache metadata changed; recomputing all shards from scratch")
            resume = False
    index_meta.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    # Fail-fast preflight check on first 5 unique paths to surface mount/decoder issues immediately.
    probe = unique_paths[: min(5, n_total)]
    if probe:
        ok_probe = sum(1 for p in probe if extract_acoustic_stats(p, max_seconds=max_seconds)[3])
        if ok_probe == 0:
            sample_raw = probe[0]
            sample_res = resolve_path_str(sample_raw)
            err_msg = ""
            try:
                sf.info(sample_res)
            except Exception as exc:
                err_msg = repr(exc)
            raise RuntimeError(
                f"Preflight failed: 0/{len(probe)} sample audio files readable! "
                f"raw={sample_raw!r} -> resolved={sample_res!r} (exists={os.path.exists(sample_res)}, err={err_msg})"
            )

    def _shard_is_usable(s_idx: int) -> bool:
        sp = _shard_path(cache_dir, s_idx)
        if not sp.is_file():
            return False
        try:
            with np.load(sp) as d:
                return int(d["valid"].sum()) > 0
        except Exception:
            return False

    t0 = time.perf_counter()
    pending_shards = [s for s in range(n_shards) if not (resume and _shard_is_usable(s))]
    if len(pending_shards) < n_shards:
        log(f"[clean_ref] resume: reusing {n_shards - len(pending_shards)}/{n_shards} cached feature shards")

    if pending_shards:
        eff_workers = max(1, min(int(workers), os.cpu_count() or 1))
        with ProcessPoolExecutor(max_workers=eff_workers) as pool:
            for done_idx, s_idx in enumerate(pending_shards, start=1):
                s_t0 = time.perf_counter()
                lo = s_idx * shard_size
                hi = min(n_total, lo + shard_size)
                sub_paths = unique_paths[lo:hi]
                batches = [
                    (sub_paths[k : k + chunk_size], max_seconds)
                    for k in range(0, len(sub_paths), chunk_size)
                ]
                parts = list(pool.map(_worker_batch, batches))
                feats = np.concatenate([x[0] for x in parts], axis=0)
                rms = np.concatenate([x[1] for x in parts], axis=0)
                dyn = np.concatenate([x[2] for x in parts], axis=0)
                valid = np.concatenate([x[3] for x in parts], axis=0)

                sp = _shard_path(cache_dir, s_idx)
                tmp = sp.with_name(f".{sp.name}.{os.getpid()}.tmp.npz")
                np.savez(tmp, feats=feats, rms=rms, dyn=dyn, valid=valid)
                tmp.replace(sp)

                dt = time.perf_counter() - s_t0
                elapsed = time.perf_counter() - t0
                rate = len(sub_paths) / max(dt, 1e-3)
                eta = (elapsed / done_idx) * (len(pending_shards) - done_idx)
                log(
                    f"[clean_ref] shard {s_idx + 1}/{n_shards} ({len(sub_paths):,} files, "
                    f"valid={int(valid.sum()):,}, {rate:.0f} files/s, ETA {eta / 60:.1f} min)"
                )

    # Load all shards into contiguous memory arrays (~170 bytes/file -> 650 MB for 3.88M files)
    all_feats, all_rms, all_dyn, all_valid = [], [], [], []
    for s_idx in range(n_shards):
        with np.load(_shard_path(cache_dir, s_idx)) as d:
            all_feats.append(d["feats"])
            all_rms.append(d["rms"])
            all_dyn.append(d["dyn"])
            all_valid.append(d["valid"])
    return (
        np.concatenate(all_feats, axis=0),
        np.concatenate(all_rms, axis=0),
        np.concatenate(all_dyn, axis=0),
        np.concatenate(all_valid, axis=0),
    )


def score_and_filter(
    input_jsonl: Path,
    unique_paths: list[str],
    feats: np.ndarray,
    rms: np.ndarray,
    dyn: np.ndarray,
    valid: np.ndarray,
    *,
    out_clean_jsonl: Path,
    out_scored_jsonl: Path | None,
    out_audit_json: Path,
    path_key: str = "path",
    ref_key: str = "ref_path",
    cos_min: float = 0.45,
    cos_max: float = 0.90,
    max_delta_rms: float | None = None,
    min_target_dyn: float | None = None,
    log=print,
) -> dict:
    """Phase 2: global Z-score centering, pair scoring, dual-threshold filtering, and audit reporting."""
    valid_idx = np.flatnonzero(valid)
    if len(valid_idx) < 2:
        raise RuntimeError(f"too few valid audio files ({len(valid_idx)}) to calibrate MFCC cosine")

    # Center & normalize across all valid files so unrelated pairs have cosine mean ~ 0.0
    g_mean = feats[valid_idx].mean(axis=0, dtype=np.float64).astype(np.float32)
    g_std = (feats[valid_idx].std(axis=0, dtype=np.float64) + 1e-8).astype(np.float32)
    unit = (feats - g_mean) / g_std
    norms = np.linalg.norm(unit, axis=1, keepdims=True) + 1e-10
    unit = (unit / norms).astype(np.float32)

    # Negative baseline audit on 10k random unrelated pairs
    rng = np.random.default_rng(42)
    n_neg = min(10000, len(valid_idx))
    a_idx = rng.choice(valid_idx, size=n_neg, replace=True)
    b_idx = rng.choice(valid_idx, size=n_neg, replace=True)
    neg_cos = np.sum(unit[a_idx] * unit[b_idx], axis=1)

    path2idx = {p: i for i, p in enumerate(unique_paths)}
    out_clean_jsonl.parent.mkdir(parents=True, exist_ok=True)
    if out_scored_jsonl is not None:
        out_scored_jsonl.parent.mkdir(parents=True, exist_ok=True)
    out_audit_json.parent.mkdir(parents=True, exist_ok=True)

    tmp_clean = out_clean_jsonl.with_name(f".{out_clean_jsonl.name}.{os.getpid()}.tmp")
    tmp_scored = (
        out_scored_jsonl.with_name(f".{out_scored_jsonl.name}.{os.getpid()}.tmp")
        if out_scored_jsonl is not None
        else None
    )

    total_rows = 0
    valid_pairs = 0
    kept_rows = 0
    drop_invalid = 0
    drop_low_cos = 0
    drop_high_cos = 0
    drop_rms = 0
    drop_dyn = 0

    bins = {
        "cos_ge_0.90": 0,
        "cos_0.80_0.90": 0,
        "cos_0.55_0.80": 0,
        "cos_0.30_0.55": 0,
        "cos_lt_0.30": 0,
    }
    cos_sample: list[float] = []
    drms_sample: list[float] = []

    f_scored = tmp_scored.open("w", encoding="utf-8") if tmp_scored is not None else None
    try:
        with input_jsonl.open("r", encoding="utf-8") as fin, tmp_clean.open("w", encoding="utf-8") as fclean:
            for line in fin:
                if not line.strip():
                    continue
                total_rows += 1
                row = json.loads(line)
                i1 = path2idx.get(str(row.get(path_key, "")))
                i2 = path2idx.get(str(row.get(ref_key, "")))
                if i1 is None or i2 is None or not (valid[i1] and valid[i2]):
                    drop_invalid += 1
                    continue

                valid_pairs += 1
                cos = float(np.dot(unit[i1], unit[i2]))
                drms = float(abs(rms[i1] - rms[i2]))
                tdyn = float(dyn[i1])
                rdyn = float(dyn[i2])

                if cos >= 0.90:
                    bins["cos_ge_0.90"] += 1
                elif cos >= 0.80:
                    bins["cos_0.80_0.90"] += 1
                elif cos >= 0.55:
                    bins["cos_0.55_0.80"] += 1
                elif cos >= 0.30:
                    bins["cos_0.30_0.55"] += 1
                else:
                    bins["cos_lt_0.30"] += 1

                if len(cos_sample) < 200000:
                    cos_sample.append(cos)
                    drms_sample.append(drms)

                row["acoustic_cos"] = round(cos, 4)
                row["delta_rms_db"] = round(drms, 2)
                row["target_dyn_db"] = round(tdyn, 2)
                row["ref_dyn_db"] = round(rdyn, 2)
                out_line = json.dumps(row, ensure_ascii=False) + "\n"

                if f_scored is not None:
                    f_scored.write(out_line)

                if cos < cos_min:
                    drop_low_cos += 1
                    continue
                if cos > cos_max:
                    drop_high_cos += 1
                    continue
                if max_delta_rms is not None and drms > max_delta_rms:
                    drop_rms += 1
                    continue
                if min_target_dyn is not None and tdyn < min_target_dyn:
                    drop_dyn += 1
                    continue

                fclean.write(out_line)
                kept_rows += 1
    finally:
        if f_scored is not None:
            f_scored.close()

    tmp_clean.replace(out_clean_jsonl)
    if tmp_scored is not None and out_scored_jsonl is not None:
        tmp_scored.replace(out_scored_jsonl)

    ca = np.array(cos_sample, dtype=np.float32) if cos_sample else np.array([0.0], dtype=np.float32)
    da = np.array(drms_sample, dtype=np.float32) if drms_sample else np.array([0.0], dtype=np.float32)
    denom = max(1, valid_pairs)

    report = {
        "input_jsonl": str(input_jsonl),
        "out_clean_jsonl": str(out_clean_jsonl),
        "out_scored_jsonl": None if out_scored_jsonl is None else str(out_scored_jsonl),
        "thresholds": {
            "cos_min": cos_min,
            "cos_max": cos_max,
            "max_delta_rms": max_delta_rms,
            "min_target_dyn": min_target_dyn,
        },
        "counts": {
            "total_rows": total_rows,
            "valid_pairs": valid_pairs,
            "kept_rows": kept_rows,
            "kept_pct_of_valid": round(100.0 * kept_rows / denom, 2),
            "drop_invalid": drop_invalid,
            "drop_low_cos": drop_low_cos,
            "drop_high_cos": drop_high_cos,
            "drop_rms": drop_rms,
            "drop_dyn": drop_dyn,
        },
        "negative_baseline": {
            "mean": round(float(neg_cos.mean()), 4),
            "p90": round(float(np.percentile(neg_cos, 90)), 4),
            "p95": round(float(np.percentile(neg_cos, 95)), 4),
        },
        "positive_stats": {
            "cos_mean": round(float(ca.mean()), 4),
            "cos_median": round(float(np.median(ca)), 4),
            "cos_p10": round(float(np.percentile(ca, 10)), 4),
            "cos_p25": round(float(np.percentile(ca, 25)), 4),
            "cos_p75": round(float(np.percentile(ca, 75)), 4),
            "delta_rms_median_db": round(float(np.median(da)), 2),
        },
        "bins_pct": {k: round(100.0 * v / denom, 2) for k, v in bins.items()},
    }
    out_audit_json.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    log(
        f"[clean_ref] DONE {input_jsonl.name}: kept {kept_rows:,}/{valid_pairs:,} "
        f"({report['counts']['kept_pct_of_valid']}%) | drop_low={drop_low_cos:,} drop_high={drop_high_cos:,} "
        f"drop_invalid={drop_invalid:,} -> {out_clean_jsonl}"
    )
    return report


def refilter_scored_jsonl(
    scored_jsonl: Path,
    out_clean_jsonl: Path,
    *,
    cos_min: float,
    cos_max: float,
    max_delta_rms: float | None = None,
    min_target_dyn: float | None = None,
    log=print,
) -> tuple[int, int]:
    """Fast re-filter an already-scored JSONL with new thresholds without touching audio files."""
    out_clean_jsonl.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_clean_jsonl.with_name(f".{out_clean_jsonl.name}.{os.getpid()}.tmp")
    total = 0
    kept = 0
    with scored_jsonl.open("r", encoding="utf-8") as fin, tmp.open("w", encoding="utf-8") as fout:
        for line in fin:
            if not line.strip():
                continue
            total += 1
            r = json.loads(line)
            cos = float(r["acoustic_cos"])
            if cos < cos_min or cos > cos_max:
                continue
            if max_delta_rms is not None and float(r.get("delta_rms_db", 0.0)) > max_delta_rms:
                continue
            if min_target_dyn is not None and float(r.get("target_dyn_db", 99.0)) < min_target_dyn:
                continue
            fout.write(line)
            kept += 1
    tmp.replace(out_clean_jsonl)
    log(f"[clean_ref] refiltered {kept:,}/{total:,} ({100.0 * kept / max(1, total):.2f}%) -> {out_clean_jsonl}")
    return kept, total


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Two-phase calibrated MFCC acoustic scoring & dual-threshold cleaner for non-speech Ref JSONLs.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--input", required=True, help="Source JSONL path (e.g. outputs/data/ref_emo_v6/freesound_ref.jsonl)")
    p.add_argument("--out-dir", default="outputs/data/ref_emo_v8", help="Output directory for clean/scored JSONLs & audit report")
    p.add_argument("--name", help="Output filename stem (default: stem of --input)")
    p.add_argument("--cache-dir", help="Feature shard cache directory (default: <out-dir>/cache_<name>)")
    p.add_argument("--path-key", default="path")
    p.add_argument("--ref-key", default="ref_path")

    p.add_argument("--cos-min", type=float, default=0.45, help="Lower cosine bound to drop cross-movement / unrelated bleed pairs")
    p.add_argument("--cos-max", type=float, default=0.88, help="Upper cosine bound to drop stationary near-duplicate copy pairs")
    p.add_argument("--max-delta-rms", type=float, default=None, help="Optional upper cap on |Target RMS - Ref RMS| in dB")
    p.add_argument("--min-target-dyn", type=float, default=None, help="Optional lower cap on Target internal dynamic range (P95-P20 dB)")

    p.add_argument("--workers", type=int, default=64, help="CPU worker processes for Phase 1 audio decoding")
    p.add_argument("--shard-size", type=int, default=50000, help="Unique files per atomic .npz cache shard")
    p.add_argument("--max-seconds", type=float, default=8.0, help="Audio seconds read per file for acoustic stats")
    p.add_argument("--no-resume", action="store_true", help="Ignore existing feature shards and recompute from scratch")
    p.add_argument("--skip-scored", action="store_true", help="Skip writing full *_scored.jsonl (only write *_clean.jsonl)")
    p.add_argument("--refilter-only", action="store_true", help="Fast re-filter existing <out-dir>/<name>_scored.jsonl with new bounds")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    input_jsonl = Path(args.input)
    out_dir = Path(args.out_dir)
    stem = args.name or input_jsonl.stem
    cache_dir = Path(args.cache_dir) if args.cache_dir else out_dir / f"cache_{stem}"

    out_clean = out_dir / f"{stem}_clean.jsonl"
    out_scored = None if args.skip_scored else out_dir / f"{stem}_scored.jsonl"
    out_audit = out_dir / f"{stem}_audit.json"

    if args.refilter_only:
        scored = out_dir / f"{stem}_scored.jsonl"
        if not scored.is_file():
            raise SystemExit(f"missing {scored}; run full scoring first")
        refilter_scored_jsonl(
            scored,
            out_clean,
            cos_min=args.cos_min,
            cos_max=args.cos_max,
            max_delta_rms=args.max_delta_rms,
            min_target_dyn=args.min_target_dyn,
        )
        return 0

    t0 = time.perf_counter()
    print(f"[clean_ref] scanning {input_jsonl} ...", flush=True)
    unique_paths, total_rows = _collect_unique_paths(input_jsonl, args.path_key, args.ref_key)
    print(
        f"[clean_ref] {total_rows:,} pairs -> {len(unique_paths):,} unique audio files "
        f"({time.perf_counter() - t0:.1f}s)",
        flush=True,
    )

    feats, rms, dyn, valid = extract_features_cached(
        unique_paths,
        cache_dir,
        workers=args.workers,
        shard_size=args.shard_size,
        max_seconds=args.max_seconds,
        resume=not args.no_resume,
    )
    score_and_filter(
        input_jsonl,
        unique_paths,
        feats,
        rms,
        dyn,
        valid,
        out_clean_jsonl=out_clean,
        out_scored_jsonl=out_scored,
        out_audit_json=out_audit,
        path_key=args.path_key,
        ref_key=args.ref_key,
        cos_min=args.cos_min,
        cos_max=args.cos_max,
        max_delta_rms=args.max_delta_rms,
        min_target_dyn=args.min_target_dyn,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
