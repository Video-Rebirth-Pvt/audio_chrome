"""Build high-purity multi-language zero-shot voice-cloning manifests from Flash20 YouTube JSONLs.

Two-phase pipeline:
  Phase 1 (`extract`, GPU-sharded, resumable):
    Filters HQ clips by metadata (`id`, duration, loudness, no-speech probability), shards by YouTube
    video `id` across GPUs, decodes audio with async CPU prefetch threads, crops a fixed 4.0 s max-RMS
    active window per clip, runs batched BF16 WavLM-Large+ECAPA speaker embedding (and optional
    TorchScript DNSMOS scoring on the already-decoded 16 kHz waveform), and appends compact crash-safe
    float16 base64 embeddings to per-shard JSONL sidecars.
  Phase 2 (`pair`, pure CPU):
    Applies acoustic quality gates (clipping + optional DNSMOS OVRL/BAK), groups clips strictly inside
    each YouTube video `id` (never cross-video `uploader_id`), runs intra-video average-linkage cosine
    clustering to isolate pure single-speaker clusters from multi-speaker podcasts/debates, caps large
    clusters (`max_per_cluster`), and pairs each target clip with a load-balanced same-cluster ref clip
    satisfying `min_sim <= cos <= max_sim`, `|seg_t - seg_r| >= min_seg_gap`, and `dur_r in [3.5, 10.0]`.

Executable commands:
  # 1. Quick 1-GPU smoke test (200 clips from flash20_ja, with DNSMOS):
  CUDA_VISIBLE_DEVICES=0 python3 -m chrome.data.flash_ref extract \
    --input outputs/data/flash_v4_chrome/flash20_ja.resp.jsonl \
    --out outputs/data/ref_emo_v7/flash_sidecars/ja_smoke.shard0.jsonl \
    --device cuda --num-shards 1 --shard-index 0 --limit 200 --with-dnsmos --resume

  # 2. Merge shard sidecars into a single deduplicated file and delete shards:
  python3 -m chrome.data.flash_ref merge-sidecars \
    --inputs outputs/data/ref_emo_v7/flash_ref/sidecars/flash_shard*.jsonl \
    --out outputs/data/ref_emo_v7/flash_ref/sidecars/flash_sidecar.jsonl \
    --remove-inputs

  # 3. Pair from merged sidecar (pure CPU):
  python3 -m chrome.data.flash_ref pair \
    --input outputs/data/flash_v4_chrome/flash20_ja.resp.jsonl \
    --sidecar outputs/data/ref_emo_v7/flash_ref/sidecars/flash_sidecar.jsonl \
    --out outputs/data/ref_emo_v7/flash20_ja_ref.jsonl

  # 4. Full 8-GPU multi-language run (auto-merges shards into sidecars/flash_sidecar.jsonl):
  bash scripts/data/prepare_flash_ref_8gpu.sh --langs zh,ja,ko,ar,yue --with-dnsmos
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import math
import os
import sys
import time
import unicodedata
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from chrome.data.speaker_purity import _embed_windows, _load_official_sv, load_mono_16k
from chrome.paths import canonical_path_key, resolve_path


def _shard_of_vid(vid: str, num_shards: int) -> int:
    if num_shards <= 1:
        return 0
    h = hashlib.blake2b(vid.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(h, "little") % num_shards


def _passes_metadata(
    row: dict[str, Any],
    *,
    min_dur: float,
    max_dur: float,
    min_lufs: float,
    max_lufs: float,
    max_no_speech: float,
) -> bool:
    vid = str(row.get("id") or "").strip()
    if not vid:
        return False
    path = row.get("path") or row.get("audio_filepath") or ""
    if not path:
        return False
    dur = float(row.get("duration") or row.get("duration_sec") or 0.0)
    if dur < min_dur or dur > max_dur:
        return False
    lufs = row.get("effective_loudness_lufs")
    if lufs is not None:
        lv = float(lufs)
        if not math.isfinite(lv) or lv < min_lufs or lv > max_lufs:
            return False
    nsp = row.get("whisper_max_no_speech_prob")
    if nsp is not None and float(nsp) > max_no_speech:
        return False
    return True


def _active_crop_16k(wave: torch.Tensor, target_samples: int) -> torch.Tensor:
    """Return a fixed ``target_samples`` 1D float32 window centered on highest active speech RMS."""
    n = int(wave.numel())
    if n == 0:
        return torch.zeros(target_samples, dtype=torch.float32)
    if n <= target_samples:
        return F.pad(wave, (0, target_samples - n))
    hop = 1600  # 100 ms at 16 kHz
    win_frames = max(1, target_samples // hop)
    n_frames = n // hop
    if n_frames <= win_frames:
        return wave[:target_samples]
    frame_e = wave[: n_frames * hop].view(n_frames, hop).pow(2).mean(dim=-1)
    # Cumulative sum for O(n_frames) sliding window energy
    csum = torch.cat([torch.zeros(1, dtype=frame_e.dtype), frame_e.cumsum(dim=0)])
    win_e = csum[win_frames:] - csum[:-win_frames]
    best = int(torch.argmax(win_e).item())
    start = best * hop
    return wave[start : start + target_samples].contiguous()


def _encode_f16_b64(vec: np.ndarray) -> str:
    arr = np.asarray(vec, dtype=np.float16).reshape(-1)
    return base64.b64encode(arr.tobytes()).decode("ascii")


def _decode_f16_b64(s: str) -> np.ndarray:
    raw = base64.b64decode(s.encode("ascii"))
    arr = np.frombuffer(raw, dtype=np.float16).astype(np.float32)
    norm = float(np.linalg.norm(arr))
    return arr / norm if norm > 1e-8 else arr


def _decode_one(task: dict[str, Any], crop_samples: int) -> dict[str, Any]:
    path = task["path"]
    try:
        wave, dur = load_mono_16k(path)
        if wave.numel() < 16000:
            return {**task, "ok": False, "err": "too_short"}
        peak_abs = float(wave.abs().max().item())
        clip_frac = float((wave.abs() >= 0.995).float().mean().item())
        rms = float(wave.pow(2).mean().sqrt().item())
        if rms < 1e-4:
            return {**task, "ok": False, "err": "silent"}
        crop = _active_crop_16k(wave, crop_samples)
        return {
            **task,
            "ok": True,
            "decoded_dur": round(dur, 3),
            "peak_abs": round(peak_abs, 4),
            "clip_frac": round(clip_frac, 6),
            "wave": wave,
            "crop": crop,
        }
    except Exception as exc:
        return {**task, "ok": False, "err": str(exc)[:160]}


def cmd_extract(args: argparse.Namespace) -> int:
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    done_keys: set[str] = set()
    resume_sources: list[Path] = []
    if args.resume:
        for rf in (args.resume_from or []):
            rp = Path(rf)
            if rp.is_file():
                resume_sources.append(rp)
        if out_path.is_file() and out_path.resolve() not in {p.resolve() for p in resume_sources}:
            resume_sources.append(out_path)
    for rp in resume_sources:
        with rp.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    k = rec.get("key")
                    if k:
                        done_keys.add(k)
                except Exception:
                    continue
    if done_keys:
        print(
            f"[flash_ref.extract] shard {args.shard_index}/{args.num_shards}: "
            f"resuming with {len(done_keys):,} done from {len(resume_sources)} file(s)",
            flush=True,
        )

    # First pass: collect metadata-valid rows grouped by video id to skip single-clip videos before GPU work
    vid_counts: Counter[str] = Counter()
    raw_tasks: list[dict[str, Any]] = []
    seen_keys: set[str] = set()
    for inp in args.input:
        with Path(inp).open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                if not _passes_metadata(
                    row,
                    min_dur=args.min_dur,
                    max_dur=args.max_dur,
                    min_lufs=args.min_lufs,
                    max_lufs=args.max_lufs,
                    max_no_speech=args.max_no_speech,
                ):
                    continue
                vid = str(row["id"]).strip()
                if _shard_of_vid(vid, args.num_shards) != args.shard_index:
                    continue
                path = str(row.get("path") or row.get("audio_filepath"))
                key = canonical_path_key(path)
                if key in seen_keys:
                    continue
                seen_keys.add(key)
                vid_counts[vid] += 1
                raw_tasks.append({
                    "key": key,
                    "path": path,
                    "vid": vid,
                    "seg": int(row.get("segment_index") or 0),
                    "dur": round(float(row.get("duration") or row.get("duration_sec") or 0.0), 3),
                })

    tasks = [t for t in raw_tasks if vid_counts[t["vid"]] >= 2 and t["key"] not in done_keys]
    if args.limit > 0:
        tasks = tasks[: args.limit]
    print(
        f"[flash_ref.extract] shard {args.shard_index}/{args.num_shards}: "
        f"candidate_rows={len(raw_tasks):,}, multi_clip_pending={len(tasks):,}",
        flush=True,
    )
    if not tasks:
        print(f"[flash_ref.extract] shard {args.shard_index}: nothing to do.", flush=True)
        return 0

    sv = _load_official_sv(args.device, checkpoint=args.sv_ckpt or None)
    dnsmos_scorer = None
    if args.with_dnsmos:
        from chrome.eval.ref_emo_preview import DEFAULT_DNSMOS_DIR, TorchDnsMosScorer

        dnsmos_dir = resolve_path(args.dnsmos_dir or DEFAULT_DNSMOS_DIR)
        if dnsmos_dir.is_dir():
            dnsmos_scorer = TorchDnsMosScorer(dnsmos_dir, torch.device(args.device))
            print(f"[flash_ref.extract] loaded TorchScript DNSMOS from {dnsmos_dir}", flush=True)
        else:
            print(f"[flash_ref.extract] warning: DNSMOS dir not found ({dnsmos_dir}); skipping DNSMOS", flush=True)

    crop_samples = int(round(args.crop_sec * 16000))
    use_bf16 = not bool(args.no_bf16)
    mode = "a" if (args.resume and out_path.is_file()) else "w"
    t0 = time.perf_counter()
    processed = 0
    ok_cnt = 0

    with out_path.open(mode, encoding="utf-8") as fout, ThreadPoolExecutor(max_workers=args.io_workers) as pool:
        chunk_sz = max(args.batch_size, args.batch_size * 2)
        for start in range(0, len(tasks), chunk_sz):
            batch_tasks = tasks[start : start + chunk_sz]
            decoded = list(pool.map(lambda item: _decode_one(item, crop_samples), batch_tasks))

            valid_items = [d for d in decoded if d["ok"]]
            failed_items = [d for d in decoded if not d["ok"]]

            for d in failed_items:
                fout.write(json.dumps({
                    "key": d["key"],
                    "vid": d["vid"],
                    "seg": d["seg"],
                    "dur": d["dur"],
                    "ok": False,
                    "err": d.get("err", "decode_error"),
                }, ensure_ascii=False) + "\n")

            if valid_items:
                crops = [d["crop"] for d in valid_items]
                embs = _embed_windows(sv, crops, max_batch_windows=args.batch_size, use_bf16=use_bf16)
                for d, emb in zip(valid_items, embs):
                    mos_ovr = mos_bak = None
                    if dnsmos_scorer is not None:
                        try:
                            mos = dnsmos_scorer.score(d["wave"].numpy())
                            mos_ovr = round(float(mos["dnsmos_ovr"]), 3) if mos.get("dnsmos_ovr") is not None else None
                            mos_bak = round(float(mos["dnsmos_bak"]), 3) if mos.get("dnsmos_bak") is not None else None
                        except Exception:
                            pass
                    rec = {
                        "key": d["key"],
                        "vid": d["vid"],
                        "seg": d["seg"],
                        "dur": d["decoded_dur"],
                        "peak_abs": d["peak_abs"],
                        "clip_frac": d["clip_frac"],
                        "dnsmos_ovr": mos_ovr,
                        "dnsmos_bak": mos_bak,
                        "ok": True,
                        "emb_b64": _encode_f16_b64(emb),
                    }
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    ok_cnt += 1

            fout.flush()
            processed += len(batch_tasks)
            if processed % (chunk_sz * 10) == 0 or processed == len(tasks):
                dt = max(1e-3, time.perf_counter() - t0)
                rate = processed / dt
                eta_min = (len(tasks) - processed) / max(1e-3, rate) / 60.0
                print(
                    f"[flash_ref.extract] shard {args.shard_index}: {processed:,}/{len(tasks):,} "
                    f"(ok={ok_cnt:,}, {rate:.1f} clips/s, ETA {eta_min:.1f} min)",
                    flush=True,
                )

    print(f"[flash_ref.extract] shard {args.shard_index} finished -> {out_path}", flush=True)
    return 0


def _cluster_video_embeddings(embs: np.ndarray, threshold: float) -> list[list[int]]:
    """Average-linkage agglomerative clustering on L2-normalized embeddings inside a single video."""
    n = int(embs.shape[0])
    if n <= 1:
        return [[0]] if n == 1 else []
    sim = embs @ embs.T  # [n, n] float32

    # Fast path: single-speaker video where nearly all pairs exceed threshold
    if n >= 2:
        triu = sim[np.triu_indices(n, k=1)]
        if float(triu.min()) >= threshold:
            return [list(range(n))]

    # Greedy centroid-based agglomeration (O(n * k), super fast even for n=1900 podcasts!)
    # Sort nodes by degree (most central clips seed the clusters first for stability)
    deg = (sim >= threshold).sum(axis=1)
    order = np.argsort(-deg, kind="stable")

    clusters: list[list[int]] = []
    centroids: list[np.ndarray] = []
    for idx in order.tolist():
        v = embs[idx]
        best_c = -1
        best_s = threshold
        for ci, cvec in enumerate(centroids):
            s = float(np.dot(v, cvec))
            if s >= best_s:
                best_s = s
                best_c = ci
        if best_c < 0:
            clusters.append([idx])
            centroids.append(v.copy())
        else:
            clusters[best_c].append(idx)
            # Update running L2-normalized centroid
            new_c = embs[clusters[best_c]].mean(axis=0)
            norm = float(np.linalg.norm(new_c))
            centroids[best_c] = new_c / norm if norm > 1e-8 else new_c

    # Optional merge pass: merge any two clusters whose centroids exceed threshold
    merged = True
    while merged and len(clusters) > 1:
        merged = False
        cmat = np.stack(centroids, axis=0)
        csim = cmat @ cmat.T
        np.fill_diagonal(csim, -1.0)
        flat_idx = int(np.argmax(csim))
        a, b = divmod(flat_idx, len(clusters))
        if csim[a, b] >= threshold:
            if a > b:
                a, b = b, a
            clusters[a].extend(clusters[b])
            clusters.pop(b)
            new_c = embs[clusters[a]].mean(axis=0)
            norm = float(np.linalg.norm(new_c))
            centroids[a] = new_c / norm if norm > 1e-8 else new_c
            centroids.pop(b)
            merged = True

    return clusters


def _cluster_purity(embs: np.ndarray, members: list[int]) -> float:
    if len(members) < 2:
        return 0.0
    sub = embs[members]
    if len(members) > 256:
        # Uniform subsample for O(1) purity estimation on huge clusters
        step = max(1, len(members) // 256)
        sub = sub[::step]
    s = sub @ sub.T
    tri = s[np.triu_indices(sub.shape[0], k=1)]
    return float(tri.mean()) if tri.size > 0 else 0.0


def _norm_overlap_text(text: str) -> str:
    """Normalize multilingual transcript to lowercase Unicode letters/digits for overlap detection."""
    if not text:
        return ""
    s = unicodedata.normalize("NFKC", text.lower())
    return "".join(ch for ch in s if unicodedata.category(ch)[0] in ("L", "N"))


def _char_ngrams(norm_text: str, n: int = 4) -> set[str]:
    if not norm_text:
        return set()
    if len(norm_text) < n:
        return {norm_text}
    return {norm_text[i : i + n] for i in range(len(norm_text) - n + 1)}


def _texts_overlap(
    norm_a: str,
    grams_a: set[str],
    norm_b: str,
    grams_b: set[str],
    *,
    max_overlap: float,
    min_substr_len: int = 6,
) -> bool:
    """Return True if two transcripts significantly overlap (substring or n-gram containment)."""
    if not norm_a or not norm_b:
        return False
    if len(norm_a) >= min_substr_len and len(norm_b) >= min_substr_len:
        if norm_a in norm_b or norm_b in norm_a:
            return True
    if not grams_a or not grams_b:
        return False
    denom = min(len(grams_a), len(grams_b))
    if denom <= 0:
        return False
    inter = len(grams_a & grams_b)
    return (inter / denom) >= max_overlap


def _segment_source_kind(row: dict[str, Any]) -> str:
    fn = str(row.get("segment_filename") or "").lower()
    if fn.startswith("voice_"):
        return "voice"
    if fn.startswith("general_"):
        return "general"
    path = str(row.get("path") or row.get("audio_filepath") or "").lower()
    if "voice_snippets" in path:
        return "voice"
    if "random_snippets" in path:
        return "general"
    return "other"


def _dedup_video_items(
    items: list[dict[str, Any]],
    *,
    max_overlap: float,
) -> tuple[list[dict[str, Any]], int]:
    """Deduplicate overlapping clips within one YouTube video (e.g. voice_snippets vs random_snippets).

    Prefers VAD-aligned `voice_segment` clips over random-window `general_segment`, then higher
    DNSMOS OVRL, then longer duration. Uses an inverted 4-gram index for O(n) intra-video speed.
    """
    if max_overlap <= 0.0 or len(items) <= 1:
        return items, 0

    order = sorted(
        range(len(items)),
        key=lambda i: (
            1 if items[i]["seg_src"] == "voice" else 0,
            float(items[i]["dnsmos_ovr"]) if items[i]["dnsmos_ovr"] is not None else 0.0,
            float(items[i]["dur"]),
            -int(items[i]["seg"]),
        ),
        reverse=True,
    )

    kept: list[dict[str, Any]] = []
    gram_to_kept: dict[str, list[int]] = defaultdict(list)
    dropped = 0

    for idx in order:
        it = items[idx]
        norm_t = it["norm_text"]
        grams = it["grams"]
        if not grams:
            kept.append(it)
            continue

        cand_hits: dict[int, int] = defaultdict(int)
        for g in grams:
            for ki in gram_to_kept.get(g, ()):
                cand_hits[ki] += 1

        is_dup = False
        for ki, shared in cand_hits.items():
            other = kept[ki]
            denom = min(len(grams), len(other["grams"]))
            if denom > 0 and (shared / denom) >= max_overlap:
                is_dup = True
                break
            if (
                len(norm_t) >= 6
                and len(other["norm_text"]) >= 6
                and (norm_t in other["norm_text"] or other["norm_text"] in norm_t)
            ):
                is_dup = True
                break

        if is_dup:
            dropped += 1
            continue

        new_ki = len(kept)
        kept.append(it)
        for g in grams:
            gram_to_kept[g].append(new_ki)

    return kept, dropped


def cmd_pair(args: argparse.Namespace) -> int:
    t0 = time.perf_counter()
    # 1. Pre-scan input manifest rows so we only keep relevant sidecars in RAM
    manifest_rows: list[tuple[str, dict[str, Any]]] = []
    wanted_keys: set[str] = set()
    stats = Counter()
    with Path(args.input).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            stats["input_rows"] += 1
            row = json.loads(line)
            path = str(row.get("path") or row.get("audio_filepath") or "")
            if not path:
                stats["drop_no_path"] += 1
                continue
            key = canonical_path_key(path)
            wanted_keys.add(key)
            manifest_rows.append((key, row))

    # 2. Load only matched sidecar embeddings & acoustic metrics
    sidecar_map: dict[str, dict[str, Any]] = {}
    sidecar_ok = sidecar_bad = 0
    for sc in args.sidecar:
        p = Path(sc)
        if not p.is_file():
            continue
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                if not rec.get("ok") or not rec.get("emb_b64"):
                    sidecar_bad += 1
                    continue
                k = rec.get("key")
                if k in wanted_keys:
                    sidecar_map[k] = rec
                    sidecar_ok += 1

    print(
        f"[flash_ref.pair] matched {sidecar_ok:,}/{len(wanted_keys):,} valid sidecar embeddings ({sidecar_bad:,} failed)",
        flush=True,
    )

    # 3. Group input manifest rows by YouTube video id after acoustic quality gates
    by_vid: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for key, row in manifest_rows:
        path = str(row.get("path") or row.get("audio_filepath") or "")
        sc = sidecar_map.get(key)
        if sc is None:
            stats["drop_no_sidecar"] += 1
            continue
        if float(sc.get("clip_frac") or 0.0) > args.max_clip_frac:
            stats["drop_clipped"] += 1
            continue
        mos_ovr = sc.get("dnsmos_ovr")
        mos_bak = sc.get("dnsmos_bak")
        if mos_ovr is not None and float(mos_ovr) < args.min_dnsmos_ovr:
            stats["drop_low_dnsmos_ovr"] += 1
            continue
        if mos_bak is not None and float(mos_bak) < args.min_dnsmos_bak:
            stats["drop_low_dnsmos_bak"] += 1
            continue
        vid = str(row.get("id") or sc.get("vid") or "").strip()
        if not vid:
            stats["drop_no_vid"] += 1
            continue
        norm_text = _norm_overlap_text(str(row.get("text") or ""))
        by_vid[vid].append({
            "row": row,
            "path": path,
            "seg": int(row.get("segment_index") or sc.get("seg") or 0),
            "seg_src": _segment_source_kind(row),
            "dur": float(sc.get("dur") or row.get("duration") or 0.0),
            "emb": _decode_f16_b64(sc["emb_b64"]),
            "dnsmos_ovr": mos_ovr,
            "dnsmos_bak": mos_bak,
            "norm_text": norm_text,
            "grams": _char_ngrams(norm_text, n=4),
        })

    # 4. Intra-video overlap dedup + speaker clustering + load-balanced high-purity pairing
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")

    ref_sims: list[float] = []
    cluster_sizes: list[int] = []

    with tmp_path.open("w", encoding="utf-8") as fout:
        for vid, raw_items in by_vid.items():
            items, n_dedup = _dedup_video_items(raw_items, max_overlap=args.dedup_text_overlap)
            stats["drop_intra_video_overlap"] += n_dedup
            if len(items) < 2:
                stats["drop_singleton_vid"] += len(items)
                continue
            stats["videos_evaluated"] += 1
            embs = np.stack([it["emb"] for it in items], axis=0)
            clusters = _cluster_video_embeddings(embs, threshold=args.cluster_sim)
            ge2_clusters = [c for c in clusters if len(c) >= 2]
            if len(clusters) == 1:
                stats["single_speaker_videos"] += 1
            elif len(ge2_clusters) >= 2:
                stats["multi_speaker_videos"] += 1
            elif len(ge2_clusters) == 1:
                stats["single_main_with_outliers"] += 1
            else:
                stats["all_singleton_videos"] += 1

            for cid, members in enumerate(clusters):
                if len(members) < 2:
                    stats["drop_singleton_cluster"] += len(members)
                    continue
                purity = _cluster_purity(embs, members)
                if purity < args.min_cluster_purity:
                    stats["drop_impure_cluster_rows"] += len(members)
                    stats["drop_impure_clusters"] += 1
                    continue

                # Sort members by segment_index; cap huge clusters evenly across timeline
                members_sorted = sorted(members, key=lambda idx: (items[idx]["seg"], items[idx]["path"]))
                if args.max_per_cluster > 0 and len(members_sorted) > args.max_per_cluster:
                    pick = np.linspace(0, len(members_sorted) - 1, args.max_per_cluster, dtype=int)
                    selected = [members_sorted[i] for i in pick]
                    stats["dropped_by_cluster_cap"] += len(members_sorted) - len(selected)
                else:
                    selected = members_sorted

                # Candidate refs: all members in this pure cluster with valid ref duration
                valid_refs = [
                    idx for idx in selected
                    if args.min_ref_dur <= items[idx]["dur"] <= args.max_ref_dur
                ]
                if len(valid_refs) < 2:
                    stats["drop_no_valid_ref_rows"] += len(selected)
                    continue

                sub_embs = embs[selected]  # [M, D]
                ref_embs = embs[valid_refs]  # [R, D]
                sim_tr = sub_embs @ ref_embs.T  # [M, R]
                ref_use_cnt = Counter()
                paired_in_cluster = 0

                for local_t, idx_t in enumerate(selected):
                    it_t = items[idx_t]
                    sims = sim_tr[local_t]
                    best_r = -1
                    best_score = -1e9
                    best_sim = 0.0
                    for local_r, idx_r in enumerate(valid_refs):
                        if idx_r == idx_t:
                            continue
                        it_r = items[idx_r]
                        if (
                            it_t["seg_src"] == it_r["seg_src"]
                            and abs(it_t["seg"] - it_r["seg"]) < args.min_seg_gap
                        ):
                            continue
                        s = float(sims[local_r])
                        if s < args.min_ref_sim or s > args.max_ref_sim:
                            continue
                        if args.max_pair_text_overlap > 0.0 and _texts_overlap(
                            it_t["norm_text"],
                            it_t["grams"],
                            it_r["norm_text"],
                            it_r["grams"],
                            max_overlap=args.max_pair_text_overlap,
                        ):
                            stats["skipped_pair_text_overlap"] += 1
                            continue
                        # Load-balanced ranking: prefer high similarity while spreading refs evenly
                        score = s - 0.015 * ref_use_cnt[idx_r]
                        if score > best_score:
                            best_score = score
                            best_r = idx_r
                            best_sim = s
                    if best_r < 0:
                        stats["drop_no_matching_ref"] += 1
                        continue
                    ref_use_cnt[best_r] += 1
                    it_r = items[best_r]
                    out_row = dict(it_t["row"])
                    out_row["ref_path"] = it_r["path"]
                    out_row["ref_duration"] = round(it_r["dur"], 3)
                    out_row["ref_sim"] = round(best_sim, 4)
                    out_row["cluster_id"] = f"{vid}_c{cid}"
                    out_row["cluster_size"] = len(members)
                    out_row["cluster_purity"] = round(purity, 4)
                    if it_t["dnsmos_ovr"] is not None:
                        out_row["dnsmos_ovr"] = it_t["dnsmos_ovr"]
                    if it_t["dnsmos_bak"] is not None:
                        out_row["dnsmos_bak"] = it_t["dnsmos_bak"]
                    fout.write(json.dumps(out_row, ensure_ascii=False) + "\n")
                    ref_sims.append(best_sim)
                    paired_in_cluster += 1
                    stats["paired_rows"] += 1

                if paired_in_cluster > 0:
                    stats["pure_clusters_kept"] += 1
                    cluster_sizes.append(paired_in_cluster)

    tmp_path.replace(out_path)
    dt = time.perf_counter() - t0
    summary = {
        "input": str(args.input),
        "output": str(out_path),
        "elapsed_s": round(dt, 1),
        "stats": dict(stats),
        "mean_ref_sim": round(float(np.mean(ref_sims)), 4) if ref_sims else 0.0,
        "p10_ref_sim": round(float(np.percentile(ref_sims, 10)), 4) if ref_sims else 0.0,
        "p50_ref_sim": round(float(np.percentile(ref_sims, 50)), 4) if ref_sims else 0.0,
        "mean_cluster_rows": round(float(np.mean(cluster_sizes)), 2) if cluster_sizes else 0.0,
    }
    stats_path = out_path.with_suffix(".stats.json")
    stats_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"[flash_ref.pair] DONE in {dt:.1f}s -> {out_path}\n"
        f"  input={stats['input_rows']:,} -> paired={stats['paired_rows']:,} "
        f"({stats['paired_rows']/max(1,stats['input_rows'])*100:.1f}%) | "
        f"dedup_overlap={stats['drop_intra_video_overlap']:,} | "
        f"pure_clusters={stats['pure_clusters_kept']:,} "
        f"(single={stats['single_speaker_videos']:,}, 1main+outliers={stats['single_main_with_outliers']:,}, "
        f"true_multi={stats['multi_speaker_videos']:,}) | "
        f"mean_ref_sim={summary['mean_ref_sim']:.4f} (p10={summary['p10_ref_sim']:.4f})",
        flush=True,
    )
    return 0


def cmd_merge_sidecars(args: argparse.Namespace) -> int:
    """Merge multiple shard sidecars (and optional existing merged file) into one deduplicated JSONL."""
    t0 = time.perf_counter()
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_resolved = out_path.resolve()

    input_paths: list[Path] = []
    seen_paths: set[Path] = set()
    for p_str in args.inputs:
        p = Path(p_str)
        if not p.is_file():
            continue
        rp = p.resolve()
        if rp not in seen_paths:
            seen_paths.add(rp)
            input_paths.append(p)

    # Include existing merged file (if not already listed) so incremental runs never lose prior keys
    if not args.no_keep_existing and out_path.is_file() and out_resolved not in seen_paths:
        input_paths.insert(0, out_path)

    if not input_paths:
        print(f"[flash_ref.merge] no existing input sidecars found; nothing to merge -> {out_path}", flush=True)
        return 0

    # Stream in reverse order (newer shards listed later override older records) while preferring ok=True
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    seen_ok: set[str] = set()
    pending_fail: dict[str, str] = {}
    written_ok = dup_skipped = bad_lines = 0

    with tmp_path.open("w", encoding="utf-8") as fout:
        for p in reversed(input_paths):
            with p.open("r", encoding="utf-8") as fin:
                for line in fin:
                    s = line.strip()
                    if not s:
                        continue
                    try:
                        rec = json.loads(s)
                    except Exception:
                        bad_lines += 1
                        continue
                    k = rec.get("key")
                    if not k:
                        bad_lines += 1
                        continue
                    if rec.get("ok") and rec.get("emb_b64"):
                        if k in seen_ok:
                            dup_skipped += 1
                            continue
                        seen_ok.add(k)
                        pending_fail.pop(k, None)
                        fout.write(s + "\n")
                        written_ok += 1
                    else:
                        if k not in seen_ok and k not in pending_fail:
                            pending_fail[k] = s
        for s in pending_fail.values():
            fout.write(s + "\n")

    tmp_path.replace(out_path)
    removed = 0
    if args.remove_inputs:
        for p in input_paths:
            if p.resolve() != out_resolved and p.is_file():
                p.unlink()
                removed += 1

    dt = time.perf_counter() - t0
    size_gb = out_path.stat().st_size / (1024**3)
    print(
        f"[flash_ref.merge] DONE in {dt:.1f}s -> {out_path} ({size_gb:.2f} GB) | "
        f"ok={written_ok:,}, failed={len(pending_fail):,}, dups_skipped={dup_skipped:,}, "
        f"bad_lines={bad_lines:,}, inputs_removed={removed}",
        flush=True,
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    pe = sub.add_parser("extract", help="GPU-sharded WavLM (+ optional DNSMOS) extraction over Flash20 JSONLs")
    pe.add_argument("--input", nargs="+", required=True, help="One or more Flash20 *.resp.jsonl manifests")
    pe.add_argument("--out", required=True, help="Output shard sidecar JSONL path")
    pe.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    pe.add_argument("--sv-ckpt", default="", help="Optional override path for wavlm_large_finetune.pth")
    pe.add_argument("--num-shards", type=int, default=1)
    pe.add_argument("--shard-index", type=int, default=0)
    pe.add_argument("--batch-size", type=int, default=96, help="GPU batch size of fixed-length crops")
    pe.add_argument("--io-workers", type=int, default=8, help="CPU threads for async audio decoding")
    pe.add_argument("--crop-sec", type=float, default=4.0, help="Active speech crop duration for WavLM embedding")
    pe.add_argument("--min-dur", type=float, default=3.0)
    pe.add_argument("--max-dur", type=float, default=20.0)
    pe.add_argument("--min-lufs", type=float, default=-32.0)
    pe.add_argument("--max-lufs", type=float, default=-12.0, help="YouTube standardizes around -14 LUFS; clip_frac handles true clipping")
    pe.add_argument("--max-no-speech", type=float, default=0.40)
    pe.add_argument("--with-dnsmos", action="store_true", help="Also score DNSMOS OVRL/BAK on decoded 16k audio")
    pe.add_argument("--dnsmos-dir", default="", help="Optional override path for TorchScript DNSMOS models")
    pe.add_argument("--no-bf16", action="store_true")
    pe.add_argument("--resume", action="store_true")
    pe.add_argument("--resume-from", nargs="*", default=[], help="Additional existing merged/shard sidecars to skip already-extracted keys when --resume is set")
    pe.add_argument("--limit", type=int, default=0, help="Cap pending clips per shard (for smoke tests)")

    pm = sub.add_parser("merge-sidecars", help="Atomically merge shard sidecars into one deduplicated JSONL")
    pm.add_argument("--inputs", nargs="+", required=True, help="Input shard sidecar JSONL files")
    pm.add_argument("--out", required=True, help="Output merged sidecar JSONL path")
    pm.add_argument("--remove-inputs", action="store_true", help="Delete merged input shard files after atomic replace")
    pm.add_argument("--no-keep-existing", action="store_true", help="Do not merge existing --out file into the new output")

    pp = sub.add_parser("pair", help="Intra-video speaker clustering and high-purity (target, ref) pairing")
    pp.add_argument("--input", required=True, help="Single-language Flash20 *.resp.jsonl manifest")
    pp.add_argument("--sidecar", nargs="+", required=True, help="Merged or shard sidecar JSONL files from extract")
    pp.add_argument("--out", required=True, help="Output Chrome Ref JSONL path")
    pp.add_argument("--cluster-sim", type=float, default=0.65, help="Intra-video clustering cosine threshold")
    pp.add_argument("--min-cluster-purity", type=float, default=0.60, help="Min mean intra-cluster cosine similarity")
    pp.add_argument("--min-ref-sim", type=float, default=0.68, help="Min target-ref cosine similarity")
    pp.add_argument("--max-ref-sim", type=float, default=0.95, help="Max target-ref cosine similarity (drop dupes)")
    pp.add_argument("--min-seg-gap", type=int, default=2, help="Min |segment_index_t - segment_index_r| within same segment source")
    pp.add_argument("--min-ref-dur", type=float, default=3.5)
    pp.add_argument("--max-ref-dur", type=float, default=10.0)
    pp.add_argument("--max-per-cluster", type=int, default=150, help="Cap rows per speaker cluster (anti-monopoly)")
    pp.add_argument("--max-clip-frac", type=float, default=0.005, help="Max fraction of clipped samples >= 0.995")
    pp.add_argument("--min-dnsmos-ovr", type=float, default=2.6)
    pp.add_argument("--min-dnsmos-bak", type=float, default=2.8)
    pp.add_argument("--dedup-text-overlap", type=float, default=0.35, help="Intra-video 4-gram containment threshold to drop overlapping voice/random snippet duplicates (<=0 disables)")
    pp.add_argument("--max-pair-text-overlap", type=float, default=0.25, help="Pair-level max 4-gram containment between target and ref transcripts (<=0 disables)")

    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.cmd == "extract":
        return cmd_extract(args)
    if args.cmd == "merge-sidecars":
        return cmd_merge_sidecars(args)
    if args.cmd == "pair":
        return cmd_pair(args)
    raise SystemExit(f"unknown cmd: {args.cmd}")


if __name__ == "__main__":
    raise SystemExit(main())
