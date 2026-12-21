"""Sliding-window speaker purity & multi-speaker detector for audio clips and JSONL manifests.

Uses the official WavLM-Large + ECAPA-TDNN speaker verification encoder (``wavlm_large_finetune.pth``)
over 2.0 s sliding windows (1.0 s hop) to detect multi-speaker / dialogue contamination inside clips,
tag each clip with ``is_multi_speaker`` / ``sp_flag``, and locate the longest pure single-speaker span.

Executable commands:
  # 1. Inspect all reference clips in preview_set_ref_emo.json + build offline HTML review
  bash scripts/data/check_speaker_purity.sh \
    --input configs/eval/preview_set_ref_emo.json --path-field ref_audio \
    --out outputs/eval/speaker_purity_demo/preview_purity.jsonl \
    --html outputs/eval/speaker_purity_demo/review_preview.html

  # 2. Sample 30 clips from cot_zh.jsonl (deduplicated by ref_path) + offline HTML review
  bash scripts/data/check_speaker_purity.sh \
    --input outputs/data/ref_emo_chrome/cot_zh.jsonl --path-field ref_path --limit 30 \
    --out outputs/eval/speaker_purity_demo/cot_zh_sample.jsonl \
    --html outputs/eval/speaker_purity_demo/review_cot_zh.html

  # 3. Full GPU sharded scan of unique ref_path clips in cot_zh.jsonl (e.g. shard 0 of 8 on GPU 0)
  CUDA_VISIBLE_DEVICES=0 bash scripts/data/check_speaker_purity.sh \
    --input outputs/data/ref_emo_chrome/cot_zh.jsonl --path-field ref_path \
    --device cuda --num-shards 8 --shard-index 0 \
    --out outputs/data/ref_emo_chrome/purity_cot_zh.shard0.jsonl

  # 4. Stage-2 Target-Guided span localization on multi-speaker refs (shard 0 of 8 on GPU 0)
  CUDA_VISIBLE_DEVICES=0 bash scripts/data/check_speaker_purity.sh \
    --target-guided \
    --input outputs/data/ref_emo_chrome/cot_zh.jsonl \
    --input outputs/data/ref_emo_chrome/cot_en.jsonl \
    --sidecar outputs/data/ref_emo_v6/purity/cot_shard0.jsonl \
    --device cuda --num-shards 8 --shard-index 0 --resume \
    --out outputs/data/ref_emo_v6/purity/cot_tg_shard0.jsonl

  # 5. Tag an existing manifest using Stage-1 + Stage-2 Target-Guided sidecars
  bash scripts/data/check_speaker_purity.sh \
    --tag-manifest outputs/data/ref_emo_chrome/cot_zh.jsonl --path-field ref_path \
    --sidecar outputs/data/ref_emo_v6/purity/cot_shard0.jsonl \
    --tg-sidecar outputs/data/ref_emo_v6/purity/cot_tg_shard0.jsonl \
    --out outputs/data/ref_emo_v6/cot_zh_pure.jsonl
"""

from __future__ import annotations

import argparse
import base64
import html as html_lib
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
import torchaudio

from chrome.paths import canonical_path_key, resolve_path

_RESAMPLER_TLS = threading.local()


def _get_resampler(orig_sr: int) -> torchaudio.transforms.Resample:
    cache = getattr(_RESAMPLER_TLS, "cache", None)
    if cache is None:
        cache = {}
        _RESAMPLER_TLS.cache = cache
    res = cache.get(orig_sr)
    if res is None:
        res = torchaudio.transforms.Resample(orig_freq=int(orig_sr), new_freq=16000)
        cache[orig_sr] = res
    return res

DEFAULT_SEED_EVAL_ROOT = Path(
    os.environ.get("SEED_TTS_EVAL_ROOT") or (Path(__file__).resolve().parents[4] / "Seed-TTS-Eval")
)


def _load_official_sv(device: str, checkpoint: str | None = None):
    seed_scripts = DEFAULT_SEED_EVAL_ROOT / "scripts"
    if str(seed_scripts) not in sys.path:
        sys.path.insert(0, str(seed_scripts))
    from official_sv import OfficialWavLMLargeSV

    kwargs = {"device": device}
    if checkpoint:
        kwargs["checkpoint"] = checkpoint
    return OfficialWavLMLargeSV(**kwargs)


def load_mono_16k(path: str | Path) -> tuple[torch.Tensor, float]:
    """Decode audio to 1D float32 tensor at 16 kHz and return ``(wave_16k, duration_sec)``."""
    resolved = resolve_path(path)
    y, sr = sf.read(str(resolved), dtype="float32", always_2d=False)
    if y.ndim > 1:
        y = y.mean(axis=-1)
    wave = torch.from_numpy(np.ascontiguousarray(y, dtype=np.float32))
    dur = float(wave.shape[-1]) / float(sr) if sr > 0 else 0.0
    if sr != 16000 and wave.numel() > 0:
        wave = _get_resampler(int(sr))(wave.unsqueeze(0)).squeeze(0)
    return wave, dur


def _longest_pure_span(
    times: list[float],
    sim_mat: np.ndarray,
    win_sec: float,
    min_sim: float,
) -> tuple[list[float], float]:
    """Return ``([start_s, end_s], pure_dur_s)`` of the longest contiguous window run with all pair sims >= min_sim."""
    n = len(times)
    if n == 0:
        return [0.0, 0.0], 0.0
    if n == 1:
        s = round(times[0], 2)
        e = round(times[0] + win_sec, 2)
        return [s, e], round(e - s, 2)

    best_l, best_r = 0, 0
    for left in range(n):
        right = left
        while right + 1 < n:
            nxt = right + 1
            # Every previous window in [left..right] must agree with nxt.
            if float(sim_mat[left : right + 1, nxt].min()) >= min_sim:
                right = nxt
            else:
                break
        if (times[right] - times[left]) > (times[best_r] - times[best_l]):
            best_l, best_r = left, right
    s = round(float(times[best_l]), 2)
    e = round(float(times[best_r] + win_sec), 2)
    return [s, e], round(e - s, 2)


def _target_guided_span(
    times: list[float],
    sim_mat: np.ndarray,
    sim_target: np.ndarray,
    win_sec: float = 2.0,
    hop_sec: float = 1.0,
    win_thresh: float = 0.45,
    mean_thresh: float = 0.50,
    intra_thresh: float = 0.25,
    min_dur: float = 3.0,
    max_gap_sec: float = 2.0,
) -> tuple[list[float], float, float, float] | None:
    """Locate the longest contiguous pure sub-span in ``ref`` that matches the ``target`` speaker.

    Every window ``k`` inside ``[left..right]`` must satisfy:
      1. ``sim_target[k] >= win_thresh`` (agrees with target speaker),
      2. ``min(sim_mat[left..k-1, k]) >= intra_thresh`` (mutually consistent single speaker),
      3. ``times[k] - times[k-1] <= hop_sec + max_gap_sec`` (no large dead-air/other-speaker gap).

    Among candidate runs with ``dur >= min_dur`` and ``mean(sim_target[left..right]) >= mean_thresh``,
    picks the longest span (tie-breaking by higher mean target similarity).
    Returns ``([start_s, end_s], dur_s, mean_sim, min_sim)`` or ``None`` if no valid span exists.
    """
    n = len(times)
    if n == 0:
        return None
    max_step = hop_sec + max_gap_sec + 1e-3
    best: tuple[float, float, float, list[float]] | None = None
    for left in range(n):
        if float(sim_target[left]) < win_thresh:
            continue
        right = left
        while right + 1 < n:
            nxt = right + 1
            if float(sim_target[nxt]) < win_thresh:
                break
            if (times[nxt] - times[right]) > max_step:
                break
            if float(sim_mat[left : right + 1, nxt].min()) < intra_thresh:
                break
            right = nxt
        s = round(float(times[left]), 2)
        e = round(float(times[right] + win_sec), 2)
        dur = round(e - s, 2)
        sub_sims = sim_target[left : right + 1]
        mean_sim = float(sub_sims.mean())
        min_sim = float(sub_sims.min())
        if dur >= min_dur - 1e-3 and mean_sim >= mean_thresh:
            cand = (dur, mean_sim, min_sim, [s, e])
            if (
                best is None
                or cand[0] > best[0] + 0.01
                or (abs(cand[0] - best[0]) <= 0.01 and cand[1] > best[1])
            ):
                best = cand
    if best is None:
        return None
    dur, mean_sim, min_sim, span = best
    return span, dur, round(mean_sim, 4), round(min_sim, 4)


def _prepare_target_windows(
    path: str | Path,
    win_sec: float = 2.0,
    hop_sec: float = 1.0,
    min_rms: float = 0.006,
    rel_rms_frac: float = 0.12,
    max_windows: int = 3,
) -> tuple[str, list[torch.Tensor], torch.Tensor | None]:
    """Decode target audio into up to ``max_windows`` active 2 s windows for batched SV embedding.

    Returns ``(status, segs_2s, short_wave)`` where ``status`` is ``"wins"``, ``"short"``, or ``"bad"``.
    """
    try:
        wave, _ = load_mono_16k(path)
    except Exception:
        return "bad", [], None

    sr = 16000
    win = int(round(win_sec * sr))
    hop = int(round(hop_sec * sr))
    n_samples = int(wave.shape[-1])
    if n_samples < int(0.8 * sr):
        return "bad", [], None
    if n_samples < win:
        rms = float(wave.pow(2).mean().sqrt().item())
        if rms < min_rms:
            return "bad", [], None
        return "short", [], wave

    raw_starts = list(range(0, n_samples - win + 1, hop))
    if n_samples - win > raw_starts[-1] + hop // 2:
        raw_starts.append(n_samples - win)

    win_tensors: list[torch.Tensor] = []
    win_rms: list[float] = []
    for st in raw_starts:
        seg = wave[st : st + win]
        win_tensors.append(seg)
        win_rms.append(float(seg.pow(2).mean().sqrt().item()))

    peak_rms = max(win_rms) if win_rms else 0.0
    if peak_rms < min_rms:
        return "bad", [], None

    rms_gate = max(min_rms, rel_rms_frac * peak_rms)
    active = [seg for seg, r in zip(win_tensors, win_rms) if r >= rms_gate]
    if not active:
        return "bad", [], None
    if len(active) > max_windows:
        idxs = np.linspace(0, len(active) - 1, max_windows).round().astype(int).tolist()
        active = [active[i] for i in idxs]
    return "wins", active, None


def _prepare_clip_windows(
    path: str | Path,
    win_sec: float = 2.0,
    hop_sec: float = 1.0,
    min_rms: float = 0.006,
    rel_rms_frac: float = 0.12,
) -> tuple[dict[str, Any] | None, str, float, list[torch.Tensor], list[float]]:
    """Decode audio and slice active 2s windows on CPU (thread-safe for prefetching).

    Returns ``(early_result, canon, dur, active_segs, active_times)``. When ``early_result`` is not
    ``None`` (error / silent / short_ok), no SV forward pass is needed.
    """
    canon = canonical_path_key(str(path))
    try:
        wave, dur = load_mono_16k(path)
    except Exception as exc:
        return (
            {
                "path": canon,
                "duration": 0.0,
                "is_multi_speaker": False,
                "sp_flag": "error",
                "error": str(exc)[:240],
            },
            canon,
            0.0,
            [],
            [],
        )

    sr = 16000
    win = int(round(win_sec * sr))
    hop = int(round(hop_sec * sr))
    n_samples = int(wave.shape[-1])
    if n_samples < int(0.8 * sr):
        return (
            {
                "path": canon,
                "duration": round(dur, 3),
                "is_multi_speaker": False,
                "sp_flag": "short_ok",
                "sp_n_windows": 0,
                "pure_span": [0.0, round(dur, 2)],
                "pure_duration": round(dur, 2),
            },
            canon,
            dur,
            [],
            [],
        )

    if n_samples < win:
        rms = float(wave.pow(2).mean().sqrt().item())
        return (
            {
                "path": canon,
                "duration": round(dur, 3),
                "is_multi_speaker": False,
                "sp_flag": "silent" if rms < min_rms else "short_ok",
                "sp_n_windows": 1 if rms >= min_rms else 0,
                "pure_span": [0.0, round(dur, 2)],
                "pure_duration": round(dur, 2),
            },
            canon,
            dur,
            [],
            [],
        )

    raw_starts = list(range(0, n_samples - win + 1, hop))
    if n_samples - win > raw_starts[-1] + hop // 2:
        raw_starts.append(n_samples - win)

    win_tensors: list[torch.Tensor] = []
    win_rms: list[float] = []
    win_times: list[float] = []
    for st in raw_starts:
        seg = wave[st : st + win]
        rms = float(seg.pow(2).mean().sqrt().item())
        win_tensors.append(seg)
        win_rms.append(rms)
        win_times.append(float(st) / float(sr))

    peak_rms = max(win_rms) if win_rms else 0.0
    if peak_rms < min_rms:
        return (
            {
                "path": canon,
                "duration": round(dur, 3),
                "is_multi_speaker": False,
                "sp_flag": "silent",
                "sp_n_windows": 0,
                "pure_span": [0.0, 0.0],
                "pure_duration": 0.0,
            },
            canon,
            dur,
            [],
            [],
        )

    rms_gate = max(min_rms, rel_rms_frac * peak_rms)
    active_segs = [seg for seg, r in zip(win_tensors, win_rms) if r >= rms_gate]
    active_times = [t for t, r in zip(win_times, win_rms) if r >= rms_gate]
    n_active = len(active_segs)

    if n_active < 2:
        span = [round(active_times[0], 2), round(active_times[0] + win_sec, 2)] if n_active == 1 else [0.0, 0.0]
        return (
            {
                "path": canon,
                "duration": round(dur, 3),
                "is_multi_speaker": False,
                "sp_flag": "short_ok",
                "sp_n_windows": n_active,
                "pure_span": span,
                "pure_duration": round(span[1] - span[0], 2),
            },
            canon,
            dur,
            [],
            [],
        )

    return None, canon, dur, active_segs, active_times


@torch.inference_mode()
def _embed_windows(
    sv,
    segs: list[torch.Tensor],
    max_batch_windows: int = 128,
    use_bf16: bool = True,
) -> torch.Tensor:
    """Embed equal-length 2 s windows in large GPU batches (BF16 autocast on CUDA)."""
    is_cuda = sv.device.type == "cuda"
    emb_chunks: list[torch.Tensor] = []
    for start in range(0, len(segs), max_batch_windows):
        batch = torch.stack(segs[start : start + max_batch_windows], dim=0).to(
            sv.device, non_blocking=is_cuda
        )
        if is_cuda and use_bf16:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                emb = sv.model(batch)
        else:
            emb = sv.model(batch)
        emb = F.normalize(emb.float(), dim=-1)
        emb_chunks.append(emb.cpu())
    return torch.cat(emb_chunks, dim=0)


def _score_clip_embeddings(
    canon: str,
    dur: float,
    active_times: list[float],
    E: torch.Tensor,
    win_sec: float = 2.0,
    min_sim_thresh: float = 0.25,
    max_drop_thresh: float = 0.45,
    hard_min_thresh: float = 0.15,
    short_adj_thresh: float = 0.35,
) -> dict[str, Any]:
    """Compute non-overlap min similarity, adjacent drop, and longest pure span from embeddings ``E``."""
    n_active = len(active_times)
    S = (E @ E.T).numpy()

    non_overlap = [
        float(S[i, j])
        for i in range(n_active)
        for j in range(i + 1, n_active)
        if abs(active_times[i] - active_times[j]) >= win_sec - 1e-3
    ]
    adj_pairs = [
        {
            "t0": round(active_times[i], 2),
            "t1": round(active_times[i + 1], 2),
            "sim": round(float(S[i, i + 1]), 3),
        }
        for i in range(n_active - 1)
    ]
    min_adj = min(p["sim"] for p in adj_pairs) if adj_pairs else 1.0

    if not non_overlap:
        all_off = [float(S[i, j]) for i in range(n_active) for j in range(i + 1, n_active)]
        sp_min = min(all_off)
        sp_p10 = float(np.percentile(all_off, 10))
        sp_med = float(np.median(all_off))
        is_multi = sp_min < short_adj_thresh
        sp_flag = "non_stationary" if is_multi else "short_ok"
    else:
        sp_min = min(non_overlap)
        sp_p10 = float(np.percentile(non_overlap, 10))
        sp_med = float(np.median(non_overlap))
        is_multi = (sp_min < hard_min_thresh) or (sp_min < min_sim_thresh and min_adj < max_drop_thresh)
        sp_flag = "non_stationary" if is_multi else "clean_single"

    pure_span, pure_dur = _longest_pure_span(active_times, S, win_sec=win_sec, min_sim=min_sim_thresh)

    worst_pair = None
    best_val = 2.0
    for i in range(n_active):
        for j in range(i + 1, n_active):
            if non_overlap and abs(active_times[i] - active_times[j]) < win_sec - 1e-3:
                continue
            v = float(S[i, j])
            if v < best_val:
                best_val = v
                worst_pair = [round(active_times[i], 2), round(active_times[j], 2)]

    return {
        "path": canon,
        "duration": round(dur, 3),
        "is_multi_speaker": bool(is_multi),
        "sp_flag": sp_flag,
        "sp_min_sim": round(sp_min, 4),
        "sp_p10_sim": round(sp_p10, 4),
        "sp_median_sim": round(sp_med, 4),
        "sp_max_drop": round(min_adj, 4),
        "sp_n_windows": n_active,
        "worst_pair_t": worst_pair,
        "pure_span": pure_span,
        "pure_duration": pure_dur,
        "adjacent_sims": adj_pairs,
    }


@torch.no_grad()
def analyze_clip(
    sv,
    path: str | Path,
    win_sec: float = 2.0,
    hop_sec: float = 1.0,
    min_rms: float = 0.006,
    rel_rms_frac: float = 0.12,
    min_sim_thresh: float = 0.25,
    max_drop_thresh: float = 0.45,
    hard_min_thresh: float = 0.15,
    short_adj_thresh: float = 0.35,
    max_batch_windows: int = 128,
) -> dict[str, Any]:
    """Run sliding-window speaker consistency analysis on one audio file."""
    early, canon, dur, active_segs, active_times = _prepare_clip_windows(
        path, win_sec=win_sec, hop_sec=hop_sec, min_rms=min_rms, rel_rms_frac=rel_rms_frac
    )
    if early is not None:
        return early
    E = _embed_windows(sv, active_segs, max_batch_windows=max_batch_windows)
    return _score_clip_embeddings(
        canon,
        dur,
        active_times,
        E,
        win_sec=win_sec,
        min_sim_thresh=min_sim_thresh,
        max_drop_thresh=max_drop_thresh,
        hard_min_thresh=hard_min_thresh,
        short_adj_thresh=short_adj_thresh,
    )


def collect_items(
    inputs: list[str],
    path_field: str = "ref_path",
    extra_audio: list[str] = (),
    limit: int = 0,
    min_dur: float = 0.0,
) -> list[dict[str, Any]]:
    """Collect deduplicated audio items (preserving optional label/text metadata for HTML review)."""
    seen: set[str] = set()
    items: list[dict[str, Any]] = []

    def add_one(raw_path: str, meta: dict[str, Any]) -> None:
        if not raw_path:
            return
        canon = canonical_path_key(raw_path)
        if canon in seen:
            return
        seen.add(canon)
        items.append({"path": canon, **meta})

    for a in extra_audio:
        add_one(a, {"label": Path(a).name})

    for inp in inputs:
        p = resolve_path(inp)
        if p.is_dir():
            for f in sorted(p.rglob("*")):
                if f.suffix.lower() in {".wav", ".flac", ".mp3", ".ogg", ".m4a"}:
                    add_one(str(f), {"label": f.name})
                    if limit and len(items) >= limit:
                        return items
        elif p.suffix.lower() == ".json":
            entries = json.loads(p.read_text(encoding="utf-8"))
            for i, row in enumerate(entries):
                raw_p = str(row.get(path_field) or "").strip()
                if not raw_p:
                    continue
                add_one(
                    raw_p,
                    {
                        "label": row.get("label") or f"item_{i}",
                        "group": row.get("group") or row.get("domain") or "",
                        "text": row.get("prompt_text") or row.get("text") or "",
                        "source_file": p.name,
                    },
                )
                if limit and len(items) >= limit:
                    return items
        else:
            with p.open("r", encoding="utf-8") as fh:
                for line in fh:
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    raw_p = str(row.get(path_field) or "").strip()
                    if not raw_p:
                        continue
                    if min_dur > 0:
                        dur_hint = float(row.get("ref_duration") or row.get("src_duration") or row.get("duration") or 0.0)
                        if dur_hint > 0 and dur_hint < min_dur:
                            continue
                    chk = row.get("ref_audio_check") or {}
                    add_one(
                        raw_p,
                        {
                            "label": row.get("index") or Path(raw_p).stem,
                            "group": row.get("language") or row.get("text_source") or "",
                            "text": row.get("text") or "",
                            "text_is_target": path_field in ("ref_path", "ref_audio", "ref_audio_filepath"),
                            "ref_flag": chk.get("ref_flag"),
                            "best_ref_sim": row.get("best_ref_similarity"),
                            "source_file": p.name,
                        },
                    )
                    if limit and len(items) >= limit:
                        return items
    return items


def _encode_audio_data_uri(path: str | Path) -> str:
    resolved = resolve_path(path)
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        proc = subprocess.run(
            [
                ffmpeg,
                "-v",
                "error",
                "-i",
                str(resolved),
                "-ac",
                "1",
                "-ar",
                "24000",
                "-b:a",
                "64k",
                "-f",
                "mp3",
                "pipe:1",
            ],
            capture_output=True,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout:
            return "data:audio/mpeg;base64," + base64.b64encode(proc.stdout).decode("ascii")
    raw = resolved.read_bytes()
    ext = resolved.suffix.lower().lstrip(".")
    mime = {"wav": "audio/wav", "flac": "audio/flac", "mp3": "audio/mpeg"}.get(ext, "audio/wav")
    return f"data:{mime};base64," + base64.b64encode(raw).decode("ascii")


def render_html_review(records: list[dict[str, Any]], out_html: Path, title: str = "Speaker Purity Check") -> None:
    """Render a standalone offline HTML review page with embedded audio and per-second similarity bars."""
    out_html.parent.mkdir(parents=True, exist_ok=True)
    # Sort multi_speaker first, then ascending sp_min_sim so the most suspicious clips are at the top.
    ordered = sorted(
        records,
        key=lambda r: (
            0 if r.get("is_multi_speaker") else 1,
            float(r.get("sp_min_sim", 1.0)),
        ),
    )
    n_tot = len(ordered)
    n_multi = sum(1 for r in ordered if r.get("is_multi_speaker"))
    n_single = sum(1 for r in ordered if r.get("sp_flag") in ("clean_single", "single"))
    n_short = sum(1 for r in ordered if r.get("sp_flag") == "short_ok")

    cards: list[str] = []
    for idx, r in enumerate(ordered, 1):
        flag = r.get("sp_flag", "unknown")
        is_multi = bool(r.get("is_multi_speaker"))
        badge_cls = "badge-multi" if is_multi else ("badge-single" if flag in ("clean_single", "single") else "badge-short")
        tag_text = "NON-STATIONARY (多人/突变)" if is_multi else ("CLEAN SINGLE" if flag in ("clean_single", "single") else flag.upper())
        try:
            data_uri = _encode_audio_data_uri(r["path"])
        except Exception:
            data_uri = ""

        # Visual adjacent-window timeline bar.
        adj = r.get("adjacent_sims") or []
        bars_html = []
        for seg in adj:
            sim = float(seg["sim"])
            color = "#ef4444" if sim < 0.40 else ("#f59e0b" if sim < 0.60 else "#22c55e")
            bars_html.append(
                f"<div class='seg' style='background:{color}' "
                f"title='{seg['t0']}s→{seg['t1']}s: sim={sim:.2f}'>"
                f"<span>{seg['t0']:.0f}s</span><b>{sim:.2f}</b></div>"
            )
        timeline = "".join(bars_html) or "<span class='muted'>（短音频，无相邻切分窗）</span>"

        meta_bits = [
            f"dur={r.get('duration', 0):.2f}s",
            f"min_sim={r.get('sp_min_sim', '-')}",
            f"p10={r.get('sp_p10_sim', '-')}",
            f"med={r.get('sp_median_sim', '-')}",
            f"min_adj={r.get('sp_max_drop', '-')}",
            f"pure={r.get('pure_span', [])} ({r.get('pure_duration', 0):.1f}s)",
        ]
        if r.get("worst_pair_t"):
            meta_bits.append(f"worst_pair={r['worst_pair_t'][0]}s vs {r['worst_pair_t'][1]}s")
        if r.get("ref_flag"):
            meta_bits.append(f"orig_flag={r['ref_flag']}")

        label = html_lib.escape(str(r.get("label") or Path(r["path"]).name))
        group = html_lib.escape(str(r.get("group") or ""))
        path_esc = html_lib.escape(str(r["path"]))
        text_esc = html_lib.escape(str(r.get("text") or ""))
        txt_prefix = "对应 Target 文本（非 ref 原文）：" if r.get("text_is_target") else "参考原文："
        audio_tag = f"<audio controls preload='none' src='{data_uri}'></audio>" if data_uri else "<em>audio unavailable</em>"

        cards.append(
            f"<div class='card' data-flag='{html_lib.escape(flag)}' data-multi='{int(is_multi)}'>"
            f"<div class='card-head'>"
            f"<div><span class='idx'>#{idx}</span> "
            f"<span class='badge {badge_cls}'>{tag_text}</span> "
            f"<span class='lbl'>{label}</span>"
            f"{f' <span class=grp>[{group}]</span>' if group else ''}</div>"
            f"<div class='metrics'>{' · '.join(meta_bits)}</div>"
            f"</div>"
            f"<div class='path'>{path_esc}</div>"
            f"{f'<div class=txt>{txt_prefix}{text_esc}</div>' if text_esc else ''}"
            f"<div class='player'>{audio_tag}</div>"
            f"<div class='timeline-label'>相邻 2s 滑窗相似度时间轴（绿 ≥0.60 / 黄 0.40–0.60 / 红 &lt;0.40 疑似换人）：</div>"
            f"<div class='timeline'>{timeline}</div>"
            f"</div>"
        )

    page = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><title>{html_lib.escape(title)}</title>
<style>
body{{margin:0;padding:20px 26px;background:#0f172a;color:#e2e8f0;font:14px/1.5 -apple-system,BlinkMacSystemFont,Segoe UI,Roboto,sans-serif}}
h1{{margin:0 0 8px;font-size:20px}}
.bar{{display:flex;gap:10px;align-items:center;flex-wrap:wrap;margin:12px 0 18px}}
button{{background:#1e293b;color:#e2e8f0;border:1px solid #334155;border-radius:8px;padding:6px 12px;cursor:pointer;font-weight:600}}
button.active,button:hover{{background:#2563eb;border-color:#3b82f6;color:#fff}}
.summary{{color:#94a3b8;font-size:13px}}
.card{{background:#1e293b;border:1px solid #334155;border-radius:12px;padding:14px 16px;margin-bottom:14px}}
.card[data-multi="1"]{{border-color:#ef4444}}
.card-head{{display:flex;justify-content:space-between;gap:12px;flex-wrap:wrap;align-items:center}}
.idx{{color:#94a3b8;font-weight:700}}
.lbl{{font-weight:700;color:#f8fafc}}
.grp{{color:#93c5fd;font-size:12px}}
.badge{{display:inline-block;padding:2px 8px;border-radius:999px;font-size:11px;font-weight:700}}
.badge-multi{{background:#7f1d1d;color:#fecaca}}
.badge-single{{background:#14532d;color:#bbf7d0}}
.badge-short{{background:#1e3a8a;color:#bfdbfe}}
.metrics{{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:12px;color:#cbd5e1}}
.path{{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:11px;color:#64748b;margin:4px 0;word-break:break-all}}
.txt{{font-size:13px;color:#e2e8f0;margin:6px 0;padding:6px 10px;background:#0f172a;border-radius:6px}}
.player audio{{width:100%;height:36px;margin:8px 0}}
.timeline-label{{font-size:12px;color:#94a3b8;margin:4px 0}}
.timeline{{display:flex;gap:4px;flex-wrap:wrap}}
.seg{{padding:3px 6px;border-radius:6px;color:#0f172a;font-size:11px;display:flex;flex-direction:column;align-items:center;min-width:36px}}
.seg span{{font-size:10px;opacity:.85}}
.muted{{color:#64748b;font-size:12px}}
</style></head><body>
<h1>{html_lib.escape(title)}</h1>
<div class="summary">共 {n_tot} 条 · <b style="color:#fca5a5">non_stationary (多人/唱歌/BGM突变): {n_multi}</b> · <b style="color:#86efac">clean_single: {n_single}</b> · short_ok: {n_short}（按可疑程度从高到低排序，单文件离线可听）</div>
<div class="bar">
  <button class="active" onclick="filt('all', this)">全部 ({n_tot})</button>
  <button onclick="filt('multi', this)">仅看 Non-Stationary ({n_multi})</button>
  <button onclick="filt('single', this)">仅看 Clean Single ({n_single})</button>
  <button onclick="filt('short', this)">仅看 Short ({n_short})</button>
</div>
{''.join(cards)}
<script>
document.addEventListener('play', e => {{
  document.querySelectorAll('audio').forEach(a => {{ if (a !== e.target) a.pause(); }});
}}, true);
function filt(mode, btn) {{
  document.querySelectorAll('.bar button').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
  document.querySelectorAll('.card').forEach(c => {{
    const m = c.dataset.multi === '1';
    const f = c.dataset.flag;
    const show = mode === 'all' || (mode === 'multi' && m) || (mode === 'single' && (f === 'clean_single' || f === 'single')) || (mode === 'short' && f === 'short_ok');
    c.style.display = show ? '' : 'none';
  }});
}}
</script></body></html>
"""
    out_html.write_text(page, encoding="utf-8")


@torch.inference_mode()
def _embed_single_wave(sv, wave: torch.Tensor, use_bf16: bool = True) -> torch.Tensor:
    """Embed a single variable-length 16 kHz wave (used only for <2 s targets)."""
    is_cuda = sv.device.type == "cuda"
    x = wave.unsqueeze(0).to(sv.device, non_blocking=is_cuda)
    if is_cuda and use_bf16:
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            emb = sv.model(x)
    else:
        emb = sv.model(x)
    return F.normalize(emb.float(), dim=-1)[0].cpu()


def run_target_guided(
    inputs: list[str],
    sidecar_paths: list[Path],
    out_path: Path,
    *,
    path_field: str = "ref_path",
    target_field: str = "path",
    device: str = "auto",
    checkpoint: str | None = None,
    win_sec: float = 2.0,
    hop_sec: float = 1.0,
    intra_thresh: float = 0.25,
    tg_win_thresh: float = 0.45,
    tg_mean_thresh: float = 0.50,
    min_pure_dur: float = 3.0,
    max_gap_sec: float = 2.0,
    target_max_windows: int = 3,
    num_shards: int = 1,
    shard_index: int = 0,
    io_workers: int = 8,
    batch_windows: int = 128,
    use_bf16: bool = True,
    resume: bool = False,
    limit: int = 0,
) -> dict[str, int]:
    """Stage-2 target-guided span resolver for multi-speaker ``ref_path`` clips.

    Groups all ``(target_path, ref_path)`` pairs whose ``ref_path`` was flagged ``is_multi_speaker=True``
    in Stage-1 ``sidecar_paths`` by ``ref_path`` so each multi-speaker ref is decoded and embedded ONCE,
    then locates the true target-speaker pure sub-span per target row.
    """
    multi_refs: set[str] = set()
    for sp in sidecar_paths:
        with sp.open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if rec.get("is_multi_speaker") and rec.get("path"):
                    multi_refs.add(canonical_path_key(rec["path"]))

    # Group unique (target_path, ref_path) pairs by ref_path (deterministic insertion order).
    ref_to_targets: dict[str, list[str]] = {}
    seen_pairs: set[tuple[str, str]] = set()
    for raw_in in inputs:
        p = resolve_path(raw_in)
        with p.open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                row = json.loads(line)
                raw_ref = str(row.get(path_field) or "").strip()
                raw_tgt = str(row.get(target_field) or "").strip()
                if not raw_ref or not raw_tgt:
                    continue
                rk = canonical_path_key(raw_ref)
                if rk not in multi_refs:
                    continue
                tk = canonical_path_key(raw_tgt)
                pair = (tk, rk)
                if pair in seen_pairs:
                    continue
                seen_pairs.add(pair)
                ref_to_targets.setdefault(rk, []).append(tk)

    all_groups = list(ref_to_targets.items())
    if limit > 0:
        all_groups = all_groups[:limit]
    if num_shards > 1:
        shard_groups = [g for idx, g in enumerate(all_groups) if idx % num_shards == shard_index]
    else:
        shard_groups = all_groups

    out_path.parent.mkdir(parents=True, exist_ok=True)
    done_pairs: set[tuple[str, str]] = set()
    counts = {"total_pairs": 0, "cached": 0, "rescued": 0, "rejected": 0, "bad_audio": 0}
    if resume and out_path.is_file():
        with out_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                tk = rec.get("target_path")
                rk = rec.get("ref_path")
                if tk and rk:
                    done_pairs.add((canonical_path_key(tk), canonical_path_key(rk)))
                    if rec.get("tg_ok"):
                        counts["rescued"] += 1
                    elif rec.get("tg_status") in ("ref_bad", "target_bad"):
                        counts["bad_audio"] += 1
                    else:
                        counts["rejected"] += 1

    # Filter out already-resolved pairs; drop groups with zero remaining targets.
    todo_groups: list[tuple[str, list[str]]] = []
    todo_pair_count = 0
    for rk, tks in shard_groups:
        counts["total_pairs"] += len(tks)
        rem = [tk for tk in tks if (tk, rk) not in done_pairs]
        counts["cached"] += len(tks) - len(rem)
        if rem:
            todo_groups.append((rk, rem))
            todo_pair_count += len(rem)

    dev = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
    print(
        f"[speaker_purity:tg] shard {shard_index}/{num_shards}: "
        f"{len(shard_groups)} multi refs / {counts['total_pairs']} pairs "
        f"({counts['cached']} cached, {todo_pair_count} to resolve across {len(todo_groups)} refs) on {dev}",
        flush=True,
    )
    if not todo_groups:
        return counts

    sv = _load_official_sv(device=dev, checkpoint=checkpoint)
    started = time.monotonic()
    mode = "a" if (resume and out_path.is_file()) else "w"
    workers = max(1, int(io_workers))
    bw = max(16, int(batch_windows))

    # Pack groups into chunks bounded by both ref count and target count to keep GPU batches steady.
    chunks: list[list[tuple[str, list[str]]]] = []
    cur_chunk: list[tuple[str, list[str]]] = []
    cur_targets = 0
    for grp in todo_groups:
        if cur_chunk and (len(cur_chunk) >= 16 or cur_targets + len(grp[1]) > 64):
            chunks.append(cur_chunk)
            cur_chunk = []
            cur_targets = 0
        cur_chunk.append(grp)
        cur_targets += len(grp[1])
    if cur_chunk:
        chunks.append(cur_chunk)

    def _prep_group(grp: tuple[str, list[str]]):
        rk, tks = grp
        early_r, _, rdur, r_segs, r_times = _prepare_clip_windows(rk, win_sec=win_sec, hop_sec=hop_sec)
        if early_r is not None or not r_segs:
            return rk, rdur, None, None, [(tk, "ref_bad", [], None) for tk in tks]
        t_items = []
        for tk in tks:
            st, segs, sw = _prepare_target_windows(
                tk, win_sec=win_sec, hop_sec=hop_sec, max_windows=target_max_windows
            )
            t_items.append((tk, st, segs, sw))
        return rk, rdur, r_segs, r_times, t_items

    processed_pairs = 0
    processed_refs = 0
    next_log = 500
    with out_path.open(mode, encoding="utf-8") as fout, ThreadPoolExecutor(max_workers=workers) as pool:
        pending_futs = None
        for ci, chunk in enumerate(chunks):
            if pending_futs is None:
                prepped = list(pool.map(_prep_group, chunk))
            else:
                prepped = [f.result() for f in pending_futs]
                pending_futs = None
            if ci + 1 < len(chunks):
                pending_futs = [pool.submit(_prep_group, g) for g in chunks[ci + 1]]

            # Collect all 2 s windows (ref + target) across the entire chunk for one unified GPU batch.
            all_segs: list[torch.Tensor] = []
            ref_slices: list[tuple[int, int] | None] = []
            tgt_slices: list[list[tuple[str, str, int, int, torch.Tensor | None]]] = []

            for rk, rdur, r_segs, r_times, t_items in prepped:
                if r_segs is None:
                    ref_slices.append(None)
                    tgt_slices.append([(tk, "ref_bad", 0, 0, None) for tk, *_ in t_items])
                    continue
                r_off = len(all_segs)
                all_segs.extend(r_segs)
                ref_slices.append((r_off, len(r_segs)))
                row_tgts = []
                for tk, st, t_segs, sw in t_items:
                    if st == "wins" and t_segs:
                        t_off = len(all_segs)
                        all_segs.extend(t_segs)
                        row_tgts.append((tk, "wins", t_off, len(t_segs), None))
                    elif st == "short" and sw is not None:
                        row_tgts.append((tk, "short", 0, 0, sw))
                    else:
                        row_tgts.append((tk, "bad", 0, 0, None))
                tgt_slices.append(row_tgts)

            E_all = (
                _embed_windows(sv, all_segs, max_batch_windows=bw, use_bf16=use_bf16)
                if all_segs
                else None
            )

            for (rk, rdur, _r_segs, r_times, _t_items), r_sl, row_tgts in zip(prepped, ref_slices, tgt_slices):
                processed_refs += 1
                if r_sl is None or E_all is None or r_times is None:
                    for tk, *_ in row_tgts:
                        rec = {
                            "target_path": tk,
                            "ref_path": rk,
                            "tg_ok": False,
                            "tg_status": "ref_bad",
                            "tg_span": [0.0, 0.0],
                            "tg_duration": 0.0,
                        }
                        fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        counts["bad_audio"] += 1
                        processed_pairs += 1
                    continue

                r_off, r_len = r_sl
                E_ref = E_all[r_off : r_off + r_len]
                S = (E_ref @ E_ref.T).numpy()

                for tk, st, t_off, t_len, sw in row_tgts:
                    if st == "wins":
                        et = F.normalize(E_all[t_off : t_off + t_len].mean(dim=0), dim=-1)
                    elif st == "short" and sw is not None:
                        et = _embed_single_wave(sv, sw, use_bf16=use_bf16)
                    else:
                        rec = {
                            "target_path": tk,
                            "ref_path": rk,
                            "tg_ok": False,
                            "tg_status": "target_bad",
                            "tg_span": [0.0, 0.0],
                            "tg_duration": 0.0,
                        }
                        fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        counts["bad_audio"] += 1
                        processed_pairs += 1
                        continue

                    sim_t = (E_ref @ et).numpy()
                    max_sim = round(float(sim_t.max()), 4) if len(sim_t) else 0.0
                    found = _target_guided_span(
                        r_times,
                        S,
                        sim_t,
                        win_sec=win_sec,
                        hop_sec=hop_sec,
                        win_thresh=tg_win_thresh,
                        mean_thresh=tg_mean_thresh,
                        intra_thresh=intra_thresh,
                        min_dur=min_pure_dur,
                        max_gap_sec=max_gap_sec,
                    )
                    if found is not None:
                        span, span_dur, mean_sim, min_sim = found
                        rec = {
                            "target_path": tk,
                            "ref_path": rk,
                            "tg_ok": True,
                            "tg_status": "tg_rescued",
                            "tg_span": span,
                            "tg_duration": span_dur,
                            "tg_mean_sim": mean_sim,
                            "tg_min_sim": min_sim,
                            "tg_max_sim": max_sim,
                            "tg_n_windows": len(r_times),
                        }
                        counts["rescued"] += 1
                    else:
                        rec = {
                            "target_path": tk,
                            "ref_path": rk,
                            "tg_ok": False,
                            "tg_status": "tg_rejected",
                            "tg_span": [0.0, 0.0],
                            "tg_duration": 0.0,
                            "tg_max_sim": max_sim,
                            "tg_n_windows": len(r_times),
                        }
                        counts["rejected"] += 1
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    processed_pairs += 1

            fout.flush()
            if processed_pairs >= next_log or processed_pairs == todo_pair_count:
                elapsed = max(time.monotonic() - started, 1e-3)
                p_rate = processed_pairs / elapsed
                r_rate = processed_refs / elapsed
                done_tot = counts["rescued"] + counts["rejected"] + counts["bad_audio"]
                print(
                    f"[speaker_purity:tg] {processed_pairs}/{todo_pair_count} pairs "
                    f"({p_rate:.1f} pairs/s, {r_rate:.1f} refs/s) | "
                    f"rescued={counts['rescued']}/{done_tot} ({100*counts['rescued']/max(done_tot,1):.1f}%) "
                    f"rejected={counts['rejected']}",
                    flush=True,
                )
                while next_log <= processed_pairs:
                    next_log += 500

    done_tot = counts["rescued"] + counts["rejected"] + counts["bad_audio"]
    print(
        f"[speaker_purity:tg] DONE -> {out_path} | pairs={done_tot} "
        f"rescued={counts['rescued']} ({100*counts['rescued']/max(done_tot,1):.1f}%) "
        f"rejected={counts['rejected']} bad={counts['bad_audio']}",
        flush=True,
    )
    return counts


def tag_manifest(
    manifest_path: Path,
    sidecar_paths: list[Path],
    out_path: Path,
    path_field: str,
    target_field: str = "path",
    min_pure_dur: float = 3.0,
    tg_sidecar_paths: list[Path] = (),
    drop_multi_ref: bool = False,
) -> dict[str, int]:
    """Attach speaker purity metadata and ``ref_start``/``ref_end`` span locks onto a manifest.

    Behavior:
      - ``clean_single`` / ``single`` / ``short_ok``: keep full clip (``ref_start=0.0, ref_end=0.0``)
        so 1 s hop quantization never trims clean clips unnecessarily.
      - ``non_stationary`` (``is_multi_speaker=True``):
          1. If ``tg_sidecar_paths`` are provided (Target-Guided Stage 2): lock ``ref_start``/``ref_end``
             to the target-verified ``tg_span`` when ``tg_ok`` and ``tg_duration >= min_pure_dur``;
             otherwise clear ``ref_path`` (degrading cleanly to text-only emotion data).
          2. Else if ``drop_multi_ref=True``: clear ``ref_path`` for all multi-speaker clips.
          3. Else (legacy Stage-1 blind fallback): lock to longest ``pure_span`` if ``>= min_pure_dur``.
      - ``silent`` / ``error``: always clear ``ref_path`` / ``ref_duration``.
    """
    lookup: dict[str, dict[str, Any]] = {}
    for sp in sidecar_paths:
        with sp.open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                p = rec.get("path")
                if p:
                    lookup[canonical_path_key(p)] = rec

    tg_lookup: dict[tuple[str, str], dict[str, Any]] = {}
    use_tg = bool(tg_sidecar_paths)
    for sp in tg_sidecar_paths:
        with sp.open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                tk = rec.get("target_path")
                rk = rec.get("ref_path")
                if tk and rk:
                    tg_lookup[(canonical_path_key(tk), canonical_path_key(rk))] = rec

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(out_path.suffix + ".partial")
    counts = {
        "total": 0,
        "matched": 0,
        "single_kept_full": 0,
        "multi_tg_rescued": 0,
        "cleared_tg_rejected": 0,
        "multi_cropped_pure": 0,
        "cleared_impure_or_bad": 0,
        "other": 0,
    }
    with manifest_path.open("r", encoding="utf-8") as fin, tmp.open("w", encoding="utf-8") as fout:
        for line in fin:
            if not line.strip():
                continue
            row = json.loads(line)
            counts["total"] += 1
            raw_p = str(row.get(path_field) or "").strip()
            rk = canonical_path_key(raw_p) if raw_p else ""
            rec = lookup.get(rk) if rk else None
            if rec is not None:
                counts["matched"] += 1
                flag = str(rec.get("sp_flag", "unknown"))
                is_multi = bool(rec.get("is_multi_speaker", False))
                pure_span = rec.get("pure_span") or [0.0, 0.0]
                pure_start = float(pure_span[0]) if len(pure_span) == 2 else 0.0
                pure_end = float(pure_span[1]) if len(pure_span) == 2 else 0.0
                pure_dur = round(max(0.0, pure_end - pure_start), 2)

                row["is_multi_speaker"] = is_multi
                row["sp_flag"] = flag
                row["ref_pure_duration"] = pure_dur
                row["speaker_purity"] = {
                    "sp_min_sim": rec.get("sp_min_sim"),
                    "sp_p10_sim": rec.get("sp_p10_sim"),
                    "sp_max_drop": rec.get("sp_max_drop"),
                    "pure_span": [round(pure_start, 2), round(pure_end, 2)],
                    "pure_duration": pure_dur,
                }

                if flag in ("silent", "error"):
                    row[path_field] = ""
                    if "ref_duration" in row:
                        row["ref_duration"] = 0.0
                    row["ref_start"] = 0.0
                    row["ref_end"] = 0.0
                    counts["cleared_impure_or_bad"] += 1
                elif is_multi:
                    if use_tg:
                        raw_t = str(row.get(target_field) or "").strip()
                        tk = canonical_path_key(raw_t) if raw_t else ""
                        tg_rec = tg_lookup.get((tk, rk)) if tk else None
                        tg_span = (tg_rec or {}).get("tg_span") or [0.0, 0.0]
                        tg_dur = round(float((tg_rec or {}).get("tg_duration", 0.0)), 2)
                        if (
                            tg_rec is not None
                            and tg_rec.get("tg_ok")
                            and len(tg_span) == 2
                            and tg_dur >= min_pure_dur - 1e-3
                        ):
                            row["ref_start"] = round(float(tg_span[0]), 2)
                            row["ref_end"] = round(float(tg_span[1]), 2)
                            row["ref_pure_duration"] = tg_dur
                            row["sp_flag"] = "multi_tg_rescued"
                            row["speaker_purity"]["target_guided"] = {
                                "tg_span": [row["ref_start"], row["ref_end"]],
                                "tg_duration": tg_dur,
                                "tg_mean_sim": tg_rec.get("tg_mean_sim"),
                                "tg_min_sim": tg_rec.get("tg_min_sim"),
                                "tg_max_sim": tg_rec.get("tg_max_sim"),
                            }
                            counts["multi_tg_rescued"] += 1
                        else:
                            row[path_field] = ""
                            if "ref_duration" in row:
                                row["ref_duration"] = 0.0
                            row["ref_start"] = 0.0
                            row["ref_end"] = 0.0
                            row["sp_flag"] = "multi_tg_rejected"
                            if tg_rec is not None:
                                row["speaker_purity"]["target_guided"] = {
                                    "tg_status": tg_rec.get("tg_status"),
                                    "tg_max_sim": tg_rec.get("tg_max_sim"),
                                }
                            counts["cleared_tg_rejected"] += 1
                    elif drop_multi_ref or pure_dur < min_pure_dur:
                        row[path_field] = ""
                        if "ref_duration" in row:
                            row["ref_duration"] = 0.0
                        row["ref_start"] = 0.0
                        row["ref_end"] = 0.0
                        counts["cleared_impure_or_bad"] += 1
                    else:
                        row["ref_start"] = round(pure_start, 2)
                        row["ref_end"] = round(pure_end, 2)
                        counts["multi_cropped_pure"] += 1
                elif flag in ("clean_single", "single", "short_ok"):
                    row["ref_start"] = 0.0
                    row["ref_end"] = 0.0
                    counts["single_kept_full"] += 1
                else:
                    row["ref_start"] = 0.0
                    row["ref_end"] = 0.0
                    counts["other"] += 1
            else:
                row.setdefault("ref_start", 0.0)
                row.setdefault("ref_end", 0.0)
            fout.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp.replace(out_path)
    return counts


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Sliding-window multi-speaker detector & manifest tagger")
    parser.add_argument("--input", action="append", default=[], help="JSONL manifest, preview JSON, or audio directory")
    parser.add_argument("--audio", action="append", default=[], help="Explicit audio file(s) to check")
    parser.add_argument("--path-field", default="ref_path", help="Field containing audio path in JSON/JSONL (default: ref_path)")
    parser.add_argument("--target-field", default="path", help="Field containing target audio path for target-guided mode (default: path)")
    parser.add_argument("--out", required=True, help="Output JSONL path")
    parser.add_argument("--html", default=None, help="Optional standalone offline HTML review output path")
    parser.add_argument("--title", default="Speaker Purity & Multi-Speaker Check", help="HTML report title")
    parser.add_argument("--limit", type=int, default=0, help="Max unique audio clips / ref groups to scan (0 = all)")
    parser.add_argument("--min-dur", type=float, default=0.0, help="Only scan manifest items with duration >= min-dur")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"], help="Inference device")
    parser.add_argument("--checkpoint", default=None, help="Path to wavlm_large_finetune.pth (auto-detected by default)")
    parser.add_argument("--win-sec", type=float, default=2.0, help="Sliding window length in seconds (default: 2.0)")
    parser.add_argument("--hop-sec", type=float, default=1.0, help="Sliding window hop in seconds (default: 1.0)")
    parser.add_argument("--min-sim-thresh", type=float, default=0.25, help="Soft min non-overlap cosine threshold (default: 0.25)")
    parser.add_argument("--max-drop-thresh", type=float, default=0.45, help="Adjacent transition drop threshold paired with --min-sim-thresh (default: 0.45)")
    parser.add_argument("--hard-min-thresh", type=float, default=0.15, help="Hard min cosine threshold (default: 0.15)")
    parser.add_argument("--num-shards", type=int, default=1, help="Total shards for parallel scanning")
    parser.add_argument("--shard-index", type=int, default=0, help="0-based shard index")
    parser.add_argument("--io-workers", type=int, default=8, help="Parallel CPU threads for audio decoding/resampling (default: 8)")
    parser.add_argument("--batch-windows", type=int, default=128, help="Cross-clip GPU batch size in 2s windows (default: 128)")
    parser.add_argument("--no-bf16", action="store_true", help="Disable BF16 autocast on CUDA")
    parser.add_argument("--resume", action="store_true", help="Skip items already present in --out")
    # Stage-2 target-guided mode:
    parser.add_argument("--target-guided", action="store_true", help="Run Stage-2 target-guided span localization for multi-speaker refs in --sidecar")
    parser.add_argument("--tg-win-thresh", type=float, default=0.45, help="Per-window min cosine to target speaker (default: 0.45)")
    parser.add_argument("--tg-mean-thresh", type=float, default=0.50, help="Span mean cosine to target speaker (default: 0.50)")
    parser.add_argument("--tg-max-gap", type=float, default=2.0, help="Max silent gap (s) allowed inside a target-guided span (default: 2.0)")
    parser.add_argument("--tg-target-wins", type=int, default=3, help="Max 2 s active windows averaged for target embedding (default: 3)")
    # Tag-manifest mode:
    parser.add_argument("--tag-manifest", default=None, help="Tag an input JSONL manifest using --sidecar JSONL(s)")
    parser.add_argument("--sidecar", action="append", default=[], help="Stage-1 purity sidecar JSONL(s)")
    parser.add_argument("--tg-sidecar", action="append", default=[], help="Stage-2 target-guided sidecar JSONL(s) for --tag-manifest")
    parser.add_argument("--drop-multi-ref", action="store_true", help="Clear ref_path for all multi-speaker rows (if no --tg-sidecar)")
    parser.add_argument("--min-pure-dur", type=float, default=3.0, help="Min pure/target-guided span duration (s) to keep multi-speaker ref (default: 3.0)")
    args = parser.parse_args(argv)

    if args.tag_manifest:
        if not args.sidecar:
            raise SystemExit("--tag-manifest requires at least one --sidecar JSONL")
        counts = tag_manifest(
            resolve_path(args.tag_manifest),
            [resolve_path(s) for s in args.sidecar],
            Path(args.out),
            path_field=args.path_field,
            target_field=args.target_field,
            min_pure_dur=args.min_pure_dur,
            tg_sidecar_paths=[resolve_path(s) for s in args.tg_sidecar],
            drop_multi_ref=bool(args.drop_multi_ref),
        )
        print(f"[speaker_purity] tagged {args.tag_manifest} -> {args.out}: {counts}", flush=True)
        return 0

    if args.target_guided:
        if not args.input or not args.sidecar:
            raise SystemExit("--target-guided requires --input <manifest.jsonl> and --sidecar <stage1.jsonl>")
        run_target_guided(
            args.input,
            [resolve_path(s) for s in args.sidecar],
            Path(args.out),
            path_field=args.path_field,
            target_field=args.target_field,
            device=args.device,
            checkpoint=args.checkpoint,
            win_sec=args.win_sec,
            hop_sec=args.hop_sec,
            intra_thresh=args.min_sim_thresh,
            tg_win_thresh=args.tg_win_thresh,
            tg_mean_thresh=args.tg_mean_thresh,
            min_pure_dur=args.min_pure_dur,
            max_gap_sec=args.tg_max_gap,
            target_max_windows=args.tg_target_wins,
            num_shards=args.num_shards,
            shard_index=args.shard_index,
            io_workers=args.io_workers,
            batch_windows=args.batch_windows,
            use_bf16=not bool(args.no_bf16),
            resume=bool(args.resume),
            limit=args.limit,
        )
        return 0

    if not args.input and not args.audio:
        raise SystemExit("Pass --input <jsonl|json|dir> or --audio <file>")

    items = collect_items(args.input, path_field=args.path_field, extra_audio=args.audio, limit=args.limit, min_dur=args.min_dur)
    if args.num_shards > 1:
        items = [it for idx, it in enumerate(items) if idx % args.num_shards == args.shard_index]

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    done_map: dict[str, dict[str, Any]] = {}
    if args.resume and out_path.is_file():
        with out_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if rec.get("path"):
                    done_map[canonical_path_key(rec["path"])] = rec

    todo = [it for it in items if it["path"] not in done_map]
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    print(
        f"[speaker_purity] shard {args.shard_index}/{args.num_shards}: "
        f"{len(items)} unique clips ({len(done_map)} cached, {len(todo)} to scan) on {device}",
        flush=True,
    )

    records: list[dict[str, Any]] = list(done_map.values())
    n_multi_running = sum(1 for r in records if r.get("is_multi_speaker"))
    if todo:
        sv = _load_official_sv(device=device, checkpoint=args.checkpoint)
        started = time.monotonic()
        mode = "a" if (args.resume and out_path.is_file()) else "w"
        io_workers = max(1, int(args.io_workers))
        batch_windows = max(16, int(args.batch_windows))
        use_bf16 = not bool(args.no_bf16)
        # Process in chunks of ~32 clips: parallel I/O decode + cross-clip GPU window batching.
        chunk_clips = max(16, min(64, io_workers * 4))

        def _prep(it: dict[str, Any]):
            return it, _prepare_clip_windows(
                it["path"], win_sec=args.win_sec, hop_sec=args.hop_sec
            )

        def _attach_meta(res: dict[str, Any], it: dict[str, Any]) -> dict[str, Any]:
            for k in ("label", "group", "text", "text_is_target", "ref_flag", "best_ref_sim", "source_file"):
                if k in it and it[k] is not None:
                    res[k] = it[k]
            return res

        processed = 0
        next_log = 200
        with out_path.open(mode, encoding="utf-8") as fout, ThreadPoolExecutor(max_workers=io_workers) as pool:
            # Prefetch next chunk's I/O asynchronously while GPU processes current chunk.
            pending_fut = None
            for start in range(0, len(todo), chunk_clips):
                cur_items = todo[start : start + chunk_clips]
                if pending_fut is None:
                    prepped = list(pool.map(_prep, cur_items))
                else:
                    prepped = [f.result() for f in pending_fut]
                    pending_fut = None
                nxt_start = start + chunk_clips
                if nxt_start < len(todo):
                    nxt_items = todo[nxt_start : nxt_start + chunk_clips]
                    pending_fut = [pool.submit(_prep, it) for it in nxt_items]

                # Gather all active windows across this chunk for one big GPU batch.
                all_segs: list[torch.Tensor] = []
                spans: list[tuple[int, int, dict[str, Any], str, float, list[float]]] = []
                chunk_results: list[dict[str, Any] | None] = [None] * len(prepped)
                for ci, (it, (early, canon, dur, segs, times)) in enumerate(prepped):
                    if early is not None:
                        chunk_results[ci] = _attach_meta(early, it)
                    else:
                        off = len(all_segs)
                        all_segs.extend(segs)
                        spans.append((ci, off, it, canon, dur, times))

                if all_segs:
                    E_all = _embed_windows(
                        sv, all_segs, max_batch_windows=batch_windows, use_bf16=use_bf16
                    )
                    for ci, off, it, canon, dur, times in spans:
                        E_clip = E_all[off : off + len(times)]
                        res = _score_clip_embeddings(
                            canon,
                            dur,
                            times,
                            E_clip,
                            win_sec=args.win_sec,
                            min_sim_thresh=args.min_sim_thresh,
                            max_drop_thresh=args.max_drop_thresh,
                            hard_min_thresh=args.hard_min_thresh,
                        )
                        chunk_results[ci] = _attach_meta(res, it)

                for res in chunk_results:
                    assert res is not None
                    fout.write(json.dumps(res, ensure_ascii=False) + "\n")
                    if res.get("is_multi_speaker"):
                        n_multi_running += 1
                    if args.html:
                        records.append(res)
                    processed += 1

                fout.flush()
                if processed >= next_log or processed == len(todo):
                    rate = processed / max(time.monotonic() - started, 1e-3)
                    tot_seen = len(done_map) + processed
                    print(
                        f"[speaker_purity] {processed}/{len(todo)} ({rate:.1f} clips/s) | multi_speaker={n_multi_running}/{tot_seen}",
                        flush=True,
                    )
                    while next_log <= processed:
                        next_log += 200

    n_tot_final = len(done_map) + (len(todo) if todo else 0)
    print(
        f"[speaker_purity] DONE -> {out_path} | total={n_tot_final} "
        f"non_stationary={n_multi_running} ({100*n_multi_running/max(n_tot_final,1):.1f}%)",
        flush=True,
    )

    if args.html:
        render_html_review(records, Path(args.html), title=args.title)
        print(f"[speaker_purity] HTML review -> {args.html}", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
