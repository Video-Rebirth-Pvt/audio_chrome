"""Long-form (hour-scale) TTS orchestration on top of Chrome-10B T2APipeline (Plan A, zero-invasive).

Splits arbitrarily long text into natural 6–14s semantic chunks, locks a single golden Anchor Ref
waveform to eliminate long-horizon timbre drift, estimates chunk durations (with optional ref_rate
calibration), trims excessive edge silence, aligns per-chunk loudness, and streams the stitched
audio to WAV/FLAC in O(1) memory. Supports single-GPU, multi-GPU sharded inference, and ``--resume``.

Run directly:
    source scripts/env.sh && "${PYTHON}" -m chrome.pipeline.long_tts --help
Or via wrapper:
    bash scripts/infer/infer_long_tts.sh --gpu 0 --ckpt outputs/train/t2a_10b_s20_v7_ref_multilang \
        --text-file story.txt --ref-audio ref.wav --out outputs/infer/long_tts/story.wav
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import asdict, dataclass
import json
import math
import os
from pathlib import Path
import re
import time

import numpy as np
import soundfile as sf
import torch

# Character classes for language-aware duration estimation
_CJK_RE = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uac00-\ud7af]")
_WORD_RE = re.compile(r"[A-Za-z0-9\u0600-\u06ff\u0400-\u04ff]+(?:['’-][A-Za-z0-9\u0600-\u06ff\u0400-\u04ff]+)*")
_STRONG_PUNCT_RE = re.compile(r"[。！？!?…]")
_CLAUSE_PUNCT_RE = re.compile(r"[，、；：,;:]")
_LEADING_TAG_RE = re.compile(r"^\s*\[[^\]]+\]")

# Abbreviations that should not trigger sentence splits on a trailing period.
_ABBREV_RE = re.compile(r"\b(?:Mr|Mrs|Ms|Dr|Prof|Sr|Jr|St|vs|etc|e\.g|i\.e|Fig|No|Vol|U\.S|U\.K)\.$", re.IGNORECASE)

# Closers that attach to the preceding sentence after terminal punctuation.
_CLOSERS = set("”’\"'）》】)]}")


@dataclass
class TextChunk:
    index: int
    text: str
    caption: str
    pause_kind: str  # "paragraph" | "sentence" | "clause" | "end"
    est_speech_s: float
    gen_seconds: int


@dataclass
class PauseConfig:
    paragraph_s: float = 0.85
    sentence_s: float = 0.40
    clause_s: float = 0.18

    def seconds_for(self, kind: str) -> float:
        if kind == "paragraph":
            return max(0.0, float(self.paragraph_s))
        if kind == "sentence":
            return max(0.0, float(self.sentence_s))
        if kind == "clause":
            return max(0.0, float(self.clause_s))
        return 0.0


def _strip_tags_for_counting(text: str) -> str:
    """Remove bracketed control tags like ``[Chinese][Mandarin]`` or ``[Happy]`` before duration estimation."""
    return re.sub(r"\[[^\]]*\]", " ", text or "")


def estimate_base_speech_seconds(
    text: str,
    *,
    cjk_chars_per_sec: float = 4.2,
    word_per_sec: float = 2.7,
) -> float:
    """Estimate natural spoken duration (seconds) for Chinese, English, multilingual, or mixed text."""
    clean = _strip_tags_for_counting(text)
    cjk_count = len(_CJK_RE.findall(clean))
    non_cjk = _CJK_RE.sub(" ", clean)
    word_count = len(_WORD_RE.findall(non_cjk))

    # Internal punctuation pauses (exclude terminal punctuation at the very end)
    body = clean.strip()
    inner = body[:-1] if body else ""
    clause_pauses = len(_CLAUSE_PUNCT_RE.findall(inner))
    strong_pauses = len(_STRONG_PUNCT_RE.findall(inner))

    speech_s = (cjk_count / max(0.5, cjk_chars_per_sec)) + (word_count / max(0.5, word_per_sec))
    pause_s = 0.14 * clause_pauses + 0.28 * strong_pauses
    return max(0.5, speech_s + pause_s)


def estimate_ref_rate_scale(
    ref_audio: str | Path,
    ref_text: str,
    *,
    lo: float = 0.65,
    hi: float = 1.55,
) -> float:
    """Calibrate speaking-rate multiplier from a reference clip and its transcript.

    Returns ``actual_ref_duration / baseline_estimate(ref_text)`` clamped to ``[lo, hi]``.
    A value > 1.0 means the reference speaker speaks slower than average (needs longer canvas).
    """
    if not ref_text or not ref_text.strip():
        return 1.0
    from chrome.paths import resolve_path_str

    info = sf.info(resolve_path_str(str(ref_audio)))
    ref_dur = max(0.5, float(info.duration))
    base_est = estimate_base_speech_seconds(ref_text)
    if base_est <= 0.1:
        return 1.0
    return float(min(hi, max(lo, ref_dur / base_est)))


def _split_sentences(paragraph: str) -> list[str]:
    """Split a paragraph into sentences while preserving trailing quotes/brackets and decimal numbers."""
    text = re.sub(r"\s+", " ", paragraph.strip())
    if not text:
        return []
    out: list[str] = []
    start = 0
    n = len(text)
    i = 0
    while i < n:
        ch = text[i]
        is_cjk_end = ch in "。！？…"
        is_ascii_end = ch in ".!?" and (
            i + 1 == n or text[i + 1].isspace() or text[i + 1] in _CLOSERS
        )
        # Do not split decimal numbers like 3.14 or common abbreviations like Mr.
        if ch == "." and is_ascii_end:
            if i > 0 and text[i - 1].isdigit() and i + 1 < n and text[i + 1].isdigit():
                is_ascii_end = False
            elif _ABBREV_RE.search(text[start : i + 1]):
                is_ascii_end = False

        if is_cjk_end or is_ascii_end:
            j = i + 1
            while j < n and text[j] in "。！？!?….":
                j += 1
            while j < n and text[j] in _CLOSERS:
                j += 1
            seg = text[start:j].strip()
            if seg:
                out.append(seg)
            while j < n and text[j].isspace():
                j += 1
            start = j
            i = j
            continue
        i += 1
    if start < n:
        tail = text[start:].strip()
        if tail:
            out.append(tail)
    return out


def _split_by_clauses(sentence: str) -> list[str]:
    """Split an overly long sentence on secondary punctuation (commas, semicolons, colons, em-dashes)."""
    parts = re.split(r"([，、；：,;:]+|——|--)", sentence)
    merged: list[str] = []
    buf = ""
    for p in parts:
        if not p:
            continue
        if re.fullmatch(r"[，、；：,;:]+|——|--", p):
            buf += p
            if buf.strip():
                merged.append(buf.strip())
            buf = ""
        else:
            if buf:
                merged.append(buf.strip())
            buf = p
    if buf.strip():
        merged.append(buf.strip())
    return merged if merged else [sentence]


def _hard_split(text: str, max_speech_s: float, rate_scale: float) -> list[str]:
    """Last-resort split for punctuation-free ultra-long text on word or CJK boundaries."""
    est = estimate_base_speech_seconds(text) * rate_scale
    if est <= max_speech_s or len(text) <= 8:
        return [text]

    # Prefer whitespace token splitting if the text has spaces (English / European / Arabic).
    if " " in text and len(text.split()) >= 4:
        words = text.split()
        out: list[str] = []
        cur: list[str] = []
        for w in words:
            cand = " ".join(cur + [w])
            if cur and estimate_base_speech_seconds(cand) * rate_scale > max_speech_s:
                out.append(" ".join(cur))
                cur = [w]
            else:
                cur.append(w)
        if cur:
            out.append(" ".join(cur))
        return out

    # Otherwise split by character count proportional to duration ratio.
    n_pieces = max(2, math.ceil(est / max(1.0, max_speech_s * 0.85)))
    step = max(1, math.ceil(len(text) / n_pieces))
    return [text[k : k + step].strip() for k in range(0, len(text), step) if text[k : k + step].strip()]


def format_chunk_caption(text: str, caption_prefix: str = "") -> str:
    """Attach an optional ``caption_prefix`` (e.g. ``[Chinese][Mandarin]``) without duplicating existing tags."""
    prefix = (caption_prefix or "").strip()
    body = text.strip()
    if not prefix:
        return body
    if _LEADING_TAG_RE.match(body):
        return body
    return f"{prefix} {body}"


def split_long_text(
    text: str,
    *,
    caption_prefix: str = "",
    target_chunk_s: float = 10.0,
    min_chunk_s: int = 4,
    max_chunk_s: int = 16,
    tail_margin_s: float = 1.0,
    rate_scale: float = 1.0,
    speed: float = 1.0,
) -> list[TextChunk]:
    """Split arbitrarily long text into sweet-spot chunks with pause metadata and integer canvas durations.

    Paragraph boundaries are always preserved so the stitched audio retains natural narrative pacing.
    """
    if max_chunk_s > 20:
        raise ValueError(f"max_chunk_s={max_chunk_s} exceeds model 20s training window; keep <= 20")
    if min_chunk_s < 1 or min_chunk_s > max_chunk_s:
        raise ValueError(f"invalid chunk bounds: min_chunk_s={min_chunk_s}, max_chunk_s={max_chunk_s}")

    eff_scale = float(rate_scale) / max(0.25, float(speed))
    max_speech_s = max(2.0, float(max_chunk_s) - float(tail_margin_s))
    target_s = min(max_speech_s, max(float(min_chunk_s), float(target_chunk_s)))

    # Normalize line breaks; blank lines or single newlines delimit paragraphs.
    norm = text.replace("\r\n", "\n").replace("\r", "\n")
    paragraphs = [p.strip() for p in re.split(r"\n+", norm) if p.strip()]
    if not paragraphs:
        return []

    raw_chunks: list[tuple[str, str, float]] = []  # (text, pause_kind, est_speech_s)

    for p_idx, para in enumerate(paragraphs):
        sentences = _split_sentences(para)
        # First expand any single sentence that exceeds max_speech_s into clause pieces.
        atoms: list[tuple[str, str]] = []  # (piece, natural_pause_after)
        for s_idx, sent in enumerate(sentences):
            sent_est = estimate_base_speech_seconds(sent) * eff_scale
            sent_pause = "paragraph" if s_idx == len(sentences) - 1 else "sentence"
            if sent_est <= max_speech_s:
                atoms.append((sent, sent_pause))
            else:
                clauses = _split_by_clauses(sent)
                expanded: list[str] = []
                for c in clauses:
                    if estimate_base_speech_seconds(c) * eff_scale <= max_speech_s:
                        expanded.append(c)
                    else:
                        expanded.extend(_hard_split(c, max_speech_s, eff_scale))
                for c_idx, piece in enumerate(expanded):
                    atoms.append((piece, sent_pause if c_idx == len(expanded) - 1 else "clause"))

        # Greedily merge consecutive atoms within the same paragraph up to target_s.
        cur_text = ""
        cur_pause = "sentence"
        for piece, pause_after in atoms:
            if not cur_text:
                cur_text = piece
                cur_pause = pause_after
                continue
            sep = "" if (_CJK_RE.search(cur_text[-1]) or cur_text[-1] in "。！？，、；：”’》】") else " "
            candidate = cur_text + sep + piece
            cand_est = estimate_base_speech_seconds(candidate) * eff_scale
            if cand_est <= target_s:
                cur_text = candidate
                cur_pause = pause_after
            else:
                raw_chunks.append((cur_text, cur_pause, estimate_base_speech_seconds(cur_text) * eff_scale))
                cur_text = piece
                cur_pause = pause_after
        if cur_text:
            raw_chunks.append((cur_text, cur_pause, estimate_base_speech_seconds(cur_text) * eff_scale))

    chunks: list[TextChunk] = []
    for idx, (chunk_text, pause_kind, est_s) in enumerate(raw_chunks):
        final_pause = "end" if idx == len(raw_chunks) - 1 else pause_kind
        gen_s = int(min(max_chunk_s, max(min_chunk_s, math.ceil(est_s + tail_margin_s))))
        chunks.append(
            TextChunk(
                index=idx,
                text=chunk_text,
                caption=format_chunk_caption(chunk_text, caption_prefix),
                pause_kind=final_pause,
                est_speech_s=round(est_s, 3),
                gen_seconds=gen_s,
            )
        )
    return chunks


def trim_chunk_silence(
    wave: torch.Tensor,
    sample_rate: int,
    *,
    keep_lead_s: float = 0.04,
    keep_tail_s: float = 0.18,
    fade_ms: float = 15.0,
    min_keep_s: float = 0.4,
) -> torch.Tensor:
    """Trim excessive leading and trailing digital silence while applying click-free edge fades."""
    mono = wave.mean(dim=0) if wave.ndim == 2 else wave
    hop = max(1, int(0.02 * sample_rate))
    n_frames = mono.numel() // hop
    if n_frames < 5:
        return wave

    rms = mono[: n_frames * hop].view(n_frames, hop).pow(2).mean(dim=-1).sqrt()
    peak_rms = float(rms.max().item())
    if peak_rms < 1e-4:
        return wave

    thr = max(0.008, 0.05 * peak_rms)
    active = torch.nonzero(rms >= thr, as_tuple=False)
    if active.numel() == 0:
        return wave

    first_sample = int(active[0].item()) * hop
    last_sample = (int(active[-1].item()) + 1) * hop
    start = max(0, first_sample - int(keep_lead_s * sample_rate))
    end = min(wave.shape[-1], last_sample + int(keep_tail_s * sample_rate))

    min_len = min(wave.shape[-1], int(min_keep_s * sample_rate))
    if end - start < min_len:
        end = min(wave.shape[-1], start + min_len)
        if end - start < min_len:
            start = max(0, end - min_len)

    out = wave[..., start:end].clone()
    fade = min(int(fade_ms * sample_rate / 1000.0), out.shape[-1] // 4)
    if fade > 1:
        ramp_in = torch.linspace(0.0, 1.0, fade, dtype=out.dtype, device=out.device)
        ramp_out = torch.linspace(1.0, 0.0, fade, dtype=out.dtype, device=out.device)
        out[..., :fade] *= ramp_in
        out[..., -fade:] *= ramp_out
    return out


def normalize_chunk_loudness(
    wave: torch.Tensor,
    sample_rate: int,
    *,
    target_dbfs: float = -18.0,
    max_gain_db: float = 12.0,
    peak_limit: float = 0.95,
) -> torch.Tensor:
    """Align active-speech RMS loudness across chunks and soft-guard peak amplitude."""
    if wave.numel() == 0:
        return wave
    mono = wave.mean(dim=0) if wave.ndim == 2 else wave
    hop = max(1, int(0.02 * sample_rate))
    n_frames = mono.numel() // hop
    if n_frames >= 5:
        frame_rms = mono[: n_frames * hop].view(n_frames, hop).pow(2).mean(dim=-1).sqrt()
        peak_rms = float(frame_rms.max().item())
        if peak_rms < 1e-5:
            return wave
        active_mask = frame_rms >= max(0.005, 0.1 * peak_rms)
        active_rms = float(frame_rms[active_mask].pow(2).mean().sqrt().item()) if active_mask.any() else peak_rms
    else:
        active_rms = float(mono.pow(2).mean().sqrt().item())

    if active_rms < 1e-5:
        return wave

    cur_db = 20.0 * math.log10(active_rms)
    gain_db = max(-max_gain_db, min(max_gain_db, float(target_dbfs) - cur_db))
    gain = 10.0 ** (gain_db / 20.0)
    out = wave * gain
    peak = float(out.abs().max().item())
    if peak > peak_limit and peak > 0.0:
        out = out * (peak_limit / peak)
    return out


def _atomic_write_wav(path: Path, wave: torch.Tensor, sample_rate: int) -> None:
    """Write ``[C, N]`` float tensor atomically to disk to guarantee resume safety."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    arr = wave.detach().float().cpu().clamp(-1.0, 1.0).numpy()
    data = arr.T if arr.ndim == 2 else arr
    sf.write(str(tmp), data, sample_rate, format="WAV", subtype="PCM_16")
    tmp.replace(path)


def _chunk_wav_path(work_dir: Path, idx: int) -> Path:
    return work_dir / f"chunk_{idx:05d}.wav"


def stitch_chunks_streaming(
    chunks: Sequence[TextChunk],
    work_dir: Path,
    out_path: Path,
    *,
    sample_rate: int,
    channels: int,
    pauses: PauseConfig,
    subtype: str | None = None,
) -> list[dict]:
    """Stream-stitch chunk WAV files into ``out_path`` (WAV/FLAC) in O(1) RAM and return timeline metadata."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ext = out_path.suffix.lower()
    if subtype is None:
        subtype = "PCM_16" if ext in (".wav", ".flac", "") else None

    tmp_out = out_path.with_name(f".{out_path.name}.{os.getpid()}.tmp{ext or '.wav'}")
    timeline: list[dict] = []
    cursor_samples = 0

    with sf.SoundFile(
        str(tmp_out),
        mode="w",
        samplerate=sample_rate,
        channels=channels,
        subtype=subtype,
    ) as writer:
        for ch in chunks:
            wav_path = _chunk_wav_path(work_dir, ch.index)
            if not wav_path.is_file():
                raise FileNotFoundError(f"missing chunk audio {wav_path}; run inference before merging")
            data, sr = sf.read(str(wav_path), dtype="float32", always_2d=True)
            if sr != sample_rate:
                raise ValueError(f"chunk {ch.index} sample rate {sr} != expected {sample_rate}")
            if data.shape[1] == 1 and channels == 2:
                data = np.repeat(data, 2, axis=1)
            elif data.shape[1] != channels:
                data = data[:, :channels]

            writer.write(data)
            start_s = cursor_samples / sample_rate
            dur_s = data.shape[0] / sample_rate
            cursor_samples += data.shape[0]

            pause_s = pauses.seconds_for(ch.pause_kind)
            pause_samples = int(round(pause_s * sample_rate))
            if pause_samples > 0:
                writer.write(np.zeros((pause_samples, channels), dtype=np.float32))
                cursor_samples += pause_samples

            timeline.append(
                {
                    **asdict(ch),
                    "start_s": round(start_s, 3),
                    "end_s": round(start_s + dur_s, 3),
                    "actual_s": round(dur_s, 3),
                    "pause_after_s": round(pause_samples / sample_rate, 3),
                }
            )

    tmp_out.replace(out_path)
    return timeline


def synthesize_long_tts(
    pipe,
    chunks: Sequence[TextChunk],
    work_dir: Path,
    *,
    ref_audio: str | Path | torch.Tensor | None = None,
    ref_max_seconds: int = 6,
    steps: int = 50,
    cfg_scale: float = 2.0,
    cfg_ref: float | None = 3.5,
    cfg_scale_no_ref: float | None = 3.5,
    cfg_mode: str = "ref_over_text",
    sampler: str = "euler",
    seed: int = 0,
    batch: int = 4,
    shard_id: int = 0,
    num_shards: int = 1,
    resume: bool = False,
    trim_silence: bool = True,
    keep_lead_s: float = 0.04,
    keep_tail_s: float = 0.18,
    fade_ms: float = 15.0,
    target_dbfs: float | None = -18.0,
    log=print,
) -> int:
    """Generate assigned shard chunks using a locked Anchor Ref waveform and save each chunk atomically."""
    from chrome.pipeline.t2a import _prepare_ref_wave

    work_dir.mkdir(parents=True, exist_ok=True)
    # Pre-load and lock the golden Anchor Ref once for the entire run (prevents timbre drift & disk I/O).
    anchor_ref: torch.Tensor | None = None
    if ref_audio is not None:
        anchor_ref = _prepare_ref_wave(ref_audio, pipe.spec, max_seconds=ref_max_seconds)

    assigned = [ch for ch in chunks if (ch.index % num_shards) == shard_id]
    pending = [ch for ch in assigned if not (resume and _chunk_wav_path(work_dir, ch.index).is_file())]
    skipped = len(assigned) - len(pending)
    if skipped:
        log(f"[long_tts][shard {shard_id}/{num_shards}] resume: skipping {skipped}/{len(assigned)} existing chunks")
    if not pending:
        return 0

    t0 = time.perf_counter()
    done = 0
    for start in range(0, len(pending), batch):
        sub = pending[start : start + batch]
        captions = [c.caption for c in sub]
        seconds = [c.gen_seconds for c in sub]
        seeds = [int(seed) + c.index for c in sub]
        refs = [anchor_ref] * len(sub) if anchor_ref is not None else None

        waves = pipe.generate(
            captions,
            seconds,
            steps=steps,
            cfg_scale=cfg_scale,
            seeds=seeds,
            batch=len(sub),
            sampler=sampler,
            ref_audios=refs,
            cfg_ref=cfg_ref if anchor_ref is not None else None,
            ref_max_seconds=ref_max_seconds,
            cfg_mode=cfg_mode,
            cfg_scale_no_ref=cfg_scale_no_ref,
        )

        for ch, wave in zip(sub, waves):
            if trim_silence:
                wave = trim_chunk_silence(
                    wave,
                    pipe.spec.sample_rate,
                    keep_lead_s=keep_lead_s,
                    keep_tail_s=keep_tail_s,
                    fade_ms=fade_ms,
                )
            if target_dbfs is not None:
                wave = normalize_chunk_loudness(wave, pipe.spec.sample_rate, target_dbfs=target_dbfs)
            _atomic_write_wav(_chunk_wav_path(work_dir, ch.index), wave, pipe.spec.sample_rate)
            done += 1

        elapsed = time.perf_counter() - t0
        rate = done / max(elapsed, 1e-3)
        eta = (len(pending) - done) / max(rate, 1e-3)
        log(
            f"[long_tts][shard {shard_id}/{num_shards}] {done}/{len(pending)} chunks "
            f"({elapsed:.1f}s elapsed, ETA {eta:.1f}s)"
        )
    return done


def _load_input_text(args) -> str:
    if args.text_file:
        return Path(args.text_file).read_text(encoding="utf-8")
    if args.text:
        return "\n".join(args.text)
    raise SystemExit("provide either --text-file <path> or --text \"...\"")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Long-form (hour-scale) Chrome-10B TTS (Plan A: semantic chunking + locked Anchor Ref + streaming stitch).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--ckpt", help="Run dir, family dir, or checkpoints/step_* (not needed with --merge-only / --plan-only)")
    p.add_argument("--weights", default="ema", choices=("ema", "model"))
    p.add_argument("--text", action="append", help="Inline text (repeatable; joined as paragraphs)")
    p.add_argument("--text-file", help="Path to UTF-8 text file (novel chapter, script, podcast transcript)")
    p.add_argument("--caption-prefix", default="", help="Optional prefix tag prepended to chunks lacking [Tag], e.g. '[Chinese][Mandarin]'")

    p.add_argument("--ref-audio", help="Golden 4–6s Anchor Ref WAV/FLAC locked across all chunks (prevents timbre drift)")
    p.add_argument("--ref-text", default="", help="Transcript of --ref-audio to calibrate speaking rate (ref_rate)")
    p.add_argument("--ref-max-seconds", type=int, default=6)

    p.add_argument("--target-chunk-s", type=float, default=10.0, help="Target speech duration per chunk (sweet spot 8–12s)")
    p.add_argument("--min-chunk-s", type=int, default=4)
    p.add_argument("--max-chunk-s", type=int, default=16, help="Hard canvas ceiling per chunk (<= 20)")
    p.add_argument("--tail-margin-s", type=float, default=1.0, help="Safety tail room added to estimated chunk speech")
    p.add_argument("--speed", type=float, default=1.0, help="Speaking rate multiplier (>1 faster/shorter, <1 slower/longer)")

    p.add_argument("--steps", type=int, default=50)
    p.add_argument("--cfg", "--cfg-scale", dest="cfg_scale", type=float, default=2.0)
    p.add_argument("--cfg-ref", type=float, default=3.5)
    p.add_argument("--cfg-no-ref", dest="cfg_scale_no_ref", type=float, default=3.5)
    p.add_argument("--cfg-mode", default="ref_over_text", choices=("ref_over_text", "text_over_ref", "joint"))
    p.add_argument("--sampler", default="euler")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--shift", type=float, default=None)

    p.add_argument("--no-trim", action="store_true", help="Disable edge silence trimming")
    p.add_argument("--keep-lead-s", type=float, default=0.04)
    p.add_argument("--keep-tail-s", type=float, default=0.18)
    p.add_argument("--fade-ms", type=float, default=15.0)
    p.add_argument("--target-dbfs", type=float, default=-18.0, help="Per-chunk active RMS loudness target (set 'none' via --no-loudnorm)")
    p.add_argument("--no-loudnorm", action="store_true", help="Disable per-chunk RMS loudness alignment")
    p.add_argument("--pause-paragraph", type=float, default=0.85)
    p.add_argument("--pause-sentence", type=float, default=0.40)
    p.add_argument("--pause-clause", type=float, default=0.18)

    p.add_argument("--out", required=True, help="Output audio path (.wav or .flac)")
    p.add_argument("--work-dir", help="Intermediate chunk directory (default: <out>.chunks)")
    p.add_argument("--keep-chunks", action="store_true", help="Keep intermediate chunk WAVs after stitching")
    p.add_argument("--resume", action="store_true", help="Skip already-generated chunk WAVs in --work-dir")
    p.add_argument("--shard-id", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--no-merge", action="store_true", help="Only generate shard chunks without final stitching")
    p.add_argument("--merge-only", action="store_true", help="Stitch existing chunks in --work-dir without loading the model")
    p.add_argument("--plan-only", action="store_true", help="Dry-run chunking & duration plan and write manifest without GPU")
    p.add_argument("--sample-rate", type=int, default=32000, help="Audio sample rate (used by --merge-only)")
    p.add_argument("--channels", type=int, default=2, help="Audio channels (used by --merge-only)")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    import shutil

    args = build_parser().parse_args(argv)
    out_path = Path(args.out)
    work_dir = Path(args.work_dir) if args.work_dir else out_path.with_suffix(".chunks")
    manifest_path = out_path.with_suffix(".manifest.json")

    raw_text = _load_input_text(args)
    rate_scale = 1.0
    if args.ref_audio and args.ref_text:
        rate_scale = estimate_ref_rate_scale(args.ref_audio, args.ref_text)
        print(f"[long_tts] calibrated ref_rate scale = {rate_scale:.3f} from {args.ref_audio}", flush=True)

    chunks = split_long_text(
        raw_text,
        caption_prefix=args.caption_prefix,
        target_chunk_s=args.target_chunk_s,
        min_chunk_s=args.min_chunk_s,
        max_chunk_s=args.max_chunk_s,
        tail_margin_s=args.tail_margin_s,
        rate_scale=rate_scale,
        speed=args.speed,
    )
    if not chunks:
        raise SystemExit("input text produced 0 chunks")

    est_total_s = sum(c.est_speech_s for c in chunks)
    canvas_total_s = sum(c.gen_seconds for c in chunks)
    print(
        f"[long_tts] planned {len(chunks)} chunks | est speech {est_total_s / 60:.1f} min "
        f"| canvas budget {canvas_total_s / 60:.1f} min",
        flush=True,
    )

    if args.plan_only:
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(
            json.dumps(
                {
                    "mode": "plan_only",
                    "rate_scale": round(rate_scale, 4),
                    "num_chunks": len(chunks),
                    "est_speech_s": round(est_total_s, 2),
                    "canvas_total_s": canvas_total_s,
                    "chunks": [asdict(c) for c in chunks],
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        print(f"[long_tts] plan written → {manifest_path}")
        return 0

    sample_rate = int(args.sample_rate)
    channels = int(args.channels)

    if not args.merge_only:
        if not args.ckpt:
            raise SystemExit("--ckpt is required unless --merge-only or --plan-only is set")
        from chrome.pipeline.t2a import T2APipeline
        from chrome.train.checkpoint import resolve_infer_source

        run_dir, ckpt = resolve_infer_source(None, args.ckpt)
        overrides = [f"flow.shift={args.shift}"] if args.shift is not None else []
        device = "cuda" if torch.cuda.is_available() else "cpu"
        pipe = T2APipeline.from_run(run_dir, ckpt or "latest", args.weights, device=device, overrides=overrides)
        sample_rate = pipe.spec.sample_rate
        channels = pipe.spec.channels

        synthesize_long_tts(
            pipe,
            chunks,
            work_dir,
            ref_audio=args.ref_audio,
            ref_max_seconds=args.ref_max_seconds,
            steps=args.steps,
            cfg_scale=args.cfg_scale,
            cfg_ref=args.cfg_ref,
            cfg_scale_no_ref=args.cfg_scale_no_ref,
            cfg_mode=args.cfg_mode,
            sampler=args.sampler,
            seed=args.seed,
            batch=args.batch,
            shard_id=args.shard_id,
            num_shards=args.num_shards,
            resume=args.resume,
            trim_silence=not args.no_trim,
            keep_lead_s=args.keep_lead_s,
            keep_tail_s=args.keep_tail_s,
            fade_ms=args.fade_ms,
            target_dbfs=None if args.no_loudnorm else args.target_dbfs,
        )

    if args.no_merge:
        return 0

    pauses = PauseConfig(
        paragraph_s=args.pause_paragraph,
        sentence_s=args.pause_sentence,
        clause_s=args.pause_clause,
    )
    timeline = stitch_chunks_streaming(
        chunks,
        work_dir,
        out_path,
        sample_rate=sample_rate,
        channels=channels,
        pauses=pauses,
    )
    total_dur_s = timeline[-1]["end_s"] + timeline[-1]["pause_after_s"] if timeline else 0.0
    manifest_path.write_text(
        json.dumps(
            {
                "output": str(out_path),
                "sample_rate": sample_rate,
                "channels": channels,
                "total_duration_s": round(total_dur_s, 3),
                "num_chunks": len(timeline),
                "ref_audio": args.ref_audio,
                "rate_scale": round(rate_scale, 4),
                "chunks": timeline,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"[long_tts] stitched {len(timeline)} chunks ({total_dur_s / 60:.2f} min) → {out_path}", flush=True)
    print(f"[long_tts] manifest → {manifest_path}", flush=True)

    if not args.keep_chunks and not args.resume and not args.merge_only:
        shutil.rmtree(work_dir, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
