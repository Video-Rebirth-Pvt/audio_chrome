"""Comprehensive Reference-Audio + Emotion + Quality evaluator for Chrome T2A previews.

Scores every completed ``samples/step_*`` directory across six diagnostic axes:
  1. Intelligibility (merges ``asr.jsonl`` from ``chrome.eval.asr_preview`` when present)
  2. Speaker similarity: ``sim_o`` (gen vs cropped ref), ``sim_gain`` (vs other speakers' refs),
     and optional ``sim_r`` (gen vs VAE-reconstructed ref) using WavLM-SV (``AutoModelForAudioXVector``)
  3. Reference leakage & boundary hygiene: ``prompt_leak`` (longest normalized overlap between ASR hyp
     and reference ``prompt_text``), leading silence seconds, active ratio, peak clipping
  4. Cross-emotion disentanglement & prosody dynamics: per-clip F0 (Hz) & RMS (dBFS), plus per-speaker
     cross-emotion F0 span (semitones) and RMS span (dB) across clips sharing the same reference audio,
     and optional automatic emotion classification (``--emo-model``)
  5. Acoustic quality: pure-PyTorch TorchScript DNSMOS (``OVRL``, ``SIG``, ``BAK``, ``P.808``)
  6. Side-by-side HTML listening report (``review_step_XXXXXXX.html``) with paired Reference vs Generated
     audio players and color-coded bad-case flags.

Outputs (under ``<run_dir>`` or ``--out-dir`` when the run dir is read-only):
    samples/step_X/ref_eval.jsonl         one JSON row per clip with all metrics
    samples/step_X/ref_eval_summary.json  overall, per-group, and cross-emotion disentanglement summary
    ref_eval_log.jsonl                    event=ref_eval rows (auto-imported by chrome.train.tensorboard)
    ref_eval_trend.tsv / .png             step-by-step multi-panel trend chart
    review_step_XXXXXXX.html              interactive side-by-side Reference vs Generated listening report

Executable commands:
    bash scripts/eval/ref_emo_preview.sh outputs/train/t2a_10b_s20_v5_ref_emo_full
    CUDA_VISIBLE_DEVICES=0 bash scripts/eval/ref_emo_preview.sh outputs/train/t2a_10b_s20_v5_ref_emo_full --watch
    python -m chrome.eval.ref_emo_preview outputs/train/t2a_10b_s20_ref_emo_full/20261202_081356 \
      --out-dir outputs/eval/ref_emo_v4_1k --device cpu
"""

from __future__ import annotations

import argparse
import base64
import html
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
import unicodedata
import warnings
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch

from chrome.paths import resolve_path, resolve_path_str, user_path

DEFAULT_PREVIEW_SET = "configs/eval/preview_set_ref_emo.json"
DEFAULT_SV_MODEL = "microsoft/wavlm-base-plus-sv"
DEFAULT_DNSMOS_DIR = str(user_path("1_CODE/FILTER/AudioFilter/assets/dnsmos_torch"))

CLIP_ROWS = "ref_eval.jsonl"
SUMMARY = "ref_eval_summary.json"
REF_EVAL_LOG = "ref_eval_log.jsonl"
REF_EVAL_TREND = "ref_eval_trend.tsv"
REF_EVAL_PLOT = "ref_eval_trend.png"

DNSMOS_SR = 16000
DNSMOS_INPUT_SAMPLES = int(9.01 * DNSMOS_SR)  # 144160
P808_N_FFT = 321
P808_HOP_LENGTH = 160
P808_PAD = P808_N_FFT // 2

SPEECH_RE = re.compile(r"^\s*\[SPEECH\]\s*:\s*<d>(.*?)(?:</d>)?\s*$", re.DOTALL)
TAGS_RE = re.compile(r"^((?:\s*\[[^\]]*\])+)\s*(.*)$", re.DOTALL)

EMO_ALIASES = {
    "neu": "Neutral", "neutral": "Neutral", "calm": "Neutral",
    "hap": "Happy", "happy": "Happy", "joy": "Happy", "joyful": "Happy",
    "ang": "Angry", "angry": "Angry", "anger": "Angry",
    "sad": "Sad", "sadness": "Sad",
    "fea": "Fearful", "fear": "Fearful", "fearful": "Fearful",
    "sur": "Surprised", "surprise": "Surprised", "surprised": "Surprised",
    "dis": "Disgusted", "disgust": "Disgusted", "disgusted": "Disgusted",
    "exc": "Excited", "excited": "Excited",
}


# --------------------------------------------------------------------------- #
# Audio I/O & signal-level prosody / hygiene diagnostics
# --------------------------------------------------------------------------- #


def load_mono_16k(path: Path, target_sr: int = 16000) -> np.ndarray:
    """Load any soundfile-readable clip as float32 mono at ``target_sr``."""
    data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    mono = data.mean(axis=1)
    if sr != target_sr and mono.size > 0:
        import librosa

        mono = librosa.resample(mono, orig_sr=sr, target_sr=target_sr).astype(np.float32)
    return mono


def prepare_ref_mono_16k(
    ref_path: Path, max_seconds: int = 6, active_crop: bool = True
) -> np.ndarray:
    """Load reference audio using the same energy-aware active window as T2APipeline."""
    mono = load_mono_16k(ref_path, target_sr=16000)
    max_samples = int(max_seconds * 16000)
    if active_crop and mono.size > max_samples:
        from chrome.data.dataset import select_active_window

        win = torch.from_numpy(mono).unsqueeze(0)
        cropped = select_active_window(win, max_samples, 16000, random_choice=False)
        mono = cropped[0].numpy() if cropped is not None else mono[:max_samples]
    elif mono.size > max_samples:
        mono = mono[:max_samples]
    return mono


def compute_acoustic_stats(mono_16k: np.ndarray, sr: int = 16000) -> dict[str, Any]:
    """Compute F0 (Hz), loudness (dBFS), leading silence, active ratio, and peak clipping."""
    if mono_16k.size == 0:
        return {
            "duration_s": 0.0, "rms_db": None, "peak": 0.0, "clipped": False,
            "lead_sil_s": 0.0, "active_ratio": 0.0, "f0_mean_hz": None, "f0_std_hz": None,
        }
    dur = float(mono_16k.size) / float(sr)
    peak = float(np.max(np.abs(mono_16k)))
    rms = float(np.sqrt(np.mean(mono_16k.astype(np.float64) ** 2)))
    rms_db = round(20.0 * math.log10(max(rms, 1e-8)), 2)

    # 20 ms frame energy for leading silence & active speech ratio
    hop = max(1, int(0.02 * sr))
    n_frames = max(1, mono_16k.size // hop)
    frames = mono_16k[: n_frames * hop].reshape(n_frames, hop)
    frame_rms = np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1))
    thresh = max(0.005, 0.08 * float(np.percentile(frame_rms, 95))) if frame_rms.size else 0.005
    active = frame_rms >= thresh
    active_ratio = round(float(np.mean(active)), 3)
    first_active = int(np.argmax(active)) if np.any(active) else n_frames
    lead_sil_s = round(first_active * (hop / float(sr)), 3)

    # F0 via librosa.yin on voiced/active frames only
    f0_mean_hz = f0_std_hz = None
    try:
        import librosa

        if active_ratio > 0.05 and mono_16k.size >= 2048:
            f0 = librosa.yin(mono_16k, fmin=65.0, fmax=520.0, sr=sr, frame_length=1024, hop_length=hop)
            n_min = min(len(f0), len(active))
            voiced = f0[:n_min][active[:n_min]]
            voiced = voiced[np.isfinite(voiced) & (voiced > 70.0) & (voiced < 500.0)]
            if voiced.size >= 5:
                # Trim 10% extreme octave jumps before stats
                lo, hi = np.percentile(voiced, [10, 90])
                trimmed = voiced[(voiced >= lo) & (voiced <= hi)]
                if trimmed.size >= 3:
                    f0_mean_hz = round(float(np.mean(trimmed)), 1)
                    f0_std_hz = round(float(np.std(trimmed)), 1)
    except Exception:
        pass

    return {
        "duration_s": round(dur, 2),
        "rms_db": rms_db,
        "peak": round(peak, 4),
        "clipped": bool(peak >= 0.995),
        "lead_sil_s": lead_sil_s,
        "active_ratio": active_ratio,
        "f0_mean_hz": f0_mean_hz,
        "f0_std_hz": f0_std_hz,
    }


# --------------------------------------------------------------------------- #
# Prompt-Text Leakage detection (catches reference-text repetition at onset)
# --------------------------------------------------------------------------- #


def _norm_leak_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text or "").casefold()
    out = [ch if unicodedata.category(ch)[0] in "LNM" else " " for ch in text]
    return " ".join("".join(out).split())


def _longest_common_subseq_contiguous(a: list[str], b: list[str]) -> int:
    """Length of the longest contiguous matching span between token sequences a and b."""
    if not a or not b:
        return 0
    best = 0
    prev = [0] * (len(b) + 1)
    for tok_a in a:
        curr = [0] * (len(b) + 1)
        for j, tok_b in enumerate(b, 1):
            if tok_a == tok_b:
                val = prev[j - 1] + 1
                curr[j] = val
                if val > best:
                    best = val
        prev = curr
    return best


def compute_prompt_leak(prompt_text: str, hyp_text: str, target_text: str = "") -> dict[str, Any]:
    """Measure how much of the reference ``prompt_text`` leaked verbatim into ASR ``hyp_text``.

    Uses character spans for CJK text and word spans for space-delimited text.
    Excludes any overlap that is legitimately part of ``target_text``.
    """
    p_norm = _norm_leak_text(prompt_text)
    h_norm = _norm_leak_text(hyp_text)
    if not p_norm or not h_norm:
        return {"prompt_leak_ratio": None, "prompt_leak_span": 0, "prompt_leak_flag": False}

    is_cjk = bool(re.search(r"[\u3040-\u30ff\u4e00-\u9fff\uac00-\ud7af]", p_norm))
    p_toks = list(p_norm.replace(" ", "")) if is_cjk else p_norm.split()
    h_toks = list(h_norm.replace(" ", "")) if is_cjk else h_norm.split()
    t_norm = _norm_leak_text(target_text)
    t_toks = list(t_norm.replace(" ", "")) if is_cjk else t_norm.split()

    span_ph = _longest_common_subseq_contiguous(p_toks, h_toks)
    span_pt = _longest_common_subseq_contiguous(p_toks, t_toks) if t_toks else 0
    excess = max(0, span_ph - span_pt)
    denom = max(1, min(len(p_toks), len(h_toks)))
    ratio = round(excess / denom, 4)
    min_flag = 4 if is_cjk else 3
    flagged = bool(excess >= min_flag and ratio >= 0.15)
    return {
        "prompt_leak_ratio": ratio,
        "prompt_leak_span": int(excess),
        "prompt_leak_flag": flagged,
    }


# --------------------------------------------------------------------------- #
# Scorer 1: TorchScript DNSMOS (pure PyTorch, reuses AudioFilter assets)
# --------------------------------------------------------------------------- #


class TorchDnsMosScorer:
    """Exact TorchScript port of Microsoft DNSMOS (OVRL / SIG / BAK / P.808)."""

    def __init__(self, assets_dir: Path, device: torch.device) -> None:
        self.device = device
        sig_path = assets_dir / "sig_bak_ovr.ts.pt"
        if not sig_path.is_file():
            raise FileNotFoundError(f"Missing DNSMOS TorchScript asset: {sig_path}")
        self.sig_model = torch.jit.load(str(sig_path), map_location=device).eval()
        p808_path = assets_dir / "model_v8.ts.pt"
        mel_path = assets_dir / "p808_mel_fb.npy"
        self.p808_model = None
        self.mel_fb = None
        self.hann_win = None
        if p808_path.is_file() and mel_path.is_file():
            self.p808_model = torch.jit.load(str(p808_path), map_location=device).eval()
            self.mel_fb = torch.from_numpy(np.load(str(mel_path)).astype(np.float32)).to(device)
            self.hann_win = torch.hann_window(P808_N_FFT, periodic=True, dtype=torch.float32, device=device)

    @torch.inference_mode()
    def _p808_melspec(self, audio_batch: torch.Tensor) -> torch.Tensor:
        x = audio_batch[:, :-160]
        x_pad = torch.nn.functional.pad(x, (P808_PAD, P808_PAD), mode="constant", value=0.0)
        stft = torch.stft(
            x_pad, n_fft=P808_N_FFT, hop_length=P808_HOP_LENGTH, win_length=P808_N_FFT,
            window=self.hann_win, center=False, return_complex=True,
        )
        mel = torch.matmul(self.mel_fb, stft.abs().pow(2))
        ref_val = mel.amax(dim=(1, 2), keepdim=True).clamp(min=1e-10)
        log_spec = 10.0 * torch.log10(mel.clamp(min=1e-10)) - 10.0 * torch.log10(ref_val)
        log_spec = torch.maximum(log_spec, log_spec.amax(dim=(1, 2), keepdim=True) - 80.0)
        return ((log_spec + 40.0) / 40.0).transpose(1, 2).contiguous()

    @torch.inference_mode()
    def score(self, mono_16k: np.ndarray) -> dict[str, float | None]:
        if mono_16k.size < 1600:
            return {"dnsmos_ovr": None, "dnsmos_sig": None, "dnsmos_bak": None, "dnsmos_p808": None}
        audio = mono_16k.astype(np.float32)
        if audio.size < DNSMOS_INPUT_SAMPLES:
            reps = math.ceil(DNSMOS_INPUT_SAMPLES / audio.size)
            audio = np.tile(audio, reps)[:DNSMOS_INPUT_SAMPLES]
            windows = audio[None, :]
        else:
            hop = DNSMOS_SR  # 1s hop matching AudioFilter multi-window average
            starts = list(range(0, audio.size - DNSMOS_INPUT_SAMPLES + 1, hop))
            if starts[-1] != audio.size - DNSMOS_INPUT_SAMPLES:
                starts.append(audio.size - DNSMOS_INPUT_SAMPLES)
            windows = np.stack([audio[s : s + DNSMOS_INPUT_SAMPLES] for s in starts], axis=0)
        chunk = torch.from_numpy(windows).to(self.device)
        raw = self.sig_model(chunk)
        sig_r, bak_r, ovr_r = raw[:, 0], raw[:, 1], raw[:, 2]
        sig_p = -0.08397278 * (sig_r * sig_r) + 1.22083953 * sig_r + 0.0052439
        bak_p = -0.13166888 * (bak_r * bak_r) + 1.60915514 * bak_r - 0.39604546
        ovr_p = -0.06766283 * (ovr_r * ovr_r) + 1.11546468 * ovr_r + 0.04602535
        p808_val = None
        if self.p808_model is not None:
            mel = self._p808_melspec(chunk)
            p808_val = round(float(self.p808_model(mel).squeeze(-1).mean().item()), 3)
        return {
            "dnsmos_ovr": round(float(ovr_p.mean().item()), 3),
            "dnsmos_sig": round(float(sig_p.mean().item()), 3),
            "dnsmos_bak": round(float(bak_p.mean().item()), 3),
            "dnsmos_p808": p808_val,
        }


# --------------------------------------------------------------------------- #
# Scorer 2: Speaker Verification (WavLM-SV via transformers AutoModelForAudioXVector)
# --------------------------------------------------------------------------- #


class SpeakerEncoder:
    """L2-normalized speaker embedding extractor (default: microsoft/wavlm-base-plus-sv)."""

    def __init__(self, model_name: str, device: torch.device) -> None:
        from transformers import AutoFeatureExtractor, AutoModelForAudioXVector

        self.device = device
        self.model_name = model_name
        resolved = resolve_path_str(model_name) if Path(model_name).exists() else model_name
        self.extractor = AutoFeatureExtractor.from_pretrained(resolved)
        self.model = AutoModelForAudioXVector.from_pretrained(resolved).to(device).eval()

    @torch.inference_mode()
    def embed(self, mono_16k: np.ndarray) -> np.ndarray:
        if mono_16k.size < 4000:
            mono_16k = np.pad(mono_16k, (0, 4000 - mono_16k.size))
        inputs = self.extractor(mono_16k, sampling_rate=16000, return_tensors="pt", padding=True)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        emb = self.model(**inputs).embeddings[0].float().cpu().numpy()
        norm = float(np.linalg.norm(emb))
        return emb / max(norm, 1e-8)


# --------------------------------------------------------------------------- #
# Scorer 3: Optional Emotion Classifier (HF AutoModelForAudioClassification)
# --------------------------------------------------------------------------- #


class EmotionClassifier:
    """Optional speech emotion classifier returning canonical coarse emotion label + confidence."""

    def __init__(self, model_name: str, device: torch.device) -> None:
        from transformers import AutoFeatureExtractor, AutoModelForAudioClassification

        self.device = device
        resolved = resolve_path_str(model_name) if Path(model_name).exists() else model_name
        self.extractor = AutoFeatureExtractor.from_pretrained(resolved)
        self.model = AutoModelForAudioClassification.from_pretrained(resolved).to(device).eval()
        self.id2label = getattr(self.model.config, "id2label", {})

    @torch.inference_mode()
    def predict(self, mono_16k: np.ndarray) -> tuple[str, float]:
        inputs = self.extractor(mono_16k, sampling_rate=16000, return_tensors="pt", padding=True)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        logits = self.model(**inputs).logits[0].float()
        probs = torch.softmax(logits, dim=-1)
        idx = int(torch.argmax(probs).item())
        raw_label = str(self.id2label.get(idx, self.id2label.get(str(idx), idx)))
        canon = EMO_ALIASES.get(raw_label.strip().lower(), raw_label)
        return canon, round(float(probs[idx].item()), 3)


# --------------------------------------------------------------------------- #
# Run / metadata resolution
# --------------------------------------------------------------------------- #


def resolve_run(path: Path) -> Path:
    path = Path(path)
    if (path / "samples").is_dir():
        return path
    runs = sorted(child for child in path.iterdir() if (child / "samples").is_dir()) if path.is_dir() else []
    if not runs:
        raise FileNotFoundError(f"no samples/ under {path}")
    return runs[-1]


def step_of(folder: Path) -> int | None:
    try:
        return int(folder.name.split("_", 1)[1])
    except (IndexError, ValueError):
        return None


def step_dirs(run: Path) -> list[Path]:
    found = [d for d in (run / "samples").glob("step_*") if d.is_dir() and step_of(d) is not None]
    return sorted(found, key=step_of)


def settled(folder: Path, seconds: float) -> bool:
    wavs = list(folder.glob("*.wav"))
    if not wavs:
        return False
    newest = max(max(p.stat().st_mtime for p in wavs), folder.stat().st_mtime)
    return time.time() - newest >= seconds


def parse_caption_meta(caption: str) -> tuple[bool, list[str], str]:
    match = SPEECH_RE.match((caption or "").strip())
    if not match:
        return False, [], caption
    body = match.group(1).strip()
    tagged = TAGS_RE.match(body)
    if not tagged:
        return True, [], body
    tags = [t.strip() for t in re.findall(r"\[([^\]]*)\]", tagged.group(1))]
    return True, tags, tagged.group(2).strip()


def load_step_metadata(folder: Path, fallback_preview_set: Path | None) -> list[dict[str, Any]]:
    """Build per-clip metadata for EVERY ``*.wav`` in ``folder``.

    Merges per-clip ``<name>.meta.json``, legacy ``preview_meta.json`` (which in sharded multi-GPU
    previews could contain only one rank's subset), and ``fallback_preview_set`` so no wav is dropped.
    """
    meta_by_name: dict[str, dict[str, Any]] = {}
    legacy_meta = folder / "preview_meta.json"
    if legacy_meta.is_file():
        try:
            for r in json.loads(legacy_meta.read_text(encoding="utf-8")):
                if isinstance(r, dict) and r.get("name"):
                    meta_by_name[r["name"]] = r
        except Exception:
            pass

    lookup: dict[str, dict[str, Any]] = {}
    if fallback_preview_set and fallback_preview_set.is_file():
        for entry in json.loads(fallback_preview_set.read_text(encoding="utf-8")):
            name = f"preview_{entry['label'].replace(' ', '_')}"
            lookup[name] = entry

    rows = []
    for wav in sorted(folder.glob("*.wav")):
        name = wav.stem
        per_clip = folder / f"{name}.meta.json"
        if per_clip.is_file():
            try:
                meta_by_name[name] = json.loads(per_clip.read_text(encoding="utf-8"))
            except Exception:
                pass
        meta = meta_by_name.get(name)
        entry = lookup.get(name, {})
        txt = wav.with_suffix(".txt")
        caption = txt.read_text(encoding="utf-8").strip() if txt.is_file() else ""
        ref_audio = (meta.get("ref_audio") if meta else None) or entry.get("ref_audio") or None
        ref_wav_candidate = folder.parent / "ref" / f"ref_{name}.wav"
        rows.append({
            "name": name,
            "label": (meta.get("label") if meta else None) or entry.get("label", name.removeprefix("preview_").replace("_", " ")),
            "domain": (meta.get("domain") if meta else None) or entry.get("domain", ""),
            "group": (meta.get("group") if meta else None) or entry.get("group") or entry.get("domain") or ("ref" if ref_audio else "other"),
            "caption": caption or (meta.get("caption") if meta else "") or entry.get("caption", ""),
            "ref_audio": ref_audio,
            "ref_wav": (meta.get("ref_wav") if meta else None) or (f"../ref/ref_{name}.wav" if ref_wav_candidate.is_file() else None),
            "prompt_text": (meta.get("prompt_text") if meta else None) or entry.get("prompt_text", ""),
            "target_emotion": (meta.get("target_emotion") if meta else None) or entry.get("target_emotion", ""),
            "ref_max_seconds": int((meta.get("ref_max_seconds") if meta else None) or 6),
        })
    return rows


def load_asr_map(folder: Path) -> dict[str, dict[str, Any]]:
    asr_path = folder / "asr.jsonl"
    if not asr_path.is_file():
        return {}
    out: dict[str, dict[str, Any]] = {}
    for line in asr_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            out[r["name"]] = r
    return out


# --------------------------------------------------------------------------- #
# Step evaluation & summarization
# --------------------------------------------------------------------------- #


def _mean_valid(values: list[float | None], decimals: int = 4) -> float | None:
    xs = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    return round(sum(xs) / len(xs), decimals) if xs else None


def evaluate_step(
    folder: Path,
    *,
    fallback_preview_set: Path | None,
    sv_encoder: SpeakerEncoder | None,
    dnsmos_scorer: TorchDnsMosScorer | None,
    emo_classifier: EmotionClassifier | None,
    export_ref_dir: Path | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    step = step_of(folder) or 0
    meta_rows = load_step_metadata(folder, fallback_preview_set)
    asr_map = load_asr_map(folder)

    # Pre-load & embed unique reference audios once per step
    ref_mono_cache: dict[str, np.ndarray] = {}
    ref_emb_cache: dict[str, np.ndarray] = {}
    for item in meta_rows:
        ref_raw = item.get("ref_audio")
        if not ref_raw:
            continue
        key = str(ref_raw)
        if key in ref_mono_cache:
            continue
        ref_rel = item.get("ref_wav")
        ref_crop_path = (folder / ref_rel).resolve() if ref_rel else None
        if ref_crop_path and ref_crop_path.is_file():
            mono = load_mono_16k(ref_crop_path)
        else:
            resolved = resolve_path(ref_raw)
            if not resolved.is_file():
                continue
            mono = prepare_ref_mono_16k(resolved, max_seconds=int(item.get("ref_max_seconds") or 6))
        ref_mono_cache[key] = mono
        if sv_encoder is not None:
            ref_emb_cache[key] = sv_encoder.embed(mono)

    # Optionally materialize cropped ref wavs for HTML playback when run dir has no samples/ref/
    if export_ref_dir is not None and ref_mono_cache:
        export_ref_dir.mkdir(parents=True, exist_ok=True)
        for item in meta_rows:
            ref_raw = item.get("ref_audio")
            if ref_raw and str(ref_raw) in ref_mono_cache:
                dst = export_ref_dir / f"ref_{item['name']}.wav"
                if not dst.is_file():
                    sf.write(str(dst), ref_mono_cache[str(ref_raw)], 16000)

    rows: list[dict[str, Any]] = []
    for item in meta_rows:
        name = item["name"]
        wav_path = folder / f"{name}.wav"
        mono = load_mono_16k(wav_path)
        is_speech, tags, target_text = parse_caption_meta(item.get("caption", ""))
        stats = compute_acoustic_stats(mono)

        # DNSMOS (speech clips only; music/SFX are non-speech so DNSMOS does not apply)
        mos = (
            dnsmos_scorer.score(mono)
            if (dnsmos_scorer is not None and is_speech)
            else {"dnsmos_ovr": None, "dnsmos_sig": None, "dnsmos_bak": None, "dnsmos_p808": None}
        )

        # Speaker similarity (SIM-o + SIM-gain against distinct other refs)
        sim_o = sim_gain = None
        ref_raw = item.get("ref_audio")
        if sv_encoder is not None and ref_raw and str(ref_raw) in ref_emb_cache:
            gen_emb = sv_encoder.embed(mono)
            sim_o = round(float(np.dot(gen_emb, ref_emb_cache[str(ref_raw)])), 4)
            other_sims = [
                float(np.dot(gen_emb, other_emb))
                for other_k, other_emb in ref_emb_cache.items()
                if other_k != str(ref_raw)
            ]
            if other_sims:
                sim_gain = round(sim_o - (sum(other_sims) / len(other_sims)), 4)

        # ASR metrics (merged from asr.jsonl if present)
        asr = asr_map.get(name, {})
        asr_hyp = asr.get("hyp")
        asr_err = asr.get("err")
        asr_cer = asr.get("cer")
        asr_wer = asr.get("wer")
        asr_lid_ok = asr.get("lid_ok")
        asr_lang = asr.get("asr_language")

        # Prompt-text leakage check
        leak = compute_prompt_leak(item.get("prompt_text", ""), asr_hyp or "", target_text)

        # Optional emotion prediction
        target_emo = item.get("target_emotion") or ""
        emo_pred = emo_conf = emo_ok = None
        if emo_classifier is not None and is_speech:
            emo_pred, emo_conf = emo_classifier.predict(mono)
            if target_emo:
                emo_ok = bool(emo_pred.lower() == target_emo.lower())

        # Bad-case diagnostic flags
        flags: list[str] = []
        if sim_o is not None and sim_o < 0.55:
            flags.append("low_sim")
        if leak["prompt_leak_flag"]:
            flags.append("prompt_leak")
        if asr_err is not None and float(asr_err) >= 0.15:
            flags.append("high_asr_err")
        if asr_lid_ok is False:
            flags.append("lid_mismatch")
        if stats["lead_sil_s"] >= 1.2:
            flags.append("lead_silence")
        if stats["clipped"]:
            flags.append("clipped")
        if mos["dnsmos_ovr"] is not None and mos["dnsmos_ovr"] < 2.6:
            flags.append("low_mos")
        if emo_ok is False:
            flags.append("emo_mismatch")

        rows.append({
            "name": name,
            "label": item.get("label", name),
            "domain": item.get("domain", ""),
            "group": item.get("group", ""),
            "is_speech": is_speech,
            "has_ref": bool(ref_raw),
            "ref_audio": ref_raw,
            "caption": item.get("caption", ""),
            "target_text": target_text,
            "prompt_text": item.get("prompt_text", ""),
            "target_emotion": target_emo,
            "sim_o": sim_o,
            "sim_gain": sim_gain,
            "asr_err": asr_err,
            "asr_cer": asr_cer,
            "asr_wer": asr_wer,
            "asr_lid_ok": asr_lid_ok,
            "asr_language": asr_lang,
            "asr_hyp": asr_hyp,
            "emo_pred": emo_pred,
            "emo_conf": emo_conf,
            "emo_ok": emo_ok,
            **leak,
            **mos,
            **stats,
            "flags": flags,
        })

    summary = summarize_step(step, rows)
    return rows, summary


def summarize_step(step: int, rows: list[dict[str, Any]]) -> dict[str, Any]:
    ref_rows = [r for r in rows if r["has_ref"]]
    speech_rows = [r for r in rows if r["is_speech"]]

    # Cross-emotion disentanglement: group ref clips by identical ref_audio when >=2 distinct target emotions exist
    by_ref: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in ref_rows:
        if r.get("ref_audio") and r.get("target_emotion"):
            by_ref[str(r["ref_audio"])].append(r)

    f0_spans_st: list[float] = []
    rms_spans_db: list[float] = []
    cross_emo_sims: list[float] = []
    for ref_k, grp in by_ref.items():
        emos = {g["target_emotion"] for g in grp}
        if len(emos) < 2:
            continue
        f0s = [g["f0_mean_hz"] for g in grp if g.get("f0_mean_hz")]
        rmss = [g["rms_db"] for g in grp if g.get("rms_db") is not None]
        if len(f0s) >= 2 and min(f0s) > 0:
            f0_spans_st.append(12.0 * math.log2(max(f0s) / min(f0s)))
        if len(rmss) >= 2:
            rms_spans_db.append(max(rmss) - min(rmss))
        for g in grp:
            if g.get("sim_o") is not None:
                cross_emo_sims.append(float(g["sim_o"]))

    by_group: dict[str, dict[str, Any]] = {}
    for group in sorted({r["group"] or "other" for r in rows}):
        g = [r for r in rows if (r["group"] or "other") == group]
        emo_vals = [1.0 if r["emo_ok"] else 0.0 for r in g if r["emo_ok"] is not None]
        by_group[group] = {
            "clips": len(g),
            "sim_o": _mean_valid([r["sim_o"] for r in g]),
            "sim_gain": _mean_valid([r["sim_gain"] for r in g]),
            "asr_err": _mean_valid([min(1.0, r["asr_err"]) if r["asr_err"] is not None else None for r in g]),
            "prompt_leak": _mean_valid([r["prompt_leak_ratio"] for r in g]),
            "dnsmos_ovr": _mean_valid([r["dnsmos_ovr"] for r in g], 3),
            "emo_acc": _mean_valid(emo_vals),
            "flagged": sum(1 for r in g if r["flags"]),
        }

    emo_all = [1.0 if r["emo_ok"] else 0.0 for r in rows if r["emo_ok"] is not None]
    leak_flags = [1.0 if r["prompt_leak_flag"] else 0.0 for r in ref_rows if r["prompt_leak_ratio"] is not None]

    return {
        "step": int(step),
        "clips": len(rows),
        "ref_clips": len(ref_rows),
        "sim_o": _mean_valid([r["sim_o"] for r in ref_rows]),
        "sim_gain": _mean_valid([r["sim_gain"] for r in ref_rows]),
        "asr_err": _mean_valid([min(1.0, r["asr_err"]) if r["asr_err"] is not None else None for r in speech_rows]),
        "asr_err_ref": _mean_valid([min(1.0, r["asr_err"]) if r["asr_err"] is not None else None for r in ref_rows]),
        "prompt_leak": _mean_valid([r["prompt_leak_ratio"] for r in ref_rows]),
        "prompt_leak_rate": _mean_valid(leak_flags),
        "dnsmos_ovr": _mean_valid([r["dnsmos_ovr"] for r in speech_rows], 3),
        "dnsmos_sig": _mean_valid([r["dnsmos_sig"] for r in speech_rows], 3),
        "dnsmos_bak": _mean_valid([r["dnsmos_bak"] for r in speech_rows], 3),
        "dnsmos_p808": _mean_valid([r["dnsmos_p808"] for r in speech_rows], 3),
        "emo_acc": _mean_valid(emo_all),
        "cross_emo_f0_span_st": _mean_valid(f0_spans_st, 2),
        "cross_emo_rms_span_db": _mean_valid(rms_spans_db, 2),
        "cross_emo_sim_o": _mean_valid(cross_emo_sims),
        "flagged_clips": sum(1 for r in rows if r["flags"]),
        "by_group": by_group,
    }


# --------------------------------------------------------------------------- #
# Report writers: JSONL, TensorBoard log, trend TSV/PNG, and HTML listening page
# --------------------------------------------------------------------------- #


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    tmp.replace(path)


def _encode_audio_data_uri(wav_path: Path, bitrate: str = "64k") -> str:
    """Encode audio as compact base64 MP3 via ffmpeg (falling back to WAV base64 if ffmpeg is missing)."""
    if shutil.which("ffmpeg"):
        cmd = [
            "ffmpeg", "-v", "error", "-i", str(wav_path),
            "-ac", "1", "-ar", "24000", "-b:a", bitrate, "-f", "mp3", "pipe:1",
        ]
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
        return "data:audio/mpeg;base64," + base64.b64encode(res.stdout).decode("ascii")
    return "data:audio/wav;base64," + base64.b64encode(wav_path.read_bytes()).decode("ascii")


def render_html_report(
    step: int,
    rows: list[dict[str, Any]],
    summary: dict[str, Any],
    sample_dir: Path,
    html_path: Path,
    ref_dir: Path | None,
    *,
    embed_audio: bool = True,
    bitrate: str = "64k",
) -> Path:
    """Write a self-contained side-by-side Reference vs Generated listening HTML page.

    When ``embed_audio=True`` (default), all reference and generated clips are embedded as base64
    MP3/WAV data URIs so downloading the single ``.html`` file works offline in any browser.
    """

    def resolve_ref_cand(r: dict[str, Any]) -> Path | None:
        if not r["has_ref"]:
            return None
        if ref_dir is not None and (ref_dir / f"ref_{r['name']}.wav").is_file():
            return ref_dir / f"ref_{r['name']}.wav"
        if (sample_dir.parent / "ref" / f"ref_{r['name']}.wav").is_file():
            return sample_dir.parent / "ref" / f"ref_{r['name']}.wav"
        if r.get("ref_audio") and resolve_path(r["ref_audio"]).is_file():
            return resolve_path(r["ref_audio"])
        return None

    # Pre-resolve unique audio paths so shared ref wavs are only encoded once.
    resolved_pairs: list[tuple[Path, Path | None]] = []
    unique_paths: set[Path] = set()
    for r in rows:
        gen_wav = sample_dir / f"{r['name']}.wav"
        ref_cand = resolve_ref_cand(r)
        resolved_pairs.append((gen_wav, ref_cand))
        if gen_wav.is_file():
            unique_paths.add(gen_wav.resolve())
        if ref_cand is not None and ref_cand.is_file():
            unique_paths.add(ref_cand.resolve())

    src_map: dict[str, str] = {}
    if embed_audio and unique_paths:
        plist = sorted(unique_paths)
        with ThreadPoolExecutor(max_workers=min(16, (os.cpu_count() or 4))) as pool:
            for p, uri in zip(plist, pool.map(lambda x: _encode_audio_data_uri(x, bitrate), plist)):
                src_map[str(p)] = uri

    def audio_src(target: Path) -> str:
        key = str(target.resolve())
        if embed_audio and key in src_map:
            return src_map[key]
        try:
            return os.path.relpath(target.resolve(), html_path.parent.resolve())
        except Exception:
            return str(target)

    def fmt(val: Any, digits: int = 3) -> str:
        if val is None:
            return "-"
        if isinstance(val, float):
            return f"{val:.{digits}f}"
        return str(val)

    groups = sorted({r["group"] or "other" for r in rows})
    cards = []
    for idx, (r, (gen_wav, cand)) in enumerate(zip(rows, resolved_pairs)):
        ref_id = f"aud_ref_{idx}"
        gen_id = f"aud_gen_{idx}"
        ref_html = "<span class='muted'>No ref</span>"
        ab_btn = ""
        if cand is not None:
            ref_html = f"<audio id='{ref_id}' controls preload='none' src='{html.escape(audio_src(cand))}'></audio>"
            if r.get("prompt_text"):
                ref_html += f"<div class='sub'>Ref text: {html.escape(r['prompt_text'][:120])}</div>"
            ab_btn = f"<div style='margin-top:6px'><button class='ab-btn' onclick=\"playAB('{ref_id}','{gen_id}',this)\">▶ 连播 Ref → Gen</button></div>"

        badges = []
        if r["sim_o"] is not None:
            cls = "good" if r["sim_o"] >= 0.65 else ("warn" if r["sim_o"] >= 0.55 else "bad")
            badges.append(f"<span class='badge {cls}'>SIM-o {r['sim_o']:.3f}</span>")
        if r["sim_gain"] is not None:
            badges.append(f"<span class='badge'>ΔSIM {r['sim_gain']:+.3f}</span>")
        if r["asr_err"] is not None:
            cls = "good" if r["asr_err"] <= 0.05 else ("warn" if r["asr_err"] < 0.15 else "bad")
            badges.append(f"<span class='badge {cls}'>ASR {r['asr_err']:.3f}</span>")
        if r["prompt_leak_ratio"] is not None and r["prompt_leak_span"] > 0:
            cls = "bad" if r["prompt_leak_flag"] else "muted"
            badges.append(f"<span class='badge {cls}'>Leak {r['prompt_leak_ratio']:.2f} ({r['prompt_leak_span']})</span>")
        if r["dnsmos_ovr"] is not None:
            cls = "good" if r["dnsmos_ovr"] >= 3.0 else ("warn" if r["dnsmos_ovr"] >= 2.6 else "bad")
            badges.append(f"<span class='badge {cls}'>MOS {r['dnsmos_ovr']:.2f}</span>")
        if r["f0_mean_hz"] is not None:
            badges.append(f"<span class='badge'>F0 {r['f0_mean_hz']:.0f}±{r['f0_std_hz'] or 0:.0f}Hz</span>")
        if r["rms_db"] is not None:
            badges.append(f"<span class='badge'>RMS {r['rms_db']:.1f}dB</span>")
        if r["emo_pred"] is not None:
            cls = "good" if r["emo_ok"] is True else ("bad" if r["emo_ok"] is False else "")
            badges.append(f"<span class='badge {cls}'>Emo {html.escape(r['emo_pred'])}</span>")
        for fl in r["flags"]:
            badges.append(f"<span class='badge flag'>{html.escape(fl)}</span>")

        asr_line = (
            f"<div class='sub'>ASR hyp: {html.escape(r['asr_hyp'])}</div>"
            if r.get("asr_hyp") else ""
        )
        cards.append(
            f"<tr data-group='{html.escape(r['group'] or 'other')}' data-flagged='{1 if r['flags'] else 0}'>"
            f"<td><b>{html.escape(r['label'])}</b><div class='sub'>{html.escape(r['group'] or '')}"
            f"{' · ' + html.escape(r['target_emotion']) if r.get('target_emotion') else ''}</div>{ab_btn}</td>"
            f"<td>{ref_html}</td>"
            f"<td><audio id='{gen_id}' controls preload='none' src='{html.escape(audio_src(gen_wav))}'></audio>"
            f"<div class='sub'>{html.escape(r['caption'])}</div>{asr_line}</td>"
            f"<td><div class='badges'>{''.join(badges)}</div></td>"
            f"</tr>"
        )

    kpi_items = [
        ("SIM-o (ref)", fmt(summary.get("sim_o"))),
        ("ΔSIM gain", fmt(summary.get("sim_gain"))),
        ("ASR err (ref)", fmt(summary.get("asr_err_ref"))),
        ("ASR err (all)", fmt(summary.get("asr_err"))),
        ("Prompt Leak", fmt(summary.get("prompt_leak"))),
        ("DNSMOS OVRL", fmt(summary.get("dnsmos_ovr"), 2)),
        ("Cross-Emo F0 Span", f"{fmt(summary.get('cross_emo_f0_span_st'), 2)} st"),
        ("Cross-Emo RMS Span", f"{fmt(summary.get('cross_emo_rms_span_db'), 1)} dB"),
        ("Flagged Clips", f"{summary.get('flagged_clips', 0)}/{summary.get('clips', 0)}"),
    ]
    kpi_html = "".join(
        f"<div class='kpi'><div class='k'>{html.escape(k)}</div><div class='v'>{html.escape(v)}</div></div>"
        for k, v in kpi_items
    )
    filter_btns = (
        "<button onclick=\"filterRows('all')\">All</button>"
        "<button onclick=\"filterRows('flagged')\">Flagged Only</button>"
        + "".join(
            f"<button onclick=\"filterRows('{html.escape(g)}')\">{html.escape(g)}</button>"
            for g in groups
        )
    )
    page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<title>Chrome Ref+Emo Review · step {step}</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif; margin: 20px; background: #0f172a; color: #e2e8f0; }}
  h1 {{ font-size: 20px; margin-bottom: 12px; }}
  .kpis {{ display: flex; flex-wrap: wrap; gap: 10px; margin-bottom: 16px; }}
  .kpi {{ background: #1e293b; border: 1px solid #334155; border-radius: 8px; padding: 10px 14px; min-width: 120px; }}
  .kpi .k {{ font-size: 11px; color: #94a3b8; text-transform: uppercase; }}
  .kpi .v {{ font-size: 18px; font-weight: 700; margin-top: 2px; }}
  .filters {{ display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 14px; }}
  button {{ background: #1e293b; color: #e2e8f0; border: 1px solid #475569; border-radius: 6px; padding: 6px 10px; cursor: pointer; font-size: 12px; }}
  button:hover {{ background: #334155; }}
  .ab-btn {{ background: #0284c7; border-color: #0284c7; color: #fff; font-weight: 600; padding: 4px 8px; font-size: 11px; }}
  .ab-btn.playing {{ background: #d97706; border-color: #d97706; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  th, td {{ border-bottom: 1px solid #334155; padding: 10px 8px; vertical-align: top; text-align: left; }}
  th {{ background: #1e293b; position: sticky; top: 0; }}
  audio {{ width: 230px; height: 32px; }}
  .sub {{ font-size: 11px; color: #94a3b8; margin-top: 4px; max-width: 380px; word-break: break-word; }}
  .muted {{ color: #64748b; font-size: 12px; }}
  .badges {{ display: flex; flex-wrap: wrap; gap: 4px; max-width: 280px; }}
  .badge {{ background: #334155; border-radius: 4px; padding: 2px 6px; font-size: 11px; white-space: nowrap; }}
  .badge.good {{ background: #14532d; color: #86efac; }}
  .badge.warn {{ background: #713f12; color: #fde047; }}
  .badge.bad {{ background: #7f1d1d; color: #fca5a5; }}
  .badge.flag {{ background: #991b1b; color: #fecaca; font-weight: 600; }}
</style></head><body>
<h1>Chrome Ref+Emo Preview Review · step {step:07d}</h1>
<div class="kpis">{kpi_html}</div>
<div class="filters">{filter_btns}</div>
<table><thead><tr><th>Clip</th><th>Reference Audio (6s crop)</th><th>Generated Audio &amp; Caption</th><th>Metrics &amp; Flags</th></tr></thead>
<tbody>{''.join(cards)}</tbody></table>
<script>
document.addEventListener('play', (e) => {{
  if (e.target.tagName !== 'AUDIO') return;
  document.querySelectorAll('audio').forEach((a) => {{ if (a !== e.target && !a.paused) a.pause(); }});
}}, true);
let abClean = null;
function playAB(refId, genId, btn) {{
  if (abClean) {{ abClean(); abClean = null; }}
  const r = document.getElementById(refId), g = document.getElementById(genId);
  if (!r || !g) return;
  const orig = btn.textContent;
  btn.classList.add('playing');
  btn.textContent = '▶ Ref...';
  const onEnd = () => {{
    btn.textContent = '▶ Gen...';
    g.currentTime = 0; g.play();
    const done = () => {{ btn.classList.remove('playing'); btn.textContent = orig; }};
    g.addEventListener('ended', done, {{ once: true }});
    g.addEventListener('pause', done, {{ once: true }});
  }};
  r.addEventListener('ended', onEnd, {{ once: true }});
  abClean = () => {{ r.removeEventListener('ended', onEnd); btn.classList.remove('playing'); btn.textContent = orig; }};
  r.currentTime = 0; r.play();
}}
function filterRows(mode) {{
  document.querySelectorAll('tbody tr').forEach(tr => {{
    if (mode === 'all') tr.style.display = '';
    else if (mode === 'flagged') tr.style.display = tr.dataset.flagged === '1' ? '' : 'none';
    else tr.style.display = tr.dataset.group === mode ? '' : 'none';
  }});
}}
</script></body></html>"""
    html_path.parent.mkdir(parents=True, exist_ok=True)
    html_path.write_text(page, encoding="utf-8")
    return html_path


def rebuild_reports(report_root: Path, step_summaries: list[tuple[int, dict[str, Any]]]) -> None:
    """Write ``ref_eval_log.jsonl`` (TensorBoard), ``ref_eval_trend.tsv``, and ``ref_eval_trend.png``."""
    step_summaries = sorted(step_summaries, key=lambda x: x[0])
    records = []
    for step, s in step_summaries:
        rec: dict[str, Any] = {"event": "ref_eval", "step": int(step)}
        for k in (
            "sim_o", "sim_gain", "asr_err", "asr_err_ref", "prompt_leak", "prompt_leak_rate",
            "dnsmos_ovr", "dnsmos_sig", "dnsmos_bak", "dnsmos_p808", "emo_acc",
            "cross_emo_f0_span_st", "cross_emo_rms_span_db", "cross_emo_sim_o", "flagged_clips",
        ):
            if s.get(k) is not None:
                rec[k] = s[k]
        rec["sim_group"] = {
            g: v["sim_o"] for g, v in (s.get("by_group") or {}).items() if v.get("sim_o") is not None
        }
        rec["asr_group"] = {
            g: v["asr_err"] for g, v in (s.get("by_group") or {}).items() if v.get("asr_err") is not None
        }
        records.append(rec)
    write_jsonl(report_root / REF_EVAL_LOG, records)

    cols = [
        "step", "sim_o", "sim_gain", "asr_err_ref", "asr_err", "prompt_leak",
        "dnsmos_ovr", "cross_emo_f0_span_st", "cross_emo_rms_span_db", "emo_acc", "flagged_clips",
    ]
    lines = ["\t".join(cols)]
    for step, s in step_summaries:
        vals = [str(step)] + ["" if s.get(c) is None else str(s[c]) for c in cols[1:]]
        lines.append("\t".join(vals))
    (report_root / REF_EVAL_TREND).write_text("\n".join(lines) + "\n", encoding="utf-8")
    _plot_trend(report_root, step_summaries)


def _plot_trend(report_root: Path, step_summaries: list[tuple[int, dict[str, Any]]]) -> Path | None:
    if not step_summaries:
        return None
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None

    steps = [s for s, _ in step_summaries]
    marker = {"marker": "o", "markersize": 4} if len(steps) <= 30 else {}
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), sharex=True)

    def series(key: str) -> list[float]:
        return [float(d[key]) if d.get(key) is not None else float("nan") for _, d in step_summaries]

    # Panel 1: SIM-o & SIM-gain
    ax = axes[0, 0]
    ax.plot(steps, series("sim_o"), label="SIM-o (all ref)", lw=2.0, **marker)
    ax.plot(steps, series("cross_emo_sim_o"), label="SIM-o (cross-emo)", lw=1.6, ls="--", **marker)
    ax.plot(steps, series("sim_gain"), label="ΔSIM gain", lw=1.4, ls=":", **marker)
    ax.set_title("Speaker Similarity (higher is better)")
    ax.set_ylabel("cosine")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

    # Panel 2: ASR err & Prompt Leak
    ax = axes[0, 1]
    ax.plot(steps, series("asr_err_ref"), label="ASR err (ref)", lw=2.0, **marker)
    ax.plot(steps, series("asr_err"), label="ASR err (all)", lw=1.6, ls="--", **marker)
    ax.plot(steps, series("prompt_leak"), label="Prompt Leak", lw=1.6, ls="-.", **marker)
    ax.set_title("Intelligibility & Reference Leakage (lower is better)")
    ax.set_ylim(bottom=0)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

    # Panel 3: DNSMOS
    ax = axes[1, 0]
    ax.plot(steps, series("dnsmos_ovr"), label="DNSMOS OVRL", lw=2.0, **marker)
    ax.plot(steps, series("dnsmos_sig"), label="SIG", lw=1.4, ls="--", **marker)
    ax.plot(steps, series("dnsmos_bak"), label="BAK", lw=1.4, ls=":", **marker)
    ax.set_title("Audio Quality · DNSMOS (higher is better)")
    ax.set_xlabel("step")
    ax.set_ylabel("MOS")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

    # Panel 4: Cross-Emotion Prosody Span
    ax = axes[1, 1]
    ax.plot(steps, series("cross_emo_f0_span_st"), label="F0 span (semitones)", lw=2.0, **marker)
    ax.plot(steps, series("cross_emo_rms_span_db"), label="RMS span (dB)", lw=1.6, ls="--", **marker)
    ax.set_title("Cross-Emotion Disentanglement Span (same ref, diff emo)")
    ax.set_xlabel("step")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

    fig.suptitle(f"Chrome Ref+Emo Preview Diagnostics · {report_root.name}", fontsize=13)
    fig.tight_layout()
    out = report_root / REF_EVAL_PLOT
    fig.savefig(out, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return out


def format_summary(s: dict[str, Any]) -> str:
    def f(k: str, d: int = 3) -> str:
        v = s.get(k)
        return "-" if v is None else f"{v:.{d}f}"

    return (
        f"[ref_eval] step {s['step']}: clips={s['clips']} (ref={s['ref_clips']}) "
        f"sim_o={f('sim_o')} d_sim={f('sim_gain')} asr_ref={f('asr_err_ref')} "
        f"leak={f('prompt_leak')} mos={f('dnsmos_ovr', 2)} "
        f"f0_span={f('cross_emo_f0_span_st', 2)}st rms_span={f('cross_emo_rms_span_db', 1)}dB "
        f"flagged={s.get('flagged_clips', 0)}"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", type=Path, help="run dir (<family>/<stamp>) or family dir (newest stamp)")
    parser.add_argument("--out-dir", type=Path, default=None, help="override output dir (useful if run dir is read-only)")
    parser.add_argument("--preview-set", type=Path, default=Path(DEFAULT_PREVIEW_SET))
    parser.add_argument("--steps", type=int, nargs="*", default=None)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--watch", action="store_true")
    parser.add_argument("--interval", type=float, default=120.0)
    parser.add_argument("--settle", type=float, default=60.0)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument(
        "--sv-backend",
        default="official",
        choices=("official", "hf_base"),
        help="official = Seed-TTS-Eval WavLM-Large+ECAPA (falls back to hf_base if ckpt missing)",
    )
    parser.add_argument(
        "--sv-ckpt",
        default=str(Path(__file__).resolve().parents[4] / "Seed-TTS-Eval" / "checkpoints" / "wavlm_large_finetune.pth"),
        help="path to official wavlm_large_finetune.pth checkpoint",
    )
    parser.add_argument("--sv-model", default=DEFAULT_SV_MODEL, help="HF/local WavLM-SV model (used with --sv-backend hf_base)")
    parser.add_argument("--dnsmos-dir", default=DEFAULT_DNSMOS_DIR, help="TorchScript DNSMOS asset dir (empty to disable)")
    parser.add_argument("--emo-model", default="", help="optional HF/local emotion classifier model")
    parser.add_argument("--no-sim", action="store_true")
    parser.add_argument("--no-dnsmos", action="store_true")
    parser.add_argument("--no-embed-audio", action="store_true", help="link relative wavs instead of embedding offline MP3")
    args = parser.parse_args(argv)

    run = resolve_run(resolve_path(args.run))
    report_root = resolve_path(args.out_dir) if args.out_dir else run
    report_root.mkdir(parents=True, exist_ok=True)
    fallback_set = resolve_path(args.preview_set) if args.preview_set else None
    device = torch.device(args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu")

    print(f"[ref_eval] run={run} report_root={report_root} device={device}", flush=True)

    sv_encoder: SpeakerEncoder | None = None
    dnsmos_scorer: TorchDnsMosScorer | None = None
    emo_classifier: EmotionClassifier | None = None
    models_loaded = False

    def ensure_models() -> None:
        nonlocal sv_encoder, dnsmos_scorer, emo_classifier, models_loaded
        if models_loaded:
            return
        models_loaded = True
        if not args.no_sim:
            try:
                ckpt_p = resolve_path(args.sv_ckpt) if args.sv_ckpt else None
                if args.sv_backend == "official" and ckpt_p is not None and ckpt_p.is_file():
                    sv_scripts = ckpt_p.parents[1] / "scripts"
                    if str(sv_scripts) not in sys.path:
                        sys.path.insert(0, str(sv_scripts))
                    from official_sv import OfficialWavLMLargeSV

                    print(f"[ref_eval] loading official Seed-TTS-Eval WavLM-Large+ECAPA: {ckpt_p}", flush=True)
                    sv_encoder = OfficialWavLMLargeSV(ckpt_p, device=device)
                elif args.sv_model:
                    print(f"[ref_eval] loading HF speaker encoder: {args.sv_model}", flush=True)
                    sv_encoder = SpeakerEncoder(args.sv_model, device)
            except Exception as exc:
                print(f"[ref_eval] WARN: speaker encoder unavailable ({type(exc).__name__}: {exc}); SIM-o skipped", flush=True)
        if not args.no_dnsmos and args.dnsmos_dir:
            try:
                d_dir = resolve_path(args.dnsmos_dir)
                if d_dir.is_dir():
                    dnsmos_scorer = TorchDnsMosScorer(d_dir, device)
                    print(f"[ref_eval] loaded TorchScript DNSMOS from {d_dir}", flush=True)
                else:
                    print(f"[ref_eval] WARN: DNSMOS dir missing ({d_dir}); DNSMOS skipped", flush=True)
            except Exception as exc:
                print(f"[ref_eval] WARN: DNSMOS unavailable ({type(exc).__name__}: {exc}); DNSMOS skipped", flush=True)
        if args.emo_model:
            try:
                print(f"[ref_eval] loading emotion classifier: {args.emo_model}", flush=True)
                emo_classifier = EmotionClassifier(args.emo_model, device)
            except Exception as exc:
                print(f"[ref_eval] WARN: emotion classifier unavailable ({type(exc).__name__}: {exc})", flush=True)

    wanted = set(args.steps) if args.steps else None
    forced: set[int] = set()

    while True:
        all_summaries: list[tuple[int, dict[str, Any]]] = []
        pending: list[Path] = []
        for folder in step_dirs(run):
            step = step_of(folder)
            if step is None or (wanted is not None and step not in wanted):
                continue
            step_out = folder if args.out_dir is None else (report_root / f"step_{step:07d}")
            redo = args.force and step not in forced
            if (step_out / SUMMARY).is_file() and not redo:
                all_summaries.append((step, json.loads((step_out / SUMMARY).read_text(encoding="utf-8"))))
                continue
            if args.watch and not settled(folder, args.settle):
                continue
            pending.append(folder)

        for folder in pending:
            ensure_models()
            step = step_of(folder) or 0
            step_out = folder if args.out_dir is None else (report_root / f"step_{step:07d}")
            step_out.mkdir(parents=True, exist_ok=True)
            ref_export_dir = (report_root / "ref") if args.out_dir is not None else (run / "samples" / "ref")
            t0 = time.perf_counter()
            rows, summary = evaluate_step(
                folder,
                fallback_preview_set=fallback_set,
                sv_encoder=sv_encoder,
                dnsmos_scorer=dnsmos_scorer,
                emo_classifier=emo_classifier,
                export_ref_dir=ref_export_dir,
            )
            write_jsonl(step_out / CLIP_ROWS, rows)
            (step_out / SUMMARY).write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            html_path = render_html_report(
                step, rows, summary, folder, report_root / f"review_step_{step:07d}.html", ref_export_dir,
                embed_audio=not args.no_embed_audio,
            )
            forced.add(step)
            all_summaries.append((step, summary))
            print(f"{format_summary(summary)} ({time.perf_counter() - t0:.1f}s) -> {html_path.name}", flush=True)

        if all_summaries:
            rebuild_reports(report_root, all_summaries)
        if not args.watch:
            return 0
        time.sleep(args.interval)


if __name__ == "__main__":
    sys.exit(main())
