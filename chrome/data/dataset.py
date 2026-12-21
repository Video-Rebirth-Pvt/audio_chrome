"""Worker side: one sampled row → a fixed-length 32 kHz stereo clip and its caption token ids."""

from __future__ import annotations

import fcntl
import math
import random
import re
from dataclasses import dataclass
from pathlib import Path

import torch
from torch.utils.data import Dataset

from chrome.data.audio_io import limit_peak, read_audio, read_audio_window, resample, to_stereo
from chrome.data.captions import NULL_CAPTION, caption_ids, load_caption_tokenizer
from chrome.data.index import SourceIndex, read_path_list
from chrome.data.silence import PAD_TAG, SilencePad
from chrome.paths import canonical_path_key, resolve_path
from chrome.spec import AudioSpec

REF_EMO_TAG = 0x52454645

_SPEECH_HEADER_RE = re.compile(r"(<d>)((?:\[[^\]]+\])+)(\s*)")
_BRACKET_TAG_RE = re.compile(r"\[([^\]]+)\]")

# Static speaker-identity tags (gender & age band) carried by ref_audio.
# Language/region slots ([English][English], [English][American], [Chinese][Mandarin], ...),
# emotion/style tags, and paralinguistic cues ([Whisper], [Sigh], ...) are strictly preserved.
SPEAKER_ATTR_TAGS: frozenset[str] = frozenset({
    # Gender
    "male", "female",
    # Age band
    "child", "teen", "young", "adult", "middle", "middle-aged", "senior", "elder", "elderly", "old",
})


def strip_speaker_attr_tags(caption: str) -> str:
    """Strip static speaker gender/age tags from ``<d>[...]`` headers.

    Preserves the unified ``[Language][Region/Dialect]`` schema (including ``[English][English]``),
    emotion/style tags, and paralinguistic events.
    """
    m = _SPEECH_HEADER_RE.search(caption)
    if not m:
        return caption
    kept: list[str] = []
    for raw_tag in _BRACKET_TAG_RE.findall(m.group(2)):
        if raw_tag.strip().lower() in SPEAKER_ATTR_TAGS:
            continue
        kept.append(f"[{raw_tag}]")
    header = "".join(kept)
    trailing_ws = m.group(3) if header else ""
    return caption[: m.start()] + m.group(1) + header + trailing_ws + caption[m.end() :]


_D_WRAP_RE = re.compile(r"(<d>)(.*?)(</d>)", re.DOTALL)
_SENT_END_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z\"'(\[])")
_ABBREV_RE = re.compile(r"(?:\b(?:no|op|st|mr|ms|mrs|dr|vs|eg|ie|etc|vol|pt|fig)|\b[a-z])\.$", re.IGNORECASE)


def shorten_non_speech_caption(caption: str, min_chars: int = 20) -> str:
    """Keep only the first core sentence of a non-speech (music/SFX) caption.

    Forces DiT to extract fine-grained acoustic timbre, room reverb, and mix texture from
    ``ref_audio`` rather than relying on redundant 600+ char acoustic essays, while matching
    real-world short user prompts. Speech captions (``[SPEECH]: ...``) are never modified.
    """
    if caption.lstrip().startswith("[SPEECH]"):
        return caption
    wrap = _D_WRAP_RE.search(caption)
    body = wrap.group(2).strip() if wrap else caption.strip()
    if len(body) <= min_chars:
        return caption
    short = None
    for m in _SENT_END_RE.finditer(body):
        if m.start() < min_chars:
            continue
        candidate = body[: m.start()].rstrip()
        if _ABBREV_RE.search(candidate):
            continue
        short = candidate
        break
    if not short or len(short) >= len(body):
        return caption
    if wrap:
        return caption[: wrap.start()] + wrap.group(1) + short + wrap.group(3) + caption[wrap.end() :]
    return short


@dataclass(frozen=True)
class RefAudioConfig:
    """Reference audio loading and 4-way condition dropout for zero-shot voice cloning."""

    enabled: bool = False
    min_seconds: int = 3
    max_seconds: int = 6
    p_both: float = 0.50
    p_text_only: float = 0.35
    p_ref_only: float = 0.05
    p_drop_both: float = 0.10
    attr_tag_drop_p: float = 0.0
    non_speech_short_caption_p: float = 0.0

    @classmethod
    def from_config(cls, cfg, eval_mode: bool = False) -> "RefAudioConfig | None":
        raw = cfg["data"]["loader"].get("ref_audio")
        if not raw or not bool(raw.get("enabled", False)):
            return None
        min_s = max(1, int(raw.get("min_seconds", 3)))
        max_s = max(min_s, int(raw.get("max_seconds", 6)))
        if eval_mode:
            return cls(enabled=True, min_seconds=min_s, max_seconds=max_s,
                       p_both=1.0, p_text_only=0.0, p_ref_only=0.0, p_drop_both=0.0,
                       attr_tag_drop_p=0.0, non_speech_short_caption_p=0.0)
        p_both = float(raw.get("p_both", 0.50))
        p_text = float(raw.get("p_text_only", 0.35))
        p_ref = float(raw.get("p_ref_only", 0.05))
        p_drop = float(raw.get("p_drop_both", max(0.0, 1.0 - p_both - p_text - p_ref)))
        attr_drop = float(raw.get("attr_tag_drop_p", 0.0))
        if not (0.0 <= attr_drop <= 1.0):
            raise ValueError(f"ref_audio.attr_tag_drop_p must be in [0, 1], got {attr_drop}")
        short_cap_p = float(raw.get("non_speech_short_caption_p", 0.0))
        if not (0.0 <= short_cap_p <= 1.0):
            raise ValueError(f"ref_audio.non_speech_short_caption_p must be in [0, 1], got {short_cap_p}")
        total = p_both + p_text + p_ref + p_drop
        if total <= 0:
            raise ValueError("ref_audio dropout probabilities must sum to > 0")
        return cls(
            enabled=True,
            min_seconds=min_s,
            max_seconds=max_s,
            p_both=p_both / total,
            p_text_only=p_text / total,
            p_ref_only=p_ref / total,
            p_drop_both=p_drop / total,
            attr_tag_drop_p=attr_drop,
            non_speech_short_caption_p=short_cap_p,
        )

    def clip_seconds(self, ref_duration: float) -> int:
        if ref_duration < self.min_seconds - 1e-3:
            return 0
        return int(min(self.max_seconds, max(self.min_seconds, int(math.floor(ref_duration + 1e-6)))))


@dataclass(frozen=True)
class EmotionCaptionConfig:
    """Granularity sampling over (plain, coarse [Emotion], [Emotion][Style: ...]) captions."""

    enabled: bool = False
    p_plain: float = 0.35
    p_coarse: float = 0.35
    p_style: float = 0.30

    @classmethod
    def from_config(cls, cfg, eval_mode: bool = False) -> "EmotionCaptionConfig | None":
        raw = cfg["data"]["loader"].get("emotion_caption")
        if not raw or not bool(raw.get("enabled", False)):
            return None
        if eval_mode:
            return cls(enabled=True, p_plain=0.0, p_coarse=1.0, p_style=0.0)
        p_plain = float(raw.get("p_plain", 0.35))
        p_coarse = float(raw.get("p_coarse", 0.35))
        p_style = float(raw.get("p_style", 0.30))
        total = p_plain + p_coarse + p_style
        if total <= 0:
            raise ValueError("emotion_caption probabilities must sum to > 0")
        return cls(enabled=True, p_plain=p_plain / total, p_coarse=p_coarse / total, p_style=p_style / total)

    def pick(self, plain: str, coarse: str, style: str, rng: random.Random) -> str:
        u = rng.random()
        if u < self.p_plain:
            return plain
        if u < self.p_plain + self.p_coarse:
            return coarse or plain
        return style or coarse or plain


def select_active_window(
    waveform: torch.Tensor,
    target_samples: int,
    sample_rate: int,
    rng: random.Random | None = None,
    random_choice: bool = True,
    min_active_frac: float = 0.25,
) -> torch.Tensor | None:
    """Select a ``target_samples`` window rich in active speech via 100 ms frame RMS.

    Prevents random cropping from landing on long dramatic pauses/silence in 10–30 s clips.
    Returns ``None`` if the clip contains no usable active speech.
    """
    n = waveform.shape[-1]
    if n <= target_samples:
        rms = float(waveform.pow(2).mean().sqrt().item())
        if rms < 1e-4:
            return None
        if n < target_samples:
            return torch.nn.functional.pad(waveform, (0, target_samples - n))
        return waveform

    frame = max(1, sample_rate // 10)  # 100 ms hop
    n_frames = n // frame
    win_frames = max(1, target_samples // frame)
    if n_frames <= win_frames:
        return waveform[:, :target_samples]

    frame_rms = waveform[:, : n_frames * frame].pow(2).mean(dim=0).view(n_frames, frame).mean(dim=-1).sqrt()
    peak_rms = float(frame_rms.max().item())
    if peak_rms < 1e-4:
        return None
    thresh = max(1e-3, 0.12 * peak_rms)
    active = (frame_rms >= thresh).float()
    cs = torch.cat([torch.zeros(1, dtype=active.dtype), active.cumsum(0)])
    win_active = (cs[win_frames:] - cs[:-win_frames]) / float(win_frames)
    best = float(win_active.max().item())
    if best < min_active_frac:
        return None

    if random_choice and rng is not None:
        floor = max(0.70, best - 0.08) if best >= 0.70 else max(min_active_frac, best - 0.05)
        cands = torch.nonzero(win_active >= floor, as_tuple=False).squeeze(-1).tolist()
        chosen = int(rng.choice(cands)) if cands else int(win_active.argmax().item())
    else:
        chosen = int(win_active.argmax().item())
    start = min(chosen * frame, n - target_samples)
    return waveform[:, start : start + target_samples]


class BadAudioList:
    """Undecodable paths, appended by any worker under a file lock and skipped from then on."""

    def __init__(self, path: str | Path, extra: list[str | Path] = ()):
        self.path = resolve_path(path)
        self.extra = [resolve_path(p) for p in extra]
        self._known: set[str] | None = None

    @property
    def known(self) -> set[str]:
        if self._known is None:
            self._known = set()
            for path in [self.path, *self.extra]:
                self._known |= {canonical_path_key(p) for p in read_path_list(path)}
        return self._known

    def contains(self, audio: str) -> bool:
        return canonical_path_key(audio) in self.known

    def add(self, audio: str, reason: str) -> None:
        self.known.add(canonical_path_key(audio))
        self.path.parent.mkdir(parents=True, exist_ok=True)
        reason = " ".join(str(reason).split())[:300]
        with self.path.open("a", encoding="utf-8") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            handle.write(f"{audio}\t{reason}\n")
            fcntl.flock(handle, fcntl.LOCK_UN)
        print(f"[data] bad audio {audio}: {reason}", flush=True)


class T2ADataset(Dataset):
    """Indexed by ``(batch_id, source, row, sample_seed)`` from the batch samplers.

    The window start and the caption dropout come from ``sample_seed``, so a resumed run reproduces them.
    A clip that fails to decode is recorded and replaced by a random train row of the same source. A fifth
    item field (silence padding) lengthens the clip by that many seconds of silence around its audio.
    """

    def __init__(
        self,
        indexes: list[SourceIndex],
        spec: AudioSpec,
        tokenizer_dir: str,
        bad_audio: BadAudioList,
        cfg_drop: float = 0.0,
        peak: float | None = 0.95,
        crop: str = "random",
        retries: int = 8,
        silence_pad: SilencePad | None = None,
        ref_audio: RefAudioConfig | None = None,
        emotion_caption: EmotionCaptionConfig | None = None,
    ):
        if crop not in ("random", "center", "start"):
            raise ValueError(f"crop must be random|center|start, got {crop}")
        self.indexes = indexes
        self.spec = spec
        self.tokenizer_dir = str(tokenizer_dir)
        self.bad_audio = bad_audio
        self.cfg_drop = float(cfg_drop)
        self.peak = peak
        self.crop = crop
        self.retries = int(retries)
        self.silence_pad = silence_pad
        self.ref_audio = ref_audio if (ref_audio is not None and ref_audio.enabled) else None
        self.emotion_caption = (
            emotion_caption if (emotion_caption is not None and emotion_caption.enabled) else None
        )
        self._tokenizer = None

    def __len__(self) -> int:
        return sum(len(index) for index in self.indexes)

    @property
    def tokenizer(self):
        if self._tokenizer is None:
            self._tokenizer = load_caption_tokenizer(self.tokenizer_dir)
        return self._tokenizer

    def load_clip(self, path: str, duration: float, seconds: int, rng: random.Random) -> tuple[torch.Tensor, int]:
        """[2, seconds·sr] and the number of real (unpadded) samples."""
        rate = self.spec.sample_rate
        target = seconds * rate
        if duration > seconds + 1e-3:
            span = duration - seconds
            start = {"random": rng.uniform(0.0, span), "center": span / 2, "start": 0.0}[self.crop]
            waveform, file_rate = read_audio_window(path, start, seconds)
        else:
            waveform, file_rate = read_audio(path)
        waveform = resample(to_stereo(waveform), file_rate, rate)
        valid = min(waveform.shape[-1], target)
        if valid < self.spec.hop_length:
            raise RuntimeError(f"decoded only {waveform.shape[-1]} samples")
        if waveform.shape[-1] >= target:
            waveform = waveform[:, :target]
        else:
            waveform = torch.nn.functional.pad(waveform, (0, target - waveform.shape[-1]))
        return limit_peak(waveform, self.peak).contiguous(), valid

    def load_ref_clip(
        self,
        path: str,
        duration: float,
        seconds: int,
        rng: random.Random,
        ref_start: float = 0.0,
        ref_end: float = 0.0,
    ) -> torch.Tensor | None:
        """Load a clean reference clip [2, seconds·sr] using energy-aware active-speech windowing.

        When ``ref_end > ref_start`` (e.g. a validated ``pure_span`` from ``speaker_purity.py``),
        decoding and active-window selection stay strictly inside ``[ref_start, ref_end]`` so long
        multi-speaker / BGM clips never bleed into the cropped reference window.
        Returns ``None`` if the clip has no active speech.
        """
        rate = self.spec.sample_rate
        target = int(seconds) * rate
        if ref_end > ref_start + 1e-3:
            span_dur = ref_end - ref_start
            if span_dur > 24.0:
                offset = rng.uniform(0.0, span_dur - 24.0) if self.crop == "random" else (span_dur - 24.0) / 2.0
                waveform, file_rate = read_audio_window(path, ref_start + offset, 24.0)
            else:
                waveform, file_rate = read_audio_window(path, ref_start, span_dur)
        elif duration > 35.0:
            # Single-read fast path: read full clip if <= 35 s, else a generous 24 s span.
            span = max(0.0, duration - 24.0)
            start = rng.uniform(0.0, span) if self.crop == "random" else span / 2.0
            waveform, file_rate = read_audio_window(path, start, 24.0)
        else:
            waveform, file_rate = read_audio(path)
        waveform = resample(to_stereo(waveform), file_rate, rate)
        if waveform.shape[-1] < self.spec.hop_length:
            raise RuntimeError(f"decoded only {waveform.shape[-1]} samples")
        selected = select_active_window(
            waveform, target, rate, rng=rng, random_choice=(self.crop == "random")
        )
        if selected is None:
            return None
        return limit_peak(selected, self.peak).contiguous()

    def __getitem__(self, item: tuple[int, ...]) -> dict:
        batch_id, source, row, seed = item[:4]
        extra = int(item[4]) if len(item) > 4 else 0
        rng = random.Random(seed)
        index = self.indexes[source]
        errors = []
        for _ in range(self.retries):
            path, caption, duration = index.row(row)
            seconds = int(index.seconds[row])
            if not self.bad_audio.contains(path):
                try:
                    waveform, valid = self.load_clip(path, duration, seconds, rng)
                    break
                except Exception as exc:
                    errors.append(f"{path}: {exc}")
                    self.bad_audio.add(path, str(exc))
            row = self._replacement(index, rng)
        else:
            raise RuntimeError(f"{index.name}: {self.retries} clips failed to decode; " + " | ".join(errors[:3]))

        cond_rng = random.Random(seed ^ REF_EMO_TAG) if (self.ref_audio or self.emotion_caption) else None
        if self.emotion_caption is not None and (index.has_caption_emo or index.has_caption_emo_style):
            plain, coarse, style = index.caption_variants(row)
            caption = self.emotion_caption.pick(plain, coarse, style, cond_rng)

        ref_wave: torch.Tensor | None = None
        ref_seconds = 0
        use_ref_branch = False
        if self.ref_audio is not None and index.has_ref:
            ref_path, ref_dur = index.ref_row(row)
            ref_start, ref_end = index.ref_span(row)
            eff_ref_dur = (ref_end - ref_start) if (ref_end > ref_start + 1e-3) else ref_dur
            cand_sec = self.ref_audio.clip_seconds(eff_ref_dur) if ref_path else 0
            if ref_path and cand_sec > 0 and not self.bad_audio.contains(ref_path):
                use_ref_branch = True
                u = cond_rng.random()
                if u < self.ref_audio.p_both:
                    dropped, want_ref = False, True
                elif u < self.ref_audio.p_both + self.ref_audio.p_text_only:
                    dropped, want_ref = False, False
                elif u < self.ref_audio.p_both + self.ref_audio.p_text_only + self.ref_audio.p_ref_only:
                    dropped, want_ref = True, True
                else:
                    dropped, want_ref = True, False
                if want_ref:
                    try:
                        ref_wave = self.load_ref_clip(
                            ref_path, ref_dur, cand_sec, cond_rng, ref_start=ref_start, ref_end=ref_end
                        )
                        ref_seconds = cand_sec if ref_wave is not None else 0
                    except Exception as exc:
                        self.bad_audio.add(ref_path, str(exc))
                        ref_wave, ref_seconds = None, 0
                if ref_wave is not None and not dropped:
                    if caption.lstrip().startswith("[SPEECH]"):
                        if (
                            self.ref_audio.attr_tag_drop_p > 0.0
                            and cond_rng.random() < self.ref_audio.attr_tag_drop_p
                        ):
                            caption = strip_speaker_attr_tags(caption)
                    else:
                        if (
                            self.ref_audio.non_speech_short_caption_p > 0.0
                            and cond_rng.random() < self.ref_audio.non_speech_short_caption_p
                        ):
                            caption = shorten_non_speech_caption(caption)
        if not use_ref_branch:
            dropped = rng.random() < self.cfg_drop

        ids = caption_ids(self.tokenizer, NULL_CAPTION if dropped else caption)
        extra = min(extra, self.silence_pad.cap(seconds)) if self.silence_pad is not None else 0
        if extra:
            # cap() again: a replacement row may be longer than the one the batch budgeted for.
            waveform, _ = self.silence_pad.place(waveform, valid, extra, self.spec.sample_rate,
                                                 random.Random(seed ^ PAD_TAG))
        return {
            "batch_id": batch_id,
            "wave": waveform,
            "ref_wave": ref_wave,
            "ref_seconds": ref_seconds,
            "seconds": seconds + extra,
            "silence_seconds": extra,
            "valid_samples": valid,
            "input_ids": torch.tensor(ids, dtype=torch.long),
            "cfg_dropped": dropped,
            "source": source,
            "row": row,
            "caption": caption,
            "path": path,
        }

    @staticmethod
    def _replacement(index: SourceIndex, rng: random.Random) -> int:
        for _ in range(64):
            row = rng.randrange(len(index))
            if not index.holdout[row]:
                return row
        return row
