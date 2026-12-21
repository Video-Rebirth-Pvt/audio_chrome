#!/usr/bin/env python3
"""Prepare emotion-tagged + reference-audio paired JSONL manifests for Stage-2 Chrome-10B training.

Outputs under ``outputs/data/ref_emo_chrome/`` (configurable via ``--out-dir``):
  - ``cot_zh.jsonl`` / ``cot_en.jsonl``: CoT-TTS HQ with standardized coarse ``[Emotion]`` tags
    (``resp_emo``), bilingual ``[Emotion][Style: ...]`` tags (``resp_emo_style``), and validated
    cross-utterance reference audio fields (``ref_path``, ``ref_duration``).
  - ``hifitts2_ref.jsonl`` (optional ``--with-hifitts2``): strict HiFi-TTS-2 rows paired with another
    same-speaker 3–10 s clip as ``ref_path`` / ``ref_duration``.
  - ``zhizhou_ref.jsonl`` (optional ``--with-zhizhou``): strict Zhizhou rows paired with another
    same-(session_id, speaker) 3–10 s clip as ``ref_path`` / ``ref_duration``.
  - ``cv_en_ref.jsonl`` (optional ``--with-cv-en``): CommonVoice 26.0 English paired by ``client_id``
    from official TSV metadata (~46k natural multi-accent speakers).
  - ``music_ref.jsonl`` (optional ``--with-music``): cleaned music tracks paired with a nearby
    non-overlapping sibling ``_slice_<k>`` from the same track.
  - ``freesound_ref.jsonl`` (optional ``--with-freesound``): FreeSound recordings paired with a
    non-overlapping sibling ``_frame_<t0>_<t1>`` from the same recording.

Executable commands:
  bash scripts/data/prepare_ref_emo.sh
  bash scripts/data/prepare_ref_emo.sh --with-hifitts2 --with-zhizhou
  bash scripts/data/prepare_ref_emo.sh --skip-cot --with-music --with-freesound --with-cv-en
  source scripts/env.sh && "${PYTHON}" scripts/data/prepare_ref_emo.py --limit 5000 --out-dir /tmp/ref_emo_test
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

from chrome.paths import canonical_path_key, resolve_path

# Header pattern for standard Chrome-10B speech captions:
#   "[SPEECH]: <d>[Chinese][Mandarin] text</d>"
#   "[SPEECH]: <d>[English] text</d>"
_HEADER_RE = re.compile(r"^(\[SPEECH\]:\s*<d>(?:\[[^\]]+\])+)\s*(.*)$", re.DOTALL)

# Ordered coarse emotion taxonomy (14 classes). Earlier rules win on multi-cue ambiguity.
_COARSE_RULES: list[tuple[str, tuple[str, ...]]] = [
    ("Sarcastic", ("讽刺", "嘲讽", "冷笑", "调侃", "挖苦", "阴阳怪气", "讥讽", "戏谑", "嘲笑", "讥笑")),
    ("Angry", ("愤怒", "生气", "恼怒", "怒斥", "暴怒", "气愤", "发火", "指责", "质问", "斥责", "严厉", "不耐烦", "愤慨", "怒火", "咆哮", "叱责")),
    ("Disgusted", ("厌恶", "嫌弃", "恶心", "鄙夷", "鄙视", "轻蔑", "反感", "不屑", "憎恶", "唾弃")),
    ("Fearful", ("害怕", "恐惧", "惊恐", "惊慌", "畏惧", "胆怯", "恐慌", "慌张", "吓坏", "颤抖", "战栗")),
    ("Surprised", ("惊讶", "吃惊", "震惊", "惊愕", "意外", "诧异", "愕然", "不可置信", "惊奇", "惊叹")),
    ("Anxious", ("焦虑", "紧张", "担忧", "担心", "焦急", "焦躁", "不安", "忐忑", "惶恐", "着急", "忧虑", "急切", "慌乱", "忧心")),
    ("Disappointed", ("失望", "无奈", "叹息", "遗憾", "失落", "灰心", "泄气", "心灰意冷", "苦笑", "勉强", "惋惜")),
    ("Sad", ("伤心", "悲伤", "难过", "伤感", "哀伤", "哭泣", "哽咽", "悲痛", "凄凉", "心碎", "委屈", "痛苦", "沮丧", "绝望", "低落", "哀求", "凄惨", "悲凉")),
    ("Excited", ("兴奋", "激动", "振奋", "狂喜", "欢呼", "亢奋", "热情", "热血", "欣喜若狂", "激昂")),
    ("Happy", ("高兴", "开心", "愉快", "喜悦", "欢喜", "欣慰", "满意", "愉悦", "赞叹", "欣赏", "轻松", "欣喜", "微笑", "欢快", "乐观", "得意", "自豪")),
    ("Tender", ("温柔", "体贴", "关怀", "关切", "怜惜", "柔和", "安抚", "安慰", "亲切", "慈爱", "深情", "温和", "暖心", "宠溺", "轻柔", "柔情")),
    ("Serious", ("严肃", "认真", "坚定", "庄重", "郑重", "沉重", "凝重", "审慎", "谨慎", "警告", "提醒", "坚决", "恳切", "诚恳", "果断", "严正")),
    ("Calm", ("平静", "冷静", "淡定", "镇定", "从容", "平淡", "沉稳", "舒缓", "释然", "放松", "平和", "坦然", "安详")),
]

# Bilingual style phrase / cue translation dictionary so English captions never leak Chinese characters.
_ZH_TO_EN_EXACT: dict[str, str] = {
    "愤怒": "angry",
    "生气": "angry",
    "愤怒指责": "angry accusation",
    "愤怒质问": "angry questioning",
    "愤怒与失望": "angry and disappointed",
    "严厉批评": "stern criticism",
    "不耐烦": "impatient",
    "失望": "disappointed",
    "无奈": "helpless",
    "无奈失望": "helpless disappointment",
    "无奈回应": "helpless response",
    "无奈陈述": "helpless statement",
    "无奈叹息": "helpless sigh",
    "无奈接受": "reluctant acceptance",
    "略带无奈": "slightly helpless",
    "略带惊讶": "slightly surprised",
    "感到惊讶": "surprised",
    "惊讶": "surprised",
    "震惊": "shocked",
    "焦虑不安": "anxious and uneasy",
    "紧张焦虑": "tense and anxious",
    "担忧": "worried",
    "略带担忧": "slightly worried",
    "略带紧张": "slightly tense",
    "略带伤感": "slightly melancholic",
    "悲伤": "sad",
    "伤心": "sad",
    "伤感": "melancholic",
    "带有讽刺": "sarcastic tone",
    "带有讽刺的语气": "sarcastic tone",
    "讽刺": "sarcastic",
    "嘲讽": "mocking",
    "严肃认真": "serious and earnest",
    "坚定且有责任感": "firm and responsible",
    "坚定": "firm and determined",
    "强作镇定": "forcing composure",
    "冷静": "calm",
    "平静": "calm",
    "释然": "relieved",
    "试探询问": "tentative inquiry",
    "试探追问": "probing question",
    "谨慎的高兴": "cautious joy",
    "愉快地分享": "cheerful sharing",
    "愉快": "cheerful",
    "高兴": "happy",
    "开心": "happy",
    "兴奋": "excited",
    "激动": "excited",
    "体贴关怀": "caring and gentle",
    "温柔安慰": "gentle comfort",
    "欣赏赞叹": "admiring praise",
    "恐惧": "fearful",
    "害怕": "afraid",
    "厌恶": "disgusted",
    "嫌弃": "disdainful",
    "委屈": "aggrieved",
}

_ZH_TO_EN_CUES: list[tuple[str, str]] = [
    ("讽刺", "sarcastic"),
    ("嘲讽", "mocking"),
    ("质问", "questioning"),
    ("指责", "accusing"),
    ("批评", "critical"),
    ("愤怒", "angry"),
    ("生气", "angry"),
    ("严厉", "stern"),
    ("不耐烦", "impatient"),
    ("失望", "disappointed"),
    ("无奈", "helpless"),
    ("叹息", "sighing"),
    ("伤感", "melancholic"),
    ("悲伤", "sad"),
    ("伤心", "sad"),
    ("痛苦", "pained"),
    ("委屈", "aggrieved"),
    ("绝望", "desperate"),
    ("焦虑", "anxious"),
    ("紧张", "tense"),
    ("担忧", "worried"),
    ("担心", "worried"),
    ("不安", "uneasy"),
    ("急切", "urgent"),
    ("惊讶", "surprised"),
    ("吃惊", "surprised"),
    ("震惊", "shocked"),
    ("害怕", "afraid"),
    ("恐惧", "fearful"),
    ("惊慌", "panicked"),
    ("厌恶", "disgusted"),
    ("嫌弃", "disdainful"),
    ("轻蔑", "contemptuous"),
    ("兴奋", "excited"),
    ("激动", "excited"),
    ("高兴", "happy"),
    ("开心", "happy"),
    ("愉快", "cheerful"),
    ("欣慰", "relieved"),
    ("释然", "relieved"),
    ("温柔", "gentle"),
    ("体贴", "caring"),
    ("关怀", "caring"),
    ("安慰", "comforting"),
    ("严肃", "serious"),
    ("认真", "earnest"),
    ("坚定", "firm"),
    ("谨慎", "cautious"),
    ("冷静", "calm"),
    ("镇定", "composed"),
    ("平静", "calm"),
    ("试探", "tentative"),
    ("赞叹", "admiring"),
    ("轻松", "relaxed"),
    ("自信", "confident"),
]


def map_coarse_emotion(
    emo_hits: list[str] | None,
    emotion_tag: str | None,
    emo_v: str | None = None,
    emo_a: int | float | None = None,
) -> str:
    """Map CoT-TTS emotion fields into one of 14 standardized English coarse labels."""
    hits = [str(x).strip() for x in (emo_hits or []) if x]
    tag = str(emotion_tag or "").strip()
    haystack = " ".join(hits) + " " + tag
    if haystack.strip():
        for label, cues in _COARSE_RULES:
            if any(c in haystack for c in cues):
                return label
    # Valence / arousal fallback when lexical rules do not match.
    v = str(emo_v or "").lower()
    a = 0 if emo_a is None else int(emo_a)
    if v == "pos":
        return "Excited" if a >= 2 else ("Happy" if a >= 0 else "Calm")
    if v == "neg":
        return "Angry" if a >= 1 else ("Sad" if a <= -1 else "Disappointed")
    return "Neutral"


def style_for_language(emotion_tag: str | None, emo_hits: list[str] | None, language: str) -> str:
    """Return a language-appropriate style phrase (Chinese for zh, clean English for en)."""
    tag = str(emotion_tag or "").strip()
    if not tag:
        return ""
    if language == "zh":
        # Keep concise natural Chinese style description (strip stray brackets).
        clean = tag.replace("[", "").replace("]", "").strip()
        return clean[:24]
    # English: translate exact match or compose from clean English cues; never emit Chinese chars.
    if tag in _ZH_TO_EN_EXACT:
        return _ZH_TO_EN_EXACT[tag]
    if all(ord(ch) < 128 for ch in tag):
        return tag.replace("[", "").replace("]", "").strip()[:40]
    src = tag + " " + " ".join(str(x) for x in (emo_hits or []))
    found: list[str] = []
    for zh_cue, en_word in _ZH_TO_EN_CUES:
        if zh_cue in src and en_word not in found:
            found.append(en_word)
        if len(found) >= 2:
            break
    if not found:
        return ""
    prefix = "slightly " if ("略带" in tag or "微" in tag) and len(found) == 1 else ""
    return prefix + (" and ".join(found))


def inject_emotion_tags(resp: str, coarse: str, style: str = "") -> tuple[str, str]:
    """Insert ``[Emotion]`` and optional ``[Style: ...]`` right after ``[SPEECH]: <d>[Lang]...``."""
    m = _HEADER_RE.match(resp.strip())
    if not m:
        return resp, resp
    header, body = m.group(1), m.group(2)
    emo_tag = f"[{coarse}]"
    resp_emo = f"{header}{emo_tag} {body}"
    if style:
        resp_style = f"{header}{emo_tag}[Style: {style}] {body}"
    else:
        resp_style = resp_emo
    return resp_emo, resp_style


def extract_cot_ref(
    row: dict,
    min_sim: float = 0.55,
    min_ref_dur: float = 3.0,
    min_ref_active_ratio: float = 0.70,
    strict_ref_ok: bool = False,
) -> tuple[str, float]:
    """Return validated ``(ref_path, ref_duration)`` for a CoT-TTS row, or ``("", 0.0)``."""
    ref = str(row.get("ref_audio_filepath") or "").strip()
    path = str(row.get("path") or "").strip()
    if not ref or not path or canonical_path_key(ref) == canonical_path_key(path):
        return "", 0.0
    check = row.get("ref_audio_check") or {}
    if check.get("is_self_ref"):
        return "", 0.0
    if check.get("ref_global_speaker_match") is False:
        return "", 0.0
    if check.get("ref_lang_match") is False:
        return "", 0.0
    if strict_ref_ok and check.get("ref_flag") != "ref_ok":
        return "", 0.0
    sim = row.get("best_ref_similarity")
    if sim is None or float(sim) < min_sim:
        return "", 0.0
    ref_dur = check.get("ref_duration")
    if ref_dur is None or float(ref_dur) < min_ref_dur:
        return "", 0.0
    ref_dur_f = float(ref_dur)
    ref_active = check.get("ref_active_duration")
    if min_ref_active_ratio > 0 and ref_active is not None:
        if float(ref_active) / max(ref_dur_f, 1e-6) < min_ref_active_ratio:
            return "", 0.0
    return canonical_path_key(ref), ref_dur_f


def process_cot_tts(
    src_path: Path,
    dst_path: Path,
    language: str,
    min_sim: float = 0.55,
    min_ref_dur: float = 3.0,
    min_ref_active_ratio: float = 0.70,
    strict_ref_ok: bool = False,
    limit: int = 0,
) -> dict:
    started = time.monotonic()
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dst_path.with_suffix(".jsonl.partial")
    total = kept_ref = shift_ref = with_style = 0
    coarse_counts: Counter = Counter()

    with src_path.open("r", encoding="utf-8") as fin, tmp_path.open("w", encoding="utf-8") as fout:
        for line in fin:
            if not line.strip():
                continue
            row = json.loads(line)
            total += 1
            resp = str(row.get("resp") or "").strip()
            coarse = map_coarse_emotion(
                row.get("emo_hits"), row.get("emotion_tag"), row.get("emo_v"), row.get("emo_a")
            )
            style = style_for_language(row.get("emotion_tag"), row.get("emo_hits"), language)
            resp_emo, resp_emo_style = inject_emotion_tags(resp, coarse, style)
            ref_path, ref_dur = extract_cot_ref(
                row,
                min_sim=min_sim,
                min_ref_dur=min_ref_dur,
                min_ref_active_ratio=min_ref_active_ratio,
                strict_ref_ok=strict_ref_ok,
            )

            coarse_counts[coarse] += 1
            if style:
                with_style += 1
            if ref_path:
                kept_ref += 1
                if row.get("emo_dynamics") == "shift":
                    shift_ref += 1

            out = dict(row)
            out["emotion_coarse"] = coarse
            out["emotion_style"] = style
            out["resp_emo"] = resp_emo
            out["resp_emo_style"] = resp_emo_style
            out["ref_path"] = ref_path
            out["ref_duration"] = ref_dur
            fout.write(json.dumps(out, ensure_ascii=False) + "\n")
            if limit and total >= limit:
                break

    tmp_path.replace(dst_path)
    return {
        "source": src_path.name,
        "output": str(dst_path),
        "rows": total,
        "with_ref": kept_ref,
        "with_shift_ref": shift_ref,
        "with_style": with_style,
        "coarse_top10": coarse_counts.most_common(10),
        "seconds": round(time.monotonic() - started, 1),
    }


def _pick_partner(pool: list[tuple[str, float]], self_path: str, seed_key: str) -> tuple[str, float]:
    """Deterministically pick a different utterance from the same speaker's pool (preferring 3–8 s)."""
    if len(pool) < 2:
        return "", 0.0
    h = int(hashlib.blake2b(seed_key.encode("utf-8"), digest_size=8).hexdigest(), 16)
    n = len(pool)
    start = h % n
    for offset in range(n):
        cand_path, cand_dur = pool[(start + offset) % n]
        if cand_path != self_path:
            return cand_path, cand_dur
    return "", 0.0


def pair_same_speaker_jsonl(
    src_paths: list[Path],
    dst_path: Path,
    speaker_fn,
    duration_key: str,
    filter_fn,
    min_ref_dur: float = 3.0,
    max_ref_dur: float = 10.0,
    limit: int = 0,
    emit_speaker_key: str | None = None,
    max_per_speaker: int = 0,
) -> dict:
    """Two-pass deterministic cross-utterance pairing by speaker key for HiFi-TTS-2 / Zhizhou / CommonVoice."""
    started = time.monotonic()
    # Pass 1: collect candidate reference clips per speaker (min_ref_dur..max_ref_dur)
    pools: dict[str, list[tuple[str, float]]] = defaultdict(list)
    scanned = passed = 0
    for sp in src_paths:
        with sp.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                scanned += 1
                if not filter_fn(row):
                    continue
                passed += 1
                spk = speaker_fn(row)
                dur = float(row.get(duration_key) or 0.0)
                p = str(row.get("path") or "").strip()
                if spk and p and min_ref_dur <= dur <= max_ref_dur:
                    # Cap pool per speaker to keep memory bounded on mega-speakers.
                    if len(pools[spk]) < 64:
                        pools[spk].append((canonical_path_key(p), dur))
                if limit and scanned >= limit:
                    break
        if limit and scanned >= limit:
            break

    # Pass 2: emit paired rows (optionally capping mega-speakers for voice diversity)
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dst_path.with_suffix(".jsonl.partial")
    written = paired = capped_skipped = 0
    emitted_per_spk: Counter[str] = Counter()
    seen = 0
    with tmp_path.open("w", encoding="utf-8") as fout:
        for sp in src_paths:
            with sp.open("r", encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    seen += 1
                    if not filter_fn(row):
                        if limit and seen >= limit:
                            break
                        continue
                    spk = speaker_fn(row)
                    if max_per_speaker > 0 and spk:
                        if emitted_per_spk[spk] >= max_per_speaker:
                            capped_skipped += 1
                            if limit and seen >= limit:
                                break
                            continue
                        emitted_per_spk[spk] += 1
                    p = canonical_path_key(str(row.get("path") or "").strip())
                    ref_path, ref_dur = _pick_partner(pools.get(spk, []), p, p) if spk else ("", 0.0)
                    out = dict(row)
                    if emit_speaker_key and spk:
                        out[emit_speaker_key] = spk
                    out["ref_path"] = ref_path
                    out["ref_duration"] = ref_dur
                    fout.write(json.dumps(out, ensure_ascii=False) + "\n")
                    written += 1
                    if ref_path:
                        paired += 1
                    if limit and seen >= limit:
                        break
            if limit and seen >= limit:
                break

    tmp_path.replace(dst_path)
    return {
        "output": str(dst_path),
        "scanned": scanned,
        "written": written,
        "paired": paired,
        "capped_skipped": capped_skipped,
        "speakers_with_pool": sum(1 for v in pools.values() if len(v) >= 2),
        "seconds": round(time.monotonic() - started, 1),
    }


_MUSIC_SLICE_RE = re.compile(r"^(.+)_slice_(\d+)\.[^.]+$")
_FREESOUND_FRAME_RE = re.compile(r"^(.+)_frame_(\d+)_(\d+)\.[^.]+$")


def _parse_music_slice(path: str) -> tuple[str, int, int] | None:
    """Extract (track_key, slice_idx, slice_idx + 1) from `<track>_slice_<k>.<ext>`."""
    m = _MUSIC_SLICE_RE.match(path)
    if not m:
        return None
    idx = int(m.group(2))
    return m.group(1), idx, idx + 1


def _parse_freesound_frame(path: str) -> tuple[str, int, int] | None:
    """Extract (sound_key, t0, t1) from `<sound_id>_frame_<t0>_<t1>.<ext>`."""
    m = _FREESOUND_FRAME_RE.match(path)
    if not m:
        return None
    t0, t1 = int(m.group(2)), int(m.group(3))
    return m.group(1), t0, max(t0 + 1, t1)


def _pick_sibling_slice(
    pool: list[tuple[int, int, str, float]],
    self_t0: int,
    self_t1: int,
    self_path: str,
    max_near_gap: int,
) -> tuple[str, float]:
    """Deterministically pick a non-overlapping sibling slice, preferring nearby sections."""
    if len(pool) < 2:
        return "", 0.0
    near: list[tuple[str, float]] = []
    other: list[tuple[int, str, float]] = []
    for c_t0, c_t1, c_path, c_dur in pool:
        if c_path == self_path:
            continue
        # Require strictly non-overlapping intervals.
        if not (c_t1 <= self_t0 or c_t0 >= self_t1):
            continue
        dist = min(abs(c_t0 - self_t1), abs(self_t0 - c_t1))
        if dist <= max_near_gap:
            near.append((c_path, c_dur))
        else:
            other.append((dist, c_path, c_dur))
    h = int(hashlib.blake2b(self_path.encode("utf-8"), digest_size=8).hexdigest(), 16)
    if near:
        return near[h % len(near)]
    if other:
        other.sort(key=lambda x: x[0])
        top = other[: min(8, len(other))]
        _, p, d = top[h % len(top)]
        return p, d
    return "", 0.0


def pair_sibling_slice_jsonl(
    src_paths: list[Path],
    dst_path: Path,
    parse_fn,
    duration_key: str,
    filter_fn,
    max_near_gap: int,
    min_ref_dur: float = 3.0,
    max_ref_dur: float = 15.0,
    limit: int = 0,
) -> dict:
    """Two-pass deterministic non-overlapping sibling slice pairing for music / FreeSound."""
    started = time.monotonic()
    pools: dict[str, list[tuple[int, int, str, float]]] = defaultdict(list)
    scanned = passed = 0
    for sp in src_paths:
        with sp.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                scanned += 1
                if not filter_fn(row):
                    continue
                passed += 1
                raw_p = str(row.get("path") or "").strip()
                dur = float(row.get(duration_key) or row.get("duration") or row.get("audio_duration") or 0.0)
                if raw_p and min_ref_dur <= dur <= max_ref_dur:
                    cpath = canonical_path_key(raw_p)
                    parsed = parse_fn(cpath)
                    if parsed is not None:
                        grp, t0, t1 = parsed
                        pools[grp].append((t0, t1, cpath, dur))
                if limit and scanned >= limit:
                    break
        if limit and scanned >= limit:
            break

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dst_path.with_suffix(".jsonl.partial")
    written = paired = 0
    seen = 0
    with tmp_path.open("w", encoding="utf-8") as fout:
        for sp in src_paths:
            with sp.open("r", encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    seen += 1
                    if not filter_fn(row):
                        if limit and seen >= limit:
                            break
                        continue
                    raw_p = str(row.get("path") or "").strip()
                    cpath = canonical_path_key(raw_p) if raw_p else ""
                    parsed = parse_fn(cpath) if cpath else None
                    if parsed is not None:
                        grp, t0, t1 = parsed
                        ref_path, ref_dur = _pick_sibling_slice(pools.get(grp, []), t0, t1, cpath, max_near_gap)
                    else:
                        ref_path, ref_dur = "", 0.0
                    out = dict(row)
                    out["ref_path"] = ref_path
                    out["ref_duration"] = ref_dur
                    fout.write(json.dumps(out, ensure_ascii=False) + "\n")
                    written += 1
                    if ref_path:
                        paired += 1
                    if limit and seen >= limit:
                        break
            if limit and seen >= limit:
                break

    tmp_path.replace(dst_path)
    return {
        "output": str(dst_path),
        "scanned": scanned,
        "written": written,
        "paired": paired,
        "groups_with_pool": sum(1 for v in pools.values() if len(v) >= 2),
        "seconds": round(time.monotonic() - started, 1),
    }


def _load_cv_en_speaker_map(data_root: Path) -> dict[str, str]:
    """Load clip filename -> client_id from CommonVoice 26.0 English TSV metadata."""
    cv_dir = data_root / "ASR/CommonVoice-26.0-en/cv-corpus-26.0-2026-06-12/en"
    mapping: dict[str, str] = {}
    for name in ("validated.tsv", "train.tsv", "dev.tsv", "test.tsv"):
        tsv = cv_dir / name
        if not tsv.is_file():
            continue
        with tsv.open("r", encoding="utf-8", errors="ignore") as f:
            reader = csv.DictReader(f, delimiter="\t")
            for row in reader:
                p = row.get("path")
                cid = row.get("client_id")
                if p and cid:
                    mapping[p] = cid
    return mapping


def _merge_summary(summary_path: Path, new_entries: list[dict]) -> None:
    existing: list[dict] = []
    if summary_path.is_file():
        try:
            existing = json.loads(summary_path.read_text(encoding="utf-8"))
        except Exception:
            existing = []
    by_out = {str(item.get("output") or i): item for i, item in enumerate(existing)}
    for item in new_entries:
        by_out[str(item.get("output"))] = item
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(list(by_out.values()), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Prepare emotion + reference-audio manifests for Chrome-10B Stage-2")
    parser.add_argument(
        "--cot-root",
        default="/mnt/data04/480634/728342682@qq.com/1_CODE/FILTER/AudioFilter/outputs/cot_tts/clean_v1",
        help="CoT-TTS clean_v1 directory containing hq_zh.jsonl and hq_en.jsonl",
    )
    parser.add_argument("--data-root", default="/mnt/data04/480634/public/0_DATA/1_AUDIO", help="Audio data root")
    parser.add_argument(
        "--out-dir", "--out", dest="out_dir", default="outputs/data/ref_emo_chrome",
        help="Output directory for prepared JSONLs",
    )
    parser.add_argument("--min-sim", type=float, default=0.55, help="Minimum best_ref_similarity for CoT-TTS refs")
    parser.add_argument("--min-ref-dur", type=float, default=3.0, help="Minimum reference clip duration in seconds")
    parser.add_argument(
        "--min-ref-active-ratio", type=float, default=0.70,
        help="Minimum ref_active_duration / ref_duration for CoT-TTS refs (drops pause-heavy drama refs)",
    )
    parser.add_argument(
        "--strict-ref-ok", action="store_true",
        help="Require ref_audio_check.ref_flag == 'ref_ok' (drops ref_unverified)",
    )
    parser.add_argument("--skip-cot", action="store_true", help="Skip regenerating cot_zh.jsonl and cot_en.jsonl")
    parser.add_argument("--with-hifitts2", action="store_true", help="Also build same-speaker pairs for HiFi-TTS-2")
    parser.add_argument("--with-zhizhou", action="store_true", help="Also build same-speaker pairs for Zhizhou")
    parser.add_argument("--with-cv-en", action="store_true", help="Also build same-speaker pairs for CommonVoice EN")
    parser.add_argument(
        "--cv-max-per-speaker", type=int, default=200,
        help="Cap rows per speaker in cv_en_ref.jsonl so mega-speakers do not dominate (0 = uncapped)",
    )
    parser.add_argument("--with-music", action="store_true", help="Also build sibling-slice ref pairs for music")
    parser.add_argument("--with-freesound", action="store_true", help="Also build sibling-frame ref pairs for FreeSound")
    parser.add_argument("--limit", type=int, default=0, help="Optional max rows per input file (for quick smoke tests)")
    args = parser.parse_args(argv)

    cot_root = resolve_path(args.cot_root)
    data_root = resolve_path(args.data_root)
    out_dir = Path(args.out_dir)

    summary = []
    if not args.skip_cot:
        for lang, fname in [("zh", "hq_zh.jsonl"), ("en", "hq_en.jsonl")]:
            src = cot_root / fname
            dst = out_dir / f"cot_{lang}.jsonl"
            print(f"[prepare_ref_emo] processing {src} → {dst} ...", flush=True)
            stat = process_cot_tts(
                src,
                dst,
                language=lang,
                min_sim=args.min_sim,
                min_ref_dur=args.min_ref_dur,
                min_ref_active_ratio=args.min_ref_active_ratio,
                strict_ref_ok=args.strict_ref_ok,
                limit=args.limit,
            )
            print(
                f"[prepare_ref_emo] cot_{lang}: {stat['rows']:,} rows, {stat['with_ref']:,} with ref "
                f"({stat['with_shift_ref']:,} cross-emotion shift), {stat['with_style']:,} with style in {stat['seconds']}s",
                flush=True,
            )
            summary.append(stat)

    if args.with_hifitts2:
        hifi_src = [data_root / "SPEECH/hifitts-2/manifest_44khz.jsonl"]
        hifi_dst = out_dir / "hifitts2_ref.jsonl"
        print(f"[prepare_ref_emo] pairing HiFi-TTS-2 → {hifi_dst} ...", flush=True)
        stat = pair_same_speaker_jsonl(
            hifi_src,
            hifi_dst,
            speaker_fn=lambda r: str(r.get("speaker") or ""),
            duration_key="duration",
            filter_fn=lambda r: (
                r.get("wer") is not None and float(r["wer"]) <= 0.05
                and r.get("bandwidth") is not None and float(r["bandwidth"]) >= 16000
                and r.get("speaker_count") == 1
            ),
            min_ref_dur=args.min_ref_dur,
            limit=args.limit,
        )
        print(f"[prepare_ref_emo] hifitts2_ref: {stat}", flush=True)
        summary.append(stat)

    if args.with_zhizhou:
        zz_src = [data_root / "zhizhou_soul/manifest_16khz.v2_clean.jsonl"]
        zz_dst = out_dir / "zhizhou_ref.jsonl"
        print(f"[prepare_ref_emo] pairing Zhizhou → {zz_dst} ...", flush=True)
        stat = pair_same_speaker_jsonl(
            zz_src,
            zz_dst,
            speaker_fn=lambda r: f"{r.get('session_id') or ''}:{r.get('speaker') or ''}" if r.get("session_id") else "",
            duration_key="duration",
            filter_fn=lambda r: (
                r.get("bw_flag") == "ok"
                and r.get("loudness_flag") in ("normal", "quiet", "loud")
                and r.get("cer") is not None and float(r["cer"]) <= 0.10
                and r.get("dnsmos") is not None and float(r["dnsmos"]) >= 2.5
            ),
            min_ref_dur=args.min_ref_dur,
            limit=args.limit,
        )
        print(f"[prepare_ref_emo] zhizhou_ref: {stat}", flush=True)
        summary.append(stat)

    if args.with_cv_en:
        cv_src = [data_root / "ASR/jsonl_chrome/commonvoice_en_26.0.resp.jsonl"]
        cv_dst = out_dir / "cv_en_ref.jsonl"
        print("[prepare_ref_emo] loading CommonVoice EN client_id map ...", flush=True)
        clip_to_spk = _load_cv_en_speaker_map(data_root)
        print(f"[prepare_ref_emo] loaded {len(clip_to_spk):,} clip->client_id entries; pairing → {cv_dst} ...", flush=True)
        bw_ok = {"ok", "likely_22k", "likely_16k", "hf_limited", "inflated"}
        loud_ok = {"normal", "quiet", "loud"}
        stat = pair_same_speaker_jsonl(
            cv_src,
            cv_dst,
            speaker_fn=lambda r: clip_to_spk.get(Path(str(r.get("path") or "")).name, ""),
            duration_key="duration",
            filter_fn=lambda r: (r.get("bw_flag") in bw_ok and r.get("loudness_flag") in loud_ok),
            min_ref_dur=args.min_ref_dur,
            max_ref_dur=12.0,
            limit=args.limit,
            emit_speaker_key="speaker_id",
            max_per_speaker=args.cv_max_per_speaker,
        )
        print(f"[prepare_ref_emo] cv_en_ref: {stat}", flush=True)
        summary.append(stat)

    if args.with_music:
        music_src = [
            data_root / "llp/data/cleaned_jsonl_0922/cleaned_music1_train1.jsonl",
            data_root / "llp/data/cleaned_jsonl_0922/cleaned_music2_train.jsonl",
            data_root / "llp/data/cleaned_jsonl_0922/cleaned_music3_train.jsonl",
            data_root / "llp/data/cleaned_jsonl_0922/cleaned_music4_train.jsonl",
            data_root / "llp/data/cleaned_jsonl_0922/cleaned_music5_train.jsonl",
            data_root / "llp/data/cleaned_jsonl_0922/cleaned_music6_train.jsonl",
        ]
        music_dst = out_dir / "music_ref.jsonl"
        bw_ok = {"ok", "likely_22k", "likely_16k", "hf_limited", "inflated"}
        loud_ok = {"normal", "quiet", "loud"}
        print(f"[prepare_ref_emo] pairing music sibling slices → {music_dst} ...", flush=True)
        stat = pair_sibling_slice_jsonl(
            music_src,
            music_dst,
            parse_fn=_parse_music_slice,
            duration_key="duration",
            filter_fn=lambda r: (r.get("bw_flag") in bw_ok and r.get("loudness_flag") in loud_ok),
            max_near_gap=6,
            min_ref_dur=args.min_ref_dur,
            max_ref_dur=15.0,
            limit=args.limit,
        )
        print(f"[prepare_ref_emo] music_ref: {stat}", flush=True)
        summary.append(stat)

    if args.with_freesound:
        fs_src = [data_root / "FreeSound/freesound.jsonl"]
        fs_dst = out_dir / "freesound_ref.jsonl"
        print(f"[prepare_ref_emo] pairing FreeSound sibling frames → {fs_dst} ...", flush=True)
        stat = pair_sibling_slice_jsonl(
            fs_src,
            fs_dst,
            parse_fn=_parse_freesound_frame,
            duration_key="audio_duration",
            filter_fn=lambda r: True,
            max_near_gap=60,
            min_ref_dur=args.min_ref_dur,
            max_ref_dur=15.0,
            limit=args.limit,
        )
        print(f"[prepare_ref_emo] freesound_ref: {stat}", flush=True)
        summary.append(stat)

    _merge_summary(out_dir / "summary.json", summary)
    print(f"[prepare_ref_emo] done → {out_dir / 'summary.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
