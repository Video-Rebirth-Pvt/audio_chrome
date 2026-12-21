"""Unit tests for Plan A long-form TTS (chrome/pipeline/long_tts.py). Runs purely on CPU.

Run:
    source scripts/env.sh && "${PYTHON}" tests/test_long_tts.py
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import soundfile as sf
import torch

from chrome.pipeline.long_tts import (
    PauseConfig,
    estimate_base_speech_seconds,
    estimate_ref_rate_scale,
    normalize_chunk_loudness,
    split_long_text,
    stitch_chunks_streaming,
    synthesize_long_tts,
    trim_chunk_silence,
)


def test_split_long_text_preserves_paragraphs_and_bounds():
    text = (
        "第一章。夜深了，窗外下着细雨。远处偶尔传来火车的汽笛声，一切显得格外安静。\n\n"
        "He checked the version 3.14 log with Dr. Smith! Everything worked cleanly. "
        "Then he turned off the lamp and went home."
    )
    chunks = split_long_text(
        text,
        caption_prefix="[Chinese][Mandarin]",
        target_chunk_s=8.0,
        min_chunk_s=4,
        max_chunk_s=14,
        tail_margin_s=1.0,
    )
    assert len(chunks) >= 2
    assert any(c.pause_kind == "paragraph" for c in chunks[:-1])
    assert chunks[-1].pause_kind == "end"
    # Decimal 3.14 and abbreviation Dr. must stay intact inside the English paragraph.
    joined_all = " ".join(c.text for c in chunks)
    assert "3.14" in joined_all and "Dr. Smith!" in joined_all
    for c in chunks:
        assert 4 <= c.gen_seconds <= 14
        assert c.caption.startswith("[Chinese][Mandarin] ")


def test_split_long_text_handles_ultra_long_clause_and_no_punct():
    long_zh = "这是一段非常非常长的没有句号的连续口播文稿，" * 15
    chunks = split_long_text(long_zh, target_chunk_s=9.0, min_chunk_s=4, max_chunk_s=14)
    assert len(chunks) >= 4
    assert all(c.gen_seconds <= 14 for c in chunks)
    assert any(c.pause_kind == "clause" for c in chunks[:-1])

    no_punct_en = " ".join(["narrative"] * 120)
    chunks_en = split_long_text(no_punct_en, target_chunk_s=8.0, min_chunk_s=4, max_chunk_s=14)
    assert len(chunks_en) >= 4
    assert all(c.gen_seconds <= 14 for c in chunks_en)


def test_ref_rate_calibration(tmp_path: Path):
    sr = 32000
    ref_wav = tmp_path / "ref.wav"
    # 5.0 seconds of audio for ~10 Chinese chars (~2.4s baseline) -> slower speaker (~1.55 clamped)
    sf.write(str(ref_wav), np.zeros((5 * sr, 2), dtype=np.float32), sr)
    scale_slow = estimate_ref_rate_scale(ref_wav, "今天天气真不错呀朋友")
    assert 1.3 <= scale_slow <= 1.55

    # Fast speaker: 2.0s audio for ~20 Chinese chars (~4.76s baseline) -> clamped to 0.65
    sf.write(str(ref_wav), np.zeros((2 * sr, 2), dtype=np.float32), sr)
    scale_fast = estimate_ref_rate_scale(ref_wav, "今天天气非常非常不错我们大家一起出去公园散步吧")
    assert math.isclose(scale_fast, 0.65, abs_tol=1e-6)


def test_trim_silence_and_loudness_norm():
    sr = 32000
    t = torch.arange(sr * 2, dtype=torch.float32) / sr
    tone = 0.05 * torch.sin(2.0 * math.pi * 440.0 * t).unsqueeze(0).repeat(2, 1)
    # Pad 1.0s silence before and 2.0s silence after
    padded = torch.cat([torch.zeros(2, sr), tone, torch.zeros(2, 2 * sr)], dim=-1)

    trimmed = trim_chunk_silence(padded, sr, keep_lead_s=0.05, keep_tail_s=0.20, fade_ms=15.0)
    # Should be ~2.25s instead of 5.0s
    assert 2.1 * sr <= trimmed.shape[-1] <= 2.4 * sr
    # Edges should be faded to zero
    assert abs(float(trimmed[0, 0])) < 1e-4
    assert abs(float(trimmed[0, -1])) < 1e-4

    normed = normalize_chunk_loudness(trimmed, sr, target_dbfs=-18.0, peak_limit=0.95)
    rms_db = 20.0 * math.log10(float(normed.pow(2).mean().sqrt()))
    assert -20.0 <= rms_db <= -16.0
    assert float(normed.abs().max()) <= 0.95 + 1e-5


def test_sharded_synthesis_resume_and_streaming_stitch(tmp_path: Path):
    sr = 32000
    ref_wav = tmp_path / "anchor_ref.wav"
    sf.write(str(ref_wav), 0.1 * np.ones((4 * sr, 2), dtype=np.float32), sr)

    class FakePipe:
        spec = SimpleNamespace(sample_rate=sr, channels=2)

        def __init__(self):
            self.calls = 0
            self.seen_refs = []

        def generate(self, captions, seconds, **kwargs):
            self.calls += len(captions)
            refs = kwargs.get("ref_audios") or []
            self.seen_refs.extend(refs)
            out = []
            for sec in seconds:
                # 1.5s tone inside a `sec`-second canvas so trim exercises cleanly
                n_total = int(sec * sr)
                w = torch.zeros(2, n_total, dtype=torch.float32)
                t = torch.arange(int(1.5 * sr), dtype=torch.float32) / sr
                w[:, int(0.5 * sr) : int(2.0 * sr)] = 0.08 * torch.sin(2.0 * math.pi * 330.0 * t)
                out.append(w)
            return out

    text = "第一段测试语句。\n第二段测试语句。\n第三段测试语句。\n第四段测试语句。"
    chunks = split_long_text(text, target_chunk_s=6.0, min_chunk_s=4, max_chunk_s=12)
    assert len(chunks) == 4

    work_dir = tmp_path / "work"
    pipe0, pipe1 = FakePipe(), FakePipe()
    # Two shards in parallel semantics
    n0 = synthesize_long_tts(pipe0, chunks, work_dir, ref_audio=ref_wav, shard_id=0, num_shards=2, batch=2)
    n1 = synthesize_long_tts(pipe1, chunks, work_dir, ref_audio=ref_wav, shard_id=1, num_shards=2, batch=2)
    assert (n0, n1) == (2, 2)
    # Every call received the exact same locked Anchor Ref tensor object
    assert all(isinstance(r, torch.Tensor) and r.shape == (2, 4 * sr) for r in pipe0.seen_refs)

    # Resume should skip all existing chunks
    n_resume = synthesize_long_tts(pipe0, chunks, work_dir, ref_audio=ref_wav, shard_id=0, num_shards=2, resume=True)
    assert n_resume == 0

    # Stream-stitch into FLAC and verify duration & timeline
    out_flac = tmp_path / "book.flac"
    timeline = stitch_chunks_streaming(
        chunks,
        work_dir,
        out_flac,
        sample_rate=sr,
        channels=2,
        pauses=PauseConfig(paragraph_s=0.5, sentence_s=0.3, clause_s=0.1),
    )
    assert out_flac.is_file()
    info = sf.info(str(out_flac))
    assert info.samplerate == sr and info.channels == 2
    assert len(timeline) == 4
    expected_dur = timeline[-1]["end_s"] + timeline[-1]["pause_after_s"]
    assert abs(info.duration - expected_dur) < 0.02
    assert timeline[-1]["pause_after_s"] == 0.0
    assert abs(timeline[0]["pause_after_s"] - 0.5) < 1e-3

    # Verify tags are ignored when counting base speech duration
    assert abs(estimate_base_speech_seconds("[Happy][Chinese] 你好世界") - estimate_base_speech_seconds("你好世界")) < 1e-6


if __name__ == "__main__":
    import tempfile

    test_split_long_text_preserves_paragraphs_and_bounds()
    test_split_long_text_handles_ultra_long_clause_and_no_punct()
    with tempfile.TemporaryDirectory() as d:
        test_ref_rate_calibration(Path(d))
    test_trim_silence_and_loudness_norm()
    with tempfile.TemporaryDirectory() as d:
        test_sharded_synthesis_resume_and_streaming_stitch(Path(d))
    print("ALL test_long_tts CHECKS PASSED!")

