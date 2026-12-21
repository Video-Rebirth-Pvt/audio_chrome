"""Unit tests for chrome/data/clean_non_speech_ref.py (pure CPU).

Run:
    source scripts/env.sh && "${PYTHON}" tests/test_clean_non_speech_ref.py
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import tempfile

import numpy as np
import soundfile as sf

from chrome.data.clean_non_speech_ref import (
    _collect_unique_paths,
    extract_features_cached,
    refilter_scored_jsonl,
    score_and_filter,
)


def _write_tone(path: Path, freqs: list[float], amp_mod: bool = False, sr: int = 32000, sec: float = 2.0):
    t = np.arange(int(sr * sec), dtype=np.float32) / sr
    y = np.zeros_like(t)
    for f in freqs:
        y += np.sin(2.0 * math.pi * f * t)
    if amp_mod:
        y *= 0.25 + 0.75 * (0.5 + 0.5 * np.sin(2.0 * math.pi * 2.5 * t))
    y = 0.2 * y / max(1e-6, float(np.max(np.abs(y))))
    sf.write(str(path), np.stack([y, y], axis=1), sr)


def test_end_to_end_dual_threshold_and_resume():
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        audio_dir = root / "wav"
        audio_dir.mkdir()

        # Build diverse background pool so global Z-score calibration has realistic variance
        rng = np.random.default_rng(7)
        bg_paths = []
        for k in range(24):
            p = audio_dir / f"bg_{k:02d}.wav"
            base_f = float(rng.uniform(120, 3500))
            _write_tone(p, [base_f, base_f * 1.5, base_f * 2.2], amp_mod=(k % 2 == 0))
            bg_paths.append(p)

        # Pair 1: stationary near-duplicate (identical spectral content -> high cos -> dropped by cos_max)
        p_dup_a = audio_dir / "dup_a.wav"
        p_dup_b = audio_dir / "dup_b.wav"
        _write_tone(p_dup_a, [440.0, 880.0, 1320.0], amp_mod=False)
        _write_tone(p_dup_b, [440.0, 880.0, 1320.0], amp_mod=False)

        # Pair 2: related evolution (shared harmonic base + added low rumble & modulation -> mid cos -> kept)
        p_evo_a = audio_dir / "evo_a.wav"
        p_evo_b = audio_dir / "evo_b.wav"
        _write_tone(p_evo_a, [300.0, 600.0, 1200.0], amp_mod=False)
        _write_tone(p_evo_b, [300.0, 600.0, 1200.0, 95.0, 2400.0], amp_mod=True)

        # Pair 3: unrelated cross-bleed (low bass vs ultra-high whistle -> low cos -> dropped by cos_min)
        p_bleed_a = audio_dir / "bleed_a.wav"
        p_bleed_b = audio_dir / "bleed_b.wav"
        _write_tone(p_bleed_a, [90.0, 180.0], amp_mod=False)
        _write_tone(p_bleed_b, [5500.0, 7200.0], amp_mod=True)

        in_jsonl = root / "in.jsonl"
        rows = [
            {"id": "dup", "path": str(p_dup_a), "ref_path": str(p_dup_b)},
            {"id": "evo", "path": str(p_evo_a), "ref_path": str(p_evo_b)},
            {"id": "bleed", "path": str(p_bleed_a), "ref_path": str(p_bleed_b)},
        ]
        # Add background self-pairs to populate calibration stats
        for i in range(0, len(bg_paths), 2):
            rows.append({"id": f"bg_{i}", "path": str(bg_paths[i]), "ref_path": str(bg_paths[i + 1])})
        in_jsonl.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")

        unique_paths, n_rows = _collect_unique_paths(in_jsonl, "path", "ref_path")
        assert n_rows == len(rows)

        cache_dir = root / "cache"
        feats, rms, dyn, valid = extract_features_cached(
            unique_paths, cache_dir, workers=2, shard_size=10, resume=False
        )
        assert int(valid.sum()) == len(unique_paths)

        # Resume must reuse cached shards identically
        feats2, rms2, dyn2, valid2 = extract_features_cached(
            unique_paths, cache_dir, workers=2, shard_size=10, resume=True
        )
        assert np.allclose(feats, feats2)

        out_clean = root / "clean.jsonl"
        out_scored = root / "scored.jsonl"
        out_audit = root / "audit.json"
        report = score_and_filter(
            in_jsonl,
            unique_paths,
            feats,
            rms,
            dyn,
            valid,
            out_clean_jsonl=out_clean,
            out_scored_jsonl=out_scored,
            out_audit_json=out_audit,
            cos_min=0.10,
            cos_max=0.95,
        )
        scored = {json.loads(l)["id"]: json.loads(l) for l in out_scored.read_text(encoding="utf-8").splitlines()}
        assert scored["dup"]["acoustic_cos"] > 0.99
        assert scored["bleed"]["acoustic_cos"] < scored["evo"]["acoustic_cos"] < scored["dup"]["acoustic_cos"]

        cleaned_ids = {json.loads(l)["id"] for l in out_clean.read_text(encoding="utf-8").splitlines()}
        assert "dup" not in cleaned_ids
        assert "evo" in cleaned_ids
        assert report["counts"]["drop_high_cos"] >= 1

        # Verify instant refilter_only path
        out_strict = root / "strict.jsonl"
        kept, total = refilter_scored_jsonl(
            out_scored,
            out_strict,
            cos_min=scored["evo"]["acoustic_cos"] - 0.01,
            cos_max=scored["evo"]["acoustic_cos"] + 0.01,
        )
        assert total == len(rows) and kept >= 1
        strict_ids = {json.loads(l)["id"] for l in out_strict.read_text(encoding="utf-8").splitlines()}
        assert "evo" in strict_ids and "dup" not in strict_ids and "bleed" not in strict_ids


if __name__ == "__main__":
    test_end_to_end_dual_threshold_and_resume()
    print("ALL test_clean_non_speech_ref CHECKS PASSED!")
