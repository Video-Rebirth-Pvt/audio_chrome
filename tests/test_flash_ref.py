"""Unit tests for Flash20 intra-video speaker clustering, overlap dedup, and Ref pairing.

Executable commands:
  source scripts/env.sh && "${PYTHON}" -m pytest tests/test_flash_ref.py -v
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from chrome.data.flash_ref import (
    _char_ngrams,
    _dedup_video_items,
    _encode_f16_b64,
    _norm_overlap_text,
    _texts_overlap,
    main,
)


def test_multilingual_text_overlap_and_substring() -> None:
    # Exact real-world Flash20 Chinese cross-pipeline overlap case
    a = _norm_overlap_text("基本上，那是一个文化交流中心，然后想要。")
    b = _norm_overlap_text("因为我们都是很公开的，就是说，基本上那是一个文化交流中心，然后想要让新移民跟")
    assert _texts_overlap(a, _char_ngrams(a), b, _char_ngrams(b), max_overlap=0.35)

    # Distinct sentences from same speaker should not overlap
    c = _norm_overlap_text("今天天气非常好，我们一起去公园散步吧。")
    assert not _texts_overlap(a, _char_ngrams(a), c, _char_ngrams(c), max_overlap=0.25)

    # Arabic with diacritics should normalize cleanly
    ar1 = _norm_overlap_text("مَرْحَباً بِكُمْ فِي بَرْنَامَجِ الْيَوْمِ")
    ar2 = _norm_overlap_text("اهلا ومرحبا بكم في برنامج اليوم الجديد")
    assert _texts_overlap(ar1, _char_ngrams(ar1), ar2, _char_ngrams(ar2), max_overlap=0.35)


def test_dedup_video_items_prefers_voice_over_general() -> None:
    t1 = _norm_overlap_text("每个人都不知道对方经历着什么东西，就可能这个人现在连面包都没有得吃。")
    t2 = _norm_overlap_text("每个人都不知道对方经历着什么东西，就可能这个。")
    t3 = _norm_overlap_text("另外一段完全不同的故事内容，讲的是未来规划。")
    items = [
        {
            "seg": 158,
            "seg_src": "general",
            "dur": 3.6,
            "dnsmos_ovr": 3.1,
            "norm_text": t2,
            "grams": _char_ngrams(t2),
            "path": "/tmp/general_158.mp3",
        },
        {
            "seg": 151,
            "seg_src": "voice",
            "dur": 4.86,
            "dnsmos_ovr": 2.8,
            "norm_text": t1,
            "grams": _char_ngrams(t1),
            "path": "/tmp/voice_151.mp3",
        },
        {
            "seg": 200,
            "seg_src": "voice",
            "dur": 5.0,
            "dnsmos_ovr": 3.0,
            "norm_text": t3,
            "grams": _char_ngrams(t3),
            "path": "/tmp/voice_200.mp3",
        },
    ]
    kept, dropped = _dedup_video_items(items, max_overlap=0.35)
    assert dropped == 1
    kept_paths = {it["path"] for it in kept}
    assert kept_paths == {"/tmp/voice_151.mp3", "/tmp/voice_200.mp3"}


def test_cmd_pair_blocks_overlap_and_counts_true_multi_speaker(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    base_spk1 = rng.standard_normal(256).astype(np.float32)
    base_spk1 /= np.linalg.norm(base_spk1)
    base_spk2 = -base_spk1 + 0.1 * rng.standard_normal(256).astype(np.float32)
    base_spk2 /= np.linalg.norm(base_spk2)

    def jitter(v: np.ndarray, scale: float = 0.25) -> str:
        noise = rng.standard_normal(v.shape).astype(np.float32)
        noise /= np.linalg.norm(noise) + 1e-8
        u = v + scale * noise
        u /= np.linalg.norm(u)
        return _encode_f16_b64(u)

    # Video 1: 1 main speaker (3 distinct clips + 1 overlapping general_segment duplicate) + 1 singleton outlier
    # Should count as single_main_with_outliers (NOT multi_speaker_videos), and never pair overlapping clips.
    rows = [
        {"id": "vid1", "path": "/data/v1_a.mp3", "segment_filename": "voice_segment_1000_1.mp3", "segment_index": 1, "duration": 5.0, "text": "大家好今天我们来聊聊声音克隆的训练细节。"},
        {"id": "vid1", "path": "/data/v1_a_dup.mp3", "segment_filename": "general_segment_1000_40.mp3", "segment_index": 40, "duration": 4.2, "text": "今天我们来聊聊声音克隆的训练细节"},
        {"id": "vid1", "path": "/data/v1_b.mp3", "segment_filename": "voice_segment_1000_10.mp3", "segment_index": 10, "duration": 5.5, "text": "首先需要确保每一个视频内部的说话人足够纯净。"},
        {"id": "vid1", "path": "/data/v1_c.mp3", "segment_filename": "voice_segment_1000_20.mp3", "segment_index": 20, "duration": 6.0, "text": "另外还要避免不同切分流水线把同一句话重复放进训练集。"},
        {"id": "vid1", "path": "/data/v1_outlier.mp3", "segment_filename": "voice_segment_1000_30.mp3", "segment_index": 30, "duration": 4.5, "text": "这是一条完全不同说话人的片头广告。"},
        # Video 2: genuinely 2 distinct speakers (2 clips each) -> multi_speaker_videos
        {"id": "vid2", "path": "/data/v2_s1a.mp3", "segment_filename": "voice_segment_2000_1.mp3", "segment_index": 1, "duration": 5.0, "text": "请问您对今年人工智能的发展趋势怎么看。"},
        {"id": "vid2", "path": "/data/v2_s1b.mp3", "segment_filename": "voice_segment_2000_8.mp3", "segment_index": 8, "duration": 5.0, "text": "谢谢嘉宾的精彩分享我们下个环节继续讨论。"},
        {"id": "vid2", "path": "/data/v2_s2a.mp3", "segment_filename": "voice_segment_2000_4.mp3", "segment_index": 4, "duration": 5.0, "text": "我认为多模态模型会在语音合成领域带来巨大突破。"},
        {"id": "vid2", "path": "/data/v2_s2b.mp3", "segment_filename": "voice_segment_2000_12.mp3", "segment_index": 12, "duration": 5.0, "text": "尤其是高质量的数据清洗和去重比盲目堆算力更重要。"},
    ]

    embs = {
        "/data/v1_a.mp3": jitter(base_spk1, 0.25),
        "/data/v1_a_dup.mp3": jitter(base_spk1, 0.20),  # artificially closest if not deduped!
        "/data/v1_b.mp3": jitter(base_spk1, 0.35),
        "/data/v1_c.mp3": jitter(base_spk1, 0.35),
        "/data/v1_outlier.mp3": jitter(base_spk2, 0.25),
        "/data/v2_s1a.mp3": jitter(base_spk1, 0.30),
        "/data/v2_s1b.mp3": jitter(base_spk1, 0.30),
        "/data/v2_s2a.mp3": jitter(base_spk2, 0.30),
        "/data/v2_s2b.mp3": jitter(base_spk2, 0.30),
    }

    manifest = tmp_path / "in.jsonl"
    sidecar = tmp_path / "sc.jsonl"
    out = tmp_path / "out.jsonl"
    manifest.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    sc_lines = []
    for r in rows:
        sc_lines.append(json.dumps({
            "key": r["path"],
            "vid": r["id"],
            "seg": r["segment_index"],
            "dur": r["duration"],
            "peak_abs": 0.5,
            "clip_frac": 0.0,
            "dnsmos_ovr": 3.2,
            "dnsmos_bak": 3.8,
            "ok": True,
            "emb_b64": embs[r["path"]],
        }))
    sidecar.write_text("\n".join(sc_lines) + "\n", encoding="utf-8")

    rc = main([
        "pair",
        "--input", str(manifest),
        "--sidecar", str(sidecar),
        "--out", str(out),
        "--min-ref-sim", "0.65",
        "--max-ref-sim", "0.99",
    ])
    assert rc == 0

    paired = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines() if line.strip()]
    stats = json.loads(out.with_suffix(".stats.json").read_text(encoding="utf-8"))["stats"]

    # Duplicate general_segment dropped before clustering
    assert stats["drop_intra_video_overlap"] == 1
    assert all(r["path"] != "/data/v1_a_dup.mp3" and r["ref_path"] != "/data/v1_a_dup.mp3" for r in paired)
    # vid1 = single_main_with_outliers, vid2 = true multi_speaker_videos
    assert stats.get("single_main_with_outliers", 0) == 1
    assert stats.get("multi_speaker_videos", 0) == 1
    assert len(paired) == 7  # 3 from vid1 + 4 from vid2


def test_merge_sidecars_dedup_and_cleanup(tmp_path: Path) -> None:
    s0 = tmp_path / "flash_shard0.jsonl"
    s1 = tmp_path / "flash_shard1.jsonl"
    merged = tmp_path / "flash_sidecar.jsonl"

    # Existing merged file has k1 (old ok) and k2 (old failed)
    merged.write_text(
        json.dumps({"key": "k1", "ok": True, "emb_b64": "OLD", "dnsmos_ovr": 2.5}) + "\n"
        + json.dumps({"key": "k2", "ok": False, "err": "tmp"}) + "\n",
        encoding="utf-8",
    )
    # New shards add k3, upgrade k2 to ok=True, and update k1
    s0.write_text(
        json.dumps({"key": "k1", "ok": True, "emb_b64": "NEW", "dnsmos_ovr": 3.1}) + "\n"
        + json.dumps({"key": "k3", "ok": True, "emb_b64": "K3", "dnsmos_ovr": 3.0}) + "\n",
        encoding="utf-8",
    )
    s1.write_text(
        json.dumps({"key": "k2", "ok": True, "emb_b64": "K2_OK", "dnsmos_ovr": 2.9}) + "\n"
        + json.dumps({"key": "k4", "ok": False, "err": "silent"}) + "\n",
        encoding="utf-8",
    )

    rc = main([
        "merge-sidecars",
        "--inputs", str(s0), str(s1),
        "--out", str(merged),
        "--remove-inputs",
    ])
    assert rc == 0
    assert merged.is_file()
    assert not s0.exists() and not s1.exists()

    recs = {json.loads(line)["key"]: json.loads(line) for line in merged.read_text(encoding="utf-8").splitlines() if line.strip()}
    assert set(recs.keys()) == {"k1", "k2", "k3", "k4"}
    assert recs["k1"]["emb_b64"] == "NEW"
    assert recs["k2"]["ok"] is True and recs["k2"]["emb_b64"] == "K2_OK"
    assert recs["k4"]["ok"] is False


def test_v7_silence_pad_explicit_prob_and_budget() -> None:
    import random
    import torch
    from chrome.data.sampler import MixtureBatchSampler, SourceStream
    from chrome.data.silence import SilencePad

    rows_per_sec = 50
    pad = SilencePad(
        eligible=frozenset({0}),
        rows_per_second=rows_per_sec,
        max_seconds=20,
        max_fill=1.0,
        min_extra_seconds=1,
        max_extra_seconds=4,
        max_ratio=1.8,
        placement=(1.0, 0.0, 0.0),
        onset_seconds=(0.02, 0.12),
        fade_ms=20.0,
        pad_prob=0.30,
    )
    pad.validate()

    # Check placement is strictly left-aligned with onset in [0.02, 0.12] s
    sr = 16000
    wave = torch.ones(2, 4 * sr)
    for seed in range(20):
        out, lead = pad.place(wave, 4 * sr, 3, sr, random.Random(seed))
        assert out.shape[-1] == 7 * sr
        assert int(0.02 * sr) <= lead <= int(0.12 * sr) + 1
        # Trailing region must be pure silence
        assert float(out[:, lead + 4 * sr + 10 :].abs().max().item()) == 0.0

    # Check MixtureBatchSampler never exceeds max_tokens with explicit pad_prob
    n_rows = 200
    secs = np.full(n_rows, 5, dtype=np.int32)
    costs = secs * rows_per_sec + 32
    s0 = SourceStream(name="speech_zh", rows=np.arange(n_rows), cost=costs, weight=1.0, fingerprint="fp0", seconds=secs)
    max_tokens = 1200
    sampler = MixtureBatchSampler([s0], max_tokens=max_tokens, max_samples=16, seed=42, silence_pad=pad)
    padded_cnt = total_cnt = 0
    for _ in range(30):
        batch = sampler.next_batch()
        used = sum(int(costs[row]) + extra * rows_per_sec for _, _, row, _, extra in batch)
        assert used <= max_tokens, f"Batch exceeded max_tokens: {used} > {max_tokens}"
        for _, _, _, _, extra in batch:
            total_cnt += 1
            if extra > 0:
                padded_cnt += 1
    assert padded_cnt / max(1, total_cnt) >= 0.25


def test_v7_config_reuses_all_19_v6_fingerprints() -> None:
    from chrome.config import load_config
    from chrome.data.index import config_fingerprint, source_specs

    cfg_v6 = load_config("configs/train/t2a_10b_s20_v6_ref_allmodal.yaml")
    cfg_v7 = load_config("configs/train/t2a_10b_s20_v7_ref_multilang.yaml")

    src_v6 = {s.name: s for s in source_specs(cfg_v6)}
    src_v7 = {s.name: s for s in source_specs(cfg_v7)}

    assert len(src_v7) == 24
    total_w = sum(s.weight for s in src_v7.values())
    assert total_w == 10_000_000

    shared = set(src_v6) & set(src_v7)
    assert len(shared) == 19
    for name in sorted(shared):
        fp6 = config_fingerprint(src_v6[name], cfg_v6)
        fp7 = config_fingerprint(src_v7[name], cfg_v7)
        assert fp6 == fp7, f"Fingerprint drift on reused source {name}: {fp6} != {fp7}"

    new_sources = sorted(set(src_v7) - set(src_v6))
    assert new_sources == [
        "flash20_ar_ref",
        "flash20_ja_ref",
        "flash20_ko_ref",
        "flash20_yue_ref",
        "flash20_zh_ref",
    ]


