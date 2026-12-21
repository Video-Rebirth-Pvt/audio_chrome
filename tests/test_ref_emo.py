"""Unit and integration tests for Stage-2 Emotion Control + Zero-Shot Voice Cloning (v1).

Executable commands:
    pytest tests/test_ref_emo.py -v
    python tests/test_ref_emo.py
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import soundfile as sf
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from chrome.config import load_config
from chrome.data.batch import collate_t2a
from chrome.data.dataset import (
    BadAudioList,
    EmotionCaptionConfig,
    RefAudioConfig,
    T2ADataset,
    select_active_window,
    shorten_non_speech_caption,
    strip_speaker_attr_tags,
)
from chrome.data.index import (
    SourceIndex,
    SourceSpec,
    build_source,
    config_fingerprint,
    source_specs,
)
from chrome.data.loader import sample_cost
from chrome.dit.config import DiTConfig
from chrome.dit.layout import T2ALayout, T2ARefLayout, build_layout
from chrome.dit.model import ChromeDiT
from chrome.dit.packing import Modality, pack_audio
from chrome.pipeline.t2a import T2APipeline
from chrome.spec import AudioSpec
from chrome.tasks.t2a import T2AInputs, t2a_flow_loss
from chrome.text.random import RandomTextEncoder
from scripts.data.prepare_ref_emo import (
    extract_cot_ref,
    inject_emotion_tags,
    map_coarse_emotion,
    process_cot_tts,
    style_for_language,
)


def _tiny_dit() -> ChromeDiT:
    cfg = DiTConfig(
        num_layers=2,
        hidden_size=64,
        num_heads=2,
        head_dim=32,
        ffn_hidden_size=128,
        time_embed_dim=32,
        timestep_input_dim=32,
        refiner_layers=1,
        text_dim=32,
        audio_dim=16,
        rope_freqs_per_axis=4,
        text_norm="none",
    )
    torch.manual_seed(0)
    model = ChromeDiT(cfg).eval()
    return model


class _StubVAE:
    """Deterministic stereo waveform <-> latent stub matching AudioSpec ([B, 2, N] <-> [B, 2, D, F])."""

    def __init__(self, spec: AudioSpec, channels: int = 16):
        self.spec = spec
        self.channels = channels
        self.device = torch.device("cpu")

    def encode_audio(self, waves: torch.Tensor) -> torch.Tensor:
        # waves: [B, 2, N] -> [B, 2, D, F]
        b, ch, n = waves.shape
        frames = max(1, int(round(n / self.spec.sample_rate * self.spec.latent_rate)))
        step = max(1, n // frames)
        pooled = waves[:, :, : frames * step].reshape(b, ch, frames, step).mean(dim=-1)  # [B, 2, F]
        return pooled.unsqueeze(2).expand(b, ch, self.channels, frames).clone()

    def decode_audio(self, latent: torch.Tensor) -> torch.Tensor:
        # latent: [B, 2, D, F] -> [B, 2, N]
        b, ch, _, frames = latent.shape
        n = int(round(frames / self.spec.latent_rate * self.spec.sample_rate))
        rep = max(1, n // frames)
        return latent.mean(dim=2).unsqueeze(-1).expand(b, ch, frames, rep).reshape(b, ch, -1)[:, :, :n]


class _StubTokenizer:
    def encode(self, text: str, add_special_tokens: bool = False):
        ids = [] if not text else [1 + (ord(ch) % 97) for ch in text[:64]]
        return SimpleNamespace(ids=ids)


def _write_wav(path: Path, seconds: float, sr: int = 32000, freq: float = 440.0) -> None:
    t = np.arange(int(round(seconds * sr)), dtype=np.float32) / sr
    wave = 0.2 * np.sin(2 * np.pi * freq * t)
    stereo = np.stack([wave, wave * 0.8], axis=-1)
    sf.write(str(path), stereo, sr)


# ------------------------------------------------------------------ 1. Packing & Layout


_STEREO = {"kind": "canvas", "latent_h": 48, "latent_w": 84}


def test_t2a_ref_zero_ref_matches_t2a_byte_for_byte():
    base = build_layout({"kind": "t2a", "stereo_w": _STEREO})
    ref = build_layout({"kind": "t2a_ref", "ref_pos": "negative", "stereo_w": _STEREO})
    assert isinstance(base, T2ALayout)
    assert isinstance(ref, T2ARefLayout)
    assert not base.supports_ref and ref.supports_ref

    seq_base = base.pack(text_lens=[5, 11], frames=[8, 12], channels=2)
    seq_ref = ref.pack(text_lens=[5, 11], frames=[8, 12], channels=2, ref_frames=[0, 0])

    assert torch.equal(seq_base.positions, seq_ref.positions)
    assert torch.equal(seq_base.token_tags, seq_ref.token_tags)
    assert torch.equal(seq_base.clean, seq_ref.clean)
    assert torch.equal(seq_base.audio_target, seq_ref.audio_target)
    assert torch.equal(seq_base.cu_seqlens, seq_ref.cu_seqlens)
    assert seq_base.audio_counts == seq_ref.audio_counts
    assert seq_base.audio_target_counts == seq_ref.audio_target_counts
    assert seq_base.max_seqlen == seq_ref.max_seqlen


def test_t2a_ref_negative_and_gap_coordinates_and_masks():
    # Negative mode: ref audio at t in [-R, -1], target audio at t in [0, F-1]
    layout_neg = build_layout({"kind": "t2a_ref", "ref_pos": "negative", "stereo_w": _STEREO})
    seq = layout_neg.pack(text_lens=[4, 6], frames=[8, 10], channels=2, ref_frames=[5, 0])

    assert seq.audio_counts == [2 * (5 + 8), 2 * 10]
    assert seq.audio_target_counts == [2 * 8, 2 * 10]

    # Sample 0 (negative): ref_ch0 (5) + ref_ch1 (5) + text (4) + tgt_ch0 (8) + tgt_ch1 (8)
    s0_end = int(seq.cu_seqlens[1].item())
    assert s0_end == 2 * 5 + 4 + 2 * 8
    ref_coords_ch0 = seq.positions[0:5, 0]
    ref_coords_ch1 = seq.positions[5:10, 0]
    text_coords = seq.positions[10:14, 0]
    tgt_coords_ch0 = seq.positions[14:22, 0]
    assert torch.equal(ref_coords_ch0, torch.arange(-5, 0, dtype=torch.float64))
    assert torch.equal(ref_coords_ch1, torch.arange(-5, 0, dtype=torch.float64))
    assert torch.equal(text_coords, torch.arange(0, 4, dtype=torch.float64))
    assert torch.equal(tgt_coords_ch0, torch.arange(4, 12, dtype=torch.float64))
    # clean=True on ref audio only (pinned to t=1.0); text & target audio get sample's t
    assert seq.clean[:10].all()
    assert not seq.clean[10:s0_end].any()
    assert not seq.audio_target[:10].any()
    assert seq.audio_target[10 : 10 + 16].all()
    assert (seq.token_tags[:10] == int(Modality.AUDIO)).all()
    assert (seq.token_tags[10:14] == int(Modality.TEXT)).all()
    assert (seq.token_tags[14:s0_end] == int(Modality.AUDIO)).all()

    # split_target_audio extracts exact target rows per sample from concatenated audio rows
    fake_audio_rows = torch.arange(sum(seq.audio_counts), dtype=torch.float32).unsqueeze(-1)
    target_slices = seq.split_target_audio(fake_audio_rows)
    assert len(target_slices) == 2
    assert target_slices[0].shape == (16, 1)
    assert target_slices[1].shape == (20, 1)
    assert float(target_slices[0][0, 0]) == 10.0

    # Gap mode: text [0, L-1], ref at [L, L+R-1], target at [L + R + gap, L + R + gap + F - 1]
    layout_gap = build_layout({"kind": "t2a_ref", "ref_pos": "gap", "ref_gap": 64, "stereo_w": _STEREO})
    seq_g = layout_gap.pack(text_lens=[3], frames=[6], channels=2, ref_frames=[4])
    assert torch.equal(seq_g.positions[0:3, 0], torch.arange(0, 3, dtype=torch.float64))
    assert torch.equal(seq_g.positions[3:7, 0], torch.arange(3, 7, dtype=torch.float64))
    assert torch.equal(seq_g.positions[11:17, 0], torch.arange(71, 77, dtype=torch.float64))


# ------------------------------------------------------------------ 2. DiT forward + loss masking


def test_dit_flow_loss_ref_clean_timestep_and_gradient_flow():
    model = _tiny_dit().train()
    layout = build_layout({"kind": "t2a_ref", "ref_pos": "negative", "stereo_w": _STEREO})

    texts = [torch.randn(5, 32), torch.randn(7, 32)]
    latents = [torch.randn(2, 16, 8), torch.randn(2, 16, 6)]
    ref0 = torch.randn(2, 16, 4, requires_grad=True)
    ref_latents = [ref0, None]
    sources = torch.tensor([0, 1], dtype=torch.long)

    seq = layout.pack(text_lens=[5, 7], frames=[8, 6], channels=2, ref_frames=[4, 0])
    inputs = T2AInputs(seq=seq, latents=latents, text_rows=torch.cat(texts), sources=sources, ref_latents=ref_latents)

    # Check row_timesteps contract: ref=1.0 (clean), target & text get sample's t=1-sigma
    sigma = torch.tensor([0.7, 0.3])
    t = 1.0 - sigma
    row_t = seq.row_timesteps(t)
    assert (row_t[seq.clean] == 1.0).all()
    assert (row_t[seq.audio_pos[~seq.audio_target]] == 1.0).all()
    tgt_t = row_t[seq.audio_pos[seq.audio_target]]
    assert torch.allclose(tgt_t[:16], torch.full((16,), 0.3))
    assert torch.allclose(tgt_t[16:], torch.full((12,), 0.7))

    # Forward + backward through t2a_flow_loss
    g = torch.Generator().manual_seed(7)
    loss, per_sample = t2a_flow_loss(model, inputs, sigma=sigma, generator=g)
    assert torch.isfinite(loss)
    assert per_sample.shape == (2,)
    assert torch.isfinite(per_sample).all()
    loss.backward()

    # Verify ref latent received non-zero gradients (model attends to clean ref audio)
    assert ref0.grad is not None and ref0.grad.abs().sum().item() > 0.0

    # Verify target-only audio rows match total loss count & varlen sample isolation
    with torch.no_grad():
        g1 = torch.Generator().manual_seed(99)
        _, per_a = t2a_flow_loss(model.eval(), inputs, sigma=sigma, generator=g1)
        # Changing ref0 changes DiT attention output on sample 0 (proves conditioning works!)
        inputs_b = T2AInputs(
            seq=seq,
            latents=latents,
            text_rows=torch.cat(texts),
            sources=sources,
            ref_latents=[ref0.detach() + 5.0, None],
        )
        g2 = torch.Generator().manual_seed(99)
        _, per_b = t2a_flow_loss(model.eval(), inputs_b, sigma=sigma, generator=g2)
        assert not torch.allclose(per_a[0], per_b[0])
        # Sample 1 has no ref -> completely isolated from sample 0's ref!
        assert torch.allclose(per_a[1], per_b[1], atol=1e-5)


# ------------------------------------------------------------------ 3. Inference 1N / 2N / 3N CFG


def test_pipeline_1n_2n_3n_cfg_and_algebraic_equivalence():
    spec = AudioSpec(sample_rate=32000, channels=2, hop_length=1280, latent_channels=16, min_seconds=1.0, max_seconds=10.0)
    model = _tiny_dit().eval()
    vae = _StubVAE(spec, channels=16)
    text_enc = RandomTextEncoder(dim=32, device="cpu")
    layout = build_layout({"kind": "t2a_ref", "ref_pos": "negative", "stereo_w": _STEREO})

    pipe = T2APipeline(
        dit=model,
        text_encoder=text_enc,
        vae=vae,
        tokenizer=_StubTokenizer(),
        spec=spec,
        layout=layout,
        shift=3.0,
        device="cpu",
        autocast_dtype=None,
    )

    with tempfile.TemporaryDirectory() as tmp:
        ref_path = Path(tmp) / "ref.wav"
        _write_wav(ref_path, seconds=2.0, sr=32000)

        prompts = ["[SPEECH]: <d>[Chinese][Happy] hello</d>", "[MUSIC]: <d>piano</d>"]
        refs = [str(ref_path), None]
        secs = [1.0, 1.0]
        seeds = [42, 43]

        # 1N (no CFG)
        out_1n = pipe.generate_latents(prompts, seconds=secs, steps=3, cfg_scale=1.0, seeds=seeds, ref_audios=refs)
        assert len(out_1n) == 2 and out_1n[0].shape == (2, 16, 25) and out_1n[1].shape == (2, 16, 25)

        # 2N joint CFG (cfg_scale=3.0, cfg_ref=None)
        out_2n = pipe.generate_latents(prompts, seconds=secs, steps=3, cfg_scale=3.0, cfg_ref=None, seeds=seeds, ref_audios=refs)

        # 3N decoupled CFG with cfg_ref == cfg_scale must equal 2N algebraically:
        # vu + s*(vr - vu) + s*(vb - vr) == vu + s*(vb - vu)
        out_3n_eq = pipe.generate_latents(prompts, seconds=secs, steps=3, cfg_scale=3.0, cfg_ref=3.0, seeds=seeds, ref_audios=refs)
        assert torch.allclose(out_2n[0], out_3n_eq[0], atol=1e-5)
        assert torch.allclose(out_2n[1], out_3n_eq[1], atol=1e-5)

        # 3N decoupled CFG with cfg_ref != cfg_scale:
        # - sample 0 (has ref) differs from 2N
        # - sample 1 (no ref) is IDENTICAL to 2N because vr == vu!
        out_3n_dec = pipe.generate_latents(prompts, seconds=secs, steps=3, cfg_scale=3.0, cfg_ref=1.5, seeds=seeds, ref_audios=refs)
        assert not torch.allclose(out_2n[0], out_3n_dec[0], atol=1e-4)
        assert torch.allclose(out_2n[1], out_3n_dec[1], atol=1e-5)


# ------------------------------------------------------------------ 4. Index + Dataset + Cost


def test_index_dataset_dropout_granularity_and_cost():
    spec = AudioSpec(sample_rate=32000, channels=2, hop_length=1280, latent_channels=16, min_seconds=1.0, max_seconds=10.0)
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        wav1 = tmp_path / "tgt1.wav"
        ref1 = tmp_path / "ref1.wav"
        wav2 = tmp_path / "tgt2.wav"
        _write_wav(wav1, seconds=3.0, sr=32000, freq=300.0)
        _write_wav(ref1, seconds=8.0, sr=32000, freq=500.0)  # longer than max_seconds=5 -> clipped
        _write_wav(wav2, seconds=2.0, sr=32000, freq=700.0)

        jsonl = tmp_path / "data.jsonl"
        rows = [
            {
                "path": str(wav1),
                "src_duration": 3.0,
                "resp": "[SPEECH]: <d>[Chinese] 你好世界</d>",
                "resp_emo": "[SPEECH]: <d>[Chinese][Happy] 你好世界</d>",
                "resp_emo_style": "[SPEECH]: <d>[Chinese][Happy][Style: 轻快开心] 你好世界</d>",
                "ref_path": str(ref1),
                "ref_duration": 8.0,
            },
            {
                "path": str(wav2),
                "src_duration": 2.0,
                "resp": "[SPEECH]: <d>[English] Plain sample</d>",
                "ref_path": str(tmp_path / "missing_ref.wav"),  # missing file -> graceful fallback
                "ref_duration": 4.0,
            },
        ]
        jsonl.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")

        import copy

        cfg_mini = copy.deepcopy(load_config(ROOT / "configs/train/t2a_10b_s20_ref_emo.yaml"))
        cfg_mini["audio"].update(
            {
                "sample_rate": 32000,
                "channels": 2,
                "hop_length": 1280,
                "latent_channels": 16,
                "min_seconds": 1.0,
                "max_seconds": 10.0,
                "fit": "drop",
            }
        )
        cfg_mini["data"]["index_root"] = str(tmp_path / "idx_root")
        cfg_mini["data"]["exclude"] = []
        cfg_mini["data"]["bad_lists"] = []
        cfg_mini["data"]["build"]["workers"] = 1
        cfg_mini["data"]["build"]["probe_missing_duration"] = False
        src_spec = SourceSpec.from_config(
            {
                "name": "test_ref_emo",
                "task": "speech_zh",
                "paths": [str(jsonl)],
                "columns": {
                    "caption": "resp",
                    "duration": "src_duration",
                    "ref_audio": "ref_path",
                    "ref_duration": "ref_duration",
                    "caption_emo": "resp_emo",
                    "caption_emo_style": "resp_emo_style",
                },
                "min_seconds": 1.0,
                "max_seconds": 10.0,
                "holdout_ppm": 0,
            },
            {},
        )
        build_source(src_spec, cfg_mini, workers=1, force=True)
        idx = SourceIndex(Path(cfg_mini["data"]["index_root"]) / "test_ref_emo")
        assert len(idx) == 2
        assert idx.has_ref and idx.has_caption_emo and idx.has_caption_emo_style
        assert idx.ref_row(0)[0] == str(ref1) and idx.ref_row(0)[1] == 8.0
        assert idx.caption_variants(0)[1] and idx.caption_variants(0)[2]
        assert not idx.caption_variants(1)[1] and not idx.caption_variants(1)[2]

        # Cost accounting includes clipped ref_duration (5s cap, not 8s)
        ref_cfg = RefAudioConfig(enabled=True, min_seconds=3.0, max_seconds=5.0)
        costs_no_ref = sample_cost(idx, spec, ref_audio=None)
        costs_with_ref = sample_cost(idx, spec, ref_audio=ref_cfg)
        rps = spec.channels * spec.latent_rate
        assert costs_with_ref[0] - costs_no_ref[0] == int(np.ceil(5.0 * rps))
        assert costs_with_ref[1] - costs_no_ref[1] == int(np.ceil(4.0 * rps))

        # Dataset: check 4-way dropout, ref cropping to [3, 5]s, caption granularity, and missing-ref fallback
        emo_cfg = EmotionCaptionConfig(enabled=True, p_plain=0.34, p_coarse=0.33, p_style=0.33)
        ds = T2ADataset(
            [idx],
            spec,
            tokenizer_dir=cfg_mini["paths"]["h3_tokenizer"],
            bad_audio=BadAudioList(tmp_path / "bad.tsv"),
            cfg_drop=0.1,
            ref_audio=ref_cfg,
            emotion_caption=emo_cfg,
        )
        modes = set()
        variants = set()
        for seed in range(60):
            item = ds[(0, 0, 0, seed)]
            has_txt = not item["cfg_dropped"]
            has_ref = item["ref_wave"] is not None
            modes.add((has_txt, has_ref))
            if has_txt:
                if "[Style:" in item["caption"]:
                    variants.add("style")
                elif "[Happy]" in item["caption"]:
                    variants.add("coarse")
                else:
                    variants.add("plain")
            if has_ref:
                assert 3.0 * spec.sample_rate <= item["ref_wave"].shape[-1] <= 5.0 * spec.sample_rate
        assert modes == {(True, True), (True, False), (False, True), (False, False)}
        assert variants == {"plain", "coarse", "style"}

        # Missing ref file degrades gracefully without raising
        item_missing = ds[(0, 0, 1, 0)]
        assert item_missing["ref_wave"] is None
        batch = collate_t2a([ds[(0, 0, 0, 0)], item_missing])
        assert len(batch["ref_waves"]) == 2 and batch["ref_waves"][1] is None


# ------------------------------------------------------------------ 5. prepare_ref_emo.py


def test_prepare_ref_emo_normalization_and_anti_leakage():
    assert map_coarse_emotion(["开心"], "愉悦", "pos", 1) == "Happy"
    assert map_coarse_emotion(["愤怒"], "生气", "neg", 2) == "Angry"
    assert map_coarse_emotion([], "温柔细腻", "pos", -1) == "Tender"
    assert map_coarse_emotion([], "", "neu", 0) == "Neutral"

    # English style must NEVER leak Chinese characters
    en_style = style_for_language("略带愤怒的质问语气", ["愤怒"], language="en")
    assert en_style and all(ord(ch) < 128 for ch in en_style)
    en_emo, en_emo_style = inject_emotion_tags("[SPEECH]: <d>[English][Male] Stop right there!</d>", "Angry", en_style)
    assert en_emo == "[SPEECH]: <d>[English][Male][Angry] Stop right there!</d>"
    assert "[Style:" in en_emo_style and all(ord(ch) < 128 for ch in en_emo_style)

    # Chinese style preserves concise Chinese description
    zh_style = style_for_language("低沉缓慢带惋惜", ["悲伤"], language="zh")
    zh_emo, zh_emo_style = inject_emotion_tags("[SPEECH]: <d>[Chinese][Mandarin][Female] 好想家。</d>", "Sad", zh_style)
    assert zh_emo == "[SPEECH]: <d>[Chinese][Mandarin][Female][Sad] 好想家。</d>"
    assert "[Style: 低沉缓慢带惋惜]" in zh_emo_style

    # Strict anti-leakage on extract_cot_ref + process_cot_tts
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "in.jsonl"
        dst = Path(tmp) / "out.jsonl"
        sample_rows = [
            {
                "path": "/a/tgt.wav",
                "src_duration": 5.0,
                "language": "Chinese",
                "emo_hits": ["开心"],
                "emotion_tag": "轻快开心",
                "emo_v": "pos",
                "emo_a": 1,
                "resp": "[SPEECH]: <d>[Chinese] 哈哈</d>",
                "ref_audio_filepath": "/a/ref.wav",
                "best_ref_similarity": 0.78,
                "ref_audio_check": {"is_self_ref": False, "ref_global_speaker_match": True, "ref_duration": 4.2},
            },
            {
                "path": "/a/same.wav",
                "src_duration": 5.0,
                "language": "Chinese",
                "emo_hits": [],
                "emotion_tag": "",
                "resp": "[SPEECH]: <d>[Chinese] 相同路径防泄漏</d>",
                "ref_audio_filepath": "/a/same.wav",
                "best_ref_similarity": 0.99,
                "ref_audio_check": {"is_self_ref": False, "ref_global_speaker_match": True, "ref_duration": 5.0},
            },
            {
                "path": "/a/low_sim.wav",
                "src_duration": 5.0,
                "language": "Chinese",
                "resp": "[SPEECH]: <d>[Chinese] 相似度太低</d>",
                "ref_audio_filepath": "/a/other.wav",
                "best_ref_similarity": 0.30,
                "ref_audio_check": {"is_self_ref": False, "ref_global_speaker_match": True, "ref_duration": 4.5},
            },
        ]
        src.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in sample_rows) + "\n", encoding="utf-8")
        stats = process_cot_tts(src, dst, language="zh")
        assert stats["rows"] == 3
        assert stats["with_ref"] == 1
        out_rows = [json.loads(line) for line in dst.read_text(encoding="utf-8").splitlines()]
        assert out_rows[0]["ref_path"] == "/a/ref.wav" and out_rows[0]["ref_duration"] == 4.2
        assert out_rows[1]["ref_path"] == "" and out_rows[1]["ref_duration"] == 0.0
        assert out_rows[2]["ref_path"] == "" and out_rows[2]["ref_duration"] == 0.0
        assert extract_cot_ref({"path": "/x.wav", "ref_audio_filepath": "/y.wav", "best_ref_similarity": 0.8, "ref_audio_check": {"is_self_ref": True, "ref_duration": 4.0}}) == ("", 0.0)
        # Pause-heavy ref (active_ratio = 0.50 < 0.70) is rejected
        assert extract_cot_ref({
            "path": "/x.wav",
            "ref_audio_filepath": "/y.wav",
            "best_ref_similarity": 0.8,
            "ref_audio_check": {"is_self_ref": False, "ref_duration": 10.0, "ref_active_duration": 5.0, "ref_flag": "ref_ok"},
        }) == ("", 0.0)
        # Language mismatch is rejected
        assert extract_cot_ref({
            "path": "/x.wav",
            "ref_audio_filepath": "/y.wav",
            "best_ref_similarity": 0.8,
            "ref_audio_check": {"is_self_ref": False, "ref_lang_match": False, "ref_duration": 5.0, "ref_active_duration": 4.5},
        }) == ("", 0.0)
        # strict_ref_ok drops ref_unverified
        assert extract_cot_ref({
            "path": "/x.wav",
            "ref_audio_filepath": "/y.wav",
            "best_ref_similarity": 0.8,
            "ref_audio_check": {"is_self_ref": False, "ref_duration": 5.0, "ref_active_duration": 4.5, "ref_flag": "ref_unverified"},
        }, strict_ref_ok=True) == ("", 0.0)


def test_select_active_window_skips_long_silence():
    import random

    sr = 32000
    # 12s clip: [0..6s] silence, [6..10s] strong speech-like tone, [10..12s] silence
    wave = torch.zeros(2, 12 * sr)
    t = torch.arange(4 * sr, dtype=torch.float32) / sr
    tone = 0.3 * torch.sin(2 * np.pi * 440.0 * t)
    wave[:, 6 * sr : 10 * sr] = tone.unsqueeze(0)

    # Deterministic eval mode must land inside [6..10s] with high RMS
    picked_det = select_active_window(wave, 4 * sr, sr, rng=None, random_choice=False)
    assert picked_det is not None and picked_det.shape == (2, 4 * sr)
    assert float(picked_det.pow(2).mean().sqrt().item()) > 0.15

    # Training random mode across 20 seeds must NEVER land on the 6s dead silence
    rng = random.Random(0)
    for _ in range(20):
        picked = select_active_window(wave, 4 * sr, sr, rng=rng, random_choice=True)
        assert picked is not None
        assert float(picked.pow(2).mean().sqrt().item()) > 0.15

    # Pure silence clip returns None
    assert select_active_window(torch.zeros(2, 6 * sr), 4 * sr, sr) is None


def test_strip_speaker_attr_tags_and_config():
    # zhizhou_ref: drops gender/age, keeps language/dialect + paralinguistic tags
    assert (
        strip_speaker_attr_tags("[SPEECH]: <d>[Chinese][Mandarin][Male][Adult] 你也没有特别想见我啊。</d>")
        == "[SPEECH]: <d>[Chinese][Mandarin] 你也没有特别想见我啊。</d>"
    )
    assert (
        strip_speaker_attr_tags("[SPEECH]: <d>[Chinese][Mandarin][Female][Young][Sigh,Whisper] 嗯。</d>")
        == "[SPEECH]: <d>[Chinese][Mandarin][Sigh,Whisper] 嗯。</d>"
    )
    # cv_en_ref: drops gender/age ONLY, preserving the unified [Language][Region] schema ([English][English], [English][South African])
    assert (
        strip_speaker_attr_tags("[SPEECH]: <d>[English][English][Male][Senior] Hello world.</d>")
        == "[SPEECH]: <d>[English][English] Hello world.</d>"
    )
    assert (
        strip_speaker_attr_tags("[SPEECH]: <d>[English][South African][Female][Adult] Hi there.</d>")
        == "[SPEECH]: <d>[English][South African] Hi there.</d>"
    )
    # CoT emotion + style tags are strictly preserved
    cot = "[SPEECH]: <d>[Chinese][Mandarin][Angry][Style: 严厉质问] 为什么？</d>"
    assert strip_speaker_attr_tags(cot) == cot
    en_cot = "[SPEECH]: <d>[English][American][Female][Adult][Happy][Style: warm smile] Great job!</d>"
    assert strip_speaker_attr_tags(en_cot) == "[SPEECH]: <d>[English][American][Happy][Style: warm smile] Great job!</d>"
    # Non-speech captions and body text are untouched
    music = "[MUSIC]: Upbeat orchestral soundtrack with male choir"
    assert strip_speaker_attr_tags(music) == music
    # All-attr header cleans leading space cleanly
    assert strip_speaker_attr_tags("[SPEECH]: <d>[Male][Adult] Hello.</d>") == "[SPEECH]: <d>Hello.</d>"

    # Non-speech short-caption truncation: keeps sentence 1, handles <d>...</d> and abbreviations, skips [SPEECH]
    music_long = (
        "A gentle piano melody unfolds in a contemplative atmosphere, with resonant chords. "
        "This instrumental piece, blending modern classical and ambient styles, evokes quiet solitude. "
        "The sound quality is clear and polished."
    )
    assert (
        shorten_non_speech_caption(music_long)
        == "A gentle piano melody unfolds in a contemplative atmosphere, with resonant chords."
    )
    sfx_long = (
        "This audio features birds chirp in a quiet outdoor setting with a persistent insect buzz. "
        "The detailed audio description is a tranquil outdoor environment."
    )
    assert (
        shorten_non_speech_caption(sfx_long)
        == "This audio features birds chirp in a quiet outdoor setting with a persistent insect buzz."
    )
    wrapped = "[MUSIC]: <d>A solo violin plays Op. 61 in a warm hall. Rich strings enter in the background.</d>"
    assert shorten_non_speech_caption(wrapped) == "[MUSIC]: <d>A solo violin plays Op. 61 in a warm hall.</d>"
    speech_multi = "[SPEECH]: <d>[English] First sentence. Second sentence.</d>"
    assert shorten_non_speech_caption(speech_multi) == speech_multi

    # Config parsing: train enables both ref dropout hooks, eval_mode always forces 0.0
    cfg_v6 = load_config(ROOT / "configs/train/t2a_10b_s20_v6_ref_allmodal.yaml")
    train_ref = RefAudioConfig.from_config(cfg_v6, eval_mode=False)
    eval_ref = RefAudioConfig.from_config(cfg_v6, eval_mode=True)
    assert train_ref is not None and abs(train_ref.attr_tag_drop_p - 0.50) < 1e-6
    assert abs(train_ref.non_speech_short_caption_p - 0.50) < 1e-6
    assert eval_ref is not None and eval_ref.attr_tag_drop_p == 0.0 and eval_ref.non_speech_short_caption_p == 0.0


# ------------------------------------------------------------------ 6. Config & index fingerprint backward compat


def test_strict_55_non_cot_source_fingerprints_unchanged():
    cfg_v5 = load_config(ROOT / "configs/train/t2a_10b_s20_ws_cv_cot_strict_qwen_v5.yaml")
    cfg_ref_emo = load_config(ROOT / "configs/train/t2a_10b_s20_ref_emo.yaml")
    cfg_ref_full = load_config(ROOT / "configs/train/t2a_10b_s20_ref_emo_full.yaml")
    cfg_v6 = load_config(ROOT / "configs/train/t2a_10b_s20_v6_ref_allmodal.yaml")
    cfg_probe = load_config(ROOT / "configs/train/t2a_10b_s20_ref_emo_probe.yaml")

    v5_specs = {s.name: s for s in source_specs(cfg_v5)}
    ref_specs = {s.name: s for s in source_specs(cfg_ref_emo)}
    full_specs = {s.name: s for s in source_specs(cfg_ref_full)}
    v6_specs = {s.name: s for s in source_specs(cfg_v6)}
    probe_specs = {s.name: s for s in source_specs(cfg_probe)}

    # Probe config: 6 sources, language_balance off, all 4 replay sources match v5 fingerprints
    assert len(probe_specs) == 6
    assert cfg_probe["data"]["loader"]["language_balance"]["enabled"] is False
    for name in ("music", "freesound", "hifitts2", "zhizhou"):
        assert config_fingerprint(v5_specs[name], cfg_v5) == config_fingerprint(probe_specs[name], cfg_probe)

    # All 55 non-ref non-CoT v5 sources must share identical config_fingerprint across v5, ref_emo, and ref_emo_full
    non_ref_full = [name for name in v5_specs if name not in ("cot_zh", "cot_en", "hifitts2", "zhizhou")]
    assert len(non_ref_full) == 55
    for name in non_ref_full:
        fp_v5 = config_fingerprint(v5_specs[name], cfg_v5)
        assert name in ref_specs, f"missing source {name} in ref_emo config"
        assert fp_v5 == config_fingerprint(ref_specs[name], cfg_ref_emo), f"ref_emo fingerprint mismatch on {name}"
        assert name in full_specs, f"missing source {name} in full config"
        assert fp_v5 == config_fingerprint(full_specs[name], cfg_ref_full), f"full fingerprint mismatch on {name}"
    for req in ("hifitts2_ref", "zhizhou_ref", "cot_zh_ref_emo", "cot_en_ref_emo"):
        assert req in ref_specs and ref_specs[req].columns.ref_audio == ("ref_path",)
        assert req in full_specs and full_specs[req].columns.ref_audio == ("ref_path",)

    # All 16 reused v5 anchor sources in v6 must share byte-for-byte identical config_fingerprint with v5
    reused_v6 = [name for name in v6_specs if name in v5_specs]
    assert len(reused_v6) == 16
    for name in reused_v6:
        assert config_fingerprint(v5_specs[name], cfg_v5) == config_fingerprint(v6_specs[name], cfg_v6), (
            f"v6 reused anchor fingerprint mismatch on {name}"
        )

    # Also verify against existing on-disk index_s20_strict_qwen_v5 meta.json if present!
    idx_root = Path(cfg_v5["data"]["index_root"])
    if idx_root.is_dir():
        checked = 0
        for name in non_ref_full:
            meta_file = idx_root / name / "meta.json"
            if meta_file.is_file():
                meta = json.loads(meta_file.read_text(encoding="utf-8"))
                expected = config_fingerprint(ref_specs[name], cfg_ref_emo)
                assert meta.get("config_fingerprint") == expected, (
                    f"on-disk index_s20_strict_qwen_v5/{name} fingerprint broke backward compatibility!"
                )
                checked += 1
        assert checked == 55


if __name__ == "__main__":
    tests = [
        test_t2a_ref_zero_ref_matches_t2a_byte_for_byte,
        test_t2a_ref_negative_and_gap_coordinates_and_masks,
        test_dit_flow_loss_ref_clean_timestep_and_gradient_flow,
        test_pipeline_1n_2n_3n_cfg_and_algebraic_equivalence,
        test_index_dataset_dropout_granularity_and_cost,
        test_prepare_ref_emo_normalization_and_anti_leakage,
        test_select_active_window_skips_long_silence,
        test_strip_speaker_attr_tags_and_config,
        test_strict_55_non_cot_source_fingerprints_unchanged,
    ]
    for fn in tests:
        fn()
        print(f"[PASS] {fn.__name__}", flush=True)
    print(f"\nAll {len(tests)} tests passed.", flush=True)
