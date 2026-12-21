"""Text → 32 kHz stereo audio: caption ids → text encoder → sampler over the DiT (with CFG) → VAE decode.

    pipe = T2APipeline.from_run("outputs/train/t2a_smoke", device="cuda")
    waves = pipe.generate(["Rain on a tin roof."], seconds=[8], steps=50, cfg_scale=4.0, seed=0)  # [2, N]

CFG puts the conditional and unconditional copy of every sample into the same packed sequence, so one
forward gives both velocities. The unconditional caption is a single space (H3's negative prompt).
Item i is seeded ``seed + i`` (or ``seeds[i]``), independent of how items are batched.
"""

from __future__ import annotations

from collections.abc import Sequence
import math
from pathlib import Path

import torch

from chrome.data.audio_io import limit_peak, read_audio, resample, to_stereo
from chrome.data.batch import encode_optional_waves
from chrome.data.captions import NULL_CAPTION, caption_ids
from chrome.data.dataset import select_active_window, load_caption_tokenizer
from chrome.dit.layout import Layout
from chrome.dit.model import ChromeDiT
from chrome.dit.packing import pack_audio, unpack_audio
from chrome.flow.sampler import build_sampler
from chrome.spec import AudioSpec
from chrome.text.base import TextEncoder


def _prepare_ref_wave(ref: str | Path | torch.Tensor, spec: AudioSpec, max_seconds: int = 6, peak: float = 0.95) -> torch.Tensor:
    """Load or normalize a reference clip to [C, seconds·sr], clamped to [1, max_seconds] integer seconds."""
    if isinstance(ref, torch.Tensor):
        wave = ref.detach().float().cpu()
        if wave.ndim == 1:
            wave = wave.unsqueeze(0)
        wave = to_stereo(wave) if spec.channels == 2 else wave.mean(dim=0, keepdim=True)
    else:
        raw, sr = read_audio(ref)
        wave = to_stereo(raw) if spec.channels == 2 else raw.mean(dim=0, keepdim=True)
        wave = resample(wave, sr, spec.sample_rate)
    # Floor to whole seconds (>= 1s, matching training clip_seconds) to avoid trailing digital zero-padding.
    whole_sec = max(1, min(int(max_seconds), int(math.floor(wave.shape[-1] / spec.sample_rate + 1e-6))))
    target = whole_sec * spec.sample_rate
    if wave.shape[-1] > target:
        picked = select_active_window(wave, target, spec.sample_rate, rng=None, random_choice=False)
        wave = picked if picked is not None else wave[:, :target]
    elif wave.shape[-1] < target:
        wave = torch.nn.functional.pad(wave, (0, target - wave.shape[-1]))
    return limit_peak(wave, peak).contiguous()


class T2APipeline:
    def __init__(
        self,
        dit: ChromeDiT,
        text_encoder: TextEncoder,
        vae,
        tokenizer,
        spec: AudioSpec,
        layout: Layout,
        shift: float,
        device: str | torch.device = "cuda",
        autocast_dtype: torch.dtype | None = torch.bfloat16,
    ):
        self.dit, self.text_encoder, self.vae, self.tokenizer = dit, text_encoder, vae, tokenizer
        self.spec, self.layout, self.shift = spec, layout, float(shift)
        self.device = torch.device(device)
        self.autocast_dtype = autocast_dtype

    @classmethod
    def from_run(
        cls, run_dir: str | Path, checkpoint: str = "latest", weights: str = "ema", device="cuda", overrides=(), log=print
    ) -> "T2APipeline":
        from chrome.codec import load_h3_audio_vae
        from chrome.config import load_config
        from chrome.dit.layout import build_layout
        from chrome.text.base import build_text_encoder
        from chrome.train.checkpoint import build_dit, load_weights, resolve_checkpoint

        run_dir = Path(run_dir)
        cfg = load_config(run_dir / "config.yaml", overrides)
        with torch.device("meta"):
            dit = build_dit(cfg)
        dit.to_empty(device=device)
        ckpt = resolve_checkpoint(run_dir, checkpoint)
        used = load_weights(dit, ckpt, weights)
        log(f"[infer] {used} weights from {ckpt}")
        return cls(
            dit.eval(),
            build_text_encoder(cfg["text"], device=device, log=log),
            load_h3_audio_vae(cfg["vae"]["checkpoint"], device=device).eval(),
            load_caption_tokenizer(cfg["data"]["tokenizer"]),
            AudioSpec.from_config(cfg),
            build_layout(cfg["layout"]),
            float(cfg["flow"]["shift"]),
            device=device,
        )

    def token_ids(self, captions: Sequence[str]) -> list[torch.Tensor]:
        return [torch.tensor(caption_ids(self.tokenizer, c), dtype=torch.long) for c in captions]

    def _autocast(self):
        enabled = self.autocast_dtype is not None and self.device.type == "cuda"
        return torch.autocast(self.device.type, dtype=self.autocast_dtype or torch.bfloat16, enabled=enabled)

    @torch.no_grad()
    def generate_latents(
        self,
        captions: Sequence[str],
        seconds: Sequence[float],
        steps: int = 50,
        cfg_scale: float = 4.0,
        seeds: Sequence[int] = (),
        negative: str = NULL_CAPTION,
        sampler: str = "euler",
        ref_audios: Sequence[str | Path | torch.Tensor | None] | None = None,
        cfg_ref: float | None = None,
        ref_max_seconds: int = 6,
        cfg_mode: str = "ref_over_text",
        cfg_scale_no_ref: float | None = None,
    ) -> list[torch.Tensor]:
        """Whitened latents [C, 32, T] per caption. Supports optional ref_audios + decoupled (cfg_ref, cfg_scale).

        cfg_mode:
          - ``ref_over_text`` (default): v = vu + cfg_scale*(vt - vu) + cfg_ref*(vb - vt).
            Uses the well-trained text-only pivot ``vt`` so ``cfg_ref > 0`` always pulls positively toward ref.
          - ``text_over_ref`` (legacy): v = vu + cfg_ref*(vr - vu) + cfg_scale*(vb - vr).
          - ``joint``: force 2N joint CFG v = vu + cfg_scale*(vb - vu).
        cfg_scale_no_ref:
          - Optional text-only CFG scale applied automatically to items without a ref audio (``ref_audios[i] is None``),
            allowing stronger text/emotion guidance (e.g. 3.5) for pure-text clips alongside softer ref+text ``cfg_scale`` (e.g. 2.0).
        """
        n = len(captions)
        if len(seconds) != n or len(seeds) != n:
            raise ValueError(f"{n} captions but {len(seconds)} durations and {len(seeds)} seeds")
        if ref_audios is not None and len(ref_audios) != n:
            raise ValueError(f"{n} captions but {len(ref_audios)} ref_audios")
        if cfg_mode not in ("ref_over_text", "text_over_ref", "joint"):
            raise ValueError(f"cfg_mode must be ref_over_text|text_over_ref|joint, got {cfg_mode!r}")
        channels = self.spec.channels
        frames = [self.spec.frames_for_seconds(s) for s in seconds]

        if ref_audios is not None and any(r is not None for r in ref_audios):
            if not self.layout.supports_ref:
                raise ValueError("ref_audios requires a model/config with layout.kind=t2a_ref")
            ref_waves = [
                None if r is None else _prepare_ref_wave(r, self.spec, max_seconds=ref_max_seconds)
                for r in ref_audios
            ]
            ref_latents = encode_optional_waves(self.vae, ref_waves, device=self.device, allow_tf32=False)
        else:
            ref_latents = [None] * n
        ref_frames = [0 if r is None else r.shape[-1] for r in ref_latents]
        has_any_ref = any(r > 0 for r in ref_frames)

        ids = self.token_ids(captions)
        texts = self.text_encoder.encode(ids)
        base_text_lens = [len(i) for i in ids]
        text_lens = list(base_text_lens)

        eff_cfg_ref = float(cfg_scale if cfg_ref is None else cfg_ref)
        eff_scales = [
            float(cfg_scale_no_ref) if (rf == 0 and cfg_scale_no_ref is not None) else float(cfg_scale)
            for rf in ref_frames
        ]
        use_decoupled = (
            has_any_ref
            and cfg_mode != "joint"
            and (cfg_ref is not None)
            and (abs(eff_cfg_ref - float(cfg_scale)) > 1e-6)
        )
        use_cfg = any(abs(s - 1.0) > 1e-6 for s in eff_scales) or (has_any_ref and abs(eff_cfg_ref - 1.0) > 1e-6)

        all_frames = list(frames)
        all_ref_frames = list(ref_frames)
        branch_refs: list[torch.Tensor | None] = list(ref_latents)
        if use_decoupled and cfg_mode == "ref_over_text":
            # 3N branches: [both (text+ref), text_only (text+no_ref), uncond (neg+no_ref)]
            neg_ids = self.token_ids([negative])[0]
            neg = self.text_encoder.encode([neg_ids])[0]
            text_lens += base_text_lens + [len(neg_ids)] * n
            all_frames += frames + frames
            all_ref_frames += [0] * (2 * n)
            branch_refs += [None] * (2 * n)
            texts = [*texts, *texts, *([neg] * n)]
            copies = 3
        elif use_decoupled:
            # 3N branches (legacy text_over_ref): [both (text+ref), ref_only (neg+ref), uncond (neg+no_ref)]
            neg_ids = self.token_ids([negative])[0]
            neg = self.text_encoder.encode([neg_ids])[0]
            text_lens += [len(neg_ids)] * (2 * n)
            all_frames += frames + frames
            all_ref_frames += ref_frames + [0] * n
            branch_refs += list(ref_latents) + [None] * n
            texts = [*texts, *([neg] * (2 * n))]
            copies = 3
        elif use_cfg:
            # 2N branches: [both (text+ref), uncond (neg+no_ref)]
            neg_ids = self.token_ids([negative])[0]
            neg = self.text_encoder.encode([neg_ids])[0]
            text_lens += [len(neg_ids)] * n
            all_frames += frames
            all_ref_frames += [0] * n
            branch_refs += [None] * n
            texts = [*texts, *([neg] * n)]
            copies = 2
        else:
            copies = 1

        if self.layout.supports_ref:
            seq = self.layout.pack(text_lens, all_frames, channels, ref_frames=all_ref_frames).to(self.device)
        else:
            seq = self.layout.pack(text_lens, all_frames, channels).to(self.device)
        text_rows = torch.cat(texts).to(self.device)
        packed_refs = [None if r is None else pack_audio(r).to(self.device) for r in branch_refs]

        noise = []
        for seed, f in zip(seeds, frames):
            generator = torch.Generator().manual_seed(int(seed))
            noise.append(torch.randn(channels, self.spec.latent_channels, f, generator=generator).to(self.device))

        def velocity(xs: list[torch.Tensor], sigma: float) -> list[torch.Tensor]:
            packed_xs = [pack_audio(x) for x in xs]
            row_parts: list[torch.Tensor] = []
            for copy_idx in range(copies):
                base = copy_idx * n
                for i, px in enumerate(packed_xs):
                    ref_r = packed_refs[base + i]
                    if ref_r is not None:
                        row_parts.append(ref_r)
                    row_parts.append(px)
            rows = torch.cat(row_parts)
            t_rows = seq.row_timesteps(torch.full((seq.num_samples,), 1.0 - sigma, device=self.device))
            with self._autocast():
                audio, _ = self.dit(seq, rows, text_rows, t_rows)
            v = [unpack_audio(part, channels) for part in seq.split_target_audio(audio.float())]
            if use_decoupled and cfg_mode == "ref_over_text":
                v = [
                    vu + s * (vt - vu) + eff_cfg_ref * (vb - vt)
                    for s, vb, vt, vu in zip(eff_scales, v[:n], v[n : 2 * n], v[2 * n :])
                ]
            elif use_decoupled:
                v = [
                    vu + eff_cfg_ref * (vr - vu) + s * (vb - vr)
                    for s, vb, vr, vu in zip(eff_scales, v[:n], v[n : 2 * n], v[2 * n :])
                ]
            elif use_cfg:
                v = [vu + s * (vc - vu) for s, vc, vu in zip(eff_scales, v[:n], v[n:])]
            return v

        return build_sampler({"kind": sampler, "steps": steps, "shift": self.shift}).sample(velocity, noise)

    @torch.no_grad()
    def decode(self, latents: list[torch.Tensor]) -> list[torch.Tensor]:
        return [self.vae.decode_audio(z[None].float())[0].cpu() for z in latents]

    def generate(
        self, captions, seconds, steps=50, cfg_scale=4.0, seed=0, negative=NULL_CAPTION, batch: int = 8,
        seeds: Sequence[int] | None = None, sampler: str = "euler",
        ref_audios: Sequence[str | Path | torch.Tensor | None] | None = None,
        cfg_ref: float | None = None, ref_max_seconds: int = 6, cfg_mode: str = "ref_over_text",
        cfg_scale_no_ref: float | None = None,
    ):
        """Waveforms [C, 40·s·800] on CPU, generated ``batch`` captions per packed sequence."""
        seeds = list(seeds) if seeds is not None else [int(seed) + i for i in range(len(captions))]
        waves = []
        for start in range(0, len(captions), batch):
            stop = start + batch
            batch_refs = None if ref_audios is None else ref_audios[start:stop]
            latents = self.generate_latents(
                captions[start:stop], seconds[start:stop], steps, cfg_scale, seeds[start:stop], negative, sampler,
                ref_audios=batch_refs, cfg_ref=cfg_ref, ref_max_seconds=ref_max_seconds, cfg_mode=cfg_mode,
                cfg_scale_no_ref=cfg_scale_no_ref,
            )
            waves += self.decode(latents)
        return waves
