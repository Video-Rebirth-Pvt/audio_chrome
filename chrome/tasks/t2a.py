"""T2A: caption → 32 kHz stereo clip. Waves go through the frozen VAE, caption ids through the (cached) text
encoder, both into the packed ``[text | audio L | audio R]`` layout; the DiT predicts v = ε − x0 per audio row.

A latent cache would replace ``encode_waves`` in ``prepare`` only (online VAE encoding is ~0.9 s per
16k-row batch, almost all of the conditioning time; text from the cache takes ~7 ms).
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import torch
import torch.nn as nn

from chrome.codec import load_h3_audio_vae
from chrome.data.audio_io import save_audio
from chrome.data.batch import encode_optional_waves, encode_waves
from chrome.data.index import source_specs
from chrome.dit.layout import Layout, build_layout
from chrome.dit.model import ChromeDiT
from chrome.dit.packing import PackedSequence, pack_audio
from chrome.flow.objective import add_noise, flow_loss, velocity_target
from chrome.flow.schedule import build_timestep_sampler
from chrome.spec import AudioSpec
from chrome.tasks.base import Generators, LossOutput, Prepared, Task, register_task
from chrome.text.base import TextEncoder, build_text_encoder
from chrome.text.cache import CachedTextEncoder

TEXT_STATS_FILE = "stats.safetensors"


@dataclass
class T2AInputs:
    seq: PackedSequence
    latents: list[torch.Tensor]  # [C, 32, T_i] whitened
    text_rows: torch.Tensor  # [Σ L_i, text_dim]
    sources: torch.Tensor  # [N] source index per sample
    ref_latents: list[torch.Tensor | None] = field(default_factory=list)  # optional [C, 32, R_i] clean


@torch.no_grad()
def encode_t2a(batch: dict, vae, text_encoder: TextEncoder, layout: Layout, device, allow_tf32=False):
    """Loader batch → (T2AInputs, seconds per stage)."""
    t0 = time.perf_counter()
    latents = encode_waves(vae, batch["waves"], device, allow_tf32)
    raw_refs = batch.get("ref_waves")
    if layout.supports_ref and raw_refs is not None and any(w is not None for w in raw_refs):
        ref_latents = encode_optional_waves(vae, raw_refs, device, allow_tf32)
    else:
        ref_latents = [None] * len(latents)
    t1 = time.perf_counter()
    texts = text_encoder.encode(batch["input_ids"])
    t2 = time.perf_counter()
    text_lens = [len(i) for i in batch["input_ids"]]
    target_frames = [z.shape[-1] for z in latents]
    channels = [z.shape[0] for z in latents]
    if layout.supports_ref:
        ref_frames = [0 if r is None else r.shape[-1] for r in ref_latents]
        seq = layout.pack(text_lens, target_frames, channels, ref_frames=ref_frames)
    else:
        seq = layout.pack(text_lens, target_frames, channels)
    inputs = T2AInputs(seq.to(device), latents, torch.cat(texts).to(device), batch["source"], ref_latents)
    return inputs, {"vae_s": t1 - t0, "text_s": t2 - t1, "pack_s": time.perf_counter() - t2}


def t2a_flow_loss(
    dit, inputs: T2AInputs, sigma: torch.Tensor, generator: torch.Generator | None = None, reduction: str = "token"
) -> tuple[torch.Tensor, torch.Tensor]:
    """Noise every target clip at its own σ, keep clean ref latents unnoised, predict v = ε − x0 on target rows."""
    seq = inputs.seq
    ref_latents = inputs.ref_latents if inputs.ref_latents else [None] * len(inputs.latents)
    noise = [torch.randn(z.shape, generator=generator, device=z.device, dtype=z.dtype) for z in inputs.latents]
    noisy = [add_noise(z, e, s) for z, e, s in zip(inputs.latents, noise, sigma.tolist())]
    targets = [velocity_target(z, e) for z, e in zip(inputs.latents, noise)]
    row_parts: list[torch.Tensor] = []
    target_parts: list[torch.Tensor] = []
    for x_t, v_t, z_ref in zip(noisy, targets, ref_latents):
        if z_ref is not None:
            ref_rows = pack_audio(z_ref)
            row_parts.append(ref_rows)
            target_parts.append(torch.zeros_like(ref_rows))
        row_parts.append(pack_audio(x_t))
        target_parts.append(pack_audio(v_t))
    rows = torch.cat(row_parts)
    target = torch.cat(target_parts)
    t_rows = seq.row_timesteps((1.0 - sigma).to(rows.device))
    pred, _ = dit(seq, rows, inputs.text_rows, t_rows)
    row_sample = seq.sample_index.index_select(0, seq.audio_pos)
    return flow_loss(pred, target, seq.audio_target, row_sample, seq.num_samples, reduction)


@register_task("t2a")
class T2ATask(Task):
    def __init__(self, cfg, device, log=print):
        super().__init__(cfg, device, log)
        self.spec = AudioSpec.from_config(cfg)
        self.vae = load_h3_audio_vae(cfg["vae"]["checkpoint"], device=self.device).eval().requires_grad_(False)
        self.spec.check_codec(self.vae.config)
        self.allow_tf32 = bool(cfg["vae"]["allow_tf32"])
        self.text_encoder = build_text_encoder(cfg["text"], device=self.device, log=log)
        self.layout = build_layout(cfg["layout"])
        self.sigma_sampler = build_timestep_sampler(cfg["flow"])
        self.reduction = str(cfg["flow"]["loss_reduction"])
        self.max_tokens = int(cfg["data"]["loader"]["max_tokens"])
        specs = source_specs(cfg)
        self.group_names = list(dict.fromkeys(s.metric for s in specs))
        self._metric_of = torch.tensor([self.group_names.index(s.metric) for s in specs])
        self._train = None

    # ------------------------------------------------------------ model

    def build_model(self) -> ChromeDiT:
        from chrome.train.checkpoint import build_dit

        model = build_dit(self.cfg)
        model.set_video_trainable(False)
        return model

    def init_model(self, model: ChromeDiT) -> None:
        model.init_weights()
        if model.config.text_norm == "stats":
            mean, std = self.text_stats()
            model.set_text_stats(mean, std)
            self.log(f"[model] text stats: |mean| max {mean.abs().max():.1f}, std range {std.min():.2f}–{std.max():.1f}")

    def text_stats(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Per-dim mean / std of the encoder output, written by ``scripts/text/cache_text.sh``."""
        from safetensors.torch import load_file

        path = self.cfg["dit"].get("text_stats")
        if not path:
            if not isinstance(self.text_encoder, CachedTextEncoder) or self.text_encoder.dir is None:
                raise ValueError("text_norm=stats needs dit.text_stats or a text cache directory")
            path = self.text_encoder.dir / TEXT_STATS_FILE
        if not Path(path).is_file():
            raise FileNotFoundError(f"{path} missing; run bash scripts/text/cache_text.sh <config> first")
        stats = load_file(str(path))
        return stats["mean"], stats["std"]

    def grad_groups(self, model: ChromeDiT) -> dict[str, list[nn.Parameter]]:
        named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
        return {
            "condition_proj": [p for n, p in named if n.startswith("condition_proj.")],
            "adaln": [p for n, p in named if "adaln" in n],
            "final_layer": [p for n, p in named if n.startswith("final_layer.")],
            "time_embedder": [p for n, p in named if n.startswith("time_embedder.")],
        }

    @torch.no_grad()
    def weight_probe(self, model: ChromeDiT) -> dict[str, float]:
        from chrome.eval.stability import online_probe

        def get(name: str) -> torch.Tensor:
            p = model.get_parameter(name).detach()
            return p.full_tensor() if hasattr(p, "full_tensor") else p

        return online_probe(get, model.config)

    # ------------------------------------------------------------ data

    def train_loader(self, rank, world_size, state):
        from chrome.data.loader import build_train_loader

        loader, sampler = build_train_loader(self.cfg, rank, world_size, state=state, log=self.log)
        self._train = (loader, sampler)
        return loader, sampler

    def val_loader(self, rank, world_size):
        from chrome.data.loader import build_val_loader

        return build_val_loader(self.cfg, rank, world_size, log=self.log)

    def prepare(self, batch: dict) -> Prepared:
        inputs, timing = encode_t2a(batch, self.vae, self.text_encoder, self.layout, self.device, self.allow_tf32)
        return Prepared(inputs, inputs.seq.num_samples, inputs.seq.used / self.max_tokens, timing)

    def loss(self, model, inputs: T2AInputs, generators: Generators) -> LossOutput:
        sigma = self.sigma_sampler.sample(inputs.seq.num_samples, generator=generators.cpu)
        loss, per_sample = t2a_flow_loss(model, inputs, sigma, generators.device, self.reduction)
        return LossOutput(loss, per_sample, self._metric_of[inputs.sources.cpu()], sigma)

    # ------------------------------------------------------------ preview

    def preview_items(self) -> list[tuple[str, str, int, int, str | None, dict]]:
        """(name, caption, seconds, seed, ref_audio, meta): preview-set clips plus first train rows."""
        p = self.cfg["preview"]
        lo, hi = int(self.spec.min_seconds), int(self.spec.max_seconds)
        items: list[tuple[str, str, int, str | None, dict]] = []
        labels = set(p.get("labels") or [])
        if p.get("set"):
            for entry in json.loads(Path(p["set"]).read_text()):
                if labels and entry["label"] not in labels:
                    continue
                seconds = int(p["seconds"]) if p.get("seconds") else min(hi, max(lo, round(entry["duration"])))
                ref_audio = entry.get("ref_audio") or None
                meta = {
                    "label": entry.get("label", ""),
                    "domain": entry.get("domain", ""),
                    "group": entry.get("group") or entry.get("domain") or "",
                    "prompt_text": entry.get("prompt_text") or "",
                    "target_emotion": entry.get("target_emotion") or "",
                }
                items.append((f"preview_{entry['label'].replace(' ', '_')}", entry["caption"], seconds, ref_audio, meta))
        if self._train is not None and int(p.get("train_captions") or 0):
            loader, sampler = self._train
            indexes, streams = loader.dataset.indexes, sampler.streams
            for k in range(int(p["train_captions"])):
                stream = streams[k % len(streams)]
                if len(stream.rows) == 0:
                    continue
                row = int(stream.rows[(k // len(streams)) % len(stream.rows)])
                index = indexes[k % len(streams)]
                _, caption, _ = index.row(row)
                ref_path, _ = index.ref_row(row)
                meta = {"label": f"train_{stream.name}_{row}", "domain": stream.name, "group": "train_fit"}
                items.append((f"train_{stream.name}_{row}", caption, int(index.seconds[row]), ref_path or None, meta))
        ab_no_ref = bool(p.get("ab_no_ref")) and bool(self.layout.supports_ref)
        out_items: list[tuple[str, str, int, int, str | None, dict]] = []
        for i, (name, cap, sec, ref, meta) in enumerate(items):
            seed = int(p["seed"]) + i
            out_items.append((name, cap, sec, seed, ref, meta))
            if ab_no_ref and ref:
                ab_meta = dict(meta)
                ab_meta["is_noref_ab"] = True
                ab_meta["ab_pair"] = name
                out_items.append((f"{name}__noref", cap, sec, seed, None, ab_meta))
        return out_items

    def pipeline(self, model: ChromeDiT):
        from chrome.data.captions import load_caption_tokenizer
        from chrome.pipeline.t2a import T2APipeline

        return T2APipeline(
            model, self.text_encoder, self.vae, load_caption_tokenizer(self.cfg["data"]["tokenizer"]),
            self.spec, self.layout, float(self.cfg["flow"]["shift"]), device=self.device,
        )

    @torch.no_grad()
    def preview(self, model, items, out_dir: Path, keep: int) -> None:
        if not items:
            return
        from chrome.pipeline.t2a import _prepare_ref_wave

        p = self.cfg["preview"]
        names, captions, seconds, seeds, refs, metas = [], [], [], [], [], []
        for item in items:
            names.append(item[0])
            captions.append(item[1])
            seconds.append(item[2])
            seeds.append(item[3])
            refs.append(item[4] if len(item) > 4 else None)
            metas.append(dict(item[5]) if len(item) > 5 and isinstance(item[5], dict) else {})
        ref_arg = refs if (self.layout.supports_ref and any(r is not None for r in refs)) else None
        cfg_ref = p.get("cfg_ref")
        cfg_scale_no_ref = p.get("cfg_scale_no_ref")
        cfg_mode = str(p.get("cfg_mode", "ref_over_text"))
        ref_max_s = int((self.cfg["data"]["loader"].get("ref_audio") or {}).get("max_seconds", 6))
        waves = self.pipeline(model).generate(
            captions, seconds, int(p["steps"]), float(p["cfg_scale"]), batch=int(p["batch"]),
            seeds=seeds, sampler=str(p.get("sampler", "euler")),
            ref_audios=ref_arg, cfg_ref=None if cfg_ref is None else float(cfg_ref),
            ref_max_seconds=ref_max_s, cfg_mode=cfg_mode,
            cfg_scale_no_ref=None if cfg_scale_no_ref is None else float(cfg_scale_no_ref),
        )
        ref_dir = out_dir.parent / "ref"
        has_refs = ref_arg is not None
        if has_refs:
            ref_dir.mkdir(parents=True, exist_ok=True)
        for name, caption, sec, seed, ref_path, meta, wave in list(
            zip(names, captions, seconds, seeds, refs, metas, waves)
        )[:keep]:
            save_audio(out_dir / f"{name}.wav", wave, self.spec.sample_rate)
            # Keep <name>.txt strictly caption-only on primary clips so chrome.eval.asr_preview parses them unchanged.
            if not meta.get("is_noref_ab"):
                (out_dir / f"{name}.txt").write_text(caption + "\n")
            ref_rel = None
            if has_refs and ref_path:
                ref_dst = ref_dir / f"ref_{name}.wav"
                if not ref_dst.is_file():
                    ref_wave = _prepare_ref_wave(ref_path, self.spec, max_seconds=ref_max_s)
                    save_audio(ref_dst, ref_wave, self.spec.sample_rate)
                ref_rel = f"../ref/ref_{name}.wav"
            row = {
                "name": name,
                "label": meta.get("label", name),
                "domain": meta.get("domain", ""),
                "group": meta.get("group", ""),
                "caption": caption,
                "seconds": int(sec),
                "seed": int(seed),
                "ref_audio": ref_path,
                "ref_wav": ref_rel,
                "prompt_text": meta.get("prompt_text", ""),
                "target_emotion": meta.get("target_emotion", ""),
                "is_noref_ab": bool(meta.get("is_noref_ab")),
                "ab_pair": meta.get("ab_pair", ""),
                "cfg_scale": float(cfg_scale_no_ref) if (ref_path is None and cfg_scale_no_ref is not None) else float(p["cfg_scale"]),
                "cfg_ref": None if (cfg_ref is None or ref_path is None) else float(cfg_ref),
                "cfg_scale_no_ref": None if cfg_scale_no_ref is None else float(cfg_scale_no_ref),
                "cfg_mode": cfg_mode,
                "ref_max_seconds": ref_max_s,
            }
            # Per-clip sidecar avoids 8-rank race conditions overwriting a single shared preview_meta.json.
            (out_dir / f"{name}.meta.json").write_text(
                json.dumps(row, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
