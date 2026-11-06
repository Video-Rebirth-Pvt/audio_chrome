"""Self-check of the training-stability tools (CPU, a few seconds).

Run from anywhere:
    python tests/test_stability.py

Checks:
  1. TimeEmbedder: default = the H3 formula; time_scale / time_norm=rmsnorm change only what they claim
  2. chrome.eval.stability reproduces the model's own time embedding, final-layer and block AdaLN (per_layer
     and shared), so offline / online probes read the numbers the forward uses
  3. σ buckets, milestone checkpoints survive keep_ckpts pruning, grad_energy shares, log_trend alarm
Exits 1 if any check fails.
"""

from __future__ import annotations

import json
import math
import sys
import tempfile
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from chrome.dit.config import DiTConfig  # noqa: E402
from chrome.dit.model import ChromeDiT  # noqa: E402
from chrome.eval import stability  # noqa: E402
from chrome.flow.schedule import SIGMA_BUCKETS, sigma_bucket, sigma_bucket_names  # noqa: E402
from chrome.train import checkpoint as ckpt  # noqa: E402

FAILED: list[str] = []


def check(name: str, ok: bool, **info) -> None:
    extra = "  (" + ", ".join(f"{k}={v}" for k, v in info.items()) + ")" if info else ""
    print(f"[{'PASS' if ok else 'FAIL'}] {name}{extra}")
    if not ok:
        FAILED.append(name)


def tiny(**overrides) -> ChromeDiT:
    torch.manual_seed(0)
    model = ChromeDiT(DiTConfig(text_dim=64, **overrides))
    model.init_weights()
    with torch.no_grad():
        for p in model.parameters():
            p.add_(0.05 * torch.randn_like(p))
    return model.eval()


def getter(model):
    params = dict(model.named_parameters())
    return lambda name: params[name].detach()


def check_time_embedder() -> None:
    model = tiny()
    te = model.time_embedder
    t = torch.tensor([0.0, 0.3, 1.0])
    half = te.frequency_embedding_size // 2
    freqs = torch.exp(-math.log(10000.0) * torch.arange(half, dtype=torch.float32) / half)
    args = t[:, None] * freqs[None]
    h3 = te.proj_out(F.silu(te.proj_in(torch.cat([args.cos(), args.sin()], -1))))
    with torch.no_grad():
        check("TimeEmbedder default = H3 formula", torch.equal(te(t), h3))
        scaled = tiny(time_scale=1000.0).time_embedder
        check("time_scale multiplies t before the sinusoid",
              torch.allclose(scaled(t), te(t * 1000.0), atol=1e-5))
        normed = tiny(time_norm="rmsnorm")
        out = normed.time_embedder(t)
        rms = out.pow(2).mean(-1).sqrt()
        check("time_norm=rmsnorm: unit RMS, no new parameters",
              torch.allclose(rms, torch.ones_like(rms), atol=1e-3)
              and set(normed.state_dict()) == set(model.state_dict()), rms=rms.tolist())


def check_probes() -> None:
    t = torch.tensor(list(stability.PROBE_T))
    for kind, extra in (("per_layer", {}), ("shared", {}), ("per_layer", {"time_norm": "rmsnorm", "time_scale": 1000.0})):
        model = tiny(adaln=kind, **extra)
        config, get = model.config, getter(model)
        with torch.no_grad():
            emb = model.time_embedder(t)
            probe_emb = stability.time_embedding(get, config, t)
            shift, scale = model.final_layer.adaln_proj(emb)
            final = stability.final_modulation(get, config, t)
            shared = model.shared_adaln(emb) if hasattr(model, "shared_adaln") else None
            expect = []
            for block in model.blocks:
                chunks = block.adaln_proj(emb, shared)  # each [T·M, H]
                stacked = torch.stack(chunks, 1).view(len(t), config.modalities, 6, -1)
                expect.append(stacked.abs().amax(dim=(1, 3)))
            blocks = stability.block_modulation(get, config, t)
        label = f"adaln={kind}" + (", time_norm+scale" if extra else "")
        check(f"probe = model forward: time embedding, final layer, blocks ({label})",
              torch.allclose(probe_emb, emb, atol=1e-5)
              and torch.allclose(final["final_shift"], shift.abs().amax(-1), atol=1e-5)
              and torch.allclose(final["final_scale"], (1 + scale).abs().amax(-1), atol=1e-5)
              and torch.allclose(blocks, torch.stack(expect), atol=1e-5))
    online = stability.online_probe(getter(model), model.config)
    check("online probe keys", sorted(online) == sorted(
        f"mod/{k}_t{v:g}" for k in ("temb", "final_shift", "final_scale") for v in stability.ONLINE_T))


def check_bookkeeping(tmp: Path) -> None:
    names = sigma_bucket_names()
    check("σ buckets cover [0, 1], σ = 1 in the last one",
          len(names) == len(SIGMA_BUCKETS) - 1 and sigma_bucket(0.0) == 0 and sigma_bucket(0.2) == 1
          and sigma_bucket(0.97) == len(names) - 1 and sigma_bucket(1.0) == len(names) - 1, names=names)

    run = tmp / "run"
    for s in range(2000, 32001, 2000):
        path = ckpt.step_dir(run, s)
        path.mkdir(parents=True)
        torch.save({"step": s}, path / ckpt.TRAINER)
        ckpt.write_latest(run, s, keep=1, keep_every=10000)
    kept = sorted(p.name for p in (run / "checkpoints").glob("step_*"))
    check("keep_every: milestones survive keep_ckpts pruning",
          kept == ["step_0010000", "step_0020000", "step_0030000", "step_0032000"], kept=kept)

    state = {"a": {"exp_avg_sq": torch.full((4,), 3.0)}, "final_layer.audio_out.weight": {"exp_avg_sq": torch.ones(4)},
             "blocks.0.adaln_proj.linear.weight": {"exp_avg_sq": torch.zeros(2)}}
    rows, groups = stability.grad_energy(state)
    check("grad_energy: shares sum to 1, sorted, grouped",
          abs(sum(r[1] for r in rows) - 1) < 1e-9 and rows[0][0] == "a" and abs(groups["final_layer.audio_out"] - 0.25) < 1e-9)

    log = tmp / "log.jsonl"
    norms = [1.0] * 5 + [0.05] * 40 + [0.05 * 1.1 ** k for k in range(40)]
    with log.open("w") as handle:
        for i, g in enumerate(norms):
            handle.write(json.dumps({"event": "train", "step": 20 * (i + 1), "grad_norm": g, "lr": 1e-4}) + "\n")
        handle.write(json.dumps({"event": "val", "step": 1000, "loss": 0.3}) + "\n")
        handle.write(json.dumps({"event": "val", "step": 1600, "loss": 0.31}) + "\n")
    trend = stability.log_trend(log)
    first_over = 20 * (45 + next(k for k in range(40) if 1.1 ** k > stability.ALARM_RATIO) + 1)
    # The rolling median (10 records) lags the raw norm by up to half a window.
    check("log_trend: post-warmup minimum, alarm when the smoothed norm passes 3× min, val best",
          abs(trend["min_grad_norm"] - 0.05) < 1e-9 and trend["alarm_step"] is not None
          and first_over <= trend["alarm_step"] <= first_over + 20 * 10
          and trend["val_best_step"] == 1000, alarm=trend["alarm_step"], first_over=first_over)


def main() -> int:
    check_time_embedder()
    check_probes()
    with tempfile.TemporaryDirectory(prefix="chrome_stability_") as tmp:
        check_bookkeeping(Path(tmp))
    print(f"\n{len(FAILED)} failed" if FAILED else "\nall passed")
    return 1 if FAILED else 0


if __name__ == "__main__":
    sys.exit(main())
