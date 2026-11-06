"""Training-stability probes for ChromeDiT (docs/training_stability.html).

- ``time_embedding`` / ``final_modulation`` / ``block_modulation``: AdaLN modulation magnitude per timestep,
  computed straight from the weights (no data, no text encoder). The 1B run blew up after its σ → 1
  modulation had grown to ~400 while mid-σ stayed below ~7.
- ``grad_energy``: where Σ v (Adam second moment ≈ recent clipped grad²) sits, per parameter and per group.
- ``log_trend``: grad-norm minimum, growth since then, first alarm step and val best / last from log.jsonl.

Weights come through a getter ``name → tensor``, so the same code reads a safetensors file (offline, CPU)
or gathers full tensors from a live FSDP / DDP model (``trainer.weight_probe``).

    bash scripts/train/diagnose_t2a.sh outputs/train/t2a_1b
    bash scripts/train/diagnose_t2a.sh outputs/train/t2a_1b --optimizer --weights model
    bash scripts/train/diagnose_t2a.sh outputs/train/t2a_10b --checkpoint 100000 --json /tmp/t2a_10b_stability.json
"""

from __future__ import annotations

import argparse
import json
import math
import re
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path

import torch
import torch.nn.functional as F

from chrome.dit.config import DiTConfig
from chrome.dit.layers import timestep_sinusoid

Getter = Callable[[str], torch.Tensor]

PROBE_T = (0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0)
# Online probe: pure noise and mid σ (t = 1 − σ).
ONLINE_T = (0.0, 0.5)
CHUNKS = ("shift_msa", "scale_msa", "gate_msa", "shift_mlp", "scale_mlp", "gate_mlp")
# A smoothed grad norm this many times its running minimum marks the start of the drift.
ALARM_RATIO = 3.0


def _linear(get: Getter, prefix: str, x: torch.Tensor) -> torch.Tensor:
    weight = get(f"{prefix}.weight").float()
    bias = get(f"{prefix}.bias").float()
    return F.linear(x.to(weight.device), weight, bias)


def time_embedding(get: Getter, config: DiTConfig, t: torch.Tensor) -> torch.Tensor:
    """[T] → [T, time_embed_dim], the same function as ``TimeEmbedder.forward`` in fp32."""
    device = get("time_embedder.proj_in.weight").device
    t_freq = timestep_sinusoid(t.to(device, torch.float32) * config.time_scale, config.timestep_input_dim)
    emb = _linear(get, "time_embedder.proj_out", F.silu(_linear(get, "time_embedder.proj_in", t_freq)))
    if config.time_norm == "rmsnorm":
        emb = F.rms_norm(emb, (emb.shape[-1],), eps=config.norm_eps)
    return emb


def final_modulation(get: Getter, config: DiTConfig, t: torch.Tensor, emb: torch.Tensor | None = None) -> dict:
    """Per t: ‖t_emb‖, max |shift| and max |1 + scale| of the final layer (what the output head reads)."""
    emb = time_embedding(get, config, t) if emb is None else emb
    shift, scale = _linear(get, "final_layer.adaln_proj.linear", F.silu(emb)).chunk(2, dim=-1)
    return {
        "temb": emb.norm(dim=-1),
        "final_shift": shift.abs().amax(dim=-1),
        "final_scale": (1.0 + scale).abs().amax(dim=-1),
    }


def block_modulation(get: Getter, config: DiTConfig, t: torch.Tensor, emb: torch.Tensor | None = None) -> torch.Tensor:
    """[layers, T, 6]: max |modulation| per block, t and chunk (``CHUNKS``), over modalities and channels."""
    emb = time_embedding(get, config, t) if emb is None else emb
    T, M, H = emb.shape[0], config.modalities, config.hidden_size
    shared = None
    if config.adaln == "shared":
        shared = _linear(get, "shared_adaln.linear", F.silu(emb)).view(T, M, 6 * H)
    out = []
    for i in range(config.num_layers):
        if shared is None:
            mod = _linear(get, f"blocks.{i}.adaln_proj.linear", F.silu(emb)).view(T, M, 6 * H)
        else:
            mod = shared + get(f"blocks.{i}.adaln_proj.table").float().to(shared.device)[None]
        out.append(mod.view(T, M, 6, H).abs().amax(dim=(1, 3)))
    return torch.stack(out)


def online_probe(get: Getter, config: DiTConfig, ts: Iterable[float] = ONLINE_T) -> dict[str, float]:
    """Cheap per-log-step scalars: time embedding + final layer only (~4M parameters to gather)."""
    ts = list(ts)
    stats = final_modulation(get, config, torch.tensor(ts))
    return {f"mod/{key}_t{t:g}": float(values[i]) for key, values in stats.items() for i, t in enumerate(ts)}


def param_group(name: str) -> str:
    if name.startswith("blocks."):
        return "blocks.*.adaln_proj" if ".adaln_proj." in name else "blocks.* (attn / mlp / norm)"
    if name.startswith("final_layer."):
        return ".".join(name.split(".")[:2])
    if name.startswith("token_refiner."):
        return "token_refiner"
    return name.rsplit(".", 1)[0]


def grad_energy(state: Mapping[str, Mapping[str, torch.Tensor]]) -> tuple[list[tuple[str, float, float]], dict[str, float]]:
    """From an optimizer state keyed by parameter name: [(name, share, sqrt Σ v)] sorted, and share per group."""
    energy = {n: float(s["exp_avg_sq"].float().sum()) for n, s in state.items() if "exp_avg_sq" in s}
    total = sum(energy.values()) or 1.0
    rows = sorted(((n, e / total, math.sqrt(e)) for n, e in energy.items()), key=lambda r: -r[1])
    groups: dict[str, float] = {}
    for name, e in energy.items():
        groups[param_group(name)] = groups.get(param_group(name), 0.0) + e / total
    return rows, dict(sorted(groups.items(), key=lambda kv: -kv[1]))


def log_trend(path: Path, warmup_frac: float = 0.05, window: int = 10) -> dict:
    """Grad-norm trend of a run's log.jsonl. The minimum ignores the first ``warmup_frac`` of the records."""
    train, val = [], []
    with Path(path).open() as handle:
        for line in handle:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if row.get("event") == "train" and "grad_norm" in row:
                train.append(row)
            elif row.get("event") == "val":
                val.append(row)
    out: dict = {"train_rows": len(train)}
    if train:
        start = int(len(train) * warmup_frac)
        smooth = []
        for i in range(len(train)):
            chunk = sorted(r["grad_norm"] for r in train[max(0, i - window + 1) : i + 1])
            smooth.append(chunk[len(chunk) // 2])
        low = min(range(start, len(train)), key=lambda i: smooth[i]) if start < len(train) else 0
        alarm = next((train[i]["step"] for i in range(low, len(train)) if smooth[i] > ALARM_RATIO * smooth[low]), None)
        last = train[-1]
        out.update(
            min_step=train[low]["step"], min_grad_norm=smooth[low], last_step=last["step"],
            last_grad_norm=smooth[-1], growth=smooth[-1] / max(smooth[low], 1e-12), alarm_step=alarm,
            last_lr=last.get("lr"),
            last_gn={k[3:]: v for k, v in last.items() if k.startswith("gn/")},
        )
    if val:
        best = min(val, key=lambda r: r["loss"])
        out.update(val_best_step=best["step"], val_best=best["loss"], val_last_step=val[-1]["step"], val_last=val[-1]["loss"])
    return out


# ---------------------------------------------------------------- CLI


def _dit_config(ckpt_dir: Path, run_dir: Path) -> DiTConfig:
    trainer = ckpt_dir / "trainer.pt"
    if trainer.is_file():
        saved = torch.load(trainer, map_location="cpu", weights_only=False).get("dit")
        if saved:
            return DiTConfig.from_config(saved)
    from omegaconf import OmegaConf

    from chrome.train.checkpoint import dit_config

    return dit_config(OmegaConf.load(run_dir / "config.yaml"))


def _fmt(values: Iterable[float], width: int = 8) -> str:
    return "".join(f"{v:>{width}.1f}" for v in values)


def report_weights(path: Path, config: DiTConfig, ts: list[float], blocks: bool) -> dict:
    from safetensors import safe_open

    handle = safe_open(str(path), "pt")
    get = handle.get_tensor
    t = torch.tensor(ts)
    emb = time_embedding(get, config, t)
    final = final_modulation(get, config, t, emb)
    print(f"\n== {path.name}")
    print(f"  {'t = 1 − σ':<26}" + "".join(f"{v:>8g}" for v in ts))
    print(f"  {'‖t_emb‖':<26}" + _fmt(final["temb"].tolist()))
    print(f"  {'final max|shift|':<26}" + _fmt(final["final_shift"].tolist()))
    print(f"  {'final max|1+scale|':<26}" + _fmt(final["final_scale"].tolist()))
    result = {k: v.tolist() for k, v in final.items()}
    if blocks:
        mod = block_modulation(get, config, t, emb)  # [L, T, 6]
        per_t = mod.amax(dim=2)  # [L, T]
        worst = per_t.argmax(dim=0)
        print(f"  {'blocks max|mod| (all)':<26}" + _fmt(per_t.amax(dim=0).tolist()))
        print(f"  {'  … in block':<26}" + "".join(f"{int(b):>8d}" for b in worst))
        for k, kind in enumerate(("shift", "scale", "gate")):
            both = mod[:, :, [k, k + 3]].amax(dim=2).amax(dim=0)
            print(f"  {f'  max|{kind}| (msa, mlp)':<26}" + _fmt(both.tolist()))
        result["blocks_max"] = per_t.amax(dim=0).tolist()
        result["blocks_worst"] = worst.tolist()
    mid = min(range(len(ts)), key=lambda i: abs(ts[i] - 0.5))
    ratio = final["final_shift"][0] / final["final_shift"][mid].clamp(min=1e-6)
    print(f"  final max|shift| t={ts[0]:g} / t={ts[mid]:g}: {float(ratio):.1f}× (1B diverged at ~160×, 10B@100k ~6×)")
    return result


def report_optimizer(path: Path, top: int) -> dict:
    state = torch.load(path, map_location="cpu", weights_only=False, mmap=True)["state"]
    rows, groups = grad_energy(state)
    print(f"\n== {path.name}: Σ v (Adam second moment ≈ recent clipped grad²), sqrt total {math.sqrt(sum(r[2] ** 2 for r in rows)):.3f}")
    for group, share in groups.items():
        if share >= 1e-3:
            print(f"  {group:<40} {share:7.2%}")
    print(f"  top {top} parameters:")
    for name, share, norm in rows[:top]:
        print(f"    {name:<52} {share:7.2%}  ‖·‖ {norm:.4f}")
    return {"groups": groups, "top": [{"name": n, "share": s, "norm": g} for n, s, g in rows[:top]]}


def report_log(path: Path) -> dict:
    trend = log_trend(path)
    print(f"\n== {path}")
    if "min_step" in trend:
        alarm = trend["alarm_step"]
        print(f"  grad_norm min {trend['min_grad_norm']:.4f} @ {trend['min_step']}, last {trend['last_grad_norm']:.4f} "
              f"@ {trend['last_step']} ({trend['growth']:.1f}×); >{ALARM_RATIO:g}× min first at "
              f"{alarm if alarm is not None else '—'}; lr {trend['last_lr']}")
        if trend["last_gn"]:
            print("  last gn groups: " + ", ".join(f"{k} {v:.4g}" for k, v in trend["last_gn"].items()))
    if "val_best" in trend:
        print(f"  val best {trend['val_best']:.4f} @ {trend['val_best_step']}, last {trend['val_last']:.4f} @ {trend['val_last_step']}")
    return trend


def main(argv: list[str] | None = None) -> None:
    from chrome.train import checkpoint as ckpt

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run", help="family dir (newest stamp), run dir, or a step_* directory")
    p.add_argument("--checkpoint", default="latest", help="latest, a step number, or a step_* name")
    p.add_argument("--weights", nargs="+", default=["model", "ema"], choices=["model", "ema"])
    p.add_argument("--t", nargs="+", type=float, default=list(PROBE_T), help="t = 1 − σ values to probe")
    p.add_argument("--no-blocks", action="store_true", help="skip per-block AdaLN (faster on 10B)")
    p.add_argument("--optimizer", action="store_true", help="also read optimizer.pt (10B: ~120 GB, mmap)")
    p.add_argument("--top", type=int, default=12)
    p.add_argument("--json", default=None, help="write every number to this file")
    args = p.parse_args(argv)

    path = Path(args.run)
    if re.match(r"^step_\d+$", path.name) and (path / ckpt.TRAINER).is_file():
        ckpt_dir, run_dir = path, path.parents[1]
    else:
        run_dir = ckpt.find_run_dir(path)
        ckpt_dir = ckpt.resolve_checkpoint(run_dir, args.checkpoint)
    config = _dit_config(ckpt_dir, run_dir)
    print(f"[diagnose] {ckpt_dir} | layers {config.num_layers}, hidden {config.hidden_size}, adaln {config.adaln}, "
          f"time_scale {config.time_scale:g}, time_norm {config.time_norm}")

    result: dict = {"checkpoint": str(ckpt_dir)}
    if (run_dir / "log.jsonl").is_file():
        result["log"] = report_log(run_dir / "log.jsonl")
    for which in args.weights:
        file = ckpt_dir / (ckpt.MODEL_FILE if which == "model" else ckpt.EMA_FILE)
        if not file.is_file():
            print(f"\n== {file.name} missing (sharded checkpoint? bash scripts/train/export_t2a.sh {run_dir} "
                  f"--checkpoint {ckpt_dir.name} --weights {which})")
            continue
        result[which] = report_weights(file, config, list(args.t), not args.no_blocks)
    if args.optimizer:
        if (ckpt_dir / ckpt.OPTIMIZER).is_file():
            result["optimizer"] = report_optimizer(ckpt_dir / ckpt.OPTIMIZER, args.top)
        else:
            print(f"\n== {ckpt.OPTIMIZER} missing (sharded checkpoints keep Adam state in state/)")
    if args.json:
        Path(args.json).write_text(json.dumps(result, indent=1))
        print(f"\n[diagnose] → {args.json}")


if __name__ == "__main__":
    main()
