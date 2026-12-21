"""Dual-scale (cfg_scale, cfg_ref) Pareto grid sweep for Chrome T2A voice cloning + emotion control.

Generates clips across a Cartesian grid of ``--cfg-grid`` x ``--cfg-ref-grid`` on a prompt file
(default: all reference-conditioned items in ``configs/eval/preview_set_ref_emo.json``), scores every
grid cell with WavLM-SV ``SIM-o``, ``ΔSIM``, TorchScript ``DNSMOS``, and cross-emotion F0 / RMS spans
(plus Qwen3-ASR ``err`` & ``prompt_leak`` if ``asr.jsonl`` is produced), and plots the Pareto frontier.

Executable commands:
    CUDA_VISIBLE_DEVICES=0 bash scripts/eval/sweep_cfg_ref.sh \
      --ckpt outputs/train/t2a_10b_s20_v5_ref_emo_full/checkpoints/step_0005000 \
      --out outputs/eval/sweep_v5_5k
    CUDA_VISIBLE_DEVICES=0 bash scripts/eval/sweep_cfg_ref.sh \
      --ckpt outputs/train/t2a_10b_s20_v5_ref_emo_full/checkpoints/step_0005000 \
      --cfg-grid 3.0,4.0,5.0 --cfg-ref-grid 1.0,1.5,2.0,2.5,3.0 --out outputs/eval/sweep_v5_5k
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import torch

from chrome.config import load_config
from chrome.data.audio_io import save_audio
from chrome.eval.ref_emo_preview import (
    DEFAULT_DNSMOS_DIR,
    DEFAULT_PREVIEW_SET,
    DEFAULT_SV_MODEL,
    EmotionClassifier,
    SpeakerEncoder,
    TorchDnsMosScorer,
    evaluate_step,
    render_html_report,
    write_jsonl,
)
from chrome.paths import resolve_path
from chrome.pipeline.t2a import T2APipeline, _prepare_ref_wave
from chrome.spec import AudioSpec
from chrome.train.cli import resolve_infer_source


def parse_floats(spec: str) -> list[float]:
    return [float(x.strip()) for x in spec.split(",") if x.strip()]


def plot_pareto(out_dir: Path, rows: list[dict[str, Any]]) -> Path | None:
    if not rows:
        return None
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    cfgs = sorted({r["cfg_scale"] for r in rows})
    colors = plt.get_cmap("tab10").colors

    for idx, cfg in enumerate(cfgs):
        sub = sorted([r for r in rows if r["cfg_scale"] == cfg], key=lambda x: x["cfg_ref"])
        xs = [r["cfg_ref"] for r in sub]
        sims = [r["sim_o"] if r["sim_o"] is not None else float("nan") for r in sub]
        moss = [r["dnsmos_ovr"] if r["dnsmos_ovr"] is not None else float("nan") for r in sub]
        spans = [r["cross_emo_f0_span_st"] if r["cross_emo_f0_span_st"] is not None else float("nan") for r in sub]
        c = colors[idx % len(colors)]

        axes[0].plot(xs, sims, marker="o", lw=1.8, color=c, label=f"cfg={cfg:g}")
        axes[1].plot(xs, spans, marker="s", lw=1.8, color=c, label=f"cfg={cfg:g}")
        axes[2].plot(sims, moss, marker="^", lw=1.8, color=c, label=f"cfg={cfg:g}")
        for r in sub:
            if r["sim_o"] is not None and r["dnsmos_ovr"] is not None:
                axes[2].annotate(f"{r['cfg_ref']:g}", (r["sim_o"], r["dnsmos_ovr"]), fontsize=7, xytext=(3, 3), textcoords="offset points")

    axes[0].set_title("Speaker Similarity vs cfg_ref")
    axes[0].set_xlabel("cfg_ref")
    axes[0].set_ylabel("SIM-o (higher better)")
    axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=8)

    axes[1].set_title("Cross-Emotion F0 Span vs cfg_ref")
    axes[1].set_xlabel("cfg_ref")
    axes[1].set_ylabel("F0 span semitones (higher = less prosody lock)")
    axes[1].grid(alpha=0.3)
    axes[1].legend(fontsize=8)

    axes[2].set_title("Pareto Frontier: SIM-o vs DNSMOS OVRL")
    axes[2].set_xlabel("SIM-o")
    axes[2].set_ylabel("DNSMOS OVRL")
    axes[2].grid(alpha=0.3)
    axes[2].legend(fontsize=8)

    fig.suptitle(f"Dual-Scale CFG Pareto Sweep · {out_dir.name}", fontsize=12)
    fig.tight_layout()
    out = out_dir / "pareto_plot.png"
    fig.savefig(out, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ckpt", required=True, help="Chrome run dir, family dir, or checkpoints/step_*")
    parser.add_argument("--out", type=Path, required=True, help="output directory for grid wavs, TSV, and plots")
    parser.add_argument("--prompt-file", type=Path, default=Path(DEFAULT_PREVIEW_SET))
    parser.add_argument("--only-ref", action="store_true", default=True, help="evaluate only ref_audio items (default: True)")
    parser.add_argument("--include-noref", action="store_true", help="also include non-ref items in the sweep")
    parser.add_argument("--cfg-grid", default="3.5,4.0,5.0", help="comma-separated cfg_scale values")
    parser.add_argument("--cfg-ref-grid", default="1.0,1.5,2.0,2.5,3.0", help="comma-separated cfg_ref values")
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--sampler", default="euler")
    parser.add_argument("--weights", default="ema", choices=("ema", "model"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--ref-max-seconds", type=int, default=6)
    parser.add_argument("--sv-model", default=DEFAULT_SV_MODEL)
    parser.add_argument("--dnsmos-dir", default=DEFAULT_DNSMOS_DIR)
    parser.add_argument("--emo-model", default="")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--score-only", action="store_true", help="skip DiT generation and score existing grid dirs")
    args = parser.parse_args(argv)

    out_dir = resolve_path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    prompt_path = resolve_path(args.prompt_file)
    entries = json.loads(prompt_path.read_text(encoding="utf-8"))
    if not args.include_noref:
        entries = [e for e in entries if e.get("ref_audio")]
    if not entries:
        raise SystemExit(f"No prompts selected from {prompt_path}")

    cfgs = parse_floats(args.cfg_grid)
    cfg_refs = parse_floats(args.cfg_ref_grid)
    grid = [(c, r) for c in cfgs for r in cfg_refs]
    print(f"[sweep] {len(entries)} clips x {len(grid)} (cfg, cfg_ref) points -> {out_dir}", flush=True)

    # Phase 1: Generate all missing grid cells using T2APipeline once in memory
    if not args.score_only:
        run_dir, ckpt = resolve_infer_source(None, str(resolve_path(args.ckpt)))
        cfg = load_config(run_dir / "config.yaml")
        spec = AudioSpec.from_config(cfg)
        lo, hi = int(spec.min_seconds), int(spec.max_seconds)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        pipe = T2APipeline.from_checkpoint(run_dir, ckpt, weights=args.weights, device=device)

        ref_dir = out_dir / "ref"
        ref_dir.mkdir(parents=True, exist_ok=True)
        for entry in entries:
            if entry.get("ref_audio"):
                name = f"preview_{entry['label'].replace(' ', '_')}"
                dst = ref_dir / f"ref_{name}.wav"
                if not dst.is_file():
                    save_audio(dst, _prepare_ref_wave(entry["ref_audio"], spec, max_seconds=args.ref_max_seconds), spec.sample_rate)

        names = [f"preview_{e['label'].replace(' ', '_')}" for e in entries]
        captions = [e["caption"] for e in entries]
        seconds = [min(hi, max(lo, round(float(e.get("duration", 8.0))))) for e in entries]
        seeds = [args.seed + i for i in range(len(entries))]
        refs = [e.get("ref_audio") or None for e in entries]

        for cfg_scale, cfg_ref in grid:
            cell_dir = out_dir / f"cfg{cfg_scale:g}_ref{cfg_ref:g}"
            cell_dir.mkdir(parents=True, exist_ok=True)
            if not args.force and all((cell_dir / f"{n}.wav").is_file() for n in names):
                print(f"[sweep] skip existing {cell_dir.name}", flush=True)
                continue
            t0 = time.perf_counter()
            waves = pipe.generate(
                captions, seconds, args.steps, cfg_scale, batch=args.batch, seeds=seeds,
                sampler=args.sampler, ref_audios=refs, cfg_ref=cfg_ref, ref_max_seconds=args.ref_max_seconds,
            )
            meta_rows = []
            for e, n, sec, sd, w in zip(entries, names, seconds, seeds, waves):
                save_audio(cell_dir / f"{n}.wav", w, spec.sample_rate)
                (cell_dir / f"{n}.txt").write_text(e["caption"] + "\n", encoding="utf-8")
                meta_rows.append({
                    "name": n,
                    "label": e["label"],
                    "domain": e.get("domain", ""),
                    "group": e.get("group") or e.get("domain") or "",
                    "caption": e["caption"],
                    "seconds": sec,
                    "seed": sd,
                    "ref_audio": e.get("ref_audio"),
                    "ref_wav": f"../ref/ref_{n}.wav" if e.get("ref_audio") else None,
                    "prompt_text": e.get("prompt_text", ""),
                    "target_emotion": e.get("target_emotion", ""),
                    "cfg_scale": cfg_scale,
                    "cfg_ref": cfg_ref,
                    "ref_max_seconds": args.ref_max_seconds,
                })
            (cell_dir / "preview_meta.json").write_text(json.dumps(meta_rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            print(f"[sweep] generated {cell_dir.name} ({time.perf_counter() - t0:.1f}s)", flush=True)

        del pipe
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Phase 2: Score every cell
    eval_device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    sv_encoder = None
    if args.sv_model:
        try:
            sv_encoder = SpeakerEncoder(args.sv_model, eval_device)
        except Exception as exc:
            print(f"[sweep] WARN: SV model unavailable ({exc})", flush=True)
    dnsmos_scorer = None
    if args.dnsmos_dir and resolve_path(args.dnsmos_dir).is_dir():
        dnsmos_scorer = TorchDnsMosScorer(resolve_path(args.dnsmos_dir), eval_device)
    emo_classifier = EmotionClassifier(args.emo_model, eval_device) if args.emo_model else None

    summary_rows: list[dict[str, Any]] = []
    for idx, (cfg_scale, cfg_ref) in enumerate(grid):
        cell_dir = out_dir / f"cfg{cfg_scale:g}_ref{cfg_ref:g}"
        if not cell_dir.is_dir():
            continue
        rows, summary = evaluate_step(
            cell_dir,
            fallback_preview_set=prompt_path,
            sv_encoder=sv_encoder,
            dnsmos_scorer=dnsmos_scorer,
            emo_classifier=emo_classifier,
            export_ref_dir=out_dir / "ref",
        )
        write_jsonl(cell_dir / "ref_eval.jsonl", rows)
        (cell_dir / "ref_eval_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        render_html_report(idx, rows, summary, cell_dir, out_dir / f"review_{cell_dir.name}.html", out_dir / "ref")
        summary_rows.append({"cell": cell_dir.name, "cfg_scale": cfg_scale, "cfg_ref": cfg_ref, **summary})

    cols = [
        "cell", "cfg_scale", "cfg_ref", "sim_o", "sim_gain", "cross_emo_sim_o",
        "cross_emo_f0_span_st", "cross_emo_rms_span_db", "asr_err_ref", "prompt_leak", "dnsmos_ovr", "flagged_clips",
    ]
    lines = ["\t".join(cols)]
    for r in summary_rows:
        lines.append("\t".join("" if r.get(c) is None else str(r[c]) for c in cols))
    tsv_path = out_dir / "pareto_summary.tsv"
    tsv_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    plot_path = plot_pareto(out_dir, summary_rows)
    print(f"[sweep] wrote {tsv_path}" + (f" and {plot_path}" if plot_path else ""), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
