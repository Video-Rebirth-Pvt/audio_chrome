#!/usr/bin/env python3
"""SFX & Music Ref-vs-Text balance sweep (static CFG grid + Timestep-Scheduled CFG + offline A/B HTML).

Compares multiple (cfg_scale, cfg_ref) policies under the EXACT SAME seed on SFX/Music reference items
(default: #18 sfx ref rain thunder and #17 music ref solo piano from preview_set_v7_ref_multilang.json),
including a Timestep-Scheduled CFG mode where early high-noise steps prioritize Text event structure
(e.g. distant thunder) and later low-noise steps boost Ref acoustic texture.

Executable command:
    CUDA_VISIBLE_DEVICES=0 bash scripts/eval/sweep_sfx_music_ref.sh \
      --ckpt outputs/train/t2a_10b_s20_v7_ref_multilang/20261209_072818/checkpoints/step_0007000 \
      --out outputs/eval/sfx_music_ref_balance_v7_7k
"""

from __future__ import annotations

import argparse
import base64
from dataclasses import dataclass
import html
import io
import json
from pathlib import Path
import time

import numpy as np
import soundfile as sf
import torch

from chrome.data.audio_io import save_audio
from chrome.data.batch import encode_optional_waves
from chrome.data.captions import NULL_CAPTION
from chrome.dit.packing import pack_audio, unpack_audio
from chrome.flow.sampler import build_sampler
from chrome.pipeline.t2a import T2APipeline, _prepare_ref_wave


@dataclass
class BalancePolicy:
    key: str
    title: str
    desc: str
    use_ref: bool
    # Static or scheduled (sigma >= split -> early, sigma < split -> late)
    cfg_early: float
    ref_early: float
    cfg_late: float | None = None
    ref_late: float | None = None
    sigma_split: float = 0.72

    def scales_at(self, sigma: float) -> tuple[float, float]:
        if self.cfg_late is None or self.ref_late is None:
            return self.cfg_early, self.ref_early
        if sigma >= self.sigma_split:
            return self.cfg_early, self.ref_early
        return self.cfg_late, self.ref_late


DEFAULT_POLICIES: list[BalancePolicy] = [
    BalancePolicy(
        key="00_noref_cfg35",
        title="No-Ref 纯文本基准",
        desc="cfg=3.5, 无 Ref（检验模型本身是否会生成雷声/完整编曲）",
        use_ref=False,
        cfg_early=3.5,
        ref_early=0.0,
    ),
    BalancePolicy(
        key="01_speech_default_20_30",
        title="Baseline (Speech默认 2.0 / 3.0)",
        desc="cfg=2.0, cfg_ref=3.0（当前默认：强 Ref 压制新增文本事件）",
        use_ref=True,
        cfg_early=2.0,
        ref_early=3.0,
    ),
    BalancePolicy(
        key="02_balanced_35_20",
        title="均衡档 (3.5 / 2.0)",
        desc="cfg=3.5, cfg_ref=2.0（Text 与 Ref 温和平衡）",
        use_ref=True,
        cfg_early=3.5,
        ref_early=2.0,
    ),
    BalancePolicy(
        key="03_text_first_40_15",
        title="Text优先 A (4.0 / 1.5)",
        desc="cfg=4.0, cfg_ref=1.5（Text 主导事件，Ref 提供背景底色）",
        use_ref=True,
        cfg_early=4.0,
        ref_early=1.5,
    ),
    BalancePolicy(
        key="04_text_first_45_10",
        title="Text优先 B (4.5 / 1.0)",
        desc="cfg=4.5, cfg_ref=1.0（最强文本事件服从 + 轻度环境贴合）",
        use_ref=True,
        cfg_early=4.5,
        ref_early=1.0,
    ),
    BalancePolicy(
        key="05_scheduled_45_05_to_30_22",
        title="分时间步调度 (Timestep-Scheduled)",
        desc="σ≥0.72(前~27步): cfg=4.5, ref=0.5 建事件骨架 → σ<0.72(后~23步): cfg=3.0, ref=2.2 贴声学质感",
        use_ref=True,
        cfg_early=4.5,
        ref_early=0.5,
        cfg_late=3.0,
        ref_late=2.2,
        sigma_split=0.72,
    ),
]


@torch.no_grad()
def generate_with_policy(
    pipe: T2APipeline,
    caption: str,
    seconds: float,
    ref_audio: str | Path | None,
    policy: BalancePolicy,
    *,
    steps: int = 50,
    seed: int = 0,
    ref_max_seconds: int = 6,
    sampler: str = "euler",
) -> torch.Tensor:
    """Single-item generation supporting both static and timestep-scheduled (cfg_scale, cfg_ref)."""
    if not policy.use_ref or ref_audio is None:
        return pipe.generate(
            [caption],
            [seconds],
            steps=steps,
            cfg_scale=policy.cfg_early,
            seeds=[seed],
            batch=1,
            sampler=sampler,
            ref_audios=[None],
            cfg_ref=None,
            cfg_scale_no_ref=policy.cfg_early,
        )[0]

    # Always run 3-way ref_over_text so both static & scheduled policies follow identical branch numerics.
    channels = pipe.spec.channels
    frames = pipe.spec.frames_for_seconds(seconds)
    ref_wave = _prepare_ref_wave(ref_audio, pipe.spec, max_seconds=ref_max_seconds)
    ref_latent = encode_optional_waves(pipe.vae, [ref_wave], device=pipe.device, allow_tf32=False)[0]
    ref_frames = ref_latent.shape[-1]

    pos_ids = pipe.token_ids([caption])[0]
    neg_ids = pipe.token_ids([NULL_CAPTION])[0]
    pos_emb, neg_emb = pipe.text_encoder.encode([pos_ids, neg_ids])

    # 3 branches: [both (text+ref), text_only (text+no_ref), uncond (neg+no_ref)]
    text_lens = [len(pos_ids), len(pos_ids), len(neg_ids)]
    all_frames = [frames, frames, frames]
    all_ref_frames = [ref_frames, 0, 0]
    seq = pipe.layout.pack(text_lens, all_frames, channels, ref_frames=all_ref_frames).to(pipe.device)
    text_rows = torch.cat([pos_emb, pos_emb, neg_emb]).to(pipe.device)
    packed_ref = pack_audio(ref_latent).to(pipe.device)

    gen = torch.Generator().manual_seed(int(seed))
    noise = [torch.randn(channels, pipe.spec.latent_channels, frames, generator=gen).to(pipe.device)]

    def velocity(xs: list[torch.Tensor], sigma: float) -> list[torch.Tensor]:
        px = pack_audio(xs[0])
        rows = torch.cat([packed_ref, px, px, px])
        t_rows = seq.row_timesteps(torch.full((seq.num_samples,), 1.0 - sigma, device=pipe.device))
        with pipe._autocast():
            audio, _ = pipe.dit(seq, rows, text_rows, t_rows)
        vb, vt, vu = [unpack_audio(part, channels) for part in seq.split_target_audio(audio.float())]
        s_text, s_ref = policy.scales_at(sigma)
        return [vu + s_text * (vt - vu) + s_ref * (vb - vt)]

    latents = build_sampler({"kind": sampler, "steps": steps, "shift": pipe.shift}).sample(velocity, noise)
    return pipe.decode(latents)[0]


def audio_diagnostics(wave: torch.Tensor, sr: int) -> dict:
    """Compute acoustic stats including <150 Hz low-frequency rumble ratio (proxy for distant thunder)."""
    mono = wave.mean(dim=0).float().cpu().numpy() if wave.ndim == 2 else wave.float().cpu().numpy()
    rms = float(np.sqrt(np.mean(mono**2) + 1e-12))
    rms_db = 20.0 * np.log10(rms + 1e-12)
    peak = float(np.max(np.abs(mono)) + 1e-12)

    # Frame-wise <150 Hz low-frequency energy vs total energy (100ms windows)
    win = int(0.1 * sr)
    n_win = max(1, len(mono) // win)
    freqs = np.fft.rfftfreq(win, d=1.0 / sr)
    low_mask = (freqs >= 25.0) & (freqs <= 150.0)
    low_ratios = []
    for k in range(n_win):
        seg = mono[k * win : (k + 1) * win]
        spec = np.abs(np.fft.rfft(seg)) ** 2
        tot = float(spec.sum()) + 1e-12
        low_ratios.append(float(spec[low_mask].sum()) / tot)

    return {
        "rms_db": round(rms_db, 1),
        "peak": round(peak, 3),
        "low150_mean_pct": round(100.0 * float(np.mean(low_ratios)), 1),
        "low150_p95_pct": round(100.0 * float(np.percentile(low_ratios, 95)), 1),
    }


def _wav_to_b64_data_uri(wave: torch.Tensor, sr: int) -> str:
    buf = io.BytesIO()
    arr = wave.detach().float().cpu().clamp(-1.0, 1.0).numpy()
    data = arr.T if arr.ndim == 2 else arr
    sf.write(buf, data, sr, format="WAV", subtype="PCM_16")
    return "data:audio/wav;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def build_html(results: list[dict], ckpt_label: str, out_html: Path) -> None:
    cards = []
    for item_idx, item in enumerate(results):
        ref_uri = item["ref_uri"]
        ref_diag = item["ref_diag"]
        cols = []
        for c_idx, run in enumerate(item["runs"]):
            aid = f"aud_{item_idx}_{c_idx}"
            d = run["diag"]
            is_sched = "scheduled" in run["key"]
            border = "#7cf0c4" if is_sched else ("#ff8a4c" if "noref" in run["key"] else "rgba(148,163,184,.25)")
            cols.append(
                f"""
                <div class="run-card" style="border-color:{border}">
                  <div class="run-title">{html.escape(run['title'])}</div>
                  <div class="run-desc">{html.escape(run['desc'])}</div>
                  <audio id="{aid}" controls preload="none" src="{run['uri']}"></audio>
                  <div class="metrics">
                    <span>RMS <b>{d['rms_db']} dB</b></span>
                    <span>&lt;150Hz 均值 <b>{d['low150_mean_pct']}%</b></span>
                    <span>&lt;150Hz P95 <b>{d['low150_p95_pct']}%</b></span>
                  </div>
                </div>"""
            )
        cards.append(
            f"""
            <section class="item">
              <div class="item-head">
                <div>
                  <span class="tag">{html.escape(item['domain'])}</span>
                  <span class="label">{html.escape(item['label'])}</span>
                  <span class="dur">{item['duration']:.0f}s · seed={item['seed']}</span>
                </div>
              </div>
              <div class="caption"><b>Prompt Caption:</b> <code>{html.escape(item['caption'])}</code></div>
              <div class="ref-box">
                <div><b>Reference Audio (6s 裁剪窗)</b> · RMS {ref_diag['rms_db']} dB · &lt;150Hz 均值 {ref_diag['low150_mean_pct']}% / P95 {ref_diag['low150_p95_pct']}%</div>
                <audio controls preload="none" src="{ref_uri}"></audio>
              </div>
              <div class="grid">{''.join(cols)}</div>
            </section>"""
        )

    doc = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>SFX / Music Ref–Text Balance Sweep | {html.escape(ckpt_label)}</title>
<style>
  body {{ margin:0; padding:24px; background:#0b1020; color:#e8eefc; font-family:"Segoe UI","PingFang SC",sans-serif; }}
  .wrap {{ max-width:1280px; margin:0 auto; }}
  h1 {{ font-size:1.5rem; margin:0 0 8px; }}
  .sub {{ color:#9aa8c7; font-size:14px; margin-bottom:22px; }}
  .item {{ background:#141d35; border:1px solid rgba(148,163,184,.2); border-radius:18px; padding:20px; margin-bottom:22px; }}
  .item-head {{ display:flex; justify-content:space-between; align-items:center; margin-bottom:10px; }}
  .tag {{ background:rgba(196,160,255,.18); color:#c4a0ff; padding:3px 10px; border-radius:999px; font-size:12px; font-weight:700; margin-right:8px; }}
  .label {{ font-size:1.15rem; font-weight:700; margin-right:8px; }}
  .dur {{ color:#9aa8c7; font-size:13px; }}
  .caption {{ background:rgba(0,0,0,.25); padding:10px 12px; border-radius:10px; font-size:13px; margin-bottom:12px; line-height:1.5; }}
  .caption code {{ color:#dce7ff; font-family:ui-monospace,Consolas,monospace; }}
  .ref-box {{ background:rgba(110,168,255,.08); border:1px solid rgba(110,168,255,.25); border-radius:12px; padding:12px; margin-bottom:14px; font-size:13px; }}
  .ref-box audio {{ width:100%; margin-top:8px; height:36px; }}
  .grid {{ display:grid; grid-template-columns:repeat(auto-fit, minmax(360px, 1fr)); gap:12px; }}
  .run-card {{ background:rgba(255,255,255,.03); border:1px solid rgba(148,163,184,.22); border-radius:14px; padding:14px; }}
  .run-title {{ font-weight:700; font-size:14px; color:#f0f5ff; margin-bottom:4px; }}
  .run-desc {{ font-size:12px; color:#9aa8c7; margin-bottom:10px; min-height:32px; }}
  .run-card audio {{ width:100%; height:36px; }}
  .metrics {{ display:flex; gap:12px; margin-top:8px; font-size:12px; color:#9aa8c7; }}
  .metrics b {{ color:#7cf0c4; }}
</style>
</head>
<body>
<div class="wrap">
  <h1>SFX / Music Ref–Text 平衡实测对比</h1>
  <div class="sub">Checkpoint: <code>{html.escape(ckpt_label)}</code> · 同 Seed 严格控制变量（含静态 CFG 网格与分时间步 Timestep-Scheduled CFG；<code>&lt;150Hz P95</code> 可作为低频雷声峰值客观参考）</div>
  {''.join(cards)}
</div>
</body>
</html>"""
    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(doc, encoding="utf-8")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", required=True, help="Run dir, family dir, or checkpoints/step_*")
    p.add_argument("--weights", default="ema", choices=("ema", "model"))
    p.add_argument("--preview-set", default="configs/eval/preview_set_v7_ref_multilang.json")
    p.add_argument("--domains", default="clone_sfx,clone_music", help="Comma-separated domains to test from preview-set")
    p.add_argument("--steps", type=int, default=50)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--ref-max-seconds", type=int, default=6)
    p.add_argument("--out", default="outputs/eval/sfx_music_ref_balance", help="Output dir for WAVs, JSON, and standalone HTML")
    args = p.parse_args()

    from chrome.train.checkpoint import resolve_infer_source

    items_all = json.loads(Path(args.preview_set).read_text(encoding="utf-8"))
    wanted = {d.strip() for d in args.domains.split(",") if d.strip()}
    items = [it for it in items_all if it.get("domain") in wanted and it.get("ref_audio")]
    if not items:
        raise SystemExit(f"no ref items matched domains={wanted} in {args.preview_set}")

    run_dir, ckpt = resolve_infer_source(None, args.ckpt)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    pipe = T2APipeline.from_run(run_dir, ckpt or "latest", args.weights, device=device)
    sr = pipe.spec.sample_rate

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    results = []
    t0 = time.perf_counter()

    for idx, it in enumerate(items):
        label = it.get("label") or f"item_{idx}"
        slug = "".join(ch if ch.isalnum() else "_" for ch in label).strip("_").lower()
        ref_wave = _prepare_ref_wave(it["ref_audio"], pipe.spec, max_seconds=args.ref_max_seconds)
        save_audio(out_dir / f"{slug}__ref.wav", ref_wave, sr)
        ref_diag = audio_diagnostics(ref_wave, sr)

        runs_out = []
        for pol in DEFAULT_POLICIES:
            print(f"[sweep] {label} | {pol.key} ...", flush=True)
            wave = generate_with_policy(
                pipe,
                it["caption"],
                float(it.get("duration", 10.0)),
                it["ref_audio"],
                pol,
                steps=args.steps,
                seed=args.seed + idx,
                ref_max_seconds=args.ref_max_seconds,
            )
            wav_path = out_dir / f"{slug}__{pol.key}.wav"
            save_audio(wav_path, wave, sr)
            diag = audio_diagnostics(wave, sr)
            print(f"        -> {wav_path.name} | {diag}", flush=True)
            runs_out.append(
                {
                    "key": pol.key,
                    "title": pol.title,
                    "desc": pol.desc,
                    "wav": str(wav_path),
                    "diag": diag,
                    "uri": _wav_to_b64_data_uri(wave, sr),
                }
            )

        results.append(
            {
                "domain": it["domain"],
                "label": label,
                "caption": it["caption"],
                "duration": float(it.get("duration", 10.0)),
                "seed": args.seed + idx,
                "ref_audio": it["ref_audio"],
                "ref_diag": ref_diag,
                "ref_uri": _wav_to_b64_data_uri(ref_wave, sr),
                "runs": runs_out,
            }
        )

    summary_json = out_dir / "summary.json"
    summary_json.write_text(
        json.dumps(
            [{k: v for k, v in r.items() if k != "ref_uri"} | {"runs": [{k2: v2 for k2, v2 in x.items() if k2 != "uri"} for x in r["runs"]]} for r in results],
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    out_html = out_dir / "sfx_music_ref_balance_standalone.html"
    build_html(results, str(args.ckpt), out_html)
    print(f"[sweep] done in {time.perf_counter() - t0:.1f}s | HTML -> {out_html}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
