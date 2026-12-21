"""Controlled A/B ablation on the 20 ref preview prompts: SAME checkpoint, SAME caption, SAME seed, WITH ref vs WITHOUT ref.

Generates the text-only (no-ref) counterpart for every ref-conditioned item in ``preview_set_ref_emo.json``,
optionally reuses existing ``samples/<step>/*.wav`` (or generates fresh with-ref clips at custom cfg/cfg_ref),
and exports a standalone offline HTML with side-by-side playback:
  [1] Reference Audio  |  [2] No-Ref Pure TTS (same ckpt/caption/seed)  |  [3] With-Ref Voice Cloning

Executable commands:
  # 1. Generate no-ref ablation on GPU 0 and reuse existing training step_0015000 with-ref wavs
  CUDA_VISIBLE_DEVICES=0 bash scripts/eval/compare_no_ref.sh \
    --ckpt outputs/train/t2a_10b_s20_v5_ref_emo_full/20261204_100608/checkpoints/step_0015000 \
    --reuse-with-ref outputs/train/t2a_10b_s20_v5_ref_emo_full/20261204_100608/samples/step_0015000 \
    --out outputs/eval/ablation_step15000_noref_vs_ref

  # 2. Fresh A/B at custom lower cfg_scale=3.0, cfg_ref=2.0 (both no-ref and with-ref generated fresh)
  CUDA_VISIBLE_DEVICES=0 bash scripts/eval/compare_no_ref.sh \
    --ckpt outputs/train/t2a_10b_s20_v5_ref_emo_full/20261204_100608/checkpoints/step_0015000 \
    --cfg 3.0 --cfg-ref 2.0 \
    --out outputs/eval/ablation_step15000_cfg30_noref_vs_ref
"""

from __future__ import annotations

import argparse
import base64
import html
import json
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import torch

from chrome.data.audio_io import save_audio
from chrome.pipeline.t2a import T2APipeline, _prepare_ref_wave
from chrome.paths import resolve_path
from chrome.train.cli import resolve_infer_source

GROUP_ORDER = ["clone_same", "clone_cross_emo", "clone_robust", "clone_cross_lang"]
GROUP_LABELS = {
    "clone_same": "同情绪克隆 (clone_same)",
    "clone_cross_emo": "跨情绪解耦 (clone_cross_emo)",
    "clone_robust": "长短/表演Ref鲁棒性 (clone_robust)",
    "clone_cross_lang": "跨语种克隆 (clone_cross_lang)",
}


def slugify_label(label: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9_-]+", "_", label.strip().lower()).strip("_")
    return f"preview_{s}"


def encode_mp3_data_uri(wav_path: Path, bitrate: str = "64k") -> str:
    cmd = [
        "ffmpeg", "-v", "error", "-i", str(wav_path),
        "-ac", "1", "-ar", "24000", "-b:a", bitrate, "-f", "mp3", "pipe:1",
    ]
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
    return "data:audio/mpeg;base64," + base64.b64encode(res.stdout).decode("ascii")


def render_ablation_html(
    rows: list[dict[str, Any]],
    out_html: Path,
    *,
    title: str,
    cfg_scale: float,
    cfg_ref: float,
    embed_mp3: bool = True,
    bitrate: str = "64k",
) -> None:
    audio_paths: set[Path] = set()
    for r in rows:
        for k in ("ref_wav", "no_ref_wav", "with_ref_wav"):
            if r.get(k) and Path(r[k]).is_file():
                audio_paths.add(Path(r[k]).resolve())

    src_map: dict[str, str] = {}
    if embed_mp3:
        plist = sorted(audio_paths)
        print(f"[compare_no_ref] encoding {len(plist)} clips to {bitrate} MP3 for standalone HTML...", flush=True)
        with ThreadPoolExecutor(max_workers=min(16, (os.cpu_count() or 4))) as pool:
            for p, uri in zip(plist, pool.map(lambda x: encode_mp3_data_uri(x, bitrate), plist)):
                src_map[str(p)] = uri
    else:
        base_dir = out_html.parent.resolve()
        for p in audio_paths:
            src_map[str(p)] = os.path.relpath(p, base_dir).replace(os.sep, "/")

    group_counts: dict[str, int] = {}
    for r in rows:
        group_counts[r["group"]] = group_counts.get(r["group"], 0) + 1
    gbtns = [f'<button class="active" data-val="all">全部 ({len(rows)})</button>']
    for g in GROUP_ORDER:
        if g in group_counts:
            gbtns.append(f'<button data-val="{g}">{html.escape(GROUP_LABELS[g].split(" (")[0])} ({group_counts[g]})</button>')

    cards = []
    for idx, r in enumerate(rows):
        rid = f"aud_ref_{idx}"
        nid = f"aud_noref_{idx}"
        wid = f"aud_withref_{idx}"
        r_src = src_map.get(str(Path(r["ref_wav"]).resolve()), "")
        n_src = src_map.get(str(Path(r["no_ref_wav"]).resolve()), "")
        w_src = src_map.get(str(Path(r["with_ref_wav"]).resolve()), "")
        emo_b = f"<span class='emo-badge'>{html.escape(r['target_emotion'])}</span>" if r.get("target_emotion") else ""
        cards.append(
            f"<div class='card' data-group='{r['group']}'>"
            f"<div class='card-head'>"
            f"<div class='head-left'>"
            f"<span class='grp-badge'>{html.escape(GROUP_LABELS.get(r['group'], r['group']))}</span>"
            f"<span class='idx'>#{idx + 1}</span>"
            f"<span class='lbl'>{html.escape(r['label'])}</span>"
            f"{emo_b}"
            f"</div>"
            f"<button class='ab-btn' onclick=\"playABC('{rid}','{nid}','{wid}',this)\">▶ 三连播：Ref → 无Ref → 带Ref</button>"
            f"</div>"
            f"<div class='caption-box'><b>相同 Prompt Caption（同权重同种子）：</b><code>{html.escape(r['caption'])}</code></div>"
            f"<div class='grid'>"
            f"<div class='audio-col ref-col'>"
            f"<div class='col-title'>① Reference Audio (参考音频)</div>"
            f"<audio id='{rid}' controls preload='none' src='{html.escape(r_src, quote=True)}'></audio>"
            f"<div class='note'><b>参考原文：</b>{html.escape(r.get('prompt_text') or '')}</div>"
            f"</div>"
            f"<div class='audio-col noref-col'>"
            f"<div class='col-title'>② 无 Ref 纯 TTS (cfg={cfg_scale:g})</div>"
            f"<audio id='{nid}' controls preload='none' src='{html.escape(n_src, quote=True)}'></audio>"
            f"<div class='note'>模型不看任何参考音，仅凭文本/情绪标签自由发挥</div>"
            f"</div>"
            f"<div class='audio-col withref-col'>"
            f"<div class='col-title'>③ 带 Ref 声音克隆 (cfg={cfg_scale:g}, cfg_ref={cfg_ref:g})</div>"
            f"<audio id='{wid}' controls preload='none' src='{html.escape(w_src, quote=True)}'></audio>"
            f"<div class='note'>同一权重 + 同一文本 + 同一随机种子，注入 Reference Audio</div>"
            f"</div>"
            f"</div>"
            f"</div>"
        )

    page = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>{html.escape(title)}</title>
<style>
  :root {{ --bg:#0f172a; --panel:#1e293b; --card:#162033; --border:#334155; --text:#e2e8f0; --muted:#94a3b8; --accent:#38bdf8; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; font-family:-apple-system,BlinkMacSystemFont,"Segoe UI","PingFang SC","Microsoft YaHei",sans-serif; background:var(--bg); color:var(--text); line-height:1.5; }}
  .wrap {{ max-width:1480px; margin:0 auto; padding:20px 24px 60px; }}
  h1 {{ margin:0 0 6px; font-size:22px; }}
  .subtitle {{ color:var(--muted); font-size:13px; margin-bottom:14px; }}
  .toolbar {{ position:sticky; top:0; z-index:20; background:rgba(15,23,42,0.95); padding:10px 0; border-bottom:1px solid var(--border); display:flex; flex-wrap:wrap; gap:6px; align-items:center; margin-bottom:16px; }}
  .toolbar button {{ background:var(--panel); color:var(--text); border:1px solid var(--border); border-radius:8px; padding:6px 12px; cursor:pointer; font-size:12px; }}
  .toolbar button.active {{ background:var(--accent); color:#082f49; border-color:var(--accent); font-weight:700; }}
  .card {{ background:var(--card); border:1px solid var(--border); border-radius:12px; padding:14px 16px; margin-bottom:14px; }}
  .card-head {{ display:flex; justify-content:space-between; align-items:center; gap:10px; flex-wrap:wrap; margin-bottom:8px; }}
  .head-left {{ display:flex; align-items:center; gap:8px; flex-wrap:wrap; }}
  .grp-badge {{ padding:2px 9px; border-radius:999px; font-size:11px; font-weight:700; background:rgba(168,85,247,0.22); color:#d8b4fe; }}
  .emo-badge {{ padding:2px 8px; border-radius:999px; font-size:11px; font-weight:700; background:rgba(245,158,11,0.22); color:#fcd34d; }}
  .idx {{ font-weight:700; color:var(--accent); }}
  .lbl {{ font-size:15px; font-weight:700; color:#f8fafc; }}
  .ab-btn {{ background:linear-gradient(135deg,#0284c7,#2563eb); color:#fff; border:none; border-radius:8px; padding:6px 12px; font-size:12px; font-weight:600; cursor:pointer; }}
  .ab-btn.playing {{ background:linear-gradient(135deg,#d97706,#ea580c); }}
  .caption-box {{ font-size:12px; color:var(--muted); margin-bottom:10px; }}
  .caption-box code {{ background:#0b1324; padding:3px 7px; border-radius:6px; color:#e2e8f0; display:inline-block; }}
  .grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(290px,1fr)); gap:12px; }}
  .audio-col {{ background:var(--panel); border:1px solid var(--border); border-radius:10px; padding:10px 12px; }}
  .ref-col {{ border-color:#475569; background:#17253b; }}
  .noref-col {{ border-color:#64748b; background:#1c2434; }}
  .withref-col {{ border-color:#0284c7; background:rgba(2,132,199,0.12); }}
  .col-title {{ font-size:12px; font-weight:700; color:#e2e8f0; margin-bottom:6px; }}
  audio {{ width:100%; height:36px; margin-bottom:6px; }}
  .note {{ font-size:12px; color:var(--muted); }}
</style>
</head>
<body>
<div class="wrap">
  <h1>{html.escape(title)}</h1>
  <div class="subtitle">严格控制变量对照实验：同一个 Checkpoint + 同一个 Prompt Caption + 同一个随机种子，仅切换「无 Ref 纯 TTS」vs「带 Ref 声音克隆」</div>
  <div class="toolbar" id="grpFilter">{''.join(gbtns)}</div>
  <div id="list">{''.join(cards)}</div>
</div>
<script>
(() => {{
  const cards = Array.from(document.querySelectorAll('.card'));
  document.addEventListener('play', (e) => {{
    if (e.target.tagName !== 'AUDIO') return;
    document.querySelectorAll('audio').forEach((a) => {{ if (a !== e.target && !a.paused) a.pause(); }});
  }}, true);
  let cleanup = null;
  window.playABC = (id1, id2, id3, btn) => {{
    if (cleanup) {{ cleanup(); cleanup = null; }}
    const a1 = document.getElementById(id1), a2 = document.getElementById(id2), a3 = document.getElementById(id3);
    if (!a1 || !a2 || !a3) return;
    const orig = btn.textContent;
    btn.classList.add('playing');
    const seq = [[a1, '▶ 1/3 Ref...'], [a2, '▶ 2/3 无Ref纯TTS...'], [a3, '▶ 3/3 带Ref克隆...']];
    let i = 0, stopped = false;
    const reset = () => {{ stopped = true; btn.classList.remove('playing'); btn.textContent = orig; }};
    cleanup = reset;
    const next = () => {{
      if (stopped || i >= seq.length) {{ reset(); return; }}
      const [aud, label] = seq[i++];
      btn.textContent = label;
      aud.currentTime = 0;
      aud.play();
      aud.addEventListener('ended', next, {{ once: true }});
    }};
    next();
  }};
  document.querySelectorAll('#grpFilter button').forEach((b) => b.addEventListener('click', () => {{
    document.querySelectorAll('#grpFilter button').forEach((x) => x.classList.remove('active'));
    b.classList.add('active');
    const v = b.dataset.val;
    cards.forEach((c) => {{ c.style.display = (v === 'all' || c.dataset.group === v) ? '' : 'none'; }});
  }}));
}})();
</script>
</body>
</html>
"""
    out_html.write_text(page, encoding="utf-8")
    mb = out_html.stat().st_size / (1024 * 1024)
    print(f"[compare_no_ref] wrote {out_html} ({len(rows)} items, {mb:.2f} MB)", flush=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ckpt", required=True, help="Checkpoint dir or run dir")
    parser.add_argument("--preview-json", type=Path, default=Path("configs/eval/preview_set_ref_emo.json"))
    parser.add_argument("--reuse-with-ref", type=Path, default=None, help="Existing step dir with with-ref wavs to reuse")
    parser.add_argument("--out", required=True, type=Path, help="Output directory")
    parser.add_argument("--cfg", type=float, default=4.0)
    parser.add_argument("--cfg-ref", type=float, default=2.5)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--ref-max-seconds", type=int, default=6)
    parser.add_argument("--weights", default="ema", choices=("ema", "model"))
    parser.add_argument("--no-embed", action="store_true", help="Use relative wav links instead of embedded MP3")
    args = parser.parse_args(argv)

    raw_items = json.loads(args.preview_json.read_text(encoding="utf-8"))
    ref_items = [it for it in raw_items if it.get("ref_audio")]
    rank = {g: i for i, g in enumerate(GROUP_ORDER)}
    ref_items.sort(key=lambda x: (rank.get(x.get("group", ""), 99), slugify_label(x["label"])))

    out_dir = args.out
    ref_out = out_dir / "ref"
    noref_out = out_dir / "no_ref"
    withref_out = out_dir / "with_ref"
    for d in (ref_out, noref_out, withref_out):
        d.mkdir(parents=True, exist_ok=True)

    run_dir, ckpt = resolve_infer_source(None, str(resolve_path(args.ckpt)))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    pipe = T2APipeline.from_run(run_dir, ckpt or "latest", args.weights, device)

    captions = [it["caption"] for it in ref_items]
    seconds = [float(it.get("duration", 8.0)) for it in ref_items]
    seeds = [args.seed + i for i in range(len(ref_items))]
    names = [slugify_label(it["label"]) for it in ref_items]
    ref_paths = [str(resolve_path(it["ref_audio"])) for it in ref_items]

    # Export exact 6s cropped ref wavs
    exported_refs: list[Path] = []
    for name, rp in zip(names, ref_paths):
        dst = ref_out / f"ref_{name}.wav"
        if not dst.is_file():
            rw = _prepare_ref_wave(rp, pipe.spec, max_seconds=args.ref_max_seconds)
            save_audio(dst, rw, pipe.spec.sample_rate)
        exported_refs.append(dst)

    # 1. Generate NO-REF pure TTS
    t0 = time.perf_counter()
    print(f"[compare_no_ref] generating {len(ref_items)} NO-REF pure TTS clips (cfg={args.cfg})...", flush=True)
    noref_waves = pipe.generate(
        captions, seconds, steps=args.steps, cfg_scale=args.cfg, seeds=seeds, batch=args.batch, ref_audios=None,
    )
    noref_wavs: list[Path] = []
    for name, w in zip(names, noref_waves):
        p = noref_out / f"{name}.wav"
        save_audio(p, w, pipe.spec.sample_rate)
        noref_wavs.append(p)
    print(f"[compare_no_ref] NO-REF done in {time.perf_counter() - t0:.1f}s", flush=True)

    # 2. Reuse or generate WITH-REF clips
    withref_wavs: list[Path] = []
    need_gen_idx: list[int] = []
    for i, name in enumerate(names):
        reused = (args.reuse_with_ref / f"{name}.wav") if args.reuse_with_ref else None
        if reused is not None and reused.is_file():
            withref_wavs.append(reused)
        else:
            p = withref_out / f"{name}.wav"
            withref_wavs.append(p)
            if not p.is_file():
                need_gen_idx.append(i)

    if need_gen_idx:
        t1 = time.perf_counter()
        print(f"[compare_no_ref] generating {len(need_gen_idx)} WITH-REF clips (cfg={args.cfg}, cfg_ref={args.cfg_ref})...", flush=True)
        w_waves = pipe.generate(
            [captions[i] for i in need_gen_idx],
            [seconds[i] for i in need_gen_idx],
            steps=args.steps,
            cfg_scale=args.cfg,
            seeds=[seeds[i] for i in need_gen_idx],
            batch=args.batch,
            ref_audios=[ref_paths[i] for i in need_gen_idx],
            cfg_ref=args.cfg_ref,
            ref_max_seconds=args.ref_max_seconds,
        )
        for idx_i, w in zip(need_gen_idx, w_waves):
            save_audio(withref_wavs[idx_i], w, pipe.spec.sample_rate)
        print(f"[compare_no_ref] WITH-REF done in {time.perf_counter() - t1:.1f}s", flush=True)

    rows = []
    for it, name, rw, nw, ww in zip(ref_items, names, exported_refs, noref_wavs, withref_wavs):
        rows.append(
            {
                "name": name,
                "label": it["label"],
                "group": it.get("group", "clone_same"),
                "target_emotion": it.get("target_emotion", ""),
                "caption": it["caption"],
                "prompt_text": it.get("prompt_text", ""),
                "ref_wav": str(rw),
                "no_ref_wav": str(nw),
                "with_ref_wav": str(ww),
            }
        )

    out_html = out_dir / "ablation_noref_vs_ref_standalone.html"
    render_ablation_html(
        rows,
        out_html,
        title=f"Ref 消融对比：{Path(args.ckpt).name} 无 Ref 纯 TTS vs 带 Ref 声音克隆",
        cfg_scale=args.cfg,
        cfg_ref=args.cfg_ref,
        embed_mp3=not args.no_embed,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
