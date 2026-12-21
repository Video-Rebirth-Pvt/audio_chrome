"""Build an interactive HTML listening page for Chrome-10B training preview samples (Ref vs checkpoints).

Pairs each exported training reference clip (``samples/ref/ref_<name>.wav``) with one or more
training checkpoint steps (e.g. ``step_0001000``, ``step_0006000``, ``step_0015000``, ``step_0020000``),
grouped by the preview test suite (``clone_same``, ``clone_cross_emo``, ``clone_cross_lang``,
``clone_robust``, ``emo_text``, ``v5_antiforget_lang``, ``antiforget_audio``).

Supports both lightweight relative WAV links and ``--embed-mp3`` single-file offline HTML.

Executable commands:
  # 1. Single-file offline HTML comparing Training Ref vs step_0015000 (download & double-click)
  bash scripts/eval/preview_html.sh \
    --run-dir outputs/train/t2a_10b_s20_v5_ref_emo_full/20261204_100608 \
    --eval-dir outputs/eval/v5_ref_emo_full_20261204 \
    --steps step_0015000 --embed-mp3 \
    --out outputs/eval/v5_ref_emo_full_20261204/preview_ref_vs_step15000_standalone.html

  # 2. Multi-step evolution offline HTML (Ref vs 1k vs 6k vs 15k vs 20k)
  bash scripts/eval/preview_html.sh \
    --run-dir outputs/train/t2a_10b_s20_v5_ref_emo_full/20261204_100608 \
    --eval-dir outputs/eval/v5_ref_emo_full_20261204 \
    --steps step_0001000,step_0006000,step_0015000,step_0020000 --embed-mp3 \
    --out outputs/eval/v5_ref_emo_full_20261204/preview_ref_multi_step_standalone.html
"""

from __future__ import annotations

import argparse
import base64
import html
import json
import os
import re
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

GROUP_ORDER = [
    "clone_multilang",
    "clone_same",
    "clone_cross_emo",
    "clone_cross_lang",
    "clone_robust",
    "clone_music",
    "clone_sfx",
    "emo_text",
    "v5_antiforget_lang",
    "antiforget_audio",
]

GROUP_LABELS = {
    "clone_multilang": "多语种克隆 韩/日/阿/粤 (clone_multilang)",
    "clone_same": "中/英同情绪克隆 (clone_same)",
    "clone_cross_emo": "跨情绪解耦 (clone_cross_emo)",
    "clone_cross_lang": "跨语种克隆 (clone_cross_lang)",
    "clone_robust": "长短/表演Ref鲁棒性 (clone_robust)",
    "clone_music": "音乐风格克隆 (clone_music)",
    "clone_sfx": "音效风格克隆 (clone_sfx)",
    "emo_text": "纯文本情绪控制 (emo_text)",
    "v5_antiforget_lang": "多语种防遗忘 (v5_antiforget_lang)",
    "antiforget_audio": "音乐/音效防遗忘 (antiforget_audio)",
}


def slugify_label(label: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9_-]+", "_", label.strip().lower()).strip("_")
    return f"preview_{s}"


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def encode_mp3_data_uri(wav_path: Path, bitrate: str = "64k") -> str:
    """Encode audio as compact base64 MP3 via ffmpeg, falling back to raw WAV base64 if ffmpeg is missing."""
    if shutil.which("ffmpeg"):
        cmd = [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            str(wav_path),
            "-ac",
            "1",
            "-ar",
            "24000",
            "-b:a",
            bitrate,
            "-f",
            "mp3",
            "pipe:1",
        ]
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
        b64 = base64.b64encode(res.stdout).decode("ascii")
        return f"data:audio/mpeg;base64,{b64}"
    b64 = base64.b64encode(wav_path.read_bytes()).decode("ascii")
    return f"data:audio/wav;base64,{b64}"


def load_preview_catalog(preview_json: Path) -> dict[str, dict[str, Any]]:
    if not preview_json.is_file():
        return {}
    raw = json.loads(preview_json.read_text(encoding="utf-8"))
    out: dict[str, dict[str, Any]] = {}
    for item in raw:
        name = slugify_label(item["label"])
        out[name] = item
    return out


def build_preview_html(
    run_dir: Path,
    steps: list[str],
    out_path: Path,
    *,
    eval_dir: Path | None = None,
    preview_json: Path | None = None,
    embed_mp3: bool = False,
    bitrate: str = "64k",
    title: str = "Training Preview Samples: Reference vs Checkpoints",
) -> None:
    samples_dir = run_dir / "samples"
    ref_dir = samples_dir / "ref"
    if not samples_dir.is_dir():
        raise SystemExit(f"samples directory not found: {samples_dir}")

    catalog = load_preview_catalog(preview_json) if preview_json else {}
    primary_step = steps[-1]

    # Load per-step ref_eval.jsonl metrics if available
    step_metrics: dict[str, dict[str, dict[str, Any]]] = {}
    for st in steps:
        m: dict[str, dict[str, Any]] = {}
        for base in ([eval_dir] if eval_dir else []) + [samples_dir]:
            p = base / st / "ref_eval.jsonl"
            if p.is_file():
                for row in read_jsonl(p):
                    m[row["name"]] = row
                break
        step_metrics[st] = m

    # Collect all clip names from primary step wavs (fold paired <name>__noref.wav into their primary card)
    primary_dir = samples_dir / primary_step
    if not primary_dir.is_dir():
        raise SystemExit(f"step directory not found: {primary_dir}")
    all_stems = sorted(p.stem for p in primary_dir.glob("*.wav"))
    stem_set = set(all_stems)
    wav_names = [s for s in all_stems if not (s.endswith("__noref") and s[:-7] in stem_set)]
    if not wav_names:
        raise SystemExit(f"no .wav files found in {primary_dir}")

    # Collect items with metadata and sort by GROUP_ORDER
    items: list[dict[str, Any]] = []
    audio_paths: set[Path] = set()

    for name in wav_names:
        cat = catalog.get(name, {})
        pm = step_metrics[primary_step].get(name, {})
        meta_p = primary_dir / f"{name}.meta.json"
        meta_json = json.loads(meta_p.read_text(encoding="utf-8")) if meta_p.is_file() else {}
        group = cat.get("group") or meta_json.get("group") or pm.get("group") or "other"
        label = cat.get("label") or meta_json.get("label") or pm.get("label") or name.replace("preview_", "").replace("_", " ")
        caption = cat.get("caption") or meta_json.get("caption") or pm.get("caption") or ""
        if not caption:
            txt_p = primary_dir / f"{name}.txt"
            if txt_p.is_file():
                caption = txt_p.read_text(encoding="utf-8").strip()
        prompt_text = cat.get("prompt_text") or meta_json.get("prompt_text") or pm.get("prompt_text") or ""
        target_emo = cat.get("target_emotion") or meta_json.get("target_emotion") or pm.get("target_emotion") or ""
        seconds_val = meta_json.get("seconds") or cat.get("duration")

        ref_wav = ref_dir / f"ref_{name}.wav"
        if not ref_wav.is_file() and cat.get("ref_audio"):
            cand = Path(cat["ref_audio"])
            if cand.is_file():
                ref_wav = cand
        has_ref = ref_wav.is_file()
        if has_ref:
            audio_paths.add(ref_wav.resolve())

        noref_wav = (primary_dir / f"{name}__noref.wav").resolve()
        has_noref_ab = noref_wav.is_file()
        if has_noref_ab:
            audio_paths.add(noref_wav)

        per_step: dict[str, dict[str, Any]] = {}
        for st in steps:
            gw = (samples_dir / st / f"{name}.wav").resolve()
            if gw.is_file():
                audio_paths.add(gw)
            rm = step_metrics[st].get(name, {})
            per_step[st] = {
                "wav": str(gw) if gw.is_file() else "",
                "sim_o": rm.get("sim_o"),
                "dsim": rm.get("sim_gain"),
                "dnsmos": rm.get("dnsmos_ovr"),
                "f0_mean": rm.get("f0_mean_hz"),
                "f0_std": rm.get("f0_std_hz"),
                "rms_db": rm.get("rms_db"),
                "peak": rm.get("peak"),
                "clipped": bool(rm.get("clipped")),
                "asr_err": rm.get("asr_err"),
                "asr_hyp": rm.get("asr_hyp") or "",
            }

        items.append(
            {
                "name": name,
                "label": label,
                "group": group,
                "target_emotion": target_emo,
                "seconds": seconds_val,
                "caption": caption,
                "prompt_text": prompt_text,
                "has_ref": has_ref,
                "ref_wav": str(ref_wav.resolve()) if has_ref else "",
                "has_noref_ab": has_noref_ab,
                "noref_wav": str(noref_wav) if has_noref_ab else "",
                "steps": per_step,
            }
        )

    order_rank = {g: i for i, g in enumerate(GROUP_ORDER)}
    items.sort(key=lambda x: (order_rank.get(x["group"], 99), x["name"]))

    # Resolve audio URIs
    out_path.parent.mkdir(parents=True, exist_ok=True)
    src_map: dict[str, str] = {}
    if embed_mp3:
        path_list = sorted(audio_paths)
        print(f"[preview_html] encoding {len(path_list)} clips to {bitrate} MP3...", flush=True)
        with ThreadPoolExecutor(max_workers=min(16, (os.cpu_count() or 4))) as pool:
            for p, uri in zip(path_list, pool.map(lambda x: encode_mp3_data_uri(x, bitrate), path_list)):
                src_map[str(p)] = uri
    else:
        base_dir = out_path.parent.resolve()
        for p in audio_paths:
            src_map[str(p)] = os.path.relpath(p, base_dir).replace(os.sep, "/")

    # Group counts for filter bar
    group_counts: dict[str, int] = {}
    for it in items:
        group_counts[it["group"]] = group_counts.get(it["group"], 0) + 1

    group_btns = ['<button class="active" data-val="all">全部 (' + str(len(items)) + ")</button>"]
    for g in GROUP_ORDER:
        if g in group_counts:
            short = GROUP_LABELS.get(g, g).split(" (")[0]
            group_btns.append(f'<button data-val="{g}">{html.escape(short)} ({group_counts[g]})</button>')

    cards_html = []
    for idx, it in enumerate(items):
        pinfo = it["steps"].get(primary_step, {})
        ref_id = f"aud_ref_{idx}"
        noref_id = f"aud_noref_{idx}"
        prim_id = f"aud_st_{idx}_{len(steps) - 1}"
        ref_src = src_map.get(it["ref_wav"], "")

        cols = []
        if it["has_ref"]:
            cols.append(
                f"<div class='audio-col ref-col'>"
                f"<div class='col-title'><span>Reference Audio (参考音频裁剪窗)</span></div>"
                f"<audio id='{ref_id}' controls preload='none' src='{html.escape(ref_src, quote=True)}'></audio>"
                f"<div class='prompt-text'><b>参考原文：</b>{html.escape(it['prompt_text'] or '（无文本）')}</div>"
                f"</div>"
            )

        if it["has_noref_ab"]:
            noref_src = src_map.get(it["noref_wav"], "")
            cols.append(
                f"<div class='audio-col noref-col'>"
                f"<div class='col-title'><span>No-Ref 纯文本对照 (同 Seed · {html.escape(primary_step)})</span></div>"
                f"<audio id='{noref_id}' controls preload='none' src='{html.escape(noref_src, quote=True)}'></audio>"
                f"<div class='prompt-text'>相同 caption / 时长 / seed，关闭 Ref 条件</div>"
                f"</div>"
            )

        for s_idx, st in enumerate(steps):
            info = it["steps"].get(st, {})
            if not info.get("wav"):
                continue
            sid = f"aud_st_{idx}_{s_idx}"
            is_prim = st == primary_step
            pills = []
            if info["sim_o"] is not None:
                c = "pill-good" if info["sim_o"] >= 0.88 else ("pill-warn" if info["sim_o"] >= 0.75 else "pill-bad")
                pills.append(f"<span class='pill {c}'>SIM-o {info['sim_o']:.3f}</span>")
            if info["dsim"] is not None:
                pills.append(f"<span class='pill'>dSIM {info['dsim']:+.3f}</span>")
            if info["dnsmos"] is not None:
                c = "pill-good" if info["dnsmos"] >= 3.1 else ("pill-warn" if info["dnsmos"] >= 2.6 else "pill-bad")
                pills.append(f"<span class='pill {c}'>MOS {info['dnsmos']:.2f}</span>")
            if info["f0_mean"] is not None:
                std_str = f"±{info['f0_std']:.0f}" if info["f0_std"] is not None else ""
                pills.append(f"<span class='pill'>F0 {info['f0_mean']:.0f}{std_str}Hz</span>")
            if info["rms_db"] is not None:
                pills.append(f"<span class='pill'>RMS {info['rms_db']:.1f}dB</span>")
            if info["clipped"]:
                pills.append("<span class='pill pill-warn'>clip</span>")
            if info["asr_err"] is not None:
                c = "pill-good" if info["asr_err"] == 0 else ("pill-warn" if info["asr_err"] <= 0.08 else "pill-bad")
                pills.append(f"<span class='pill {c}'>ASR {100*info['asr_err']:.1f}%</span>")
            hyp_html = f"<div class='hyp'><b>ASR:</b> {html.escape(info['asr_hyp'])}</div>" if info["asr_hyp"] else ""
            prim_cls = " run-primary" if is_prim else ""
            col_lbl = f"With-Ref 克隆 ({st})" if it["has_ref"] else st
            cols.append(
                f"<div class='audio-col{prim_cls}'>"
                f"<div class='col-title'><span>{html.escape(col_lbl)}</span></div>"
                f"<audio id='{sid}' controls preload='none' src='{html.escape(src_map.get(info['wav'], ''), quote=True)}'></audio>"
                f"<div class='pills'>{''.join(pills)}</div>"
                f"{hyp_html}"
                f"</div>"
            )

        if it["has_ref"] and it["has_noref_ab"]:
            ab_btn = (
                f"<button class='ab-btn' onclick=\"playSeq(['{ref_id}','{noref_id}','{prim_id}'], "
                f"['Ref','No-Ref','With-Ref'], this)\">▶ 连播 Ref → No-Ref → With-Ref</button>"
            )
        elif it["has_ref"]:
            ab_btn = (
                f"<button class='ab-btn' onclick=\"playSeq(['{ref_id}','{prim_id}'], "
                f"['Ref','With-Ref'], this)\">▶ 连播 Ref → {html.escape(primary_step)}</button>"
            )
        else:
            ab_btn = ""
        emo_badge = f"<span class='emo-badge'>{html.escape(it['target_emotion'])}</span>" if it["target_emotion"] else ""
        dur_badge = f"<span class='dur-badge'>{int(round(float(it['seconds'])))}s</span>" if it.get("seconds") else ""
        search_blob = f"{it['group']} {it['label']} {it['caption']} {it['prompt_text']} {it['target_emotion']}".lower()
        cards_html.append(
            f"<div class='card' data-group='{it['group']}' data-hasref='{1 if it['has_ref'] else 0}' "
            f"data-search='{html.escape(search_blob, quote=True)}'>"
            f"<div class='card-head'>"
            f"<div class='head-left'>"
            f"<span class='grp-badge'>{html.escape(GROUP_LABELS.get(it['group'], it['group']))}</span>"
            f"<span class='idx'>#{idx + 1}</span>"
            f"<span class='lbl'>{html.escape(it['label'])}</span>"
            f"{dur_badge}{emo_badge}"
            f"</div>"
            f"{ab_btn}"
            f"</div>"
            f"<div class='caption-box'><b>Prompt Caption：</b><code>{html.escape(it['caption'])}</code></div>"
            f"<div class='grid'>{''.join(cols)}</div>"
            f"</div>"
        )

    n_ref = sum(1 for it in items if it["has_ref"])
    n_ab = sum(1 for it in items if it["has_noref_ab"])
    n_plain = len(items) - n_ref
    summary_note = (
        f"共 {len(items)} 条（{n_ref} 条带 Ref，其中 {n_ab} 条含同 Seed No-Ref 对照；{n_plain} 条纯文本对照）"
        if n_ab > 0
        else f"共 {len(items)} 条（{n_ref} 条带 Ref 克隆 + {n_plain} 条纯文本）"
    )

    mode_note = (
        f"单文件离线自包含版 (MP3 {bitrate}，右键下载到本机双击浏览器直接播放)"
        if embed_mp3
        else "无损原始 WAV 相对路径版 (配合 python3 -m http.server 浏览)"
    )

    page = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>{html.escape(title)}</title>
<style>
  :root {{
    --bg: #0f172a; --panel: #1e293b; --card: #162033; --border: #334155;
    --text: #e2e8f0; --muted: #94a3b8; --accent: #38bdf8;
    --good: #22c55e; --warn: #f59e0b; --bad: #ef4444;
  }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "PingFang SC", "Microsoft YaHei", sans-serif;
          background: var(--bg); color: var(--text); line-height: 1.5; }}
  .wrap {{ max-width: 1520px; margin: 0 auto; padding: 20px 24px 60px; }}
  h1 {{ margin: 0 0 6px; font-size: 22px; }}
  .subtitle {{ color: var(--muted); font-size: 13px; margin-bottom: 16px; }}
  .toolbar {{ position: sticky; top: 0; z-index: 20; background: rgba(15, 23, 42, 0.95); backdrop-filter: blur(8px);
              padding: 10px 0; border-bottom: 1px solid var(--border); display: flex; flex-wrap: wrap; gap: 8px; align-items: center; margin-bottom: 16px; }}
  .btn-group {{ display: flex; flex-wrap: wrap; gap: 6px; }}
  .btn-group button {{ background: var(--panel); color: var(--text); border: 1px solid var(--border); border-radius: 8px; padding: 6px 11px; cursor: pointer; font-size: 12px; }}
  .btn-group button.active {{ background: var(--accent); color: #082f49; border-color: var(--accent); font-weight: 700; }}
  input[type=search] {{ background: var(--panel); color: var(--text); border: 1px solid var(--border); border-radius: 8px; padding: 6px 10px; font-size: 13px; min-width: 210px; }}
  .count-info {{ margin-left: auto; color: var(--muted); font-size: 13px; }}
  .card {{ background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 14px 16px; margin-bottom: 14px; }}
  .card-head {{ display: flex; justify-content: space-between; align-items: center; gap: 10px; flex-wrap: wrap; margin-bottom: 8px; }}
  .head-left {{ display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }}
  .grp-badge {{ padding: 2px 9px; border-radius: 999px; font-size: 11px; font-weight: 700; background: rgba(168, 85, 247, 0.22); color: #d8b4fe; }}
  .dur-badge {{ padding: 2px 7px; border-radius: 999px; font-size: 11px; font-weight: 700; background: rgba(56, 189, 248, 0.16); color: #7dd3fc; font-family: ui-monospace, monospace; }}
  .emo-badge {{ padding: 2px 8px; border-radius: 999px; font-size: 11px; font-weight: 700; background: rgba(245, 158, 11, 0.22); color: #fcd34d; }}
  .idx {{ font-weight: 700; color: var(--accent); }}
  .lbl {{ font-size: 15px; font-weight: 700; color: #f8fafc; }}
  .ab-btn {{ background: linear-gradient(135deg, #0284c7, #2563eb); color: #fff; border: none; border-radius: 8px;
             padding: 6px 12px; font-size: 12px; font-weight: 600; cursor: pointer; }}
  .ab-btn.playing {{ background: linear-gradient(135deg, #d97706, #ea580c); }}
  .caption-box {{ font-size: 12px; color: var(--muted); margin-bottom: 10px; word-break: break-word; }}
  .caption-box code {{ background: #0b1324; padding: 3px 7px; border-radius: 6px; color: #e2e8f0; display: inline-block; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); gap: 12px; }}
  .audio-col {{ background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 10px 12px; }}
  .ref-col {{ border-color: #475569; background: #17253b; }}
  .noref-col {{ border-color: #b45309; background: rgba(180, 83, 9, 0.10); }}
  .run-primary {{ border-color: #0284c7; background: rgba(2, 132, 199, 0.11); }}
  .col-title {{ font-size: 12px; font-weight: 700; color: #cbd5e1; margin-bottom: 6px; }}
  audio {{ width: 100%; height: 36px; margin-bottom: 6px; }}
  .pills {{ display: flex; flex-wrap: wrap; gap: 5px; margin-bottom: 6px; }}
  .pill {{ font-size: 11px; padding: 2px 7px; border-radius: 6px; background: #0f172a; color: #cbd5e1; font-family: ui-monospace, monospace; }}
  .pill-good {{ background: rgba(34, 197, 94, 0.18); color: #86efac; }}
  .pill-warn {{ background: rgba(245, 158, 11, 0.20); color: #fcd34d; }}
  .pill-bad {{ background: rgba(239, 68, 68, 0.22); color: #fca5a5; }}
  .prompt-text, .hyp {{ font-size: 12px; color: var(--muted); word-break: break-word; }}
</style>
</head>
<body>
<div class="wrap">
  <h1>{html.escape(title)}</h1>
  <div class="subtitle">{html.escape(mode_note)} · 展示阶段：<b>{html.escape(', '.join(steps))}</b> · {html.escape(summary_note)}</div>

  <div class="toolbar">
    <div class="btn-group" id="grpFilter">
      {''.join(group_btns)}
    </div>
    <input type="search" id="searchBox" placeholder="搜索标签 / 文本 / 情绪..." />
    <span class="count-info" id="countInfo"></span>
  </div>

  <div id="list">
    {''.join(cards_html)}
  </div>
</div>

<script>
(() => {{
  const cards = Array.from(document.querySelectorAll('.card'));
  let curGrp = 'all';
  let curQ = '';

  document.addEventListener('play', (e) => {{
    if (e.target.tagName !== 'AUDIO') return;
    document.querySelectorAll('audio').forEach((a) => {{
      if (a !== e.target && !a.paused) a.pause();
    }});
  }}, true);

  let abClean = null;
  window.playSeq = (ids, labels, btn) => {{
    if (abClean) {{ abClean(); abClean = null; }}
    const audios = ids.map((id) => document.getElementById(id)).filter(Boolean);
    if (!audios.length) return;
    btn.classList.add('playing');
    const orig = btn.textContent;
    let activeIdx = 0;
    let cancelled = false;
    const stopAll = () => {{
      cancelled = true;
      audios.forEach((a) => {{ a.onended = null; if (!a.paused) a.pause(); }});
      btn.classList.remove('playing');
      btn.textContent = orig;
    }};
    abClean = stopAll;
    const stepPlay = (i) => {{
      if (cancelled || i >= audios.length) {{
        btn.classList.remove('playing');
        btn.textContent = orig;
        abClean = null;
        return;
      }}
      activeIdx = i;
      btn.textContent = `▶ 正在播 ${{labels[i] || (i + 1)}}...`;
      const a = audios[i];
      a.currentTime = 0;
      a.onended = () => {{ a.onended = null; stepPlay(i + 1); }};
      a.play().catch(() => stopAll());
    }};
    stepPlay(0);
  }};

  function apply() {{
    let vis = 0;
    for (const c of cards) {{
      const ok = (curGrp === 'all' || c.dataset.group === curGrp) && (!curQ || c.dataset.search.includes(curQ));
      c.style.display = ok ? '' : 'none';
      if (ok) vis++;
    }}
    document.getElementById('countInfo').textContent = `显示 ${{vis}} / ${{cards.length}} 条`;
  }}

  document.querySelectorAll('#grpFilter button').forEach((b) => b.addEventListener('click', () => {{
    document.querySelectorAll('#grpFilter button').forEach((x) => x.classList.remove('active'));
    b.classList.add('active'); curGrp = b.dataset.val; apply();
  }}));
  document.getElementById('searchBox').addEventListener('input', (e) => {{ curQ = e.target.value.trim().toLowerCase(); apply(); }});
  apply();
}})();
</script>
</body>
</html>
"""

    out_path.write_text(page, encoding="utf-8")
    mb = out_path.stat().st_size / (1024 * 1024)
    print(f"[preview_html] wrote {out_path} ({len(items)} items, {mb:.2f} MB)", flush=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dir", required=True, type=Path, help="Training run directory containing samples/")
    parser.add_argument("--eval-dir", type=Path, default=None, help="Optional eval output dir containing step_*/ref_eval.jsonl")
    parser.add_argument("--preview-json", type=Path, default=Path("configs/eval/preview_set_ref_emo.json"))
    parser.add_argument("--steps", required=True, help="Comma-separated step dirs, e.g. step_0001000,step_0015000")
    parser.add_argument("--out", required=True, type=Path, help="Output HTML path")
    parser.add_argument("--embed-mp3", action="store_true", help="Embed compact MP3 audio directly into standalone HTML")
    parser.add_argument("--bitrate", default="64k", help="MP3 bitrate for --embed-mp3 (default: 64k)")
    parser.add_argument("--title", default="Training Preview Samples: Reference vs Checkpoints")
    args = parser.parse_args(argv)

    steps = [s.strip() for s in args.steps.split(",") if s.strip()]
    build_preview_html(
        args.run_dir,
        steps,
        args.out,
        eval_dir=args.eval_dir,
        preview_json=args.preview_json,
        embed_mp3=args.embed_mp3,
        bitrate=args.bitrate,
        title=args.title,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
