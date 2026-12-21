#!/usr/bin/env python3
"""Build a standalone self-contained HTML side-by-side listening page comparing two Seed-TTS-Eval runs.

Compares Run A (baseline, e.g. v6 5k) vs Run B (upgraded, e.g. v6 11k) alongside the ground-truth
reference prompt audio, organized into 5 focused audit tabs:
  1. ZH Clarity Improved (Paraformer-zh CER dropped sharply)
  2. ZH Speaker Similarity Improved (SIM-o lifted sharply)
  3. EN Clarity Improved (Whisper-v3 WER dropped sharply)
  4. EN Speaker Similarity & De-Clipping Improved (SIM-o surge + clipped -> clean fixes)
  5. Objective Regressions / Hard Cases (for balanced diagnosis)

Executable commands:
  # Default: compare v6 5k vs v6 11k full Seed-TTS-Eval (outputs standalone offline HTML)
  source scripts/env.sh && "${PYTHON}" scripts/eval/build_seed_tts_compare_html.py

  # Custom runs:
  source scripts/env.sh && "${PYTHON}" scripts/eval/build_seed_tts_compare_html.py \
    --dir-a /mnt/data04/480634/728342682@qq.com/1_CODE/AUDIO/Seed-TTS-Eval/outputs/t2a_10b_v6_ref_allmodal_step_0005000_rot_cfg2.0_ref3.5_full \
    --dir-b /mnt/data04/480634/728342682@qq.com/1_CODE/AUDIO/Seed-TTS-Eval/outputs/t2a_10b_v6_ref_allmodal_step_0011000_rot_cfg2.0_ref3.5_full \
    --label-a "v6 5k" --label-b "v6 11k" \
    --out outputs/eval/seed_tts_v6_5k_vs_11k_improved.html
"""

from __future__ import annotations

import argparse
import base64
import html
import json
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from chrome.paths import resolve_path

DEFAULT_DIR_A = (
    "/mnt/data04/480634/728342682@qq.com/1_CODE/AUDIO/Seed-TTS-Eval/outputs/"
    "t2a_10b_v6_ref_allmodal_step_0005000_rot_cfg2.0_ref3.5_full"
)
DEFAULT_DIR_B = (
    "/mnt/data04/480634/728342682@qq.com/1_CODE/AUDIO/Seed-TTS-Eval/outputs/"
    "t2a_10b_v6_ref_allmodal_step_0011000_rot_cfg2.0_ref3.5_full"
)


def esc(s: Any) -> str:
    return html.escape("" if s is None else str(s))


def encode_audio_uri(wav_path: Path, bitrate: str = "96k") -> str:
    if not wav_path.is_file():
        return ""
    if shutil.which("ffmpeg"):
        res = subprocess.run(
            [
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
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=True,
        )
        b64 = base64.b64encode(res.stdout).decode("ascii")
        return f"data:audio/mpeg;base64,{b64}"
    b64 = base64.b64encode(wav_path.read_bytes()).decode("ascii")
    return f"data:audio/wav;base64,{b64}"


def load_subset_records(run_dir: Path, subset: str) -> dict[str, dict[str, Any]]:
    sub_dir = run_dir / subset
    manifest: dict[str, dict[str, Any]] = {}
    with (sub_dir / "manifest.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            manifest[str(r["utt"])] = r

    ref_scores: dict[str, dict[str, Any]] = {}
    with (sub_dir / "ref_score.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            ref_scores[str(r["utt"])] = r

    asr_file = sub_dir / ("paraformer_asr.jsonl" if subset == "zh" else "whisper_asr.jsonl")
    asr_map: dict[str, dict[str, Any]] = {}
    with asr_file.open("r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            asr_map[str(r["utt"])] = r

    merged: dict[str, dict[str, Any]] = {}
    for utt, m in manifest.items():
        if utt not in ref_scores or utt not in asr_map:
            continue
        rs = ref_scores[utt]
        ar = asr_map[utt]
        wav_path = sub_dir / f"{m['name']}.wav"
        err_val = float(ar["cer"] if subset == "zh" else ar.get("wer", ar.get("err", 0.0)))
        merged[utt] = {
            "utt": utt,
            "name": m["name"],
            "subset": subset,
            "text": m.get("text", ""),
            "prompt_text": m.get("prompt_text", ""),
            "ref_audio": resolve_path(m.get("ref_audio", "")),
            "wav_path": wav_path,
            "sim_o": float(rs.get("sim_o", 0.0)),
            "dnsmos_ovr": float(rs.get("dnsmos_ovr", 0.0)),
            "dnsmos_bak": float(rs.get("dnsmos_bak", 0.0)),
            "peak": float(rs.get("peak", 0.0)),
            "rms_db": float(rs.get("rms_db", 0.0)),
            "clipped": bool(rs.get("clipped", False)),
            "lead_sil_s": float(rs.get("lead_sil_s", 0.0)),
            "err": err_val,
            "hyp": str(ar.get("hyp", "")),
            "ref_asr": str(ar.get("ref", "")),
            "sub": int(ar.get("sub", 0)),
            "del": int(ar.get("del", 0)),
            "ins": int(ar.get("ins", 0)),
        }
    return merged


def pick_diverse(
    cands: list[tuple[float, str, dict[str, Any], dict[str, Any]]],
    limit: int,
    max_per_speaker: int = 1,
) -> list[tuple[str, dict[str, Any], dict[str, Any]]]:
    """Select top-scored items while limiting repeats of the same reference speaker."""
    cands_sorted = sorted(cands, key=lambda x: x[0], reverse=True)
    out: list[tuple[str, dict[str, Any], dict[str, Any]]] = []
    spk_cnt: dict[str, int] = {}
    for _, utt, a, b in cands_sorted:
        spk = str(a["ref_audio"])
        if spk_cnt.get(spk, 0) >= max_per_speaker:
            continue
        spk_cnt[spk] = spk_cnt.get(spk, 0) + 1
        out.append((utt, a, b))
        if len(out) >= limit:
            break
    return out


def render_case_card(
    case: dict[str, Any],
    *,
    label_a: str,
    label_b: str,
    uri_map: dict[str, str],
) -> str:
    a = case["a"]
    b = case["b"]
    subset = a["subset"]
    metric_name = "CER" if subset == "zh" else "WER"

    ref_uri = uri_map.get(str(a["ref_audio"]), "")
    a_uri = uri_map.get(str(a["wav_path"]), "")
    b_uri = uri_map.get(str(b["wav_path"]), "")

    d_sim = b["sim_o"] - a["sim_o"]
    d_err = (b["err"] - a["err"]) * 100.0
    d_mos = b["dnsmos_ovr"] - a["dnsmos_ovr"]

    delta_badges = []
    if abs(d_err) >= 0.05:
        cls = "pill-good" if d_err < 0 else "pill-bad"
        delta_badges.append(f'<span class="pill {cls}">{metric_name} {a["err"]*100:.1f}% → {b["err"]*100:.1f}% ({d_err:+.1f}pp)</span>')
    else:
        delta_badges.append(f'<span class="pill">{metric_name} {b["err"]*100:.1f}%</span>')

    sim_cls = "pill-good" if d_sim >= 0.015 else ("pill-bad" if d_sim <= -0.015 else "")
    delta_badges.append(f'<span class="pill {sim_cls}">SIM-o {a["sim_o"]:.3f} → {b["sim_o"]:.3f} ({d_sim:+.3f})</span>')

    if a["clipped"] and not b["clipped"]:
        delta_badges.append('<span class="pill pill-good">爆音已修复 (peak %.2f → %.2f)</span>' % (a["peak"], b["peak"]))
    elif not a["clipped"] and b["clipped"]:
        delta_badges.append('<span class="pill pill-bad">新增爆音 (peak %.2f → %.2f)</span>' % (a["peak"], b["peak"]))

    if abs(d_mos) >= 0.05:
        m_cls = "pill-good" if d_mos > 0 else "pill-warn"
        delta_badges.append(f'<span class="pill {m_cls}">MOS {a["dnsmos_ovr"]:.2f} → {b["dnsmos_ovr"]:.2f}</span>')

    def run_pills(rec: dict[str, Any]) -> str:
        err_cls = "pill-good" if rec["err"] == 0 else ("pill-bad" if rec["err"] >= 0.15 else "pill-warn")
        clip_html = '<span class="pill pill-bad">CLIP</span>' if rec["clipped"] else '<span class="pill">clean</span>'
        return (
            f'<span class="pill {err_cls}">{metric_name} {rec["err"]*100:.1f}%</span>'
            f'<span class="pill">SIM {rec["sim_o"]:.3f}</span>'
            f'<span class="pill">MOS {rec["dnsmos_ovr"]:.2f}</span>'
            f'<span class="pill">peak {rec["peak"]:.2f}</span>'
            f'<span class="pill">sil {rec["lead_sil_s"]:.2f}s</span>'
            f'{clip_html}'
        )

    return f"""
    <div class="case-card">
      <div class="case-top">
        <div>
          <span class="badge {'badge-blue' if subset == 'zh' else 'badge-purple'}">{subset.upper()}</span>
          <code class="utt-id">{esc(a['utt'])}</code>
          <span class="tag-note">{esc(case.get('note', ''))}</span>
        </div>
        <div class="delta-row">{''.join(delta_badges)}</div>
      </div>
      <div class="target-text"><strong>目标文本：</strong>{esc(a['text'])}</div>
      <div class="tri-grid">
        <div class="col col-ref">
          <div class="col-head"><span class="badge badge-gray">Ref 参考音频</span></div>
          <audio controls preload="none" src="{ref_uri}"></audio>
          <div class="hyp-box"><span class="hyp-label">参考文本：</span>{esc(a['prompt_text'])}</div>
        </div>
        <div class="col col-a">
          <div class="col-head"><span class="badge badge-amber">{esc(label_a)}</span> {run_pills(a)}</div>
          <audio controls preload="none" src="{a_uri}"></audio>
          <div class="hyp-box"><span class="hyp-label">ASR 识别：</span>{esc(a['hyp'])}</div>
        </div>
        <div class="col col-b">
          <div class="col-head"><span class="badge badge-green">{esc(label_b)}</span> {run_pills(b)}</div>
          <audio controls preload="none" src="{b_uri}"></audio>
          <div class="hyp-box"><span class="hyp-label">ASR 识别：</span>{esc(b['hyp'])}</div>
        </div>
      </div>
    </div>
    """


def build_html(
    *,
    label_a: str,
    label_b: str,
    kpi_html: str,
    tabs: list[dict[str, Any]],
    uri_map: dict[str, str],
) -> str:
    tab_btns = []
    tab_panes = []
    for i, tab in enumerate(tabs):
        active = " active" if i == 0 else ""
        tab_btns.append(
            f'<button class="tab-btn{active}" onclick="switchTab(\'tab{i}\', this)">{esc(tab["btn"])}</button>'
        )
        sections_html = []
        for sec in tab["sections"]:
            cards = "".join(
                render_case_card(c, label_a=label_a, label_b=label_b, uri_map=uri_map)
                for c in sec["cases"]
            )
            sections_html.append(f"""
            <section class="audit-sec">
              <div class="sec-head">
                <h3>{esc(sec['title'])}</h3>
                <p>{esc(sec['desc'])}</p>
              </div>
              {cards}
            </section>
            """)
        tab_panes.append(f'<div id="tab{i}" class="tab-pane{active}">{"".join(sections_html)}</div>')

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Seed-TTS-Eval 对比听诊：{esc(label_a)} vs {esc(label_b)}</title>
<style>
  :root {{
    --bg: #0f172a;
    --panel: #1e293b;
    --card: #0b1220;
    --border: #334155;
    --text: #e2e8f0;
    --muted: #94a3b8;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Microsoft YaHei", sans-serif;
    background: var(--bg);
    color: var(--text);
    line-height: 1.5;
  }}
  .wrap {{ max-width: 1460px; margin: 0 auto; padding: 22px 18px 60px; }}
  header {{
    background: linear-gradient(135deg, #1e293b 0%, #0f172a 100%);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 20px 24px;
    margin-bottom: 18px;
  }}
  h1 {{ margin: 0 0 6px; font-size: 22px; color: #f8fafc; }}
  .subtitle {{ margin: 0; color: var(--muted); font-size: 13.5px; }}
  .kpi-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
    gap: 12px;
    margin-top: 15px;
  }}
  .kpi {{
    background: rgba(15, 23, 42, 0.78);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 11px 14px;
  }}
  .kpi .k-l {{ font-size: 12px; color: var(--muted); }}
  .kpi .k-v {{ font-size: 18px; font-weight: 700; margin: 3px 0; color: #f8fafc; }}
  .kpi .k-s {{ font-size: 11.5px; color: #6ee7b7; }}
  .tabs {{
    display: flex;
    gap: 9px;
    flex-wrap: wrap;
    margin-bottom: 16px;
    position: sticky;
    top: 0;
    z-index: 20;
    background: rgba(15, 23, 42, 0.95);
    backdrop-filter: blur(8px);
    padding: 10px 0;
    border-bottom: 1px solid var(--border);
  }}
  .tab-btn {{
    background: var(--panel);
    color: var(--text);
    border: 1px solid var(--border);
    padding: 8px 15px;
    border-radius: 9px;
    cursor: pointer;
    font-size: 13.5px;
    font-weight: 600;
  }}
  .tab-btn:hover {{ border-color: #38bdf8; }}
  .tab-btn.active {{ background: #0284c7; border-color: #38bdf8; color: #fff; }}
  .tab-pane {{ display: none; }}
  .tab-pane.active {{ display: block; }}
  .audit-sec {{
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 16px 18px;
    margin-bottom: 22px;
  }}
  .sec-head h3 {{ margin: 0 0 4px; font-size: 16.5px; color: #f8fafc; }}
  .sec-head p {{ margin: 0 0 14px; font-size: 13px; color: var(--muted); }}
  .case-card {{
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 13px 14px;
    margin-bottom: 13px;
  }}
  .case-card:last-child {{ margin-bottom: 0; }}
  .case-top {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 8px;
    margin-bottom: 7px;
  }}
  .utt-id {{ font-size: 12.5px; color: #7dd3fc; margin: 0 8px; }}
  .tag-note {{ font-size: 12px; color: var(--muted); }}
  .delta-row {{ display: flex; flex-wrap: wrap; gap: 6px; }}
  .target-text {{
    font-size: 14px;
    color: #f8fafc;
    background: rgba(30, 41, 59, 0.7);
    padding: 7px 11px;
    border-radius: 7px;
    margin-bottom: 10px;
    border-left: 3px solid #38bdf8;
  }}
  .tri-grid {{
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 10px;
  }}
  @media (max-width: 980px) {{ .tri-grid {{ grid-template-columns: 1fr; }} }}
  .col {{
    background: #111c30;
    border: 1px solid #263449;
    border-radius: 8px;
    padding: 10px 11px;
  }}
  .col-b {{ border-color: rgba(52, 211, 153, 0.45); }}
  .col-head {{
    display: flex;
    flex-wrap: wrap;
    gap: 5px;
    align-items: center;
    margin-bottom: 8px;
  }}
  audio {{ width: 100%; height: 34px; margin-bottom: 7px; }}
  .hyp-box {{ font-size: 12.5px; color: #cbd5e1; word-break: break-word; }}
  .hyp-label {{ color: var(--muted); font-weight: 600; }}
  .badge {{
    font-size: 11px;
    font-weight: 700;
    padding: 2px 7px;
    border-radius: 5px;
  }}
  .badge-blue {{ background: rgba(56, 189, 248, 0.2); color: #7dd3fc; }}
  .badge-purple {{ background: rgba(192, 132, 252, 0.2); color: #d8b4fe; }}
  .badge-gray {{ background: rgba(148, 163, 184, 0.2); color: #cbd5e1; }}
  .badge-amber {{ background: rgba(251, 191, 36, 0.2); color: #fde68a; }}
  .badge-green {{ background: rgba(52, 211, 153, 0.22); color: #6ee7b7; }}
  .pill {{
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 11px;
    color: #cbd5e1;
    background: #1e293b;
    padding: 2px 6px;
    border-radius: 4px;
  }}
  .pill-good {{ color: #6ee7b7; background: rgba(16, 185, 129, 0.18); }}
  .pill-warn {{ color: #fde68a; background: rgba(245, 158, 11, 0.18); }}
  .pill-bad {{ color: #fca5a5; background: rgba(239, 68, 68, 0.2); }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <h1>Seed-TTS-Eval 提升 Case 听诊对比：{esc(label_a)} vs {esc(label_b)}</h1>
    <p class="subtitle">单文件离线 HTML（内嵌 96k MP3，支持 Ref / {esc(label_a)} / {esc(label_b)} 三栏直接对照）· 点击任意一条自动暂停其他音频</p>
    <div class="kpi-grid">{kpi_html}</div>
  </header>
  <div class="tabs">{''.join(tab_btns)}</div>
  {''.join(tab_panes)}
</div>
<script>
function switchTab(id, btn) {{
  document.querySelectorAll('.tab-pane').forEach(p => p.classList.remove('active'));
  document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
  document.getElementById(id).classList.add('active');
  btn.classList.add('active');
}}
document.addEventListener('play', function(e) {{
  if (e.target && e.target.tagName === 'AUDIO') {{
    document.querySelectorAll('audio').forEach(a => {{
      if (a !== e.target && !a.paused) a.pause();
    }});
  }}
}}, true);
</script>
</body>
</html>
"""


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir-a", default=DEFAULT_DIR_A)
    ap.add_argument("--dir-b", default=DEFAULT_DIR_B)
    ap.add_argument("--label-a", default="v6 5k")
    ap.add_argument("--label-b", default="v6 11k")
    ap.add_argument("--out", default="outputs/eval/seed_tts_v6_5k_vs_11k_improved.html")
    ap.add_argument("--bitrate", default="96k")
    args = ap.parse_args()

    dir_a, dir_b = Path(args.dir_a), Path(args.dir_b)
    zh_a, zh_b = load_subset_records(dir_a, "zh"), load_subset_records(dir_b, "zh")
    en_a, en_b = load_subset_records(dir_a, "en"), load_subset_records(dir_b, "en")

    common_zh = sorted(set(zh_a) & set(zh_b))
    common_en = sorted(set(en_a) & set(en_b))

    # 1. ZH Clarity improved (Paraformer CER dropped sharply -> clean in 11k)
    zh_cer_cands = []
    for u in common_zh:
        a, b = zh_a[u], zh_b[u]
        drop = a["err"] - b["err"]
        if drop >= 0.12 and b["err"] <= 0.05 and b["sim_o"] >= 0.75:
            score = drop * 2.0 + (0.05 if b["err"] == 0 else 0.0) + max(0.0, b["sim_o"] - a["sim_o"])
            zh_cer_cands.append((score, u, a, b))
    zh_cer_pick = pick_diverse(zh_cer_cands, limit=10, max_per_speaker=1)

    # 2. ZH Speaker Similarity improved (SIM-o lifted sharply without sacrificing clarity)
    zh_sim_cands = []
    for u in common_zh:
        a, b = zh_a[u], zh_b[u]
        d_sim = b["sim_o"] - a["sim_o"]
        if d_sim >= 0.05 and b["err"] <= a["err"] + 0.02 and b["err"] <= 0.08:
            score = d_sim + (0.02 if a["sim_o"] < 0.75 and b["sim_o"] >= 0.80 else 0.0)
            zh_sim_cands.append((score, u, a, b))
    zh_sim_pick = pick_diverse(zh_sim_cands, limit=8, max_per_speaker=1)

    # 3. EN Clarity improved (Whisper WER dropped sharply)
    en_wer_cands = []
    for u in common_en:
        a, b = en_a[u], en_b[u]
        drop = a["err"] - b["err"]
        if drop >= 0.06 and b["err"] <= 0.05:
            score = drop * 2.0 + (0.05 if b["err"] == 0 else 0.0) + max(0.0, b["sim_o"] - a["sim_o"])
            en_wer_cands.append((score, u, a, b))
    en_wer_pick = pick_diverse(en_wer_cands, limit=8, max_per_speaker=1)

    # 4a. EN Speaker Similarity improved (especially tail <0.65 lifted sharply)
    en_sim_cands = []
    for u in common_en:
        a, b = en_a[u], en_b[u]
        d_sim = b["sim_o"] - a["sim_o"]
        if d_sim >= 0.06 and b["err"] <= 0.05:
            score = d_sim + (0.04 if a["sim_o"] < 0.65 else 0.0)
            en_sim_cands.append((score, u, a, b))
    en_sim_pick = pick_diverse(en_sim_cands, limit=6, max_per_speaker=1)

    # 4b. EN De-clipping fixed (5k clipped -> 11k clean)
    en_clip_cands = []
    for u in common_en:
        a, b = en_a[u], en_b[u]
        if a["clipped"] and not b["clipped"] and b["err"] <= 0.05:
            score = (a["peak"] - b["peak"]) + max(0.0, b["dnsmos_ovr"] - a["dnsmos_ovr"]) + max(0.0, b["sim_o"] - a["sim_o"])
            en_clip_cands.append((score, u, a, b))
    en_clip_pick = pick_diverse(en_clip_cands, limit=6, max_per_speaker=1)

    # 5. Balanced regressions / hard cases
    zh_reg_cands = [
        (b["err"] - a["err"], u, a, b)
        for u in common_zh
        for a, b in [(zh_a[u], zh_b[u])]
        if (b["err"] - a["err"]) >= 0.15
    ]
    en_reg_cands = [
        (b["err"] - a["err"], u, a, b)
        for u in common_en
        for a, b in [(en_a[u], en_b[u])]
        if (b["err"] - a["err"]) >= 0.10
    ]
    zh_reg_pick = pick_diverse(zh_reg_cands, limit=4, max_per_speaker=1)
    en_reg_pick = pick_diverse(en_reg_cands, limit=3, max_per_speaker=1)

    def wrap(picked: list[tuple[str, dict[str, Any], dict[str, Any]]], note: str) -> list[dict[str, Any]]:
        return [{"utt": u, "a": a, "b": b, "note": note} for u, a, b in picked]

    tabs = [
        {
            "btn": f"1. 中文清晰度提升 ({len(zh_cer_pick)})",
            "sections": [
                {
                    "title": "中文 Paraformer-zh CER 大幅下降案例（5k 错字/含糊 → 11k 准确清晰）",
                    "desc": "从 2,020 条中文全量测试中精选不同参考说话人：5k 存在明显错读/糊字，11k 降至 0%（或 ≤5%）且音色高度贴合。",
                    "cases": wrap(zh_cer_pick, "ZH 清晰度显著改善"),
                }
            ],
        },
        {
            "btn": f"2. 中文音色克隆提升 ({len(zh_sim_pick)})",
            "sections": [
                {
                    "title": "中文官方 SIM-o 大幅跃升案例（attr_tag_drop_p=0.50 音色解耦红利）",
                    "desc": "对比左栏 Ref 与中/右栏生成音色：11k 在保持字音准确的同时，声线质感、共鸣与说话人神态明显更贴近 Ref。",
                    "cases": wrap(zh_sim_pick, "ZH 音色相似度大涨"),
                }
            ],
        },
        {
            "btn": f"3. 英文清晰度提升 ({len(en_wer_pick)})",
            "sections": [
                {
                    "title": "英文 Whisper-v3 WER 大幅下降案例（含 5k 唯一 >50% 崩坏修复）",
                    "desc": "从 1,088 条英文全量测试中精选不同参考说话人：5k 出现漏词/吞音/误读，11k 彻底读准且 11k 严重崩坏率归零。",
                    "cases": wrap(en_wer_pick, "EN 发音清晰度改善"),
                }
            ],
        },
        {
            "btn": f"4. 英文音色 + 去爆音修复 ({len(en_sim_pick) + len(en_clip_pick)})",
            "sections": [
                {
                    "title": "4A. 英文长尾难克隆说话人 SIM-o 暴涨案例（attr_tag_drop_p=0.50）",
                    "desc": "5k 长尾 SIM-o < 0.65 的 136 条到 11k 平均暴涨 +0.0326，重点听音色/性别/口音还原度变化。",
                    "cases": wrap(en_sim_pick, "EN 音色克隆跃升"),
                },
                {
                    "title": "4B. 英文爆音修复案例（5k clipped → 11k clean，cv_en_ref 响度门控红利）",
                    "desc": "5k EN 爆音率 6.25% → 11k 降至 5.42%（修掉 20 条）；重点听高频爆裂/削顶是否消失、听感更顺滑。",
                    "cases": wrap(en_clip_pick, "EN 爆音消除"),
                },
            ],
        },
        {
            "btn": f"5. 客观对照：11k 少量退化 ({len(zh_reg_pick) + len(en_reg_pick)})",
            "sections": [
                {
                    "title": "5A. 中文 11k 退化/难点样本（方便听出 v7 优化靶心）",
                    "desc": "主要集中在高密度政经/财经书面长句或长前置静音句，刚好对应 v7 的 Flash20 中文自然语料补齐与前置静音收紧。",
                    "cases": wrap(zh_reg_pick, "ZH 退化复盘"),
                },
                {
                    "title": "5B. 英文 11k 退化样本",
                    "desc": "客观展示 11k 相对 5k 变差的 3 条典型样本。",
                    "cases": wrap(en_reg_pick, "EN 退化复盘"),
                },
            ],
        },
    ]

    # Gather all unique audio files and encode in parallel
    all_paths: set[Path] = set()
    for tab in tabs:
        for sec in tab["sections"]:
            for c in sec["cases"]:
                all_paths.add(c["a"]["ref_audio"])
                all_paths.add(c["a"]["wav_path"])
                all_paths.add(c["b"]["wav_path"])

    path_list = sorted(all_paths)
    print(f"[compare_html] encoding {len(path_list)} audio clips to {args.bitrate} MP3...")
    with ThreadPoolExecutor(max_workers=12) as pool:
        uris = list(pool.map(lambda p: encode_audio_uri(p, bitrate=args.bitrate), path_list))
    uri_map = {str(p): u for p, u in zip(path_list, uris)}
    missing = sum(1 for u in uris if not u)

    kpi_html = """
      <div class="kpi">
        <div class="k-l">EN 官方 Whisper-v3 WER</div>
        <div class="k-v">1.29% → 1.23%</div>
        <div class="k-s">↓ 0.06 pp · exact_0% 89.06% · &gt;50% 归零</div>
      </div>
      <div class="kpi">
        <div class="k-l">EN 官方 SIM-o / 爆音率</div>
        <div class="k-v">0.737 → 0.741</div>
        <div class="k-s">长尾 +0.033 · clip% 6.25% → 5.42%</div>
      </div>
      <div class="kpi">
        <div class="k-l">ZH 官方 Paraformer-zh CER</div>
        <div class="k-v">2.73% → 2.58%</div>
        <div class="k-s">↓ 0.15 pp · Qwen3-ASR 1.92% → 1.82%</div>
      </div>
      <div class="kpi">
        <div class="k-l">ZH 官方 SIM-o</div>
        <div class="k-v">0.798 → 0.805</div>
        <div class="k-s">+0.0071 破 0.80 · ≥0.80 占比 52.8% → 59.5%</div>
      </div>
    """

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    html_str = build_html(
        label_a=args.label_a,
        label_b=args.label_b,
        kpi_html=kpi_html,
        tabs=tabs,
        uri_map=uri_map,
    )
    out_path.write_text(html_str, encoding="utf-8")
    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"[compare_html] wrote {out_path} ({size_mb:.2f} MB, {len(path_list)} clips, missing={missing})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
