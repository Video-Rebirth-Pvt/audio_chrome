#!/usr/bin/env python3
"""Build a standalone self-contained HTML audio audit report for Flash20 Ref clustering & DNSMOS gates.

Inspects two key questions with playable embedded original MP3 clips (zero re-encoding loss):
  1. Multi-speaker / multi-cluster breakdown (`multi_spk_vids`):
     - A1: >=2 real clusters with low centroid cosine (< 0.30, likely genuine multi-speaker videos)
     - A2: >=2 real clusters with medium centroid cosine (0.35 - 0.50, borderline / accent / BGM shift)
     - A3: >=2 real clusters with high centroid cosine (0.55 - 0.65, likely same-speaker over-splitting)
     - A4: 1 main cluster + singleton outlier(s) (counted in multi_spk_vids by len(clusters) > 1)
  2. DNSMOS score bucket listening (OVR & BAK) across rejected and accepted bands:
     - B1: OVR < 1.8 (very low, rejected)
     - B2: 1.8 <= OVR < 2.3 (low, rejected)
     - B3: 2.3 <= OVR < 2.6 & BAK >= 2.8 (critical borderline rejected)
     - B4: OVR >= 2.6 & BAK < 2.8 (rejected by BAK only)
     - B5: 2.6 <= OVR < 3.0 & BAK >= 2.8 (borderline accepted)
     - B6: OVR >= 3.1 & BAK >= 3.5 (high-quality accepted)
  3. Final paired (Target, Ref) spot-check across high / median / P10-edge similarity tiers.

Executable commands:
  # 1. Build standalone zh audit HTML (default):
  source scripts/env.sh && "${PYTHON}" scripts/data/build_flash_audit_html.py --lang zh

  # 2. Build standalone ja or yue audit HTML:
  source scripts/env.sh && "${PYTHON}" scripts/data/build_flash_audit_html.py --lang ja
  source scripts/env.sh && "${PYTHON}" scripts/data/build_flash_audit_html.py --lang yue
"""

from __future__ import annotations

import argparse
import base64
import glob
import html
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from chrome.data.flash_ref import _cluster_purity, _cluster_video_embeddings, _decode_f16_b64
from chrome.paths import canonical_path_key, resolve_path

MANIFEST_BY_LANG = {
    "zh": "outputs/data/flash_v4_chrome/flash20_zh.resp.jsonl",
    "ja": "outputs/data/flash_v4_chrome/flash20_ja.resp.jsonl",
    "ko": "outputs/data/flash_v4_chrome/flash20_ko.resp.jsonl",
    "ar": "outputs/data/flash_v5_chrome/flash20_ar.resp.jsonl",
    "yue": "outputs/data/flash_v5_chrome/flash20_yue.resp.jsonl",
}


def esc(s: Any) -> str:
    return html.escape("" if s is None else str(s))


def mp3_data_uri(path_str: str) -> str:
    p = resolve_path(path_str)
    if not p.is_file():
        return ""
    raw = p.read_bytes()
    b64 = base64.b64encode(raw).decode("ascii")
    mime = "audio/wav" if p.suffix.lower() == ".wav" else "audio/mpeg"
    return f"data:{mime};base64,{b64}"


def pick_medoids(embs: np.ndarray, members: list[int], k: int = 2) -> list[int]:
    """Pick up to k representative members closest to cluster centroid with distinct segments."""
    if len(members) <= k:
        return members
    sub = embs[members]
    c = sub.mean(axis=0)
    c /= np.linalg.norm(c) + 1e-8
    sims = sub @ c
    order = np.argsort(-sims)
    return [members[int(i)] for i in order[:k]]


def render_clip_card(
    item: dict[str, Any],
    *,
    badge: str = "",
    badge_cls: str = "badge-blue",
    extra_meta: str = "",
) -> str:
    uri = mp3_data_uri(item["path"])
    ovr = item.get("ovr")
    bak = item.get("bak")
    lufs = item.get("lufs")
    nsp = item.get("no_speech")
    dur = item.get("dur", 0.0)
    seg = item.get("seg", 0)
    text = item.get("text") or ""
    title = item.get("title") or ""
    uploader = item.get("uploader") or ""

    pills = []
    if badge:
        pills.append(f'<span class="badge {badge_cls}">{esc(badge)}</span>')
    if ovr is not None:
        ovr_cls = "pill-good" if ovr >= 2.6 else ("pill-warn" if ovr >= 2.3 else "pill-bad")
        pills.append(f'<span class="pill {ovr_cls}">OVR {ovr:.2f}</span>')
    if bak is not None:
        bak_cls = "pill-good" if bak >= 2.8 else "pill-bad"
        pills.append(f'<span class="pill {bak_cls}">BAK {bak:.2f}</span>')
    if lufs is not None:
        pills.append(f'<span class="pill">LUFS {lufs:.1f}</span>')
    if nsp is not None:
        pills.append(f'<span class="pill">no_sp {nsp:.2f}</span>')
    pills.append(f'<span class="pill">dur {dur:.1f}s</span>')
    pills.append(f'<span class="pill">seg #{seg}</span>')
    if extra_meta:
        pills.append(f'<span class="pill pill-accent">{esc(extra_meta)}</span>')

    audio_html = (
        f'<audio controls preload="none" src="{uri}"></audio>'
        if uri
        else '<div class="missing">Audio file not found</div>'
    )
    sub_meta = ""
    if title or uploader:
        sub_meta = (
            f'<div class="sub-meta">vid=<code>{esc(item.get("vid", ""))}</code>'
            + (f' · UP: {esc(uploader)}' if uploader else "")
            + (f' · 标题: {esc(title[:60])}' if title else "")
            + "</div>"
        )

    return f"""
    <div class="clip-card">
      <div class="pill-row">{''.join(pills)}</div>
      {audio_html}
      <div class="clip-text">{esc(text)}</div>
      {sub_meta}
    </div>
    """


def build_html(
    *,
    lang: str,
    summary_stats: dict[str, Any],
    multi_groups: list[dict[str, Any]],
    dns_groups: list[dict[str, Any]],
    pair_groups: list[dict[str, Any]],
) -> str:
    # Summary KPI cards
    st = summary_stats
    total_vids = max(1, st["total_vids"])
    c_single = st["cats"].get("1_single_cluster", 0)
    c_all_s1 = st["cats"].get("2_all_singletons", 0)
    c_1m_s1 = st["cats"].get("3_1main_plus_singletons", 0)
    c_ge2 = st["cats"].get("4_ge2_real_clusters", 0)
    c_ge2_low = st["ge2_low"]
    c_ge2_mid = st["ge2_mid"]
    c_ge2_hi = st["ge2_hi"]

    # Build Tab 1 HTML (Multi-cluster cases)
    tab1_sections = []
    for grp in multi_groups:
        vid_cards = []
        for vc in grp["cases"]:
            cols_html = []
            for col in vc["columns"]:
                clips_html = "".join(
                    render_clip_card(
                        clip,
                        badge=col["label"],
                        badge_cls=col["badge_cls"],
                        extra_meta=clip.get("extra_meta", ""),
                    )
                    for clip in col["clips"]
                )
                cols_html.append(f'<div class="cluster-col"><div class="col-title">{esc(col["title"])}</div>{clips_html}</div>')
            vid_cards.append(f"""
            <div class="video-case">
              <div class="case-header">
                <div>
                  <span class="case-vid">YouTube ID: <code>{esc(vc['vid'])}</code></span>
                  <span class="case-title">{esc(vc['title'][:80])}</span>
                  {f'<span class="case-up">UP: {esc(vc["uploader"])}</span>' if vc["uploader"] else ''}
                </div>
                <div class="case-metrics">{esc(vc['metric_summary'])}</div>
              </div>
              <div class="cluster-grid">{''.join(cols_html)}</div>
            </div>
            """)
        tab1_sections.append(f"""
        <section class="audit-section">
          <div class="sec-head">
            <h3>{esc(grp['title'])}</h3>
            <p>{esc(grp['desc'])}</p>
          </div>
          {''.join(vid_cards)}
        </section>
        """)

    # Build Tab 2 HTML (DNSMOS buckets)
    tab2_sections = []
    for grp in dns_groups:
        cards = "".join(
            render_clip_card(
                item,
                badge=grp["badge"],
                badge_cls=grp["badge_cls"],
            )
            for item in grp["items"]
        )
        tab2_sections.append(f"""
        <section class="audit-section">
          <div class="sec-head">
            <h3>{esc(grp['title'])}</h3>
            <p>{esc(grp['desc'])}</p>
          </div>
          <div class="dns-grid">{cards}</div>
        </section>
        """)

    # Build Tab 3 HTML (Final paired Target vs Ref)
    tab3_sections = []
    for grp in pair_groups:
        pair_cards = []
        for pr in grp["pairs"]:
            t_html = render_clip_card(pr["target"], badge="Target", badge_cls="badge-blue")
            r_html = render_clip_card(pr["ref"], badge="Ref", badge_cls="badge-green")
            pair_cards.append(f"""
            <div class="video-case">
              <div class="case-header">
                <div>
                  <span class="case-vid">Cluster: <code>{esc(pr['cluster_id'])}</code></span>
                  <span class="case-title">{esc(pr['title'][:75])}</span>
                </div>
                <div class="case-metrics">ref_sim = {pr['ref_sim']:.4f} · cluster_size = {pr['cluster_size']} · purity = {pr['cluster_purity']:.3f} · Δseg = {pr['seg_gap']}</div>
              </div>
              <div class="cluster-grid">
                <div class="cluster-col">{t_html}</div>
                <div class="cluster-col">{r_html}</div>
              </div>
            </div>
            """)
        tab3_sections.append(f"""
        <section class="audit-section">
          <div class="sec-head">
            <h3>{esc(grp['title'])}</h3>
            <p>{esc(grp['desc'])}</p>
          </div>
          {''.join(pair_cards)}
        </section>
        """)

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Flash20 ({esc(lang.upper())}) 多人聚类 &amp; DNSMOS 听诊报告</title>
<style>
  :root {{
    --bg: #0f172a;
    --panel: #1e293b;
    --card: #0b1220;
    --border: #334155;
    --text: #e2e8f0;
    --muted: #94a3b8;
    --blue: #38bdf8;
    --green: #34d399;
    --amber: #fbbf24;
    --red: #f87171;
    --purple: #c084fc;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Microsoft YaHei", sans-serif;
    background: var(--bg);
    color: var(--text);
    line-height: 1.5;
  }}
  .wrap {{ max-width: 1380px; margin: 0 auto; padding: 24px 20px 60px; }}
  header {{
    background: linear-gradient(135deg, #1e293b 0%, #0f172a 100%);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 20px 24px;
    margin-bottom: 20px;
  }}
  h1 {{ margin: 0 0 6px; font-size: 22px; color: #f8fafc; }}
  .subtitle {{ margin: 0; color: var(--muted); font-size: 13.5px; }}
  .kpi-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
    gap: 12px;
    margin-top: 16px;
  }}
  .kpi {{
    background: rgba(15, 23, 42, 0.75);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 12px 14px;
  }}
  .kpi .k-label {{ font-size: 12px; color: var(--muted); }}
  .kpi .k-val {{ font-size: 20px; font-weight: 700; margin: 3px 0; color: #f8fafc; }}
  .kpi .k-sub {{ font-size: 11.5px; color: var(--muted); }}
  .tabs {{
    display: flex;
    gap: 10px;
    margin-bottom: 18px;
    flex-wrap: wrap;
    position: sticky;
    top: 0;
    z-index: 20;
    background: rgba(15, 23, 42, 0.94);
    backdrop-filter: blur(8px);
    padding: 10px 0;
    border-bottom: 1px solid var(--border);
  }}
  .tab-btn {{
    background: var(--panel);
    color: var(--text);
    border: 1px solid var(--border);
    padding: 9px 18px;
    border-radius: 9px;
    cursor: pointer;
    font-size: 14px;
    font-weight: 600;
    transition: all 0.15s;
  }}
  .tab-btn:hover {{ border-color: var(--blue); }}
  .tab-btn.active {{
    background: #0284c7;
    border-color: #38bdf8;
    color: #fff;
  }}
  .tab-pane {{ display: none; }}
  .tab-pane.active {{ display: block; }}
  .audit-section {{
    margin-bottom: 28px;
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 18px;
  }}
  .sec-head h3 {{ margin: 0 0 4px; font-size: 16.5px; color: #f8fafc; }}
  .sec-head p {{ margin: 0 0 14px; font-size: 13px; color: var(--muted); }}
  .video-case {{
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 14px;
    margin-bottom: 14px;
  }}
  .video-case:last-child {{ margin-bottom: 0; }}
  .case-header {{
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    gap: 12px;
    flex-wrap: wrap;
    margin-bottom: 10px;
    padding-bottom: 8px;
    border-bottom: 1px dashed #263449;
  }}
  .case-vid {{ font-size: 12.5px; color: var(--blue); margin-right: 10px; }}
  .case-title {{ font-size: 13.5px; font-weight: 600; color: #f1f5f9; margin-right: 10px; }}
  .case-up {{ font-size: 12px; color: var(--muted); }}
  .case-metrics {{
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 12px;
    color: var(--amber);
    background: rgba(251, 191, 36, 0.1);
    padding: 3px 8px;
    border-radius: 6px;
  }}
  .cluster-grid {{
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 12px;
  }}
  @media (max-width: 860px) {{ .cluster-grid {{ grid-template-columns: 1fr; }} }}
  .col-title {{
    font-size: 12.5px;
    font-weight: 600;
    color: var(--muted);
    margin-bottom: 8px;
  }}
  .dns-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(380px, 1fr));
    gap: 12px;
  }}
  .clip-card {{
    background: #111c30;
    border: 1px solid #263449;
    border-radius: 8px;
    padding: 10px 12px;
    margin-bottom: 8px;
  }}
  .clip-card:last-child {{ margin-bottom: 0; }}
  .pill-row {{ display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 8px; align-items: center; }}
  .badge {{
    font-size: 11px;
    font-weight: 700;
    padding: 2px 7px;
    border-radius: 5px;
  }}
  .badge-blue {{ background: rgba(56, 189, 248, 0.2); color: #7dd3fc; }}
  .badge-green {{ background: rgba(52, 211, 153, 0.2); color: #6ee7b7; }}
  .badge-amber {{ background: rgba(251, 191, 36, 0.2); color: #fde68a; }}
  .badge-red {{ background: rgba(248, 113, 113, 0.2); color: #fca5a5; }}
  .badge-purple {{ background: rgba(192, 132, 252, 0.2); color: #d8b4fe; }}
  .pill {{
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 11px;
    color: #cbd5e1;
    background: #1e293b;
    padding: 2px 6px;
    border-radius: 4px;
  }}
  .pill-good {{ color: #6ee7b7; background: rgba(16, 185, 129, 0.16); }}
  .pill-warn {{ color: #fde68a; background: rgba(245, 158, 11, 0.18); }}
  .pill-bad {{ color: #fca5a5; background: rgba(239, 68, 68, 0.18); }}
  .pill-accent {{ color: #7dd3fc; background: rgba(14, 165, 233, 0.18); }}
  audio {{ width: 100%; height: 34px; margin-bottom: 6px; }}
  .clip-text {{ font-size: 13px; color: #f1f5f9; word-break: break-word; }}
  .sub-meta {{ font-size: 11.5px; color: var(--muted); margin-top: 4px; }}
  code {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 11.5px; }}
  .missing {{ color: var(--red); font-size: 12px; padding: 6px 0; }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <h1>Flash20 ({esc(lang.upper())}) 视频内聚类 &amp; DNSMOS 听诊报告</h1>
    <p class="subtitle">离线单文件（内嵌原始 MP3，无二次压缩）· 点击任意一条自动暂停其他音频 · 当前默认门控：<code>cluster_sim=0.65, min_dnsmos_ovr=2.6, min_dnsmos_bak=2.8, min_ref_sim=0.68</code></p>
    <div class="kpi-grid">
      <div class="kpi">
        <div class="k-label">有效评测视频总数</div>
        <div class="k-val">{total_vids:,}</div>
        <div class="k-sub">纯单簇 {c_single:,} ({c_single/total_vids*100:.1f}%)</div>
      </div>
      <div class="kpi">
        <div class="k-label">日志口径虚高：1主簇+离群点 / 全散</div>
        <div class="k-val">{c_1m_s1 + c_all_s1:,} ({(c_1m_s1+c_all_s1)/total_vids*100:.1f}%)</div>
        <div class="k-sub">1主+单条离群 {c_1m_s1:,} ({c_1m_s1/total_vids*100:.1f}%) · 全散 {c_all_s1:,} ({c_all_s1/total_vids*100:.1f}%)</div>
      </div>
      <div class="kpi">
        <div class="k-label">真正 &ge;2 个有效簇 (size&ge;2)</div>
        <div class="k-val">{c_ge2:,} ({c_ge2/total_vids*100:.1f}%)</div>
        <div class="k-sub">cos&lt;0.35: {c_ge2_low:,} · 0.35-0.50: {c_ge2_mid:,} · 0.50-0.65: {c_ge2_hi:,}</div>
      </div>
      <div class="kpi">
        <div class="k-label">DNSMOS OVR 分位 (全部 sidecar)</div>
        <div class="k-val">P50 = {st['ovr_p50']:.2f}</div>
        <div class="k-sub">P10={st['ovr_p10']:.2f} · P25={st['ovr_p25']:.2f} · P75={st['ovr_p75']:.2f} · P90={st['ovr_p90']:.2f}</div>
      </div>
    </div>
  </header>

  <div class="tabs">
    <button class="tab-btn active" onclick="switchTab('tab1', this)">1. 多人/多簇视频听诊 (A1–A4)</button>
    <button class="tab-btn" onclick="switchTab('tab2', this)">2. DNSMOS 各分数段听诊 (B1–B6)</button>
    <button class="tab-btn" onclick="switchTab('tab3', this)">3. 最终配对 Target vs Ref 抽检</button>
  </div>

  <div id="tab1" class="tab-pane active">{''.join(tab1_sections)}</div>
  <div id="tab2" class="tab-pane">{''.join(tab2_sections)}</div>
  <div id="tab3" class="tab-pane">{''.join(tab3_sections)}</div>
</div>
<script>
function switchTab(id, btn) {{
  document.querySelectorAll('.tab-pane').forEach(p => p.classList.remove('active'));
  document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
  document.getElementById(id).classList.add('active');
  btn.classList.add('active');
}}
// Exclusive playback: pause other audio players when one starts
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
    ap.add_argument("--lang", default="zh", choices=sorted(MANIFEST_BY_LANG.keys()))
    ap.add_argument("--sidecar-dir", default="outputs/data/ref_emo_v7/flash_ref/sidecars")
    ap.add_argument("--paired-jsonl", default="", help="Override path to paired flash20_<lang>_ref.jsonl")
    ap.add_argument("--out", default="", help="Output HTML path")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    lang = args.lang
    manifest_path = Path(MANIFEST_BY_LANG[lang])
    paired_path = Path(args.paired_jsonl or f"outputs/data/ref_emo_v7/flash_ref/flash20_{lang}_ref.jsonl")
    out_path = Path(args.out or f"outputs/eval/flash_audit/flash_audit_{lang}.html")

    # 1. Pre-scan manifest keys so we only retain needed sidecars in RAM
    wanted_keys: set[str] = set()
    manifest_rows: list[tuple[str, dict[str, Any]]] = []
    with manifest_path.open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            path = str(row.get("path") or row.get("audio_filepath") or "")
            if not path:
                continue
            key = canonical_path_key(path)
            wanted_keys.add(key)
            manifest_rows.append((key, row))

    sidecar_map: dict[str, dict[str, Any]] = {}
    sc_dir = Path(args.sidecar_dir)
    sc_files = [str(sc_dir / "flash_sidecar.jsonl")] if (sc_dir / "flash_sidecar.jsonl").is_file() else []
    sc_files.extend(sorted(glob.glob(str(sc_dir / "flash_shard*.jsonl"))))
    for sc_file in sc_files:
        with open(sc_file, "r", encoding="utf-8") as f:
            for line in f:
                try:
                    rec = json.loads(line)
                except Exception:
                    continue
                k = rec.get("key")
                if k in wanted_keys and rec.get("ok") and rec.get("emb_b64"):
                    sidecar_map[k] = rec
    print(f"[audit] matched {len(sidecar_map):,}/{len(wanted_keys):,} sidecars for {lang}")

    # 2. Scan manifest for DNSMOS buckets + video grouping
    by_vid: dict[str, list[dict[str, Any]]] = defaultdict(list)
    row_by_key: dict[str, dict[str, Any]] = {}
    dns_buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    all_ovr: list[float] = []

    for key, row in manifest_rows:
        path = str(row.get("path") or row.get("audio_filepath") or "")
        sc = sidecar_map.get(key)
        if sc is None:
            continue
        ovr = sc.get("dnsmos_ovr")
        bak = sc.get("dnsmos_bak")
        vid = str(row.get("id") or sc.get("vid") or "").strip()
        item = {
            "key": key,
            "path": path,
            "vid": vid,
            "seg": int(row.get("segment_index") or sc.get("seg") or 0),
            "dur": float(sc.get("dur") or row.get("duration") or 0.0),
            "ovr": float(ovr) if ovr is not None else None,
            "bak": float(bak) if bak is not None else None,
            "lufs": float(row["effective_loudness_lufs"]) if row.get("effective_loudness_lufs") is not None else None,
            "no_speech": float(row["whisper_max_no_speech_prob"]) if row.get("whisper_max_no_speech_prob") is not None else None,
            "text": str(row.get("text") or ""),
            "title": str(row.get("title") or ""),
            "uploader": str(row.get("uploader") or ""),
            "emb_b64": sc["emb_b64"],
        }
        row_by_key[key] = item

        if item["ovr"] is not None:
            all_ovr.append(item["ovr"])
            o = item["ovr"]
            b = item["bak"] if item["bak"] is not None else 5.0
            if o < 1.8:
                dns_buckets["b1_lt18"].append(item)
            elif o < 2.3:
                dns_buckets["b2_18_23"].append(item)
            elif o < 2.6 and b >= 2.8:
                dns_buckets["b3_23_26"].append(item)
            elif o >= 2.6 and b < 2.8:
                dns_buckets["b4_bak_only"].append(item)
            elif 2.6 <= o < 3.0 and b >= 2.8:
                dns_buckets["b5_26_30"].append(item)
            elif o >= 3.1 and b >= 3.5:
                dns_buckets["b6_ge31"].append(item)

        if float(sc.get("clip_frac") or 0.0) > 0.005:
            continue
        if item["ovr"] is not None and item["ovr"] < 2.6:
            continue
        if item["bak"] is not None and item["bak"] < 2.8:
            continue
        by_vid[vid].append(item)

    # 3. Cluster videos and collect multi-speaker categories
    cats = Counter()
    ge2_low_cases: list[dict[str, Any]] = []
    ge2_mid_cases: list[dict[str, Any]] = []
    ge2_hi_cases: list[dict[str, Any]] = []
    main_plus_s1_cases: list[dict[str, Any]] = []
    ge2_low = ge2_mid = ge2_hi = 0
    total_vids = 0

    for vid, items in by_vid.items():
        if len(items) < 2:
            continue
        total_vids += 1
        embs = np.stack([_decode_f16_b64(it["emb_b64"]) for it in items], axis=0)
        clusters = _cluster_video_embeddings(embs, threshold=0.65)
        if len(clusters) == 1:
            cats["1_single_cluster"] += 1
            continue
        ge2 = sorted([c for c in clusters if len(c) >= 2], key=len, reverse=True)
        s1 = [c for c in clusters if len(c) == 1]

        if len(ge2) == 0:
            cats["2_all_singletons"] += 1
        elif len(ge2) == 1:
            cats["3_1main_plus_singletons"] += 1
            if len(ge2[0]) >= 5:
                main_c = embs[ge2[0]].mean(axis=0)
                main_c /= np.linalg.norm(main_c) + 1e-8
                # Pick outlier with clearest / varied cosine
                s1_scored = [(float(np.dot(embs[c[0]], main_c)), c[0]) for c in s1]
                s1_scored.sort(key=lambda x: x[0])
                main_plus_s1_cases.append({
                    "vid": vid,
                    "items": items,
                    "embs": embs,
                    "main_members": ge2[0],
                    "outliers": s1_scored,
                })
        else:
            cats["4_ge2_real_clusters"] += 1
            c0 = embs[ge2[0]].mean(axis=0)
            c0 /= np.linalg.norm(c0) + 1e-8
            c1 = embs[ge2[1]].mean(axis=0)
            c1 /= np.linalg.norm(c1) + 1e-8
            ccos = float(np.dot(c0, c1))
            if ccos < 0.35:
                ge2_low += 1
            elif ccos < 0.50:
                ge2_mid += 1
            else:
                ge2_hi += 1

            # Prefer cases where both clusters have >= 3 clips so listening is super clear
            if len(ge2[0]) >= 3 and len(ge2[1]) >= 3:
                entry = {
                    "vid": vid,
                    "items": items,
                    "embs": embs,
                    "c0": ge2[0],
                    "c1": ge2[1],
                    "n_clusters": len(clusters),
                    "ccos": ccos,
                }
                if ccos < 0.30:
                    ge2_low_cases.append(entry)
                elif 0.35 <= ccos < 0.50:
                    ge2_mid_cases.append(entry)
                elif 0.55 <= ccos < 0.65:
                    ge2_hi_cases.append(entry)

    def format_ge2_case(e: dict[str, Any]) -> dict[str, Any]:
        items = e["items"]
        embs = e["embs"]
        p0 = _cluster_purity(embs, e["c0"])
        p1 = _cluster_purity(embs, e["c1"])
        m0 = pick_medoids(embs, e["c0"], k=2)
        m1 = pick_medoids(embs, e["c1"], k=2)
        ref0 = items[m0[0]]
        return {
            "vid": e["vid"],
            "title": ref0["title"],
            "uploader": ref0["uploader"],
            "metric_summary": f"Top-2 簇中心相似度 cos = {e['ccos']:.3f} · 总切片={len(items)} · 簇数={e['n_clusters']} (C0={len(e['c0'])}, C1={len(e['c1'])})",
            "columns": [
                {
                    "label": "Cluster 0",
                    "badge_cls": "badge-blue",
                    "title": f"主簇 C0（共 {len(e['c0'])} 条，簇内纯度 {p0:.3f}）",
                    "clips": [items[i] for i in m0],
                },
                {
                    "label": "Cluster 1",
                    "badge_cls": "badge-purple",
                    "title": f"次簇 C1（共 {len(e['c1'])} 条，簇内纯度 {p1:.3f}）",
                    "clips": [items[i] for i in m1],
                },
            ],
        }

    def format_s1_case(e: dict[str, Any], pick_high: bool) -> dict[str, Any]:
        items = e["items"]
        embs = e["embs"]
        p0 = _cluster_purity(embs, e["main_members"])
        m0 = pick_medoids(embs, e["main_members"], k=2)
        outliers = e["outliers"]
        chosen_outs = outliers[-2:] if pick_high else outliers[:2]
        out_clips = []
        for cos_v, idx in chosen_outs:
            c = dict(items[idx])
            c["extra_meta"] = f"cos_to_main={cos_v:.3f}"
            out_clips.append(c)
        ref0 = items[m0[0]]
        return {
            "vid": e["vid"],
            "title": ref0["title"],
            "uploader": ref0["uploader"],
            "metric_summary": f"主簇={len(e['main_members'])} 条 + 离群单条={len(outliers)} 条 · 展示离群点 cos={[round(x[0],3) for x in chosen_outs]}",
            "columns": [
                {
                    "label": "主簇 C0",
                    "badge_cls": "badge-blue",
                    "title": f"主说话人簇（共 {len(e['main_members'])} 条，纯度 {p0:.3f}）",
                    "clips": [items[i] for i in m0],
                },
                {
                    "label": "离群点",
                    "badge_cls": "badge-amber",
                    "title": "被拆成 size=1 的离群切片（不参与配对）",
                    "clips": out_clips,
                },
            ],
        }

    rng.shuffle(ge2_low_cases)
    rng.shuffle(ge2_mid_cases)
    rng.shuffle(ge2_hi_cases)

    # Split A4 into low-cos outliers (<0.30) and high-cos outliers (0.50-0.64)
    s1_low = [e for e in main_plus_s1_cases if e["outliers"][0][0] < 0.30]
    s1_hi = [e for e in main_plus_s1_cases if e["outliers"][-1][0] >= 0.52]
    rng.shuffle(s1_low)
    rng.shuffle(s1_hi)
    a4_formatted = [format_s1_case(e, pick_high=False) for e in s1_low[:2]] + [
        format_s1_case(e, pick_high=True) for e in s1_hi[:3]
    ]

    multi_groups = [
        {
            "title": f"A1. 真正多簇 · 极低簇间相似度 (centroid_cos < 0.30) — 共 {ge2_low:,} 个视频（占全部 {ge2_low/max(1,total_vids)*100:.1f}%）",
            "desc": "同一 YouTube 视频内出现 ≥2 个有效簇且两簇中心余弦 < 0.30。听一听左列 C0 和右列 C1：绝大多数是男女对谈、主持+受访者、片头旁白/配音等真正跨切片多人视频。",
            "cases": [format_ge2_case(e) for e in ge2_low_cases[:5]],
        },
        {
            "title": f"A2. 真正多簇 · 中间模糊带 (0.35 ≤ centroid_cos < 0.50) — 共 {ge2_mid:,} 个视频（占全部 {ge2_mid/max(1,total_vids)*100:.1f}%）",
            "desc": "两簇相似度介于 0.35~0.50：通常是同性别双人对话，或同一说话人换了麦克风/距离/强 BGM/表演声线。",
            "cases": [format_ge2_case(e) for e in ge2_mid_cases[:4]],
        },
        {
            "title": f"A3. 真正多簇 · 疑似同人过分裂 (0.55 ≤ centroid_cos < 0.65) — 高区共 {ge2_hi:,} 个视频（占全部 {ge2_hi/max(1,total_vids)*100:.1f}%）",
            "desc": "重点听诊区！两簇相似度接近 0.65 阈值，用来判断 cluster_sim=0.65 是否把同一个人的不同情绪/场景误拆成了两簇（即便误拆，簇内配对仍绝对纯净，只会略损一点跨场景多样性）。",
            "cases": [format_ge2_case(e) for e in ge2_hi_cases[:4]],
        },
        {
            "title": f"A4. 「1 主簇 + 零星单条离群点」— 共 {cats['3_1main_plus_singletons']:,} 个视频（占全部 {cats['3_1main_plus_singletons']/max(1,total_vids)*100:.1f}%）",
            "desc": "这就是日志里 multi_spk_vids 显得偏高的主因（len(clusters)>1 把单条离群点也算进去了）。前 2 个为 cos<0.30 异声插播，后 3 个为 cos∈[0.52,0.65) 同人边缘语气切片。",
            "cases": a4_formatted,
        },
    ]

    # 4. Sample distinct-video items per DNSMOS bucket
    def sample_distinct_vids(items: list[dict[str, Any]], n: int = 5) -> list[dict[str, Any]]:
        pool = list(items)
        rng.shuffle(pool)
        out = []
        seen_v = set()
        for it in pool:
            if it["vid"] in seen_v:
                continue
            seen_v.add(it["vid"])
            out.append(it)
            if len(out) >= n:
                break
        return out

    total_scored = max(1, len(all_ovr))
    dns_groups = [
        {
            "title": f"B1. 极低分被拒：OVR < 1.80（占比 {len(dns_buckets['b1_lt18'])/total_scored*100:.1f}%，{len(dns_buckets['b1_lt18']):,} 条）",
            "desc": "强噪声、纯 BGM 盖过人声、电话音或严重失真区间。",
            "badge": "被拒 <1.8",
            "badge_cls": "badge-red",
            "items": sample_distinct_vids(dns_buckets["b1_lt18"], 5),
        },
        {
            "title": f"B2. 低分被拒：1.80 ≤ OVR < 2.30（占比 {len(dns_buckets['b2_18_23'])/total_scored*100:.1f}%，{len(dns_buckets['b2_18_23']):,} 条）",
            "desc": "明显混响、背景音乐、低码率或远场杂音区间。",
            "badge": "被拒 1.8-2.3",
            "badge_cls": "badge-red",
            "items": sample_distinct_vids(dns_buckets["b2_18_23"], 5),
        },
        {
            "title": f"B3. ★临界被拒区（最关键）：2.30 ≤ OVR < 2.60 且 BAK ≥ 2.8（占比 {len(dns_buckets['b3_23_26'])/total_scored*100:.1f}%，{len(dns_buckets['b3_23_26']):,} 条）",
            "desc": "重点盲听区！如果这 6 条听起来已经很干净，说明 min_dnsmos_ovr=2.6 偏严，可降至 2.3–2.4 秒级重配多回收一批好数据；如果仍有明显 BGM/混响/闷糊，说明 2.6 恰到好处。",
            "badge": "临界被拒 2.3-2.6",
            "badge_cls": "badge-amber",
            "items": sample_distinct_vids(dns_buckets["b3_23_26"], 6),
        },
        {
            "title": f"B4. 仅因 BAK 被拒：OVR ≥ 2.60 但 BAK < 2.80（占比 {len(dns_buckets['b4_bak_only'])/total_scored*100:.1f}%，{len(dns_buckets['b4_bak_only']):,} 条）",
            "desc": "主干人声清晰但背景分偏低（多为清晰人声+轻配乐/环境底噪），用来核查 min_dnsmos_bak=2.8 的效果。",
            "badge": "BAK<2.8 被拒",
            "badge_cls": "badge-amber",
            "items": sample_distinct_vids(dns_buckets["b4_bak_only"], 5),
        },
        {
            "title": f"B5. 临界放行区：2.60 ≤ OVR < 3.00 且 BAK ≥ 2.8（占比 {len(dns_buckets['b5_26_30'])/total_scored*100:.1f}%，{len(dns_buckets['b5_26_30']):,} 条）",
            "desc": "当前刚好放行进入训练的腰部主力数据，检验底线音质是否达标。",
            "badge": "放行 2.6-3.0",
            "badge_cls": "badge-blue",
            "items": sample_distinct_vids(dns_buckets["b5_26_30"], 6),
        },
        {
            "title": f"B6. 高分优质区：OVR ≥ 3.10 且 BAK ≥ 3.5（占比 {len(dns_buckets['b6_ge31'])/total_scored*100:.1f}%，{len(dns_buckets['b6_ge31']):,} 条）",
            "desc": "录音棚级/近场清晰干声标杆。",
            "badge": "优质 ≥3.1",
            "badge_cls": "badge-green",
            "items": sample_distinct_vids(dns_buckets["b6_ge31"], 5),
        },
    ]

    # 5. Spot-check final paired (Target, Ref)
    pair_edge: list[dict[str, Any]] = []
    pair_mid: list[dict[str, Any]] = []
    pair_hi: list[dict[str, Any]] = []
    if paired_path.is_file():
        with paired_path.open("r", encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                sim = float(row.get("ref_sim") or 0.0)
                tk = canonical_path_key(str(row.get("path") or ""))
                rk = canonical_path_key(str(row.get("ref_path") or ""))
                ti = row_by_key.get(tk)
                ri = row_by_key.get(rk)
                if ti is None or ri is None:
                    continue
                rec = {
                    "target": ti,
                    "ref": ri,
                    "ref_sim": sim,
                    "cluster_id": str(row.get("cluster_id") or ""),
                    "cluster_size": int(row.get("cluster_size") or 0),
                    "cluster_purity": float(row.get("cluster_purity") or 0.0),
                    "seg_gap": abs(ti["seg"] - ri["seg"]),
                    "title": ti["title"],
                }
                if 0.68 <= sim <= 0.72:
                    pair_edge.append(rec)
                elif 0.78 <= sim <= 0.82:
                    pair_mid.append(rec)
                elif sim >= 0.88:
                    pair_hi.append(rec)

    def sample_pairs(pool: list[dict[str, Any]], n: int = 4) -> list[dict[str, Any]]:
        p = list(pool)
        rng.shuffle(p)
        out = []
        seen = set()
        for r in p:
            if r["cluster_id"] in seen:
                continue
            seen.add(r["cluster_id"])
            out.append(r)
            if len(out) >= n:
                break
        return out

    pair_groups = [
        {
            "title": "C1. P10 边缘配对（0.68 ≤ ref_sim ≤ 0.72）— 检验下限是否绝对同人",
            "desc": "这是最终产出的最底部 10% 边缘配对，实听确认 min_ref_sim=0.68 是否零串人。",
            "pairs": sample_pairs(pair_edge, 5),
        },
        {
            "title": "C2. 中位数典型配对（0.78 ≤ ref_sim ≤ 0.82）",
            "desc": "代表整套数据最典型的音色一致性与文本/情绪多样性。",
            "pairs": sample_pairs(pair_mid, 4),
        },
        {
            "title": "C3. 高相似度配对（ref_sim ≥ 0.88）",
            "desc": "检查 max_ref_sim=0.95 与 min_seg_gap=2 下是否避免重复句/同句克隆。",
            "pairs": sample_pairs(pair_hi, 4),
        },
    ]

    ovr_arr = np.array(all_ovr, dtype=np.float32) if all_ovr else np.array([0.0])
    p10, p25, p50, p75, p90 = [float(x) for x in np.percentile(ovr_arr, [10, 25, 50, 75, 90])]
    summary_stats = {
        "total_vids": total_vids,
        "cats": dict(cats),
        "ge2_low": ge2_low,
        "ge2_mid": ge2_mid,
        "ge2_hi": ge2_hi,
        "ovr_p10": p10,
        "ovr_p25": p25,
        "ovr_p50": p50,
        "ovr_p75": p75,
        "ovr_p90": p90,
    }

    html_str = build_html(
        lang=lang,
        summary_stats=summary_stats,
        multi_groups=multi_groups,
        dns_groups=dns_groups,
        pair_groups=pair_groups,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html_str, encoding="utf-8")
    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"[audit] wrote {out_path} ({size_mb:.2f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
