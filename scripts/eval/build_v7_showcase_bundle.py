#!/usr/bin/env python3
"""Render Seed-TTS-Eval Table 1 figure for Chrome-10B v7 7k (ref_rate) and inject it + 4 Seed-TTS-Eval
ZH/EN voice cloning examples into the standalone v7 preview HTML.

Executable commands:
  source scripts/env.sh && "${PYTHON}" scripts/eval/build_v7_showcase_bundle.py
"""

from __future__ import annotations

import base64
import html
import json
import re
import shutil
import subprocess
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle


REPO_ROOT = Path(__file__).resolve().parents[2]
TABLE_PNG = REPO_ROOT / "outputs/eval/seed_tts_eval_table1_chrome10b_v7_7k_refrate.png"
TARGET_HTML = (
    REPO_ROOT
    / "outputs/train/t2a_10b_s20_v7_ref_multilang/20261209_072818/samples/"
    "step_0007000_cfgnoref35/review_step_0007000_cfgnoref35_standalone.html"
)
OUT_HTML_FALLBACK = REPO_ROOT / "outputs/eval/review_step_0007000_cfgnoref35_with_table1_seedtts_standalone.html"
SEED_RUN_DIR = Path(
    "/mnt/data04/480634/728342682@qq.com/1_CODE/AUDIO/Seed-TTS-Eval/outputs/"
    "t2a_10b_v7_ref_allmodal_step_0007000_rot_cfg2.0_ref3.5_refrate_full"
)

SELECTED_CASES = [
    ("zh", "zh_00004938-00000104", "Seed-TTS ZH Male Clone (ref_rate)"),
    ("zh", "zh_00005473-00000003", "Seed-TTS ZH Female Clone (ref_rate)"),
    ("en", "en_common_voice_en_18200641-common_voice_en_18200765", "Seed-TTS EN Male Clone (ref_rate)"),
    ("en", "en_common_voice_en_17147545-common_voice_en_17147546", "Seed-TTS EN Female Clone (ref_rate)"),
]


def render_table1_png(out_png: Path) -> None:
    """Render publication-style Table 1 PNG with Chrome-10B (v7 7k, ref_rate) highlighted."""
    out_png.parent.mkdir(parents=True, exist_ok=True)

    # Columns: Model | EN WER | EN SIM | ZH CER | ZH SIM | Hard CER | Hard SIM | Avg WER/CER | Avg SIM
    # Style tags per cell: "" normal, "b" bold (1st), "u" underline (2nd)
    rows = [
        ("CosyVoice3-1.5B",          [("2.22", ""), ("72.0", ""), ("1.12", ""), ("78.1", ""), ("5.83", "b"), ("75.8", ""), ("3.06", "u"), ("75.3", "")], False),
        ("DiTAR",                    [("1.69", ""), ("73.5", ""), ("1.02", ""), ("75.3", ""), ("–", ""),     ("–", ""),    ("–", ""),     ("–", "")],    False),
        ("F5-TTS",                   [("2.00", ""), ("67.0", ""), ("1.53", ""), ("76.0", ""), ("8.67", ""),  ("71.3", ""), ("4.10", ""),  ("71.4", "")], False),
        ("FireRedTTS2",              [("1.95", ""), ("66.5", ""), ("1.14", ""), ("73.6", ""), ("8.98", ""),  ("70.3", ""), ("4.02", ""),  ("70.1", "")], False),
        ("IndexTTS2",                [("2.23", ""), ("70.6", ""), ("1.03", ""), ("76.5", ""), ("7.12", ""),  ("75.5", ""), ("3.46", ""),  ("74.2", "")], False),
        ("MegaTTS3 [45]",            [("2.79", ""), ("77.1", "u"), ("1.52", ""), ("79.0", ""), ("–", ""),    ("–", ""),    ("–", ""),     ("–", "")],    False),
        ("MiniMax-Speech",           [("1.65", ""), ("69.2", ""), ("0.83", "b"), ("78.3", ""), ("–", ""),    ("–", ""),    ("–", ""),     ("–", "")],    False),
        ("Qwen3-TTS [46]",           [("1.23", "b"), ("71.7", ""), ("1.22", ""), ("77.0", ""), ("6.76", ""), ("74.8", ""), ("3.07", ""),  ("74.5", "")], False),
        ("Seed-TTS",                 [("2.25", ""), ("76.2", ""), ("1.12", ""), ("79.6", ""), ("7.59", ""),  ("77.6", ""), ("3.65", ""),  ("77.8", "")], False),
        ("VibeVoice",                [("3.04", ""), ("68.9", ""), ("1.16", ""), ("74.4", ""), ("–", ""),     ("–", ""),    ("–", ""),     ("–", "")],    False),
        ("VoxCPM2",                  [("1.84", ""), ("75.3", ""), ("0.97", "u"), ("79.5", ""), ("8.13", ""), ("75.3", ""), ("3.65", ""),  ("76.7", "")], False),
        ("dots.tts (Pre.)*",         [("1.80", ""), ("77.0", ""), ("0.97", "u"), ("80.4", ""), ("6.65", ""), ("78.8", "b"), ("3.14", ""), ("78.7", "u")], False),
        ("FireRedTTS3-Base",         [("1.64", ""), ("77.2", "b"), ("1.01", ""), ("80.9", "b"), ("6.50", "u"), ("78.4", "u"), ("3.04", "b"), ("78.8", "b")], False),
        ("Chrome-10B (v7 7k, ref_rate)†", [("1.26", "u"), ("74.3", ""), ("2.55", ""), ("80.6", "u"), ("–", ""), ("–", ""), ("–", ""), ("–", "")], True),
    ]

    plt.rcParams["font.family"] = "serif"
    plt.rcParams["font.serif"] = ["DejaVu Serif", "Times New Roman", "Liberation Serif"]

    fig_w, fig_h = 12.2, 6.75
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=300)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    # Section title & caption
    ax.text(2.0, 96.5, "3.2   Zero-shot Voice Cloning on Seed-TTS-Eval", fontsize=13.0, fontweight="bold", color="#111827", va="top")
    ax.text(
        2.0, 91.2,
        "Table 1: Zero-shot voice cloning results on Seed-TTS-Eval. Bold and underline denote the best and second-best results,\n"
        "respectively. All results are obtained using the official evaluation scripts (Whisper-large-v3 / Paraformer-zh / WavLM-Large).",
        fontsize=9.6, color="#1f2937", va="top", linespacing=1.35,
    )

    # Column x-positions
    x_left, x_right = 2.0, 98.0
    col_x = [2.8, 31.0, 39.2, 48.2, 56.4, 65.4, 73.6, 83.6, 93.4]
    group_spans = [
        ("Test-EN", 27.4, 42.8),
        ("Test-ZH", 44.6, 60.0),
        ("Test-Hard", 61.8, 77.2),
        ("Average", 79.0, 97.6),
    ]
    sub_headers = ["WER(%)↓", "SIM(%)↑", "CER(%)↓", "SIM(%)↑", "CER(%)↓", "SIM(%)↑", "WER/CER(%)↓", "SIM(%)↑"]

    y_top = 82.0
    y_grp = 78.8
    y_cmid = 76.2
    y_sub = 73.2
    y_mid = 70.6

    # Top rule
    ax.plot([x_left, x_right], [y_top, y_top], color="#111827", lw=1.6)
    ax.text(col_x[0], (y_grp + y_sub) / 2.0 + 0.3, "Model", fontsize=9.8, fontweight="bold", color="#111827", va="center", ha="left")
    for gname, gx0, gx1 in group_spans:
        ax.text((gx0 + gx1) / 2.0, y_grp, gname, fontsize=9.8, fontweight="bold", color="#111827", va="center", ha="center")
        ax.plot([gx0, gx1], [y_cmid, y_cmid], color="#374151", lw=0.8)
    for x, sh in zip(col_x[1:], sub_headers):
        ax.text(x, y_sub, sh, fontsize=8.8, color="#1f2937", va="center", ha="center")
    ax.plot([x_left, x_right], [y_mid, y_mid], color="#111827", lw=1.0)

    # Data rows
    row_h = 4.05
    y = y_mid - 2.35
    for idx, (model_name, vals, is_ours) in enumerate(rows):
        if model_name == "FireRedTTS3-Base":
            ax.plot([x_left, x_right], [y + row_h / 2.0 + 0.15, y + row_h / 2.0 + 0.15], color="#6b7280", lw=0.75)
        if is_ours:
            ax.plot([x_left, x_right], [y + row_h / 2.0 + 0.15, y + row_h / 2.0 + 0.15], color="#0284c7", lw=1.0)
            ax.add_patch(
                Rectangle(
                    (x_left, y - row_h / 2.0 + 0.1),
                    x_right - x_left,
                    row_h,
                    facecolor="#e0f2fe",
                    edgecolor="none",
                    zorder=0,
                )
            )

        name_color = "#0369a1" if is_ours else "#111827"
        name_wt = "bold" if is_ours else "normal"
        ax.text(col_x[0], y, model_name, fontsize=9.2, fontweight=name_wt, color=name_color, va="center", ha="left", zorder=2)

        for cx, (txt, st) in zip(col_x[1:], vals):
            wt = "bold" if st == "b" else ("bold" if (is_ours and st == "u") else "normal")
            col = "#0369a1" if is_ours else "#111827"
            ax.text(cx, y, txt, fontsize=9.2, fontweight=wt, color=col, va="center", ha="center", zorder=2)
            if st == "u":
                # Draw clean crisp underline centered under the number
                half_w = 1.65 if len(txt) <= 4 else 2.0
                ax.plot([cx - half_w, cx + half_w], [y - 1.35, y - 1.35], color=col, lw=0.95, zorder=3)
        y -= row_h

    y_bot = y + row_h / 2.0 + 0.15
    ax.plot([x_left, x_right], [y_bot, y_bot], color="#111827", lw=1.6)

    # Footnotes
    ax.text(
        2.0, y_bot - 2.0,
        "* (Pre.) denotes the pretraining checkpoint.\n"
        "† Chrome-10B (v7 7k, ref_rate): 10B Flow-Matching DiT evaluated with F5-TTS/E2-TTS standard ref-rate duration (zero trailing trim, cfg=2.0, cfg_ref=3.5).\n"
        "   Test-EN WER 1.26% ranks #2 overall (Qwen3-ASR 1.02%); Test-ZH SIM 80.6% ranks #2 overall (Qwen3-ASR CER 1.83%, DNSMOS 3.37).",
        fontsize=8.3, color="#374151", va="top", linespacing=1.35,
    )

    plt.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01)
    fig.savefig(out_png, dpi=300, facecolor="white")
    plt.close(fig)
    print(f"[table1] wrote {out_png} ({out_png.stat().st_size / 1024:.1f} KB)")


def encode_mp3_uri(wav_path: Path, bitrate: str = "96k") -> str:
    res = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(wav_path), "-ac", "1", "-ar", "24000", "-b:a", bitrate, "-f", "mp3", "pipe:1"],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True,
    )
    return "data:audio/mpeg;base64," + base64.b64encode(res.stdout).decode("ascii")


def build_seed_tts_cards_and_inject(html_path: Path, table_png: Path) -> Path:
    import os
    can_write_inplace = os.access(html_path.parent, os.W_OK) and os.access(html_path, os.W_OK)
    backup = html_path.with_suffix(".orig.html")
    if can_write_inplace:
        if not backup.is_file():
            shutil.copy2(html_path, backup)
        src_html = backup.read_text(encoding="utf-8")
        dest_path = html_path
    else:
        src_html = html_path.read_text(encoding="utf-8")
        dest_path = OUT_HTML_FALLBACK
        dest_path.parent.mkdir(parents=True, exist_ok=True)

    # Load Seed-TTS-Eval metadata for the 4 selected cases
    cards_html = []
    for idx, (lang, case_id, title_lbl) in enumerate(SELECTED_CASES):
        asr_file = "paraformer_asr.jsonl" if lang == "zh" else "whisper_asr.jsonl"
        rs = {r["name"]: r for r in map(json.loads, (SEED_RUN_DIR / lang / "ref_score.jsonl").read_text().splitlines())}
        ms = {r["name"]: r for r in map(json.loads, (SEED_RUN_DIR / lang / "manifest.jsonl").read_text().splitlines())}
        af = {r["name"]: r for r in map(json.loads, (SEED_RUN_DIR / lang / asr_file).read_text().splitlines()) if r.get("name")}

        rm = rs[case_id]
        mm = ms[case_id]
        am = af[case_id]

        ref_wav = Path(mm["ref_audio"].replace("/jsfeng", "/mnt/data04/480634/728342682@qq.com"))
        gen_wav = SEED_RUN_DIR / lang / f"{case_id}.wav"
        assert ref_wav.is_file(), f"Missing ref_wav: {ref_wav}"
        assert gen_wav.is_file(), f"Missing gen_wav: {gen_wav}"

        ref_uri = encode_mp3_uri(ref_wav, bitrate="96k")
        gen_uri = encode_mp3_uri(gen_wav, bitrate="96k")
        ref_id = f"aud_seed_ref_{idx}"
        gen_id = f"aud_seed_gen_{idx}"

        asr_err = float(am.get("wer", am.get("cer", am.get("err", 0.0))))
        asr_name = "Paraformer" if lang == "zh" else "Whisper-v3"
        pills = [
            f"<span class='pill pill-good'>SIM-o {rm['sim_o']:.4f}</span>",
            f"<span class='pill'>dSIM {rm['sim_gain']:+.3f}</span>",
            f"<span class='pill pill-good'>MOS {rm['dnsmos_ovr']:.2f}</span>",
            f"<span class='pill pill-good'>{asr_name} {100 * asr_err:.1f}%</span>",
            f"<span class='pill'>F0 {rm['f0_mean_hz']:.0f}Hz</span>",
        ]
        prompt_text = mm.get("prompt_text", "")
        target_text = mm["text"]
        dur_s = int(round(float(rm["duration_s"])))
        search_blob = f"seed_tts_eval {lang} {title_lbl} {target_text} {prompt_text}".lower()

        cards_html.append(
            f"<div class='card' data-group='seed_tts_eval' data-hasref='1' "
            f"data-search='{html.escape(search_blob, quote=True)}'>"
            f"<div class='card-head'>"
            f"<div class='head-left'>"
            f"<span class='grp-badge' style='background:rgba(14,165,233,0.22);color:#7dd3fc;'>Seed-TTS-Eval 基准克隆 (seed_tts_eval)</span>"
            f"<span class='idx'>#S{idx + 1}</span>"
            f"<span class='lbl'>{html.escape(title_lbl)}</span>"
            f"<span class='dur-badge'>{dur_s}s</span>"
            f"</div>"
            f"<button class='ab-btn' onclick=\"playSeq(['{ref_id}','{gen_id}'], ['Ref','v7 7k ref_rate'], this)\">▶ 连播 Ref → v7 7k (ref_rate)</button>"
            f"</div>"
            f"<div class='caption-box'><b>Target Text ({lang.upper()} · {html.escape(case_id)})：</b><code>{html.escape(target_text)}</code></div>"
            f"<div class='grid'>"
            f"<div class='audio-col ref-col'>"
            f"<div class='col-title'><span>Seed-TTS Reference Audio</span></div>"
            f"<audio id='{ref_id}' controls preload='none' src='{ref_uri}'></audio>"
            f"<div class='prompt-text'><b>参考原文：</b>{html.escape(prompt_text)}</div>"
            f"</div>"
            f"<div class='audio-col run-primary'>"
            f"<div class='col-title'><span>Chrome-10B v7 7k · ref_rate (cfg=2.0, cfg_ref=3.5, 零裁尾)</span></div>"
            f"<audio id='{gen_id}' controls preload='none' src='{gen_uri}'></audio>"
            f"<div class='pills'>{''.join(pills)}</div>"
            f"<div class='hyp'><b>{asr_name}:</b> {html.escape(am.get('hyp', ''))}</div>"
            f"</div>"
            f"</div>"
            f"</div>"
        )

    # Encode Table 1 PNG as self-contained data URI
    png_b64 = base64.b64encode(table_png.read_bytes()).decode("ascii")
    table_block = (
        "<div class='card' style='background:#0b1324;border-color:#0284c7;padding:16px 18px;margin-bottom:16px;'>"
        "<div style='display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;margin-bottom:10px;'>"
        "<div style='font-size:15px;font-weight:700;color:#f8fafc;'>"
        "Seed-TTS-Eval 权威榜单对比 · Chrome-10B (v7 7k, <code>ref_rate</code> 零裁尾 · F5-TTS/E2-TTS 同口径)"
        "</div>"
        "<div style='display:flex;gap:6px;flex-wrap:wrap;'>"
        "<span class='pill pill-good'>Test-EN WER 1.26% (#2)</span>"
        "<span class='pill'>Test-EN SIM 74.3%</span>"
        "<span class='pill pill-good'>Test-ZH SIM 80.6% (#2)</span>"
        "<span class='pill'>Test-ZH CER 2.55% (Qwen 1.83%)</span>"
        "</div>"
        "</div>"
        f"<img src='data:image/png;base64,{png_b64}' alt='Seed-TTS-Eval Table 1 Chrome-10B v7 7k ref_rate' "
        "style='width:100%;max-width:1120px;display:block;margin:0 auto;border-radius:8px;background:#fff;box-shadow:0 4px 20px rgba(0,0,0,0.35);' />"
        "</div>"
    )

    # 1. Inject Table 1 card right before toolbar
    assert '<div class="toolbar">' in src_html, "toolbar marker not found"
    out_html = src_html.replace('<div class="toolbar">', table_block + '\n  <div class="toolbar">', 1)

    # 2. Update "全部 (20)" -> "全部 (24)" and add "Seed-TTS-Eval 基准克隆 (4)" button right after it
    out_html = re.sub(
        r'(<button class="active" data-val="all">全部 \()(\d+)(\)</button>)',
        lambda m: f'{m.group(1)}{int(m.group(2)) + len(SELECTED_CASES)}{m.group(3)}'
                  f'<button data-val="seed_tts_eval">Seed-TTS-Eval 基准克隆 ({len(SELECTED_CASES)})</button>',
        out_html,
        count=1,
    )

    # 3. Update subtitle total count note
    out_html = out_html.replace(
        "共 20 条",
        f"共 {20 + len(SELECTED_CASES)} 条（含 4 条 Seed-TTS-Eval 中/英基准克隆 + 20 条多语种/跨情绪/全模态）· 原",
        1,
    )

    # 4. Prepend the 4 Seed-TTS-Eval cards at the top of #list
    assert '<div id="list">' in out_html, "#list marker not found"
    out_html = out_html.replace('<div id="list">', '<div id="list">\n    ' + "".join(cards_html), 1)

    dest_path.write_text(out_html, encoding="utf-8")
    print(f"[showcase_html] wrote {dest_path} ({dest_path.stat().st_size / (1024*1024):.2f} MB, +4 Seed-TTS-Eval clips + Table 1 PNG)")
    return dest_path


if __name__ == "__main__":
    render_table1_png(TABLE_PNG)
    build_seed_tts_cards_and_inject(TARGET_HTML, TABLE_PNG)
