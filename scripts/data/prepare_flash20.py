"""Prepare AudioFilter merged_flash20_clean HQ manifests for Chrome-10B training.

Raw ``merged_flash20_clean/hq/<Language>.jsonl`` files contain an English LAION audio description in
``caption`` and the verified transcript in ``text``, with no Chrome-10B ``resp`` field. This script:
  1. Wraps ``text`` into Chrome-10B's standard speech prompt format:
       ``[SPEECH]: <d>[Language][Dialect] {text}</d>``
  2. Computes a unified ``asr_dist`` field (``qw_dist`` for Qwen+Whisper ``tier1_agree`` rows, otherwise
     ``qt_dist`` for ``dual_qwen_orig`` rows) so YAML ``keep:`` rules can tune ASR agreement uniformly.
  3. Drops rows whose ``caption`` positively describes acoustic background music / singing / crowd noise /
     severe audio distortion (while ignoring negated descriptions such as "no background noise" or
     "devoid of significant background noise").

Executable commands:
    bash scripts/data/prepare_flash20.sh
    bash scripts/data/prepare_flash20.sh --languages Korean Japanese Arabic Cantonese
    bash scripts/data/prepare_flash20.sh --max-dist 0.05
    python scripts/data/prepare_flash20.py --src /path/to/merged_flash20_clean/hq --out outputs/data/flash20_chrome

Output: <out>/flash20_<locale>.resp.jsonl and <out>/report.json.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import Counter
from pathlib import Path

import orjson

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from chrome.paths import resolve_path, user_path  # noqa: E402

DEFAULT_SRC = user_path("1_CODE/FILTER/AudioFilter/outputs/merged_flash20_clean/hq")
DEFAULT_OUT = ROOT / "outputs/data/flash20_chrome"

# Language filename stem -> (output locale tag, [Language][Dialect] prefix)
LANGUAGE_SPECS: dict[str, tuple[str, str]] = {
    "Arabic": ("ar", "[Arabic][Arabic]"),
    "Korean": ("ko", "[Korean][Korean]"),
    "Japanese": ("ja", "[Japanese][Japanese]"),
    "Cantonese": ("yue", "[Cantonese][Cantonese]"),
    "Chinese": ("zh", "[Chinese][Mandarin]"),
}
DEFAULT_LANGUAGES = ("Korean", "Japanese", "Arabic", "Cantonese")

# Strip negated clauses before testing positive acoustic music/noise indicators.
NEG_CLAUSE_RE = re.compile(
    r"\b(?:no|not|without|free\s+(?:of|from)|devoid\s+of|minimal|little|absence\s+of|neither|lacks?)\b[^.!?;]*",
    re.I,
)
ACOUSTIC_BAD_RE = re.compile(
    r"\b(?:"
    r"background\s+music|music\s+playing|music\s+in\s+the\s+background|musical\s+accompaniment|"
    r"is\s+singing|are\s+singing|singing\s+in\s+the\s+background|sings\s+a\s+song|choir\s+singing|"
    r"heavy\s+background\s+noise|loud\s+background\s+noise|significant\s+background\s+noise|"
    r"crowd\s+noise|cheering|applause|static\s+noise|"
    r"heavily\s+muffled|very\s+muffled|poor\s+audio\s+quality|low\s+audio\s+quality|"
    r"voice\s+is\s+(?:slightly\s+|heavily\s+)?(?:muffled\s+and\s+)?distorted"
    r")\b",
    re.I,
)


def caption_acoustic_flag(caption: str) -> str | None:
    if not caption:
        return None
    cleaned = NEG_CLAUSE_RE.sub("", caption)
    match = ACOUSTIC_BAD_RE.search(cleaned)
    return match.group(0).lower() if match else None


def resolve_asr_dist(row: dict) -> float | None:
    for key in ("qw_dist", "qt_dist"):
        val = row.get(key)
        if val not in (None, ""):
            return float(val)
    return None


def convert_language(
    src: Path,
    dest: Path,
    tag: str,
    max_dist: float | None,
    filter_acoustic: bool,
) -> dict:
    counts: Counter = Counter()
    acoustic_hits: Counter = Counter()
    kept_hours = 0.0
    partial = dest.with_suffix(dest.suffix + ".partial")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with src.open("rb") as reader, partial.open("wb") as writer:
        for line in reader:
            if not line.strip():
                continue
            counts["input"] += 1
            row = orjson.loads(line)
            text = str(row.get("text") or "").strip()
            if not text:
                counts["drop_empty_text"] += 1
                continue
            dist = resolve_asr_dist(row)
            if max_dist is not None and (dist is None or dist > max_dist):
                counts["drop_asr_dist"] += 1
                continue
            if filter_acoustic:
                bad = caption_acoustic_flag(str(row.get("caption") or ""))
                if bad is not None:
                    counts["drop_acoustic_caption"] += 1
                    acoustic_hits[bad] += 1
                    continue
            row["resp"] = f"[SPEECH]: <d>{tag} {text}</d>"
            row["asr_dist"] = dist
            writer.write(orjson.dumps(row) + b"\n")
            counts["kept"] += 1
            kept_hours += float(row.get("duration") or row.get("duration_sec") or 0.0) / 3600.0
    os.replace(partial, dest)
    return {
        "src": str(src),
        "dest": str(dest),
        "tag": tag,
        "counts": dict(counts),
        "kept_hours": round(kept_hours, 2),
        "acoustic_hits_top10": dict(acoustic_hits.most_common(10)),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--src", type=Path, default=DEFAULT_SRC)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--languages", nargs="+", default=list(DEFAULT_LANGUAGES), choices=sorted(LANGUAGE_SPECS))
    parser.add_argument("--max-dist", type=float, default=None, help="optional max asr_dist filter (default: keep all HQ)")
    parser.add_argument("--no-acoustic-filter", action="store_true", help="disable caption acoustic music/noise filter")
    args = parser.parse_args()

    src_dir = resolve_path(args.src)
    out_dir = resolve_path(args.out)
    if src_dir.resolve() == out_dir.resolve():
        raise SystemExit("--out must differ from --src")
    out_dir.mkdir(parents=True, exist_ok=True)

    report = {"src": str(src_dir), "out": str(out_dir), "max_dist": args.max_dist, "languages": {}}
    total_in = total_kept = 0
    total_hrs = 0.0
    for lang in args.languages:
        locale, tag = LANGUAGE_SPECS[lang]
        src_file = src_dir / f"{lang}.jsonl"
        if not src_file.is_file():
            raise FileNotFoundError(src_file)
        dest_file = out_dir / f"flash20_{locale}.resp.jsonl"
        info = convert_language(src_file, dest_file, tag, args.max_dist, not args.no_acoustic_filter)
        report["languages"][lang] = info
        c = info["counts"]
        total_in += c.get("input", 0)
        total_kept += c.get("kept", 0)
        total_hrs += info["kept_hours"]
        print(
            f"[prepare_flash20] {lang:10s} -> {dest_file.name}: "
            f"kept={c.get('kept', 0):6,d}/{c.get('input', 0):6,d} ({info['kept_hours']:5.1f}h), "
            f"dropped_acoustic={c.get('drop_acoustic_caption', 0)}"
        )

    report["total_input"] = total_in
    report["total_kept"] = total_kept
    report["total_hours"] = round(total_hrs, 2)
    report_path = out_dir / "report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[prepare_flash20] done: kept={total_kept:,}/{total_in:,} ({total_hrs:.1f}h) -> {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
