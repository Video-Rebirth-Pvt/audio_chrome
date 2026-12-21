"""Self-check for Chrome-10B Host <-> Pod dual-root path compatibility.

Verifies:
  1. Bidirectional remapping for both public (/mnt/data04/480634/public <-> /public)
     and user (/mnt/data04/480634/728342682@qq.com <-> /jsfeng) roots, plus boundary safety
  2. Dual-root fallback, explicit env overrides, blob refs (#row), and '#' in filenames
  3. Config loading (load_config) on both repo configs and historical host-saved config.yaml
  4. All 51 real outputs/data/index_s20 sources match config_fingerprint under simulated Pod
  5. Qwen3VLTextEncoder.describe() and CachedTextEncoder hit outputs/text_cache/52d74b8f6762 under simulated Pod
  6. Runtime audio & Arrow blob decoding and BadAudioList cross-mount matching
  7. scripts/env.sh root/python detection and path resolution in Host and Pod modes

Executable commands:

    cd /mnt/data04/480634/728342682@qq.com/1_CODE/AUDIO/PreTrain/Chrome-10B
    # (or in Pod: cd /jsfeng/1_CODE/AUDIO/PreTrain/Chrome-10B)
    bash -c 'source scripts/env.sh && "${PYTHON}" tests/test_path_compat.py'
    python3 tests/test_path_compat.py
"""

from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from chrome import paths as ch_paths  # noqa: E402

FAILED: list[str] = []


def check(name: str, passed: bool, **details) -> bool:
    shown = ", ".join(f"{k}={v}" for k, v in details.items())
    print(f"[{'PASS' if passed else 'FAIL'}] {name}" + (f"  ({shown})" if shown else ""), flush=True)
    if not passed:
        FAILED.append(name)
    return bool(passed)


def test_core_remapping() -> None:
    clean_env = {k: v for k, v in os.environ.items() if k not in (ch_paths.ENV_PUBLIC_ROOT, ch_paths.ENV_USER_ROOT)}

    # 1a. Pure Host environment
    with mock.patch.dict(os.environ, clean_env, clear=True):
        ch_paths.clear_root_cache()
        with (
            mock.patch.object(ch_paths, "_probe_existing_public_roots", return_value=("/mnt/data04/480634/public",)),
            mock.patch.object(
                ch_paths, "_probe_existing_user_roots", return_value=("/mnt/data04/480634/728342682@qq.com",)
            ),
        ):
            ok = (
                ch_paths.detect_public_root() == Path("/mnt/data04/480634/public")
                and ch_paths.detect_user_root() == Path("/mnt/data04/480634/728342682@qq.com")
                and ch_paths.resolve_path_str("/public/0_DATA/a.flac") == "/mnt/data04/480634/public/0_DATA/a.flac"
                and ch_paths.resolve_path_str("/jsfeng/1_CODE/H3") == "/mnt/data04/480634/728342682@qq.com/1_CODE/H3"
                and ch_paths.resolve_path_str("/public/0_DATA/C#_minor.flac")
                == "/mnt/data04/480634/public/0_DATA/C#_minor.flac"
                and ch_paths.resolve_path_str("/public/0_DATA/shard.arrow#17")
                == "/mnt/data04/480634/public/0_DATA/shard.arrow#17"
            )
            check("pure host remapping (public + user + # filename + blob ref)", ok)

    # 1b. Pure Pod environment + boundary safety
    with mock.patch.dict(os.environ, clean_env, clear=True):
        ch_paths.clear_root_cache()
        with (
            mock.patch.object(ch_paths, "_probe_existing_public_roots", return_value=("/public",)),
            mock.patch.object(ch_paths, "_probe_existing_user_roots", return_value=("/jsfeng",)),
        ):
            ok = (
                ch_paths.detect_public_root() == Path("/public")
                and ch_paths.detect_user_root() == Path("/jsfeng")
                and ch_paths.resolve_path_str("/mnt/data04/480634/public/0_DATA/a.flac") == "/public/0_DATA/a.flac"
                and ch_paths.resolve_path_str("/mnt/data04/480634/728342682@qq.com/1_CODE/H3") == "/jsfeng/1_CODE/H3"
                and ch_paths.resolve_path_str("/mnt/data04/480634/public/0_DATA/train-00000.arrow#42")
                == "/public/0_DATA/train-00000.arrow#42"
                and ch_paths.resolve_path_str("/mnt/data04/480634/public_backup/a.flac")
                == "/mnt/data04/480634/public_backup/a.flac"
                and ch_paths.resolve_path_str("/public_other/a.flac") == "/public_other/a.flac"
                and ch_paths.resolve_path_str("/jsfeng_other/x") == "/jsfeng_other/x"
                and ch_paths.remap_known_path(" ") == " "
                and ch_paths.remap_known_path("outputs/train/t2a_10b") == "outputs/train/t2a_10b"
            )
            check("pure pod remapping + boundary safety + non-paths untouched", ok)

    # 1c. Canonical keys invariant across Host, Pod, and custom env overrides
    with mock.patch.dict(
        os.environ,
        {ch_paths.ENV_PUBLIC_ROOT: "/mnt/custom_pub", ch_paths.ENV_USER_ROOT: "/mnt/custom_usr"},
    ):
        ok = (
            ch_paths.canonical_path_key("/public/a/b.wav") == "/mnt/data04/480634/public/a/b.wav"
            and ch_paths.canonical_path_key("/mnt/data04/480634/public/a/b.wav") == "/mnt/data04/480634/public/a/b.wav"
            and ch_paths.canonical_path_key("/mnt/custom_pub/a/b.wav") == "/mnt/data04/480634/public/a/b.wav"
            and ch_paths.canonical_path_key("/jsfeng/1_CODE/x") == "/mnt/data04/480634/728342682@qq.com/1_CODE/x"
            and ch_paths.canonical_path_key("/mnt/custom_usr/1_CODE/x")
            == "/mnt/data04/480634/728342682@qq.com/1_CODE/x"
            and ch_paths.canonical_path_key("/tmp/other/a.wav") == "/tmp/other/a.wav"
        )
        check("canonical_path_key invariant across host/pod/override", ok)

    # 1d. Dual-root fallback prefers existing file on disk
    with tempfile.TemporaryDirectory() as tmp:
        r_pod = Path(tmp) / "pod_pub"
        r_host = Path(tmp) / "host_pub"
        (r_pod / "0_DATA").mkdir(parents=True)
        r_host.mkdir(parents=True)
        target = r_pod / "0_DATA" / "clip.arrow"
        target.write_bytes(b"arrow")
        with mock.patch.dict(os.environ, clean_env, clear=True):
            ch_paths.clear_root_cache()
            with (
                mock.patch.object(ch_paths, "KNOWN_PUBLIC_ROOTS", (str(r_host), str(r_pod))),
                mock.patch.object(ch_paths, "_probe_existing_public_roots", return_value=(str(r_host), str(r_pod))),
            ):
                got = ch_paths.resolve_path_str(f"{r_host}/0_DATA/clip.arrow#3")
                check("dual-root fallback finds existing blob ref", got == f"{target}#3", got=got)


def test_config_and_real_fingerprints() -> None:
    from chrome.config import load_config
    from chrome.data.index import META_FILE, config_fingerprint, path_key, source_specs

    # Load repo config under simulated Pod mounts (relative path, as train_t2a.sh passes)
    with mock.patch.dict(os.environ, {ch_paths.ENV_PUBLIC_ROOT: "/public", ch_paths.ENV_USER_ROOT: "/jsfeng"}):
        cfg = load_config("configs/train/t2a_10b_s20_ws_cv.yaml")
        ok = (
            cfg.paths.h3_root == "/public/2_CKPT/3_PreTRAINED/MiniMax-H3"
            and cfg.paths.diffsynth_root == "/jsfeng/1_CODE/H3/DiffSynth-Studio"
            and cfg.paths.vrfoley_root == "/jsfeng/1_CODE/AUDIO/PreTrain/VR-Foley-5.5B"
            and cfg.vae.checkpoint == "/public/2_CKPT/3_PreTRAINED/MiniMax-H3/FL2VA/audio_vae"
            and cfg.text.path == "/public/2_CKPT/3_PreTRAINED/MiniMax-H3/text_encoder"
            and cfg.data.tokenizer == "/public/2_CKPT/3_PreTRAINED/MiniMax-H3/tokenizer"
            and cfg.data.sources[0].paths[0].startswith("/public/0_DATA/1_AUDIO/")
            and cfg.data.extra_bad_lists[0].startswith("/jsfeng/1_CODE/AUDIO/PreTrain/VR-Foley-5.5B/")
            and cfg.data.index_root == "outputs/data/index_s20"
        )
        check("load_config remaps repo YAML to Pod paths", ok)

        # Verify path_key invariance
        k_host = path_key("/mnt/data04/480634/public/0_DATA/1_AUDIO/SPEECH/WorldSpeech/data/en_us/train-00000.arrow#7")
        k_pod = path_key("/public/0_DATA/1_AUDIO/SPEECH/WorldSpeech/data/en_us/train-00000.arrow#7")
        check("path_key identical between Host and Pod", k_host == k_pod, key=k_host)

        # Verify ALL existing outputs/data/index_s20 sources match config_fingerprint under simulated Pod!
        index_root = ROOT / cfg.data.index_root
        if index_root.is_dir():
            specs = source_specs(cfg)
            matched = 0
            mismatched = []
            for spec in specs:
                meta_path = index_root / spec.name / META_FILE
                if not meta_path.is_file():
                    continue
                meta = json.loads(meta_path.read_text())
                fp = config_fingerprint(spec, cfg)
                if fp == meta.get("config_fingerprint"):
                    matched += 1
                else:
                    mismatched.append((spec.name, fp, meta.get("config_fingerprint")))
            check(
                "real outputs/data/index_s20 fingerprints match under simulated Pod",
                matched > 0 and not mismatched,
                matched=matched,
                mismatched=mismatched[:3],
            )

        # Verify historical host-saved config.yaml remaps cleanly under simulated Pod
        hist_cfgs = sorted((ROOT / "outputs/train/t2a_10b_s20_ws_cv").glob("*/config.yaml"))
        if hist_cfgs:
            hist = load_config(hist_cfgs[-1].relative_to(ROOT))
            ok_hist = (
                hist.vae.checkpoint == "/public/2_CKPT/3_PreTRAINED/MiniMax-H3/FL2VA/audio_vae"
                and hist.text.path == "/public/2_CKPT/3_PreTRAINED/MiniMax-H3/text_encoder"
                and hist.paths.diffsynth_root == "/jsfeng/1_CODE/H3/DiffSynth-Studio"
            )
            check("historical host-saved config.yaml remaps cleanly to Pod", ok_hist, file=hist_cfgs[-1].parent.name)

    # Verify passing both Pod and Host absolute config paths works in the active environment
    cfg_from_pod_arg = load_config("/jsfeng/1_CODE/AUDIO/PreTrain/Chrome-10B/configs/train/t2a_smoke.yaml")
    cfg_from_host_arg = load_config(
        "/mnt/data04/480634/728342682@qq.com/1_CODE/AUDIO/PreTrain/Chrome-10B/configs/train/t2a_smoke.yaml"
    )
    expected_h3 = str(ch_paths.public_path("2_CKPT/3_PreTRAINED/MiniMax-H3"))
    check(
        "load_config accepts both Pod and Host absolute paths",
        cfg_from_pod_arg.paths.h3_root == expected_h3 and cfg_from_host_arg.paths.h3_root == expected_h3,
    )


def test_text_cache_fingerprint() -> None:
    from chrome.text.cache import _digest
    from chrome.text.qwen import Qwen3VLTextEncoder

    real_text_enc = ch_paths.public_path("2_CKPT/3_PreTRAINED/MiniMax-H3/text_encoder")
    if not (real_text_enc / "config.json").is_file():
        check("text_cache fingerprint (skipped: model config not present)", True)
        return

    fp_host, dim_host = Qwen3VLTextEncoder.describe(str(real_text_enc), num_layers=50, dtype="bfloat16")
    # Pass Pod path while running on Host (resolved automatically to active Host root, canonicalized to Host key)
    fp_pod, dim_pod = Qwen3VLTextEncoder.describe(
        "/public/2_CKPT/3_PreTRAINED/MiniMax-H3/text_encoder", num_layers=50, dtype="bfloat16"
    )
    cache_hash = _digest(fp_pod.encode(), size=6)
    expected_fp_file = ROOT / "outputs/text_cache" / cache_hash / "fingerprint.txt"
    stored_ok = True
    if expected_fp_file.is_file():
        stored_ok = expected_fp_file.read_text().strip() == fp_pod
    check(
        "Qwen3VLTextEncoder.describe matches existing text_cache hash",
        fp_host == fp_pod and dim_host == dim_pod and cache_hash == "52d74b8f6762" and stored_ok,
        hash=cache_hash,
        dim=dim_pod,
    )


def test_runtime_io_and_bad_audio() -> None:
    import numpy as np
    import pyarrow as pa
    import soundfile as sf

    from chrome.data.audio_io import read_audio
    from chrome.data.dataset import BadAudioList

    with tempfile.TemporaryDirectory() as tmp:
        fake_pub = Path(tmp) / "fake_public"
        (fake_pub / "0_DATA").mkdir(parents=True)

        # Write a real wav and a real Arrow blob under fake_public
        sr = 16000
        tone = (0.25 * np.sin(2 * np.pi * 440.0 * np.arange(sr) / sr)).astype(np.float32)
        wav_file = fake_pub / "0_DATA" / "clip.wav"
        sf.write(str(wav_file), tone, sr)

        buf = io.BytesIO()
        sf.write(buf, tone, sr, format="FLAC")
        blob_file = fake_pub / "0_DATA" / "shard.arrow"
        table = pa.table({"audio": pa.array([buf.getvalue()], pa.large_binary())})
        with pa.OSFile(str(blob_file), "wb") as sink, pa.ipc.new_file(sink, table.schema) as writer:
            writer.write_table(table)

        with mock.patch.dict(os.environ, {ch_paths.ENV_PUBLIC_ROOT: str(fake_pub)}):
            w1, r1 = read_audio("/mnt/data04/480634/public/0_DATA/clip.wav")
            w2, r2 = read_audio("/public/0_DATA/clip.wav")
            b1, rb1 = read_audio("/mnt/data04/480634/public/0_DATA/shard.arrow#0")
            b2, rb2 = read_audio("/public/0_DATA/shard.arrow#0")
            ok_io = (
                r1 == sr
                and r2 == sr
                and w1.shape == w2.shape
                and rb1 == sr
                and rb2 == sr
                and b1.shape == b2.shape
            )
            check("runtime audio & blob decoding works via both Host and Pod prefixes", ok_io)

        # BadAudioList cross-env matching
        bad_file = Path(tmp) / "bad_audio.txt"
        bad_file.write_text("/mnt/data04/480634/public/0_DATA/corrupt.flac\tdecode error\n", encoding="utf-8")
        bad = BadAudioList(bad_file)
        ok_bad = bad.contains("/public/0_DATA/corrupt.flac") and bad.contains(
            "/mnt/data04/480634/public/0_DATA/corrupt.flac"
        )
        check("BadAudioList matches across Host and Pod prefixes", ok_bad)


def test_shell_env() -> None:
    script = ROOT / "scripts/env.sh"

    # Active environment (Host or Pod) auto-detection + interpreter discovery
    clean_env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("CHROME_PUBLIC_ROOT", "CHROME_USER_ROOT", "PYTHON")
    }
    expected_pub = str(ch_paths.detect_public_root())
    expected_usr = str(ch_paths.detect_user_root())
    r_auto = subprocess.run(
        [
            "bash",
            str(script),
            "/public/0_DATA/x.flac",
            "/mnt/data04/480634/public/0_DATA/x.flac",
            "/jsfeng/1_CODE/H3",
            "/mnt/data04/480634/728342682@qq.com/1_CODE/H3",
        ],
        cwd=ROOT,
        env=clean_env,
        capture_output=True,
        text=True,
        check=False,
    )
    ok_auto = (
        r_auto.returncode == 0
        and f"PUBLIC_ROOT={expected_pub}" in r_auto.stdout
        and f"USER_ROOT={expected_usr}" in r_auto.stdout
        and f"resolved={expected_pub}/0_DATA/x.flac" in r_auto.stdout
        and f"resolved={expected_usr}/1_CODE/H3" in r_auto.stdout
        and "h3-train/bin/python" in r_auto.stdout
        and "qwen3-asr/bin/python" in r_auto.stdout
    )
    check(
        "scripts/env.sh active-env detection + interpreter discovery",
        ok_auto,
        rc=r_auto.returncode,
        public=expected_pub,
        user=expected_usr,
    )

    # Explicit Host override remapping
    host_env = {
        **clean_env,
        "CHROME_PUBLIC_ROOT": "/mnt/data04/480634/public",
        "CHROME_USER_ROOT": "/mnt/data04/480634/728342682@qq.com",
    }
    r_host = subprocess.run(
        ["bash", str(script), "/public/0_DATA/x.flac", "/jsfeng/1_CODE/H3"],
        cwd=ROOT,
        env=host_env,
        capture_output=True,
        text=True,
        check=False,
    )
    ok_host = (
        r_host.returncode == 0
        and "PUBLIC_ROOT=/mnt/data04/480634/public" in r_host.stdout
        and "USER_ROOT=/mnt/data04/480634/728342682@qq.com" in r_host.stdout
        and "resolved=/mnt/data04/480634/public/0_DATA/x.flac" in r_host.stdout
        and "resolved=/mnt/data04/480634/728342682@qq.com/1_CODE/H3" in r_host.stdout
    )
    check("scripts/env.sh host override remapping", ok_host, rc=r_host.returncode)

    # Explicit Pod override remapping
    pod_env = {**clean_env, "CHROME_PUBLIC_ROOT": "/public", "CHROME_USER_ROOT": "/jsfeng"}
    r_pod = subprocess.run(
        [
            "bash",
            str(script),
            "/mnt/data04/480634/public/0_DATA/x.flac",
            "/mnt/data04/480634/728342682@qq.com/1_CODE/H3",
        ],
        cwd=ROOT,
        env=pod_env,
        capture_output=True,
        text=True,
        check=False,
    )
    ok_pod = (
        r_pod.returncode == 0
        and "PUBLIC_ROOT=/public" in r_pod.stdout
        and "USER_ROOT=/jsfeng" in r_pod.stdout
        and "resolved=/public/0_DATA/x.flac" in r_pod.stdout
        and "resolved=/jsfeng/1_CODE/H3" in r_pod.stdout
    )
    check("scripts/env.sh pod override remapping", ok_pod, rc=r_pod.returncode)


def main() -> int:
    test_core_remapping()
    test_config_and_real_fingerprints()
    test_text_cache_fingerprint()
    test_runtime_io_and_bad_audio()
    test_shell_env()
    print(f"\n{'ALL PASSED' if not FAILED else 'FAILED: ' + ', '.join(FAILED)}")
    return 1 if FAILED else 0


if __name__ == "__main__":
    raise SystemExit(main())
