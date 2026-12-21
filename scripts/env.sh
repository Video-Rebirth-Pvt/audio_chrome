#!/usr/bin/env bash
# Sourced by every Chrome-10B launcher after it cds to the Chrome-10B root.
# Mirrors chrome/paths.py for Host <-> Pod storage mounts and conda env python discovery:
#   Public root: /public (Pod) <-> /mnt/data04/480634/public (Host), override via CHROME_PUBLIC_ROOT
#   User root:   /jsfeng (Pod) <-> /mnt/data04/480634/728342682@qq.com (Host), override via CHROME_USER_ROOT
#
# Executable self-check commands:
#   bash scripts/env.sh
#   bash scripts/env.sh /mnt/data04/480634/public/2_CKPT/3_PreTRAINED/MiniMax-H3 /jsfeng/1_CODE/H3/DiffSynth-Studio
#   CHROME_PUBLIC_ROOT=/public CHROME_USER_ROOT=/jsfeng bash scripts/env.sh \
#       /mnt/data04/480634/public/0_DATA/1_AUDIO/FreeSound/freesound.jsonl \
#       /mnt/data04/480634/728342682@qq.com/1_CODE/AUDIO/PreTrain/VR-Foley-5.5B
#   PYTHON=/path/to/python bash scripts/vae/check_h3_parity.sh

is_pod_env() {
  if [[ "${PWD}" == "/jsfeng" || "${PWD}" == /jsfeng/* ]]; then
    return 0
  fi
  if [[ -n "${KUBERNETES_SERVICE_HOST:-}" || -f "/.dockerenv" || -f "/run/.containerenv" ]]; then
    return 0
  fi
  return 1
}

detect_public_root() {
  if [[ -n "${CHROME_PUBLIC_ROOT:-}" ]]; then
    printf '%s\n' "${CHROME_PUBLIC_ROOT%/}"
    return 0
  fi
  if is_pod_env; then
    if [[ -d "/public" ]]; then
      printf '%s\n' "/public"
      return 0
    fi
    if [[ -d "/mnt/data04/480634/public" ]]; then
      printf '%s\n' "/mnt/data04/480634/public"
      return 0
    fi
    printf '%s\n' "/public"
    return 0
  fi
  if [[ -d "/mnt/data04/480634/public" ]]; then
    printf '%s\n' "/mnt/data04/480634/public"
    return 0
  fi
  if [[ -d "/public" ]]; then
    printf '%s\n' "/public"
    return 0
  fi
  printf '%s\n' "/mnt/data04/480634/public"
}

detect_user_root() {
  if [[ -n "${CHROME_USER_ROOT:-}" ]]; then
    printf '%s\n' "${CHROME_USER_ROOT%/}"
    return 0
  fi
  if is_pod_env; then
    if [[ -d "/jsfeng" ]]; then
      printf '%s\n' "/jsfeng"
      return 0
    fi
    if [[ -d "/mnt/data04/480634/728342682@qq.com" ]]; then
      printf '%s\n' "/mnt/data04/480634/728342682@qq.com"
      return 0
    fi
    printf '%s\n' "/jsfeng"
    return 0
  fi
  if [[ -d "/mnt/data04/480634/728342682@qq.com" ]]; then
    printf '%s\n' "/mnt/data04/480634/728342682@qq.com"
    return 0
  fi
  if [[ -d "/jsfeng" ]]; then
    printf '%s\n' "/jsfeng"
    return 0
  fi
  printf '%s\n' "/mnt/data04/480634/728342682@qq.com"
}

resolve_public_path() {
  local raw="$1"
  local active_root
  active_root="$(detect_public_root)"

  if [[ "${raw}" == "/mnt/data04/480634/public" ]]; then
    printf '%s\n' "${active_root}"
    return 0
  fi
  if [[ "${raw}" == /mnt/data04/480634/public/* ]]; then
    printf '%s/%s\n' "${active_root}" "${raw#/mnt/data04/480634/public/}"
    return 0
  fi
  if [[ "${raw}" == "/public" ]]; then
    printf '%s\n' "${active_root}"
    return 0
  fi
  if [[ "${raw}" == /public/* ]]; then
    printf '%s/%s\n' "${active_root}" "${raw#/public/}"
    return 0
  fi
  printf '%s\n' "${raw}"
}

resolve_user_path() {
  local raw="$1"
  local active_root
  active_root="$(detect_user_root)"

  if [[ "${raw}" == "/mnt/data04/480634/728342682@qq.com" ]]; then
    printf '%s\n' "${active_root}"
    return 0
  fi
  if [[ "${raw}" == /mnt/data04/480634/728342682@qq.com/* ]]; then
    printf '%s/%s\n' "${active_root}" "${raw#/mnt/data04/480634/728342682@qq.com/}"
    return 0
  fi
  if [[ "${raw}" == "/jsfeng" ]]; then
    printf '%s\n' "${active_root}"
    return 0
  fi
  if [[ "${raw}" == /jsfeng/* ]]; then
    printf '%s/%s\n' "${active_root}" "${raw#/jsfeng/}"
    return 0
  fi
  printf '%s\n' "${raw}"
}

resolve_path() {
  local raw="$1"
  local mapped
  mapped="$(resolve_public_path "${raw}")"
  if [[ "${mapped}" != "${raw}" ]]; then
    printf '%s\n' "${mapped}"
    return 0
  fi
  resolve_user_path "${raw}"
}

# Address conda envs directly by their python binary instead of `conda activate`
# (conda.sh can bake a /jsfeng prefix that does not exist on the host, or vice versa).
resolve_env_python() {
  local env_name="$1"
  local active_user_root root conda_base
  active_user_root="$(detect_user_root)"

  for root in \
    "${CHROME_CONDA_ROOT:-}" \
    "${active_user_root}/3_CONFIG/miniconda3" \
    "/jsfeng/3_CONFIG/miniconda3" \
    "/mnt/data04/480634/728342682@qq.com/3_CONFIG/miniconda3" \
    "/data/jsfeng/miniconda3"; do
    [[ -n "${root}" ]] || continue
    if [[ -x "${root}/envs/${env_name}/bin/python" ]]; then
      printf '%s\n' "${root}/envs/${env_name}/bin/python"
      return 0
    fi
  done

  if command -v conda >/dev/null 2>&1; then
    conda_base="$(conda info --base 2>/dev/null || true)"
    if [[ -n "${conda_base}" && -x "${conda_base}/envs/${env_name}/bin/python" ]]; then
      printf '%s\n' "${conda_base}/envs/${env_name}/bin/python"
      return 0
    fi
  fi

  if [[ -n "${CONDA_PREFIX:-}" && "${CONDA_DEFAULT_ENV:-}" == "${env_name}" && -x "${CONDA_PREFIX}/bin/python" ]]; then
    printf '%s\n' "${CONDA_PREFIX}/bin/python"
    return 0
  fi

  return 1
}

PUBLIC_ROOT="$(detect_public_root)"
USER_ROOT="$(detect_user_root)"

if [[ -n "${PYTHON:-}" ]]; then
  PYTHON="$(resolve_path "${PYTHON}")"
  if [[ ! -x "${PYTHON}" ]] && ! command -v "${PYTHON}" >/dev/null 2>&1; then
    echo "ERROR: PYTHON=${PYTHON} is not executable" >&2
    return 1 2>/dev/null || exit 1
  fi
else
  if PYTHON="$(resolve_env_python h3-train)"; then
    :
  elif [[ -n "${CONDA_PREFIX:-}" && -x "${CONDA_PREFIX}/bin/python" ]]; then
    PYTHON="${CONDA_PREFIX}/bin/python"
  elif command -v python3 >/dev/null 2>&1; then
    PYTHON="$(command -v python3)"
  elif command -v python >/dev/null 2>&1; then
    PYTHON="$(command -v python)"
  else
    echo "ERROR: could not locate h3-train python (set PYTHON=/path/to/python or CHROME_CONDA_ROOT=/path/to/miniconda3)" >&2
    return 1 2>/dev/null || exit 1
  fi
fi

export PYTHON
export PYTHONPATH="${PWD}${PYTHONPATH:+:${PYTHONPATH}}"
export PYTHONWARNINGS="${PYTHONWARNINGS:-ignore::FutureWarning}"
export PYTHONUNBUFFERED="${PYTHONUNBUFFERED:-1}"

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
  set -euo pipefail
  echo "PUBLIC_ROOT=${PUBLIC_ROOT}"
  echo "USER_ROOT=${USER_ROOT}"
  echo "PYTHON=${PYTHON}"
  echo "ASR_PYTHON=$(resolve_env_python qwen3-asr || echo NOT_FOUND)"
  for arg in "$@"; do
    echo "input=${arg} -> resolved=$(resolve_path "${arg}")"
  done
fi
