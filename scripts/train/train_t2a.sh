#!/usr/bin/env bash
# S2/S3: train the T2A DiT with torchrun on every visible GPU (or NPROC of them). Extra args are config overrides.
# Re-running the same command resumes from <output_dir>/checkpoints/latest (train.resume=auto).
# Single node by default; set NNODES / NODE_RANK / MASTER_ADDR (/ MASTER_PORT) on every node for multi-node.
#
# Usage (from anywhere):
#   bash scripts/train/train_t2a.sh configs/train/t2a_smoke.yaml                                    # 8 GPUs, DDP, 500 clips
#   CUDA_VISIBLE_DEVICES=0 bash scripts/train/train_t2a.sh configs/train/t2a_smoke.yaml train.run_name=t2a_smoke_1gpu
#   bash scripts/train/train_t2a.sh configs/train/t2a_smoke.yaml train.parallel.kind=fsdp train.run_name=t2a_smoke_fsdp
#   bash scripts/train/train_t2a.sh configs/train/t2a_smoke.yaml train.max_steps=50 train.resume=null
#   bash scripts/train/train_t2a.sh configs/train/t2a_smoke.yaml dit.adaln=shared train.run_name=smoke_shared
#   bash scripts/train/train_t2a.sh configs/train/t2a_1b.yaml
#   bash scripts/train/train_t2a.sh configs/train/t2a_10b.yaml data.loader.subset=100 train.max_steps=20 train.run_name=t2a_10b_dry
#   NNODES=4 NODE_RANK=0 MASTER_ADDR=10.0.0.1 bash scripts/train/train_t2a.sh configs/train/t2a_10b.yaml train.parallel.shard_size=8
#   bash scripts/train/train_t2a.sh configs/train/t2a_10b.yaml train.tensorboard=false
#
# In a Pod (/public + /jsfeng mounts are auto-detected; PET_* / VC_* multi-node env vars are also supported):
#   cd /jsfeng/1_CODE/AUDIO/PreTrain/Chrome-10B && bash scripts/train/train_t2a.sh configs/train/t2a_10b_s20_ws_cv.yaml
#   CHROME_PUBLIC_ROOT=/public CHROME_USER_ROOT=/jsfeng bash scripts/train/train_t2a.sh configs/train/t2a_1b_s20_ws_cv.yaml
#
# Stop leftover ranks (Ctrl-C / closing the terminal often leaves orphans on GPU):
#   bash scripts/train/kill_t2a.sh
#   bash scripts/train/kill_t2a.sh configs/train/t2a_10b.yaml
#   bash scripts/train/kill_t2a.sh --force
#
# After a mid-run c10d / RendezvousConnectionError (rank 0 hung writing the 173 GB snapshot):
#   bash scripts/train/kill_t2a.sh
#   bash scripts/train/train_t2a.sh configs/train/t2a_10b_s20.yaml
# resume=auto continues checkpoints/latest (last complete step). Incomplete step_* dirs are dropped.
#
# TensorBoard (another terminal; also imports an older run's log.jsonl / samples/):
#   bash scripts/train/tensorboard.sh outputs/train/t2a_10b
#   bash scripts/train/tensorboard.sh outputs/train
#   PORT=6007 bash scripts/train/tensorboard.sh outputs/train/t2a_10b
#   bash scripts/train/tensorboard.sh outputs/train/t2a_10b --sync-only
#
# Output: outputs/train/<run_name>/{config.yaml, log.jsonl, tb/, checkpoints/, samples/}
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/../.."
source scripts/env.sh

CONFIG="${1:-configs/train/t2a_smoke.yaml}"
shift || true

NPROC="${NPROC:-${PET_NPROC_PER_NODE:-}}"
if [[ -z "${NPROC}" ]]; then
  cvd="${CUDA_VISIBLE_DEVICES:-}"
  cvd="${cvd// /}"
  case "${cvd}" in
    ""|all|ALL|void|NoDevFiles|none|NONE|-1)
      if command -v nvidia-smi >/dev/null 2>&1; then
        NPROC="$(nvidia-smi -L 2>/dev/null | grep -c '^GPU ' || true)"
      else
        NPROC=0
      fi
      ;;
    *)
      NPROC="$(awk -F, '{c=0; for(i=1;i<=NF;i++) if($i!="") c++; print c}' <<< "${cvd}")"
      ;;
  esac
fi
NPROC=$(( NPROC > 0 ? NPROC : 1 ))
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
# Rank-0 hosts the c10d TCPStore. A 10B JuiceFS write can stall that process; give the NCCL
# watchdog long enough that a slow-but-alive writer is not treated as a dead rank.
export TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC="${TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC:-1800}"

NNODES="${NNODES:-${PET_NNODES:-${VC_WORKER_NUM:-1}}}"
if [[ "${NNODES}" -gt 1 ]]; then
  NODE_RANK="${NODE_RANK:-${PET_NODE_RANK:-${VC_TASK_INDEX:-}}}"
  MASTER_ADDR="${MASTER_ADDR:-${PET_MASTER_ADDR:-}}"
  MASTER_PORT="${MASTER_PORT:-${PET_MASTER_PORT:-29500}}"
  LAUNCH=(--nnodes "${NNODES}" --node_rank "${NODE_RANK:?set NODE_RANK (or PET_NODE_RANK/VC_TASK_INDEX) on every node}"
          --master_addr "${MASTER_ADDR:?set MASTER_ADDR (or PET_MASTER_ADDR) to node 0}" --master_port "${MASTER_PORT}")
else
  LAUNCH=(--standalone)
fi

echo "[train_t2a] python=${PYTHON} public=${PUBLIC_ROOT} user=${USER_ROOT} nnodes=${NNODES} nproc=${NPROC} config=${CONFIG}"
"${PYTHON}" -m torch.distributed.run "${LAUNCH[@]}" --nproc_per_node "${NPROC}" \
  -m chrome.train.cli train "${CONFIG}" "$@"
