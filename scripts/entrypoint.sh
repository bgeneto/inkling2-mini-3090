#!/usr/bin/env bash
# Serve Inkling-2-Mini on RTX 3090 with the pinned Ampere overlays.
# Profile defaults match lulakien/inkling2-mini-3090-recipe launch/1gpu.sh and launch/2gpu.sh
# at RECIPE_SHA in /config/pins.env. Overlays are copied onto the pinned image at start;
# the image itself is never rebuilt.
set -euo pipefail

log() { printf '%s %s\n' "$(date -u +%H:%M:%S)" "$*"; }

# shellcheck disable=SC1091
source /config/pins.env

MODEL_DIR=/model
STATE_DIR=/state
mkdir -p "$MODEL_DIR" "$STATE_DIR" /root/.cache

gpu_line=$(nvidia-smi --query-gpu=memory.used,memory.total,power.limit --format=csv,noheader,nounits | awk -F', *' 'NR==1 { print int($1), int($2), int($3) }')
if [ -z "$gpu_line" ]; then
  log "nvidia-smi returned no GPU. Install the NVIDIA Container Toolkit and start with the GPU runtime."
  exit 1
fi
read -r GPU_USED_MIB GPU_TOTAL_MIB GPU_POWER_W <<< "$gpu_line"

resolve_profile() {
  local asked=${PROFILE:-auto}
  case "$asked" in
    auto)
      if [ "$GPU_USED_MIB" -gt 1024 ]; then
        echo 1gpu-desktop
      else
        echo 1gpu-262k
      fi
      ;;
    262k | 1gpu | 1gpu-262k) echo 1gpu-262k ;;
    128k | 1gpu-128k) echo 1gpu-128k ;;
    desktop | 1gpu-desktop) echo 1gpu-desktop ;;
    2gpu | 2gpu-262k) echo 2gpu-262k ;;
    2gpu-512k | 512k) echo 2gpu-512k ;;
    2gpu-1m | 1m) echo 2gpu-1m ;;
    *)
      log "PROFILE must be auto, 1gpu-262k, 1gpu-128k, 1gpu-desktop, 2gpu-262k, 2gpu-512k, or 2gpu-1m"
      exit 1
      ;;
  esac
}

PROFILE_RESOLVED=$(resolve_profile)
if [ "${PROFILE:-auto}" = auto ]; then
  log "PROFILE=auto -> $PROFILE_RESOLVED (GPU memory in use: ${GPU_USED_MIB} MiB)"
fi

# ${VAR:=default} only fills an unset or empty variable, so .env overrides win.
case "$PROFILE_RESOLVED" in
  1gpu-128k)
    : "${TP:=1}" "${MAXLEN:=131072}" "${KV_DTYPE:=bfloat16}" "${CG_MAX:=32}" "${PLP_CHUNK:=128}"
    : "${MNBT:=1024}" "${MAXSEQS:=2}" "${SCONV_TAIL:=1}" "${GMU:=1.0}" "${KV_MARGIN_MB:=512}"
    : "${EMBED_HOST:=1}" "${ASYNC:=0}"
    ;;
  1gpu-262k)
    : "${TP:=1}" "${MAXLEN:=262144}" "${KV_DTYPE:=fp8}" "${CG_MAX:=16}" "${PLP_CHUNK:=64}"
    : "${NONTORCH_MB:=256}" "${MNBT:=1024}" "${MAXSEQS:=2}" "${SCONV_TAIL:=1}" "${GMU:=1.0}"
    : "${KV_MARGIN_MB:=512}" "${EMBED_HOST:=1}" "${ASYNC:=0}"
    if [ -z "${SPEC_SCHED+x}" ]; then SPEC_SCHED=""; fi
    ;;
  1gpu-desktop)
    # Same kernels as 1gpu-262k, but the card is already driving a display.
    # Weights need ~16.7 GiB. Leaving the in-use memory plus 1 GiB puts the KV
    # budget near 80K tokens of FP8, not the published 262K.
    : "${TP:=1}" "${MAXLEN:=81920}" "${KV_DTYPE:=fp8}" "${CG_MAX:=16}" "${PLP_CHUNK:=64}"
    : "${NONTORCH_MB:=256}" "${MNBT:=1024}" "${MAXSEQS:=2}" "${SCONV_TAIL:=1}"
    : "${KV_MARGIN_MB:=512}" "${EMBED_HOST:=1}" "${ASYNC:=0}"
    if [ -z "${GMU:-}" ]; then
      GMU=$(python3 -c 'used, total = int("'"$GPU_USED_MIB"'"), int("'"$GPU_TOTAL_MIB"'"); reserve = used + 1024; gmu = (total - reserve) / total; print(f"{max(0.50, min(0.90, gmu)):.3f}")')
    fi
    if [ -z "${SPEC_SCHED+x}" ]; then SPEC_SCHED=""; fi
    log "desktop profile: context ${MAXLEN}, FP8 KV, GMU ${GMU}. Published 262K numbers need a headless GPU (PROFILE=1gpu-262k)."
    ;;
  2gpu-262k)
    : "${TP:=2}" "${MAXLEN:=262144}" "${MAXSEQS:=8}" "${GMU:=0.97}" "${CG_MAX:=64}"
    ;;
  2gpu-512k)
    : "${TP:=2}" "${MAXLEN:=524288}" "${MAXSEQS:=4}" "${GMU:=0.97}" "${CG_MAX:=64}"
    : "${SCONV_TAIL:=1}" "${ASYNC:=0}"
    ;;
  2gpu-1m)
    : "${TP:=2}" "${MAXLEN:=1048576}" "${MAXSEQS:=2}" "${GMU:=1.0}" "${CG_MAX:=16}"
    : "${SCONV_TAIL:=1}" "${ASYNC:=0}" "${KV_DTYPE:=fp8}" "${MNBT:=1024}"
    : "${KV_MARGIN_MB:=512}" "${PLP_CHUNK:=64}" "${NONTORCH_MB:=256}" "${EMBED_HOST:=1}"
    ;;
esac

: "${TP:=2}" "${KV_DTYPE:=bfloat16}" "${MAXSEQS:=8}" "${GMU:=0.97}" "${CG_MAX:=64}"
: "${SPEC:=1}" "${W8:=attn,head,markov,draft}" "${HOSTAR:=1}" "${CEAR:=1}"
: "${ATTN_SPLITK:=5}" "${FAR_ATTN:=0}" "${ALIGN_MODE:=auto}" "${ATTN_RES_2PASS:=1}"
: "${SCONV_TAIL:=0}" "${EMBED_HOST:=0}" "${PLP_CHUNK:=1024}" "${ASYNC:=1}" "${MM:=0}"
: "${WARMUP:=1}" "${SERVED_NAME:=inkling-2-mini}"

if [ "$TP" = 1 ]; then CEAR=0; fi
if [ "$GPU_POWER_W" != 280 ]; then
  log "note: GPU power limit is ${GPU_POWER_W} W. The published numbers are at 280 W."
fi
gmu_millis=$(python3 -c 'print(int(float("'"$GMU"'") * 1000))')
if [ "$GPU_USED_MIB" -gt 1024 ] && [ "$gmu_millis" -ge 950 ]; then
  log "warning: ${GPU_USED_MIB} MiB is already in use and GMU=${GMU} claims almost the whole card. The display can stall. Use PROFILE=1gpu-desktop on a shared GPU."
fi

ensure_api_key() {
  if [ -n "${VLLM_API_KEY:-}" ]; then
    printf '%s\n' "$VLLM_API_KEY" > "$STATE_DIR/api-key"
    chmod 644 "$STATE_DIR/api-key"
    log "using VLLM_API_KEY from the environment"
    return
  fi
  if [ -s "$STATE_DIR/api-key" ]; then
    VLLM_API_KEY=$(tr -d '[:space:]' < "$STATE_DIR/api-key")
    log "using API key from /state/api-key"
    return
  fi
  VLLM_API_KEY=$(python3 -c 'import secrets; print(secrets.token_urlsafe(32))')
  umask 022
  printf '%s\n' "$VLLM_API_KEY" > "$STATE_DIR/api-key"
  chmod 644 "$STATE_DIR/api-key"
  log "generated API key: $VLLM_API_KEY"
  log "saved on the host at data/state/api-key"
}

download_model() {
  if [ -f "$MODEL_DIR/config.json" ]; then
    local ident ident_rc=0
    ident=$(python3 - "$MODEL_DIR/config.json" <<'PY'
import json, sys
cfg = json.load(open(sys.argv[1]))
arch = cfg.get("architectures") or []
model_type = cfg.get("model_type") or ""
text = cfg.get("text_config") or {}
limit = text.get("model_max_length") or cfg.get("max_position_embeddings")
if model_type == "inkling2_loop" or "Inkling2LoopForConditionalGeneration" in arch:
    print(f"inkling2_loop model_max_length={limit}")
    raise SystemExit(0)
print(f"model_type={model_type or 'unknown'} architectures={arch or ['?']} max_position_embeddings={cfg.get('max_position_embeddings')}")
raise SystemExit(1)
PY
    ) || ident_rc=$?
    if [ "$ident_rc" -eq 0 ]; then
      log "checkpoint present at $MODEL_DIR ($ident)"
      return
    fi
    log "refusing $MODEL_DIR: $ident"
    log "that directory is not $MODEL_REPO. Move data/models aside and restart so the Inkling checkpoint can be downloaded."
    exit 1
  fi
  log "downloading $MODEL_REPO @ $MODEL_REVISION"
  python3 -c 'import hf_transfer' 2>/dev/null || python3 -m pip install -q hf_transfer || true
  export HF_HUB_ENABLE_HF_TRANSFER=${HF_HUB_ENABLE_HF_TRANSFER:-1}
  export HF_HOME=/root/.cache/huggingface
  if [ -n "${HF_TOKEN:-}" ]; then export HUGGING_FACE_HUB_TOKEN="$HF_TOKEN"; fi
  python3 - <<'PY'
import os
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id=os.environ["MODEL_REPO"],
    revision=os.environ["MODEL_REVISION"],
    local_dir=os.environ["MODEL_DIR"],
)
PY
  [ -f "$MODEL_DIR/config.json" ] || { log "download finished without config.json"; exit 1; }
  log "download complete"
}

apply_overlays() {
  local py
  py=$(python3 -c 'import pathlib, vllm; print(pathlib.Path(vllm.__file__).resolve().parent.parent)')
  local p=/patches
  local vm=$py/vllm/models/inkling2
  local tr=$py/triton
  local n=0
  overlay() {
    local src=$1 dst=$2
    [ -f "$src" ] || { log "missing patch $src"; exit 1; }
    [ -d "$(dirname "$dst")" ] || { log "pinned image layout mismatch, missing $(dirname "$dst")"; exit 1; }
    cp -f "$src" "$dst"
    n=$((n + 1))
  }
  overlay "$p/quant_config.py" "$vm/quant_config.py"
  overlay "$p/inkling2_init.py" "$vm/__init__.py"
  overlay "$p/vision.py" "$vm/nvidia/vision.py"
  overlay "$p/conv_mix.py" "$vm/nvidia/ops/conv_mix.py"
  overlay "$p/linear.py" "$vm/nvidia/ops/linear.py"
  overlay "$p/attn_res.py" "$vm/nvidia/ops/attn_res.py"
  overlay "$p/skinny_gemm.py" "$vm/nvidia/ops/skinny_gemm.py"
  overlay "$p/sconv_ops.py" "$vm/nvidia/ops/sconv.py"
  overlay "$p/attention_sm90.py" "$vm/nvidia/ops/attention_sm90.py"
  overlay "$p/e4m3.py" "$vm/nvidia/ops/e4m3.py"
  overlay "$p/sconv_swa_attn.py" "$py/vllm/models/inkling/nvidia/sconv_swa_attn.py"
  overlay "$p/inkling_sconv_ops.py" "$py/vllm/models/inkling/nvidia/ops/sconv.py"
  overlay "$p/w8_gemm.py" "$vm/nvidia/ops/w8_gemm.py"
  overlay "$p/loop.py" "$vm/nvidia/loop.py"
  overlay "$p/sconv.py" "$vm/nvidia/sconv.py"
  overlay "$p/inkling2_attention.py" "$vm/nvidia/attention.py"
  overlay "$p/inkling2_model.py" "$vm/nvidia/model.py"
  overlay "$p/inkling2_dspark.py" "$vm/nvidia/dspark.py"
  overlay "$p/dspark_boot.py" "$vm/nvidia/dspark_boot.py"
  overlay "$p/moe_align_block_size.py" "$py/vllm/model_executor/layers/fused_moe/moe_align_block_size.py"
  overlay "$p/vocab_parallel_embedding.py" "$py/vllm/model_executor/layers/vocab_parallel_embedding.py"
  overlay "$p/fa_utils.py" "$py/vllm/v1/attention/backends/fa_utils.py"
  overlay "$p/cuda_communicator.py" "$py/vllm/distributed/device_communicators/cuda_communicator.py"
  overlay "$p/prompt_logprob.py" "$py/vllm/v1/worker/gpu/sample/prompt_logprob.py"
  overlay "$p/extensible_kv_cache.py" "$py/vllm/v1/worker/extensible_kv_cache.py"
  overlay "$p/gdc.py" "$tr/language/extra/cuda/gdc.py"
  overlay "$p/triton_driver.py" "$tr/backends/nvidia/driver.py"
  [ -d "$p/hostar" ] || { log "missing /patches/hostar"; exit 1; }
  ln -sfn "$p/hostar" /hostar
  log "applied $n Ampere overlays (recipe $RECIPE_SHA)"
}

export MODEL_REPO MODEL_REVISION MODEL_DIR
export VLLM_INKLING_W8="$W8"
export VLLM_HOST_ALLREDUCE="$HOSTAR"
export HOSTAR_BUILD_DIR=/root/.cache/hostar-build
export VLLM_CEAR="$CEAR"
export VLLM_CEAR_TAIL="$CEAR"
export VLLM_CEAR_TAIL_STAGE=2
export VLLM_ATTN_SPLITK="$ATTN_SPLITK"
export INKLING2_FAR_ATTN="$FAR_ATTN"
export VLLM_ALIGN_MODE="$ALIGN_MODE"
export VLLM_ATTN_RES_2PASS="$ATTN_RES_2PASS"
export VLLM_SCONV_TAIL="$SCONV_TAIL"
export VLLM_INKLING_EMBED_HOST="$EMBED_HOST"
export VLLM_PROMPT_LOGPROB_CHUNK="$PLP_CHUNK"
export TORCHINDUCTOR_CACHE_DIR=/root/.cache/inductor
export TRITON_CACHE_DIR=/root/.cache/triton
if [ -n "${KV_MARGIN_MB:-}" ]; then export VLLM_KV_MARGIN_FLOOR_MB="$KV_MARGIN_MB"; fi
if [ -n "${NONTORCH_MB:-}" ]; then export VLLM_KV_NON_TORCH_RESERVE_MB="$NONTORCH_MB"; fi

ensure_api_key
download_model
apply_overlays

case "${KV_DTYPE}" in
  fp8*) PREFIX_RET=${PREFIX_RET:-128} ;;
  *) PREFIX_RET=${PREFIX_RET:-64} ;;
esac

args=(
  "$MODEL_DIR"
  --served-model-name "$SERVED_NAME"
  --tensor-parallel-size "$TP"
  --max-model-len "$MAXLEN"
  --max-num-seqs "$MAXSEQS"
  --kv-cache-dtype "$KV_DTYPE"
  --gpu-memory-utilization "$GMU"
  --reasoning-parser inkling
  --tool-call-parser inkling
  --enable-auto-tool-choice
  --compilation-config "{\"max_cudagraph_capture_size\": ${CG_MAX}}"
  --prefix-cache-retention-interval "$PREFIX_RET"
  --enable-prompt-tokens-details
  --api-key "$VLLM_API_KEY"
  --host 0.0.0.0
  --port 8001
)
[ "$TP" = 2 ] && args+=(--enable-batch-sharded-sampling)
[ -n "${MNBT:-}" ] && args+=(--max-num-batched-tokens "$MNBT")
[ "$ASYNC" = 0 ] && args+=(--no-async-scheduling)
[ "${MM}" = 1 ] || args+=(--language-model-only)
[ "${EAGER:-0}" = 1 ] && args+=(--enforce-eager)
[ -n "${LPT:-}" ] && args+=(--long-prefill-token-threshold "$LPT")
[ "${LOOP_SHARE:-0}" = 1 ] && args+=(--hf-overrides '{"text_config":{"loop_share_cache":true}}')

SPEC_SCHED=${SPEC_SCHED-'[[1,1,7],[2,2,4],[3,4,2],[5,256,1]]'}
if [ "$SPEC" = 1 ]; then
  spec='{"method":"dspark","num_speculative_tokens":7,"draft_sample_method":"probabilistic"'
  [ -n "$SPEC_SCHED" ] && spec="$spec,\"num_speculative_tokens_per_batch_size\":$SPEC_SCHED"
  spec="$spec}"
  args+=(--speculative-config "$spec")
fi
if [ -n "${EXTRA:-}" ]; then
  # shellcheck disable=SC2206
  extra=( ${EXTRA} )
  args+=("${extra[@]}")
fi

log "starting $SERVED_NAME profile=$PROFILE_RESOLVED tp=$TP len=$MAXLEN kv=$KV_DTYPE gmu=$GMU seqs=$MAXSEQS"
log "OpenAI API listening on 0.0.0.0:8001/v1  model=$SERVED_NAME"

server_pid=
cleanup() {
  if [ -n "${server_pid:-}" ] && kill -0 "$server_pid" 2>/dev/null; then
    kill -TERM "$server_pid" 2>/dev/null || true
    wait "$server_pid" 2>/dev/null || true
  fi
}
trap 'cleanup; exit 0' TERM INT

python3 -m vllm.entrypoints.openai.api_server "${args[@]}" &
server_pid=$!

ready=0
for _ in $(seq 1 360); do
  if python3 -c 'import urllib.request; urllib.request.urlopen("http://127.0.0.1:8001/health", timeout=2).read()' 2>/dev/null; then
    ready=1
    break
  fi
  if ! kill -0 "$server_pid" 2>/dev/null; then
    log "server exited during boot"
    wait "$server_pid"
    exit $?
  fi
  sleep 5
done
[ "$ready" = 1 ] || { log "boot timed out"; cleanup; exit 1; }
log "server is up"

if [ "$WARMUP" != 0 ]; then
  case "$PROFILE_RESOLVED" in
    1gpu-desktop) : "${WARMUP_TOKENS:=2048}" "${WARMUP_STREAMS:=2}" ;;
    *) : "${WARMUP_TOKENS:=34000}" "${WARMUP_STREAMS:=8}" ;;
  esac
  export INKLING_MODEL="$SERVED_NAME" VLLM_API_KEY
  if ! python3 /warmup.py --tokens "$WARMUP_TOKENS" --streams "$WARMUP_STREAMS"; then
    log "warm-up failed; the server stays up"
  fi
fi

cat > "$STATE_DIR/ready" <<EOF
profile=$PROFILE_RESOLVED
model=$SERVED_NAME
max_model_len=$MAXLEN
kv_cache_dtype=$KV_DTYPE
api=http://0.0.0.0:8001/v1
EOF

wait "$server_pid"
