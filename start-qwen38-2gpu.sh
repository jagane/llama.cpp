#!/bin/bash
# Qwen3.8-27B at Q8_0 on TWO Arc Pro B60s, up to the native 256K (262144) tokens per request, dense-attention KV in
# host RAM (--kv-offload-swa-only) with as many dense layers as fit kept on the GPUs. 2-GPU sibling of
# start-qwen38-1gpu.sh; fork build in build-rebased/ (branch dense-attn-kv-in-cpumem).
#
#   ./start-qwen38-2gpu.sh                          # 1 slot x 256K, MTP
#   NP=2 ./start-qwen38-2gpu.sh                     # 2 concurrent 256K requests, no drafter
#   NP=4 CTX_PER_SEQ=114688 ./start-qwen38-2gpu.sh  # 4 concurrent 112K requests
#
# Model: the ggml-org 8-bit GGUFs in ~/models/ggml-org/Qwen3.8-27B-GGUF (Qwen3.8-27B-Q8_0.gguf + the
# mtp-Qwen3.8-27B-Q8_0.gguf draft head).
#
# Weights ~27 GB Q8_0 -> ~13 GB per GPU with -sm layer (token_embd stays in host RAM), ~1.6x the 1-GPU Q4_K_M:
# expect lower short-context decode, but each GPU has its own PCIe link for the host-layer KV copies.
#
# NOT MEASURED: the VRAM envelope below is ESTIMATED from the 1-GPU measurements (overheads taken per GPU, which is
# conservative). Watch xpu-smi on the first runs; set RESIDENT by hand once you have the real numbers.
#
# Knobs (environment variables):
#   NP           parallel slots, 1-8 (default 1)
#   CTX_PER_SEQ  context per slot, tokens (default and max 262144 = the model's native context)
#   KVQ          fast (q4_0, default) | exact (q8_0)
#   SPEC         mtp (default for NP=1) | none (default for NP>1: at 256K the drafter's VRAM costs more resident layers
#                than it gains, as on 1 GPU at NP=2)
#   RESIDENT     dense layers kept on the GPUs (0-16, spread over both); default: as many as fit the estimate
#   ARRIVALS     staggered (default, -cb) | waves (-nocb)
#   CONVS        conversations to keep warm in the host prompt cache (default 2*NP)
#   TS           tensor split SYCL0,SYCL1 (default 1,1; the output head lands on SYCL1, the MTP drafter on SYCL0)
#   MODEL, MTP_MODEL, UB, PORT, FORCE=1 (skip the envelope checks)
source ~/working/intel/oneapi/setvars.sh >/dev/null 2>&1

NP=${NP:-1}
CTX_PER_SEQ=${CTX_PER_SEQ:-262144}
KVQ=${KVQ:-fast}
ARRIVALS=${ARRIVALS:-staggered}
CONVS=${CONVS:-$(( 2 * NP ))}
TS=${TS:-1,1}
PORT=${PORT:-8080}
FORCE=${FORCE:-0}
HERE=$(cd "$(dirname "$0")" && pwd)
BIN=${BIN:-$HERE/build-rebased/bin/llama-server}
G=/home/jagane/models/ggml-org/Qwen3.8-27B-GGUF
MODEL=${MODEL:-$G/Qwen3.8-27B-Q8_0.gguf}
MTP_MODEL=${MTP_MODEL:-$G/mtp-Qwen3.8-27B-Q8_0.gguf}

if [ $NP -lt 1 ] || [ $NP -gt 8 ]; then echo "NP must be 1-8"; exit 1; fi
[ $NP -eq 1 ] && SPEC=${SPEC:-mtp} || SPEC=${SPEC:-none}
case $KVQ in
  fast)  CTK=q4_0; CTV=q4_0; BPT=1152 ;;   # bytes per token per dense layer (K+V)
  exact) CTK=q8_0; CTV=q8_0; BPT=2176 ;;
  *) echo "KVQ must be fast|exact"; exit 1 ;;
esac
case $SPEC in mtp|none) ;; *) echo "SPEC must be mtp|none"; exit 1 ;; esac
[ -z "$UB" ] && { [ $NP -le 2 ] && UB=1024 || UB=512; }

[ -f "$MODEL" ] || { echo "error: $MODEL not found"; exit 1; }
[ $SPEC = mtp ] && [ ! -f "$MTP_MODEL" ] && { echo "error: $MTP_MODEL not found"; exit 1; }

SPEC_ARGS=""
[ $SPEC = mtp ] && SPEC_ARGS="-md $MTP_MODEL -devd SYCL0 --spec-type draft-mtp --spec-draft-n-max 3"

# --- VRAM envelope (ESTIMATED, MiB of 24480 per GPU) ---
# Weights on the GPUs: the GGUF minus token_embd (Q8_0, 248K x 5120, stays in host RAM), split over the two cards.
MODEL_MIB=$(( $(stat -c %s "$MODEL") / 1048576 ))
W_GPU=$(( (MODEL_MIB - 1300) / 2 ))
# Non-weight overhead per GPU, from the 1-GPU startup measurements (BASE - model size) with no drafter:
# NP=1 q4_0 1650 / q8_0 1987; each extra slot +976 (q4_0) / +1314 (q8_0). Includes the 3 staging buffers.
# Measured at 114688/slot; the staging buffers (3 per GPU, NP*CTX_PER_SEQ*BPT each) scale with the context.
case $CTK in q4_0) OVH=$(( 1650 + (NP - 1) * 976 )) ;; q8_0) OVH=$(( 1987 + (NP - 1) * 1314 )) ;; esac
OVH=$(( OVH + 3 * NP * (CTX_PER_SEQ - 114688) * BPT / 1048576 ))
# MTP: measured +1822 (NP=1) / +2283 (NP=2) with the Q4_0 drafter; the Q8_0 drafter is ~1415 MiB larger. On SYCL0.
MTP_MIB=0
if [ $SPEC = mtp ]; then
  MTP_MIB=$(( 1822 + (NP - 1) * 461 + $(stat -c %s "$MTP_MODEL") / 1048576 - 1602 ))
  # the drafter's own KV (1 layer, f16: 4 KiB/token) also scales with the context
  MTP_MIB=$(( MTP_MIB + NP * (CTX_PER_SEQ - 114688) * 4096 / 1048576 ))
fi
GPU0=$(( W_GPU + OVH + MTP_MIB ))
GPU1=$(( W_GPU + OVH ))
BUDGET=22528   # startup VRAM limit per GPU: ~1.9 GiB free for decode scratch
WORST=$(( GPU0 > GPU1 ? GPU0 : GPU1 ))
if [ $WORST -gt $BUDGET ] && [ $FORCE != 1 ]; then
  echo "refusing: NP=$NP SPEC=$SPEC KV=$CTK is estimated at ~$GPU0 / $GPU1 MiB per GPU, over the $BUDGET MiB budget (FORCE=1 to try)"; exit 1
fi
if [ $CTX_PER_SEQ -gt 262144 ] && [ $FORCE != 1 ]; then
  echo "refusing: CTX_PER_SEQ=$CTX_PER_SEQ > 262144, the model's native context (FORCE=1 to try)"; exit 1
fi

# resident dense layers: spread evenly over the 16, so each GPU gets ~half; each costs NP*CTX_PER_SEQ*BPT on its GPU.
# A GPU has 8 dense layers; once 5 of them fit, all 8 do (its 3 staging buffers go away) -> all 16.
LAYER_MIB=$(( NP * CTX_PER_SEQ * BPT / 1048576 + 1 ))
if [ -z "$RESIDENT" ]; then
  PER_GPU=$(( (BUDGET - WORST) / LAYER_MIB ))
  [ $PER_GPU -lt 0 ] && PER_GPU=0
  RESIDENT=$(( 2 * PER_GPU ))
  [ $PER_GPU -ge 5 ] && RESIDENT=16
fi
[ $RESIDENT -gt 16 ] && RESIDENT=16
export LLAMA_KVOS_RESIDENT=$RESIDENT

case $ARRIVALS in
  staggered) CB="-cb" ;;
  waves)     CB="-nocb" ;;
  *) echo "ARRIVALS must be staggered|waves"; exit 1 ;;
esac

# host prompt cache: one saved conversation = its dense KV (16 layers) + recurrent state (~150 MB).
# 62 GB host RAM also holds the pinned KV of the live non-resident layers; capped at 16 GiB.
PER_CONV_MIB=$(( CTX_PER_SEQ * 16 * BPT / 1048576 + 150 ))
CRAM=$(( CONVS * PER_CONV_MIB ))
[ $CRAM -gt 16384 ] && CRAM=16384
[ $CRAM -lt 4096 ] && CRAM=4096

# host RAM: the pinned KV of the non-resident layers (allocated at startup) + the prompt cache (fills over time)
HOST_KV=$(( (16 - RESIDENT) * LAYER_MIB ))
AVAIL=$(( $(awk '/MemAvailable/ {print $2}' /proc/meminfo) / 1024 ))
if [ $(( HOST_KV + CRAM )) -gt $AVAIL ]; then
  echo "warning: host KV ${HOST_KV} MiB + prompt cache ${CRAM} MiB > ${AVAIL} MiB available RAM (lower CONVS, NP or CTX_PER_SEQ)"
fi

# Copy queue: needs the event-record fix (commit 2eaa7744f); without it the copies race the attention.
[ "${IN_ORDER_COPIES:-0}" = 1 ] && export GGML_SCHED_PREFETCH_SYNC=1
if ! grep -q 'ext_oneapi_submit_barrier()));' "$HERE/ggml/src/ggml-sycl/ggml-sycl.cpp" 2>/dev/null || \
   [ "$(dirname "$BIN")/libggml-sycl.so" -ot "$HERE/ggml/src/ggml-sycl/ggml-sycl.cpp" ]; then
  echo "warning: $BIN may predate the copy-queue fix; forcing in-order copies"; export GGML_SCHED_PREFETCH_SYNC=1
fi
# speculation needs the SYCL gated-delta-net replay (commit 30207a07c): without it every recurrent layer runs on the CPU
if [ $SPEC != none ] && { ! grep -q 'ggml_sycl_gdn_replay' "$HERE/ggml/src/ggml-sycl/gated_delta_net.cpp" 2>/dev/null || \
   [ "$(dirname "$BIN")/libggml-sycl.so" -ot "$HERE/ggml/src/ggml-sycl/gated_delta_net.cpp" ]; }; then
  echo "warning: $BIN may lack the SYCL GDN replay kernel: with SPEC=$SPEC the recurrent layers would run on the CPU (3x slower prefill)"
fi

# same SYCL settings as the 1-GPU launcher
export GGML_SYCL_ENABLE_GRAPH=${GGML_SYCL_ENABLE_GRAPH:-0}
export GGML_SYCL_XMX_MAX_COLS=160
export GGML_SYCL_HOST_PINNED_MEM_2G=1
export GGML_SYCL_FA_ONEDNN_MAX_KV=32768

RES0=$(( (RESIDENT + 1) / 2 )); RES1=$(( RESIDENT / 2 ))
echo "qwen3.8 q8_0 2gpu: NP=$NP ctx/slot=$CTX_PER_SEQ KV=$CTK/$CTV spec=$SPEC resident=$RESIDENT/16 ub=$UB ts=$TS arrivals=$ARRIVALS host-kv=${HOST_KV}MiB cache-ram=${CRAM}MiB model=$(basename $MODEL)"
echo "  est. startup VRAM (unmeasured): SYCL0 ~$(( GPU0 + RES0 * LAYER_MIB - (RES0 >= 8 ? 3 * LAYER_MIB : 0) )) MiB, SYCL1 ~$(( GPU1 + RES1 * LAYER_MIB - (RES1 >= 8 ? 3 * LAYER_MIB : 0) )) MiB"
exec $BIN -m $MODEL --alias Qwen3.8-27B -sm layer -ts $TS -ngl 99 -fa on \
     --kv-offload-swa-only -ctk $CTK -ctv $CTV \
     -c $(( NP * CTX_PER_SEQ )) -np $NP -b 2048 -ub $UB $CB -cram $CRAM $SPEC_ARGS \
     --jinja --temp 1.0 --top-p 0.95 --top-k 20 --host 0.0.0.0 --port $PORT
