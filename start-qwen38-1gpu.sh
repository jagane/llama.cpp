#!/bin/bash
# Qwen3.8-27B on ONE Arc Pro B60, ~100K tokens per request, dense-attention KV in host RAM (--kv-offload-swa-only).
# Uses the fork build in build-rebased/ (branch dense-attn-kv-in-cpumem: hybrid-memory -kvos, SYCL gated-delta-net replay).
# Evidence: ~/working/llm-service-desginer/experiments/qwen38/REPORT.md
#
#   ./start-qwen38-1gpu.sh          # 1 slot: MTP, q4_0 KV, all 16 dense layers fit on the GPU: ~31 t/s at 100K
#   NP=2 ./start-qwen38-1gpu.sh     # 2 concurrent ~100K requests: 10 dense layers on the GPU, 6 in host RAM: ~9.6 t/s each
#   NP=4 ./start-qwen38-1gpu.sh     # 4 concurrent: 15 dense layers in host RAM, PCIe-bound: ~3.8 t/s each
#
# Model: 64 layers = 48 Gated DeltaNet (fixed-size recurrent state, on the GPU) + 16 full-attention layers whose KV
# grows with the context: 18.4 KB/token at q4_0, 34.8 KB at q8_0 (1.8 / 3.5 GB per 100K sequence).
# Decode is bound by the PCIe copies of the host-layer KV (6.9 GB/s per card): every step streams the KV of every
# host layer of every sequence. Two levers, both applied here:
#   - RESIDENT: dense layers whose KV stays on the GPU (no copy). Sized automatically from the measured VRAM envelope.
#   - SPEC=mtp: the model's MTP heads draft 3 tokens, verified in one step (one KV stream for ~2.2 tokens).
#
# Knobs (environment variables):
#   NP           parallel slots: 1 (default), 2, 4                                     (VRAM envelope below)
#   CTX_PER_SEQ  context per slot, tokens (default 114688 = 112K: a ~100K prompt plus generation)
#   KVQ          fast (q4_0, default) | exact (q8_0). KLD vs Q8_0 weights + f16 KV, 16K code: 0.0058 vs 0.0050
#   SPEC         mtp (default for NP=1) | none (default for NP=2,4) | dflash2 (same speed as mtp, 0.4 GiB more VRAM)
#   RESIDENT     dense layers kept on the GPU (0-16); default: as many as fit with ~2 GiB of VRAM left at startup
#   ARRIVALS     staggered (default, -cb) | waves (-nocb: requests that arrive together decode together)
#   CONVS        conversations to keep warm in the host prompt cache (default 2*NP; one ~100K conversation = 2 GB at q4_0)
#   MODEL, UB, DEV, PORT, FORCE=1 (skip the envelope check)
source ~/working/intel/oneapi/setvars.sh >/dev/null 2>&1

NP=${NP:-1}
CTX_PER_SEQ=${CTX_PER_SEQ:-114688}
KVQ=${KVQ:-fast}
ARRIVALS=${ARRIVALS:-staggered}
CONVS=${CONVS:-$(( 2 * NP ))}
DEV=${DEV:-SYCL0}
PORT=${PORT:-8080}
HERE=$(cd "$(dirname "$0")" && pwd)
BIN=${BIN:-$HERE/build-rebased/bin/llama-server}
G=/home/jagane/working/models/ggml-org/Qwen3.8-27B-GGUF
# Q4_K_M with the Q8_0 projections of the ggml-org file at Q6_K: 16.83 vs 18.06 GiB, KLD 0.0058 vs 0.0060 (q4_0 KV)
MODEL=${MODEL:-/home/jagane/working/models/qwen38-quants/Qwen3.8-27B-Q4_K_M-q6proj.gguf}

# NP=2: 10 resident layers without a drafter beat MTP with 1 (9.6 vs 8.4 t/s per request at ~100K)
case $NP in 1) SPEC=${SPEC:-mtp} ;; 2|4) SPEC=${SPEC:-none} ;; *) echo "NP must be 1, 2 or 4 (measured envelope)"; exit 1 ;; esac
case $KVQ in
  fast)  CTK=q4_0; CTV=q4_0; BPT=1152 ;;   # bytes per token per dense layer (K+V)
  exact) CTK=q8_0; CTV=q8_0; BPT=2176 ;;
  *) echo "KVQ must be fast|exact"; exit 1 ;;
esac
case $SPEC in
  mtp)     SPEC_ARGS="-md $G/mtp-Qwen3.8-27B-Q4_0.gguf -devd $DEV --spec-type draft-mtp --spec-draft-n-max 3" ;;
  dflash2) SPEC_ARGS="-md $G/dflash-Qwen3.8-27B-Q4_0.gguf -devd $DEV --spec-type draft-dflash2 --spec-draft-n-max 7" ;;
  none)    SPEC_ARGS="" ;;
  *) echo "SPEC must be mtp|dflash2|none"; exit 1 ;;
esac
[ -z "$UB" ] && { [ $NP -le 2 ] && UB=1024 || UB=512; }

# VRAM envelope: startup VRAM (xpu-smi, MiB of 24480) with 0 resident layers, CTX_PER_SEQ=114688, custom quant.
# NP=4 with MTP reached 24470 MiB (full): refused. Overfilling VRAM once wedged a GPU in the xe driver.
FORCE=${FORCE:-0}
key="$NP:$SPEC:$CTK:$UB"
case $key in
  1:none:q4_0:1024) BASE=18884 ;;  1:none:q8_0:1024) BASE=19221 ;;
  2:none:q4_0:1024) BASE=19860 ;;  2:none:q8_0:1024) BASE=20535 ;;
  1:mtp:q4_0:1024)  BASE=20706 ;;  1:mtp:q8_0:1024)  BASE=21042 ;;
  2:mtp:q4_0:1024)  BASE=22143 ;;  2:mtp:q8_0:1024)  BASE=22816 ;;
  1:dflash2:q4_0:1024) BASE=21087 ;;
  4:none:q4_0:512)  BASE=21587 ;;  4:none:q4_0:1024) BASE=21789 ;;
  *) BASE="" ;;
esac
if [[ $(basename "$MODEL") != Qwen3.8-27B-Q4_K_M-q6proj.gguf ]] && [ -n "$BASE" ]; then
  BASE=$(( BASE + 1570 ))   # the ggml-org Q4_K_M needs ~1570 MiB more at startup (measured)
fi
BUDGET=22528   # startup VRAM limit: ~1.9 GiB free for decode scratch (MTP adds up to ~0.5 GiB at runtime)
if [ -z "$BASE" ]; then
  [ $FORCE = 1 ] || { echo "refusing: NP=$NP SPEC=$SPEC KV=$CTK UB=$UB is outside the measured envelope (FORCE=1 to try)"; exit 1; }
  BASE=$BUDGET
fi
if [ $CTX_PER_SEQ -gt 114688 ] && [ $FORCE != 1 ]; then
  echo "refusing: CTX_PER_SEQ=$CTX_PER_SEQ > 114688, the envelope was measured at 114688 (FORCE=1 to try)"; exit 1
fi
if [ $BASE -gt $BUDGET ] && [ $FORCE != 1 ]; then
  echo "refusing: NP=$NP SPEC=$SPEC KV=$CTK starts at ~$BASE MiB of VRAM, over the $BUDGET MiB budget (FORCE=1 to try)"; exit 1
fi

# resident dense layers: each costs NP*CTX_PER_SEQ*BPT bytes; once 13 fit, all 16 do (the 3 staging buffers go away)
LAYER_MIB=$(( NP * CTX_PER_SEQ * BPT / 1048576 + 1 ))
if [ -z "$RESIDENT" ]; then
  RESIDENT=$(( (BUDGET - BASE) / LAYER_MIB ))
  [ $RESIDENT -lt 0 ] && RESIDENT=0
  [ $RESIDENT -ge 13 ] && RESIDENT=16
fi
[ $RESIDENT -gt 16 ] && RESIDENT=16
export LLAMA_KVOS_RESIDENT=$RESIDENT

case $ARRIVALS in
  staggered) CB="-cb" ;;
  waves)     CB="-nocb" ;;
  *) echo "ARRIVALS must be staggered|waves"; exit 1 ;;
esac

# host prompt cache: one saved ~100K conversation = its dense KV (16 layers) + recurrent state (~150 MB).
# 62 GB host RAM also holds the pinned KV of the live slots; capped at 16 GiB.
PER_CONV_MIB=$(( CTX_PER_SEQ * 16 * BPT / 1048576 + 150 ))
CRAM=$(( CONVS * PER_CONV_MIB ))
[ $CRAM -gt 16384 ] && CRAM=16384
[ $CRAM -lt 4096 ] && CRAM=4096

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

# same SYCL settings as validated for Muse/Ripple: graphs off (no gain with -kvos), XMX column tuning,
# host KV in <=2 GiB pinned buffers, oneDNN SDPA capped at 32K KV (GPU watchdog)
export GGML_SYCL_ENABLE_GRAPH=${GGML_SYCL_ENABLE_GRAPH:-0}
export GGML_SYCL_XMX_MAX_COLS=160
export GGML_SYCL_HOST_PINNED_MEM_2G=1
export GGML_SYCL_FA_ONEDNN_MAX_KV=32768

echo "qwen3.8 1gpu: NP=$NP ctx/slot=$CTX_PER_SEQ KV=$CTK/$CTV spec=$SPEC resident=$RESIDENT/16 (est. startup $(( BASE + RESIDENT * LAYER_MIB - (RESIDENT == 16 ? 3 * LAYER_MIB : 0) )) MiB) ub=$UB arrivals=$ARRIVALS cache-ram=${CRAM}MiB model=$(basename $MODEL)"
exec $BIN -m $MODEL --alias Qwen3.8-27B -dev $DEV -sm none -ngl 99 -fa on \
     --kv-offload-swa-only -ctk $CTK -ctv $CTV \
     -c $(( NP * CTX_PER_SEQ )) -np $NP -b 2048 -ub $UB $CB -cram $CRAM $SPEC_ARGS \
     --jinja --temp 1.0 --top-p 0.95 --top-k 20 --host 0.0.0.0 --port $PORT
