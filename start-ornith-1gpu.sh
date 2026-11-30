#!/bin/bash
# Ornith-1.5-35B-A3B on ONE Arc Pro B60: >=100K tokens per request, up to 4 concurrent requests, image input,
# dense-attention KV in host RAM (--kv-offload-swa-only). Fork build in build-rebased/ (branch dense-attn-kv-in-cpumem).
# Evidence: ~/working/llm-service-desginer/experiments/ornith/REPORT.md
#
#   ./start-ornith-1gpu.sh             # 1 slot
#   NP=4 ./start-ornith-1gpu.sh        # 4 concurrent ~100K requests
#
# Model: qwen35moe, 35B total / ~3B active (256 experts, 8 used), 40 layers = 30 Gated DeltaNet + 10 full attention.
# Dense KV at q8_0: 10.9 KB/token = 1.1 GB per 100K sequence, kept in host RAM.
# Decode is bound by the PCIe copy of that KV at every step (6.9 GB/s): ~6 t/s total without speculation, ~13 t/s with
# MTP, whatever NP is (4 x 100K: 5.8 t/s total). More slots share it; they need room on the GPU, which comes from
# moving the experts of the first N layers to host RAM (--n-cpu-moe; prefill is slower, decode barely).
#
# Knobs (environment variables):
#   NP           1 (default), 2 or 4 parallel slots
#   CTX_PER_SEQ  context per slot, tokens (default 114688 = 112K)
#   SPEC         mtp (default: the model's built-in MTP layer, 5 drafts; 1 x 100K 13.0 vs 6.1 t/s) | none
#   IMAGE        1 (default: vision projector loaded, ~1.1 GiB of VRAM) | 0
#   ARRIVALS     staggered (default, -cb) | waves (-nocb)
#   CONVS        conversations kept warm in the host prompt cache (default 2*NP; ~1.3 GB each)
#   MODEL, UB, DEV, PORT, FORCE=1 (skip the envelope check)
# Fixed: q8_0 KV. KLD vs Q8_0 weights + f16 KV, 64K code: Q4_K_M + q8_0 KV 0.0196 (the quality floor), q4_0 KV 0.0220.
source ~/working/intel/oneapi/setvars.sh >/dev/null 2>&1

NP=${NP:-1}
CTX_PER_SEQ=${CTX_PER_SEQ:-114688}
SPEC=${SPEC:-mtp}
IMAGE=${IMAGE:-1}
ARRIVALS=${ARRIVALS:-staggered}
CONVS=${CONVS:-$(( 2 * NP ))}
DEV=${DEV:-SYCL0}
PORT=${PORT:-8080}
UB=${UB:-512}
FORCE=${FORCE:-0}
HERE=$(cd "$(dirname "$0")" && pwd)
BIN=${BIN:-$HERE/build-rebased/bin/llama-server}
O=/home/jagane/models/ornith-ai
MODEL=${MODEL:-$O/Ornith-1.5-35B-Q4_K_M.gguf}
MMPROJ=$O/gguf/mmproj-Ornith-1.5-35B-A3B-F16.gguf

# VRAM envelope (xpu-smi, MiB of 24480), MTP + vision loaded, one image request, 114688/slot, -ub 512:
#   NP=1 --n-cpu-moe 0: peak 23895 (too tight)   NP=1 --n-cpu-moe 2: peak 23086
#   NP=2 --n-cpu-moe 4: peak 22968               NP=4 --n-cpu-moe 8: peak 22863
# Overfilling VRAM once wedged a GPU in the xe driver; keep >= 1.4 GiB free at peak.
case $NP in
  1) NCM=2 ;;  2) NCM=4 ;;  4) NCM=9 ;;   # NP=4: 9, not 8: under load (4 x 95K + image) 8 peaked at 23198
  *) echo "NP must be 1, 2 or 4 (measured envelope; capped at 4 on one GPU)"; exit 1 ;;
esac
[ "$SPEC" = none ] || [ "$SPEC" = mtp ] || { echo "SPEC must be mtp|none"; exit 1; }
if [ $CTX_PER_SEQ -gt 114688 ] && [ $FORCE != 1 ]; then
  echo "refusing: CTX_PER_SEQ=$CTX_PER_SEQ > 114688, the envelope was measured at 114688 (FORCE=1 to try)"; exit 1
fi
SPEC_ARGS=""; [ $SPEC = mtp ] && SPEC_ARGS="--spec-type draft-mtp --spec-draft-n-max 5"
MM_ARGS=""; [ $IMAGE = 1 ] && MM_ARGS="--mmproj $MMPROJ -mmdev $DEV"

case $ARRIVALS in
  staggered) CB="-cb" ;;
  waves)     CB="-nocb" ;;
  *) echo "ARRIVALS must be staggered|waves"; exit 1 ;;
esac

# host prompt cache: one saved ~100K conversation = dense KV (10 layers, q8_0) + recurrent state (~63 MB)
PER_CONV_MIB=$(( CTX_PER_SEQ * 10 * 1088 / 1048576 + 63 ))
CRAM=$(( CONVS * PER_CONV_MIB ))
[ $CRAM -gt 16384 ] && CRAM=16384
[ $CRAM -lt 4096 ] && CRAM=4096

# copy queue for the host KV: needs the event-record fix (commit 2eaa7744f)
if ! grep -q 'ext_oneapi_submit_barrier()));' "$HERE/ggml/src/ggml-sycl/ggml-sycl.cpp" 2>/dev/null || \
   [ "$(dirname "$BIN")/libggml-sycl.so" -ot "$HERE/ggml/src/ggml-sycl/ggml-sycl.cpp" ]; then
  echo "warning: $BIN may predate the copy-queue fix; forcing in-order copies"; export GGML_SCHED_PREFETCH_SYNC=1
fi
# MTP needs the SYCL gated-delta-net replay (commit 30207a07c), or the recurrent layers run on the CPU
if [ $SPEC = mtp ] && ! grep -q 'ggml_sycl_gdn_replay' "$HERE/ggml/src/ggml-sycl/gated_delta_net.cpp" 2>/dev/null; then
  echo "warning: no SYCL GDN replay kernel in this tree: MTP would run the recurrent layers on the CPU"
fi

export GGML_SYCL_ENABLE_GRAPH=${GGML_SYCL_ENABLE_GRAPH:-0}
export GGML_SYCL_XMX_MAX_COLS=160
export GGML_SYCL_HOST_PINNED_MEM_2G=1
export GGML_SYCL_FA_ONEDNN_MAX_KV=32768

echo "ornith 1gpu: NP=$NP ctx/slot=$CTX_PER_SEQ KV=q8_0 (host) spec=$SPEC image=$IMAGE n-cpu-moe=$NCM ub=$UB arrivals=$ARRIVALS cache-ram=${CRAM}MiB"
exec $BIN -m $MODEL --alias Ornith-1.5-35B-A3B -dev $DEV -sm none -ngl 99 -fa on \
     --kv-offload-swa-only -ctk q8_0 -ctv q8_0 --n-cpu-moe $NCM \
     -c $(( NP * CTX_PER_SEQ )) -np $NP -b 2048 -ub $UB $CB -cram $CRAM --ctx-checkpoints 2 $SPEC_ARGS $MM_ARGS \
     --jinja --temp 0.6 --top-p 0.95 --top-k 20 --host 0.0.0.0 --port $PORT
