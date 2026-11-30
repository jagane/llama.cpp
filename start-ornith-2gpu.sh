#!/bin/bash
# Ornith-1.5-35B-A3B on TWO Arc Pro B60s: >=100K tokens per request, as many concurrent requests as fit (16),
# all KV on the GPUs, image input. Fork build in build-rebased/ (branch dense-attn-kv-in-cpumem).
# Evidence: ~/working/llm-service-desginer/experiments/ornith/REPORT.md
#
#   ./start-ornith-2gpu.sh           # 16 slots x 112K
#
# KV per 112K slot at q8_0: 1.25 GB (595 MiB per GPU). 16 x 100K decode together at 89 t/s (5.6 t/s each), prefill
# ~1900 t/s. LLAMA_UBATCH_MAX_SEQS=4 puts at most 4 sequences in a ubatch: the worst-case flash-attention scratch is
# then reserved for 4 streams instead of 16 (compute buffer 1.46 vs 4.2+ GB per GPU), which is what lets 16 slots fit.
#
# Knobs (environment variables):
#   NP           parallel slots, 1-16 (default 16)
#   CTX_PER_SEQ  context per slot, tokens (default 114688 = 112K)
#   IMAGE        1 (default: vision projector on SYCL1) | 0
#   ARRIVALS     staggered (default, -cb) | waves (-nocb)
#   CONVS        conversations kept warm in the host prompt cache (default NP; ~1.3 GB each)
#   MODEL, PORT, FORCE=1 (skip the envelope check)
# Fixed: q8_0 KV (quality floor, see the 1-GPU launcher), no speculation: MTP needs ~6 GB at 12+ slots (its KV and
# compute buffers), i.e. the room of ~5 slots.
source ~/working/intel/oneapi/setvars.sh >/dev/null 2>&1

NP=${NP:-16}
CTX_PER_SEQ=${CTX_PER_SEQ:-114688}
IMAGE=${IMAGE:-1}
ARRIVALS=${ARRIVALS:-staggered}
CONVS=${CONVS:-$NP}
PORT=${PORT:-8080}
FORCE=${FORCE:-0}
HERE=$(cd "$(dirname "$0")" && pwd)
BIN=${BIN:-$HERE/build-rebased/bin/llama-server}
O=/home/jagane/models/ornith-ai
MODEL=${MODEL:-$O/Ornith-1.5-35B-Q4_K_M.gguf}
MMPROJ=$O/gguf/mmproj-Ornith-1.5-35B-A3B-F16.gguf

# VRAM envelope (xpu-smi, MiB of 24480 per GPU), vision on SYCL1, one image request, 114688/slot, -ub 512:
#   16 slots, cap 4, -ts 1.03,0.97: peak 22887 / 22689   (-ts 1,1: 22399 / 23178; cap 5: 23405 on GPU1; cap 6 or
#   16 slots without the cap: does not fit)
if [ $NP -lt 1 ] || [ $NP -gt 16 ]; then echo "NP must be 1-16 (16 is the measured maximum)"; exit 1; fi
if [ $CTX_PER_SEQ -gt 114688 ] && [ $FORCE != 1 ]; then
  echo "refusing: CTX_PER_SEQ=$CTX_PER_SEQ > 114688, the envelope was measured at 114688 (FORCE=1 to try)"; exit 1
fi
if ! grep -q 'LLAMA_UBATCH_MAX_SEQS' "$HERE/src/llama-context.cpp" 2>/dev/null; then
  echo "refusing: this tree lacks LLAMA_UBATCH_MAX_SEQS; 16 slots would not fit (FORCE=1 to try)"; [ $FORCE = 1 ] || exit 1
fi
export LLAMA_UBATCH_MAX_SEQS=4
MM_ARGS=""; [ $IMAGE = 1 ] && MM_ARGS="--mmproj $MMPROJ -mmdev SYCL1"

case $ARRIVALS in
  staggered) CB="-cb" ;;
  waves)     CB="-nocb" ;;
  *) echo "ARRIVALS must be staggered|waves"; exit 1 ;;
esac

# host prompt cache: one saved ~100K conversation = KV (10 layers, q8_0) + recurrent state (~63 MB); the live KV is
# on the GPUs, so the 62 GB host RAM is free for it (capped at 24 GiB)
PER_CONV_MIB=$(( CTX_PER_SEQ * 10 * 1088 / 1048576 + 63 ))
CRAM=$(( CONVS * PER_CONV_MIB ))
[ $CRAM -gt 24576 ] && CRAM=24576
[ $CRAM -lt 4096 ] && CRAM=4096

export GGML_SYCL_ENABLE_GRAPH=${GGML_SYCL_ENABLE_GRAPH:-0}
export GGML_SYCL_XMX_MAX_COLS=160
export GGML_SYCL_HOST_PINNED_MEM_2G=1
export GGML_SYCL_FA_ONEDNN_MAX_KV=32768

echo "ornith 2gpu: NP=$NP ctx/slot=$CTX_PER_SEQ KV=q8_0 (GPUs) seqs/ubatch=4 image=$IMAGE arrivals=$ARRIVALS cache-ram=${CRAM}MiB"
exec $BIN -m $MODEL --alias Ornith-1.5-35B-A3B -sm layer -ts 1.03,0.97 -ngl 99 -fa on \
     -ctk q8_0 -ctv q8_0 \
     -c $(( NP * CTX_PER_SEQ )) -np $NP -b 2048 -ub 512 $CB -cram $CRAM --ctx-checkpoints 2 $MM_ARGS \
     --jinja --temp 0.6 --top-p 0.95 --top-k 20 --host 0.0.0.0 --port $PORT
