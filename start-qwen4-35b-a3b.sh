#!/bin/bash
# Qwen4-35B-A3B (qwen4exp, Q4_K_M, 30.6 GiB) on TWO Arc Pro B60s: 112K tokens per request, as many concurrent
# requests as fit (14), all KV on the GPUs, image input. Fork build in build-rebased/ (branch dense-attn-kv-in-cpumem).
# Derived from start-ornith-2gpu.sh; the weights are ~5.5 GB per GPU larger than Ornith's, which costs 2 slots.
#
#   ./start-qwen4-35b-a3b.sh          # 14 slots x 112K
#
# LLAMA_UBATCH_MAX_SEQS=4 puts at most 4 sequences in a ubatch, so the worst-case flash-attention scratch is reserved
# for 4 streams instead of all slots. At 14 slots the pipeline-parallel compute buffer does not fit: llama.cpp would
# try it, log allocation errors and retry without pipeline parallelism. -ot 'token_embd\.weight=CPU' skips that
# attempt (any tensor override disables pipeline parallelism, src/llama-context.cpp) and moves nothing, as the token
# embeddings are on the CPU already.
# --kv-offload-swa-only has no effect on this model yet: qwen4exp uses llama_memory_hybrid_idx, which the branch's
# host-KV path does not cover.
#
# Knobs (environment variables):
#   NP           parallel slots, 1-14 (default 14)
#   CTX_PER_SEQ  context per slot, tokens (default 114688 = 112K)
#   IMAGE        1 (default: vision projector on SYCL1) | 0
#   ARRIVALS     staggered (default, -cb) | waves (-nocb)
#   CONVS        conversations kept warm in the host prompt cache (default NP; ~1.3 GB each)
#   TS           tensor split across the two GPUs (default 1,1)
#   MODEL, PORT, FORCE=1 (skip the envelope check)
# Fixed: q8_0 KV (quality floor, see the 1-GPU launcher), no speculation: MTP needs ~6 GB at 12+ slots (its KV and
# compute buffers), i.e. the room of ~5 slots.
source ~/working/intel/oneapi/setvars.sh >/dev/null 2>&1

NP=${NP:-14}
CTX_PER_SEQ=${CTX_PER_SEQ:-114688}
IMAGE=${IMAGE:-1}
ARRIVALS=${ARRIVALS:-staggered}
CONVS=${CONVS:-$NP}
PORT=${PORT:-8080}
TS=${TS:-1,1}
FORCE=${FORCE:-0}
HERE=$(cd "$(dirname "$0")" && pwd)
BIN=${BIN:-$HERE/build-rebased/bin/llama-server}
MODEL=${MODEL:-/home/jagane/models/qwen/ggml-org/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf}
MMPROJ=/home/jagane/models/qwen/ggml-org/mmproj-Qwen4-35B-A3B-Q8_0.gguf

# VRAM envelope (xpu-smi, MiB of 24480 per GPU), vision on SYCL1, 114688/slot, -ub 512, cap 4, all slots busy at once
# (13 x 18K-token prompts + 1 image request):
#   14 slots, -ts 1,1:       peak 23754 / 24074
#   14 slots, -ts 1.03,0.97: peak 24269 / 23560
#   15 slots: does not load (compute buffer: cannot allocate 2020 MiB on SYCL0)
if [ $NP -lt 1 ] || [ $NP -gt 14 ]; then echo "NP must be 1-14 (14 is the measured maximum)"; exit 1; fi
if [ $CTX_PER_SEQ -gt 114688 ] && [ $FORCE != 1 ]; then
  echo "refusing: CTX_PER_SEQ=$CTX_PER_SEQ > 114688, the envelope was measured at 114688 (FORCE=1 to try)"; exit 1
fi
if ! grep -q 'LLAMA_UBATCH_MAX_SEQS' "$HERE/src/llama-context.cpp" 2>/dev/null; then
  echo "refusing: this tree lacks LLAMA_UBATCH_MAX_SEQS; 14 slots would not fit (FORCE=1 to try)"; [ $FORCE = 1 ] || exit 1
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

# Decode speed (Q4_K_M, 2 GPUs, server, 200-300 token generations; t/s per request / all requests together):
#                                              1 request   4 at once   8 at once   14 at once
#   before the small-k mul_mat kernel, oneDNN on     2.9          75          75          72
#   before the small-k mul_mat kernel, oneDNN off  6.7-7.0        71          70          68
#   with it, oneDNN on, graph on (default)          ~34           77          86          76
# The PLE depthwise conv (im2col + mul_mat, k=4 x 8192 batches) used to run one library GEMM per batch, 90-350 ms
# of host time per token; the SYCL small-k kernel (ggml_sycl_mul_mat_small_k) does it in one launch. With that gone
# oneDNN no longer costs single-sequence decode and its GEMMs keep prompt processing fastest (llama-bench pp512
# ~1550 t/s vs ~1050-1400 with it off). Passive OpenMP stops 8 idle threads spinning.
export GGML_SYCL_ENABLE_DNN=${GGML_SYCL_ENABLE_DNN:-1}
export OMP_WAIT_POLICY=${OMP_WAIT_POLICY:-PASSIVE}
export GGML_SYCL_ENABLE_GRAPH=${GGML_SYCL_ENABLE_GRAPH:-1}
export GGML_SYCL_XMX_MAX_COLS=160
export GGML_SYCL_HOST_PINNED_MEM_2G=1
export GGML_SYCL_FA_ONEDNN_MAX_KV=32768

echo "qwen4 2gpu: NP=$NP ctx/slot=$CTX_PER_SEQ KV=q8_0 (GPUs) seqs/ubatch=4 image=$IMAGE arrivals=$ARRIVALS cache-ram=${CRAM}MiB"
exec $BIN -m $MODEL --alias Qwen4-35B-A3B -sm layer -ts $TS -ngl 99 -fa on \
     -ot 'token_embd\.weight=CPU' \
     -ctk q8_0 -ctv q8_0 \
     -c $(( NP * CTX_PER_SEQ )) -np $NP -b 2048 -ub 512 $CB -cram $CRAM --ctx-checkpoints 2 $MM_ARGS \
     --jinja --temp 0.6 --top-p 0.95 --top-k 20 --host 0.0.0.0 --port $PORT
