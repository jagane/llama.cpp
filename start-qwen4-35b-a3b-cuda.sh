#!/bin/bash
# Qwen4-35B-A3B (qwen4exp, unsloth UD-Q4_K_M) on an RTX 5060 Ti 16GB + RTX 4060 Ti 16GB: one slot at the full 256K
# context, all weights and KV on the GPUs, prefill pipelined over the two GPUs. CUDA build in build-cuda/.
#
#   ./start-qwen4-35b-a3b-cuda.sh
#
# Memory (MiB used at startup, -ub 768, f16 KV):  5060 Ti 15235 / 16311     4060 Ti 15685 / 16380
#   weights ~10.9 GiB per GPU; the 11 GB per_layer_token_embd (PLE lookup table, 2nd GGUF shard) stays in host RAM
#   KV of the 10 dense (QSA) layers at 256K: 5 GiB f16 + 1.25 GiB indexer keys, split 5/5 layers
#
# Prefill = pipeline parallelism of -sm layer: the 5060 Ti runs layers 0-19 of ubatch N+1 while the 4060 Ti runs
# layers 20-39 of ubatch N. llama_decode does not sync when no logits are needed, so the pipeline also runs across
# the server's batches. Measured (250K-token prompt, nvidia-smi 200 ms samples, nsys):
#                                                   pp t/s (250K)   GPU busy 5060/4060   both busy
#   tuned (this script)                                   4112            92% / 96%            98%
#   same, -ts 19,21 (pipeline does not fit, falls back)   3696            83% / 93%            89%
#   pp8192 (llama-bench), before tuning                   3912 (2 GPUs both busy 23% of the time)
#   250K prefill takes ~61 s: ~4960 t/s over the first 70K tokens, ~3850 t/s at 140-200K depth.
# The settings, and why:
#   - CUDA_SCALE_LAUNCH_QUEUES=4x: prefill does not use CUDA graphs, a 768-token ubatch is ~2500 kernel launches.
#     With the default launch queue the one host thread blocked ~130 ms per ubatch in cudaLaunchKernel on a full
#     queue, and the other GPU starved. +18% prefill.
#   - CUDA_DEVICE_ORDER=PCI_BUS_ID: the CUDA default (FASTEST_FIRST) makes the 4060 Ti CUDA0. PCI order puts the
#     5060 Ti first; the 4060 Ti then holds the output head and the (unused) MTP layer.
#   - -ts 20,20: the only split where the pipeline-parallel compute buffers fit (21,19 and 19,21 run out of memory
#     and llama.cpp silently retries without the pipeline), and the most even one (GPUs 92% / 96% busy).
#   - -ub 768: pp8192 512 / 768 / 1024 / 1536 / 2048 -> 5358 / 5495 / 5467 / 5279 / 5078 t/s (q8_0 KV). Smaller
#     ubatches make a finer pipeline. At 256K f16 KV, 1024 does not fit with the pipeline.
#   - -ctk/-ctv f16: 250K prefill is the same as q8_0 (4100 vs 4109 t/s at -ub 1024), but decode at 250K depth is
#     2x faster (50.9 vs 24.4 t/s; the FA vec kernel dequantizes q8_0).
#   - -b 8192: fewer server round trips; with the async decode, b 1024 vs 8192 is within 1% in llama-bench.
# Not used, because they turn off the pipeline (src/llama-context.cpp, pipeline_parallel) or do not fit:
#   - --kv-offload-swa-only (dense KV in host memory): disables pipeline parallelism, and qwen4exp uses
#     llama_memory_hybrid_idx, which does not take that option yet. Not needed: all the KV fits on the GPUs.
#   - -ot / --n-cpu-moe: any tensor override disables pipeline parallelism.
#   - MTP speculation (--spec-type draft-mtp): its draft context (KV + ~1.1 GB compute) does not fit at 256K with
#     f16 KV, even at -ub 512, draft ubatch 128, q8_0 draft KV. With q8_0 main KV it would fit, but decode would be
#     ~1.4 x 24 t/s, below 51 t/s with f16 and no drafter.
# PLE table: -lzm off -lm none. The default --lazy-mode auto reads the rows of tensors > 4 GiB from disk on demand;
# here that is the 10.7 GiB per_layer_token_embd, looked up by n-gram hash at every token. The model is on a
# spinning disk (sdc), so decode waits on seeks whenever a row is not in the page cache: varied text (sampling)
# decoded at ~30 t/s, repetitive greedy text at ~70. -lzm off keeps the table resident; -lm none copies it into
# process memory (~11 GB RSS), where the page cache cannot evict it. Decode, short context, top-k 20 / temp 1:
#   -lzm auto 36.6 t/s, -lzm off 72.8 t/s, -lzm off -lm none 72.5 t/s.
#
# Knobs (environment variables):
#   CTX       context, tokens (default 262144)
#   UB        physical batch (default 768; 512 leaves ~380 MiB more room per GPU)
#   KV        f16 (default) | q8_0 (half the KV, half the decode speed at long context)
#   CONVS     conversations kept in the host prompt cache (default 2, ~6.4 GB each at 256K)
#   MODEL, PORT, BIN

CTX=${CTX:-262144}
UB=${UB:-768}
KV=${KV:-f16}
CONVS=${CONVS:-2}
PORT=${PORT:-8080}
HERE=$(cd "$(dirname "$0")" && pwd)
BIN=${BIN:-$HERE/build-cuda/bin/llama-server}
MODEL=${MODEL:-/home/jagane/data3/models/Qwen/Qwen4-35B-A3B/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf}

[ -x "$BIN" ] || { echo "error: $BIN not found; build with: cmake -B build-cuda -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES='89;120' && cmake --build build-cuda -j --target llama-server"; exit 1; }

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1}   # PCI 01:00.0 5060 Ti, 02:00.0 4060 Ti; the A400 (display) is out
export CUDA_SCALE_LAUNCH_QUEUES=4x

# -ts 20,20 assumes the 5060 Ti is first
GPUS=$(nvidia-smi --query-gpu=name --format=csv,noheader -i "$CUDA_VISIBLE_DEVICES" 2>/dev/null | tr '\n' ',')
case "$GPUS" in
  *5060*4060*) ;;
  *) echo "warning: expected the 5060 Ti then the 4060 Ti in PCI order, got: $GPUS" ;;
esac

# host prompt cache: a saved 256K conversation is its dense KV + indexer keys + recurrent state
# bytes per token per dense layer: K+V (2 x 2 heads x 256) + indexer row (raw | pooled key, 2 x 128)
case $KV in
  f16)  BPT=$(( 2048 + 512 )) ;;
  q8_0) BPT=$(( 1088 + 272 )) ;;
  *) echo "KV must be f16|q8_0"; exit 1 ;;
esac
PER_CONV_MIB=$(( CTX * 10 * BPT / 1048576 + 63 ))
CRAM=$(( CONVS * PER_CONV_MIB ))
[ $CRAM -lt 4096 ] && CRAM=4096

echo "qwen4 cuda: ctx=$CTX np=1 KV=$KV ub=$UB b=8192 ts=20,20 cache-ram=${CRAM}MiB gpus=$GPUS"
echo "  a 'retrying without pipeline parallelism' warning in the log means the pipeline did not fit (lower UB)"
exec $BIN -m $MODEL --alias Qwen4-35B-A3B -lzm off -lm none -sm layer -ts 20,20 -ngl 99 -fa on -fit off \
     -ctk $KV -ctv $KV -c $CTX -np 1 -b 8192 -ub $UB -cram $CRAM \
     --jinja --temp 1.0 --top-p 0.95 --top-k 20 --host 0.0.0.0 --port $PORT
