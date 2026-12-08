#!/bin/bash
# Qwen3.8-27B (Q4_K_M) on TWO Arc Pro B60s: 2 concurrent requests at the native 256K (262144) tokens each, with the
# mtp-Q8_0 drafter and all dense-attention KV on the GPUs. 2-GPU sibling of start-qwen38-1gpu.sh; fork build in
# build-rebased/ (branch dense-attn-kv-in-cpumem). Uses --kv-offload-swa-only: if a configuration does not fit, the dense
# layers that don't fit spill to host RAM (slow) instead of failing.
#
#   ./start-qwen38-2gpu.sh                    # 2 x 256K, MTP drafter, layer split balanced automatically (27,37)
#   SPEC=none ./start-qwen38-2gpu.sh          # 2 x 256K, no drafter: faster prefill, slower decode
#   NP=4 ./start-qwen38-2gpu.sh               # 4 x 256K, no drafter (the most that fits at 256K)
#   NP=1 ./start-qwen38-2gpu.sh               # 1 x 256K, MTP drafter
#   MODEL=.../Qwen3.8-27B-Q8_0.gguf SPEC=none ./start-qwen38-2gpu.sh   # Q8_0 weights, 2 x 256K
#
# Models in ~/models/ggml-org/Qwen3.8-27B-GGUF: Qwen3.8-27B-Q4_K_M.gguf and the mtp-Qwen3.8-27B-Q8_0.gguf drafter.
# Q4_K_M vs Q8_0, measured 2026-12-07: wikitext-2 PPL (512 ctx, 580 chunks) 6.9999 vs 6.9546 (+0.65%). With the same
# mtp-Q8_0 drafter, both accept ~70% of drafts and Q4_K_M decodes ~28% faster (44.7 vs 34.9 t/s, short context).
# Q4_K_M weights are ~8.7 GB per GPU (token_embd stays in host RAM), which leaves room for 256K contexts.
#
# MEASURED 2026-12-07 at 262144 per slot, q4_0 KV, all 16 dense layers on the GPUs; xpu-smi MiB (SYCL0 / SYCL1, of
# 24480), every slot filled to ~254-262K at once; greedy decoding:
#   NP=2 mtp  TS=27,37  startup 19298 / 19327, peak 19930 / 19647. Prefill 342 t/s per slot; decode 23.2 t/s with one
#                       slot active, 13.4 + 13.4 with both; ~76% of drafts accepted. (TS=1,1: 21196 / 17430)
#   NP=2 none TS=33,31  startup 16990 / 17149, peak 17310 / 17468. Prefill 518 t/s per slot; decode 12.3 t/s with one
#                       slot active, 8.8 + 8.8 with both.
#   NP=4 none TS=1,1    startup 23113 / 23814, peak 23325 / 24025. 4 x 260K prefill took 42 min in total (~400 t/s
#                       across the slots). NP=5 does not fit: each 256K slot adds ~2.3 GB of KV per GPU.
# With MTP, decode is 1.5-1.9x faster but prefill is 1.5x slower: a fresh 254K prompt costs ~4 min more, which ~6.5K
# output tokens win back. Multi-turn chats, where most of each prompt is already cached, favour MTP. At NP>2 x 256K the
# drafter (~5 GB at 256K, on SYCL0) does not fit, so SPEC defaults to none there.
# (The numbers above predate the tuning below.)
#
# TUNED 2026-12-07 (NP=2 mtp, TS=27,37, same 2 x ~254K test). The settings: oneDNN SDPA for prefill attention at any
# KV length (GGML_SYCL_FA_ONEDNN_MAX_KV=0), drafter KV in q4_0 (-ctkd/-ctvd), 4 draft tokens, and -b 8192.
#   startup = peak 20295 / 19539 MiB. Prefill of both slots 1027 s (was 1463 s; ~472 t/s per slot, was 342). Decode
#   28.1 t/s with one slot active (was 23.2), 17.8 + 16.9 with both (was 13.6 + 13.2); ~72% of drafts accepted.
#   - oneDNN at long KV: per 1024-token ubatch at 256K, 177 ms per layer vs 347 ms for the MKL path. The longest call
#     stays far under the xe 640 ms preempt timeout; no DEVICE_LOST seen. ONEDNN_MAX_KV=32768 restores the old cap.
#   - Draft length 4: verify = 5 tokens x 6 query heads per KV head = 30 rows, inside one 32-row tile of the DPAS FA
#     kernel. A 6-token verify (n-max 5) needs two passes over the KV. +14% decode at 128K, no change at 16K.
#   - -b 8192: after each batch, the drafter catch-up syncs both GPUs and drains the layer pipeline. Bigger batches
#     sync less often: MTP prefill +19% at 16K (the drafter's own GPU time is only ~30 ms per 1024 tokens).
#     Cost: while one slot prefills, the other slot's decode waits for a whole batch (BATCH=2048 for the old behaviour).
#
# Knobs (environment variables):
#   NP           parallel slots, 1-8 (default 2)
#   CTX_PER_SEQ  context per slot, tokens (default and max 262144 = the model's native context)
#   SPEC         mtp (default for NP<=2) | none (default for NP>2)
#   KVQ          fast (q4_0, default) | exact (q8_0)
#   TS           layer split SYCL0,SYCL1 (default: computed to balance VRAM, see below)
#   RESIDENT     dense layers kept on the GPUs (0-16, spread over both); default: as many as fit the estimate
#   ARRIVALS     staggered (default, -cb) | waves (-nocb)
#   CONVS        conversations to keep warm in the host prompt cache (default 2*NP)
#   BATCH        logical batch, tokens (default 8192 with SPEC=mtp, 2048 with none)
#   DRAFT_N      draft tokens per verify (default 4)
#   ONEDNN_MAX_KV  GGML_SYCL_FA_ONEDNN_MAX_KV (default 0 = oneDNN prefill attention at any KV length)
#   MODEL, MTP_MODEL, UB, PORT, FORCE=1 (skip the envelope checks)
source ~/working/intel/oneapi/setvars.sh >/dev/null 2>&1

NP=${NP:-2}
CTX_PER_SEQ=${CTX_PER_SEQ:-262144}
KVQ=${KVQ:-fast}
ARRIVALS=${ARRIVALS:-staggered}
CONVS=${CONVS:-$(( 2 * NP ))}
PORT=${PORT:-8080}
FORCE=${FORCE:-0}
HERE=$(cd "$(dirname "$0")" && pwd)
BIN=${BIN:-$HERE/build-rebased/bin/llama-server}
G=/home/jagane/models/ggml-org/Qwen3.8-27B-GGUF
MODEL=${MODEL:-$G/Qwen3.8-27B-Q4_K_M.gguf}
MTP_MODEL=${MTP_MODEL:-$G/mtp-Qwen3.8-27B-Q8_0.gguf}

if [ $NP -lt 1 ] || [ $NP -gt 8 ]; then echo "NP must be 1-8"; exit 1; fi
[ $NP -le 2 ] && SPEC=${SPEC:-mtp} || SPEC=${SPEC:-none}
case $SPEC in mtp|none) ;; *) echo "SPEC must be mtp|none"; exit 1 ;; esac
case $KVQ in
  fast)  CTK=q4_0; CTV=q4_0; BPT=1152 ;;   # bytes per token per dense layer (K+V)
  exact) CTK=q8_0; CTV=q8_0; BPT=2176 ;;
  *) echo "KVQ must be fast|exact"; exit 1 ;;
esac
case $ARRIVALS in
  staggered) CB="-cb" ;;
  waves)     CB="-nocb" ;;
  *) echo "ARRIVALS must be staggered|waves"; exit 1 ;;
esac
[ -z "$UB" ] && { [ $NP -le 2 ] && UB=1024 || UB=512; }
[ $SPEC = mtp ] && BATCH=${BATCH:-8192} || BATCH=${BATCH:-2048}
DRAFT_N=${DRAFT_N:-4}

[ -f "$MODEL" ] || { echo "error: $MODEL not found"; exit 1; }
[ $SPEC = mtp ] && [ ! -f "$MTP_MODEL" ] && { echo "error: $MTP_MODEL not found"; exit 1; }
if [ $CTX_PER_SEQ -gt 262144 ] && [ $FORCE != 1 ]; then
  echo "refusing: CTX_PER_SEQ=$CTX_PER_SEQ > 262144, the model's native context (FORCE=1 to try)"; exit 1
fi

SPEC_ARGS=""
[ $SPEC = mtp ] && SPEC_ARGS="-md $MTP_MODEL -devd SYCL0 --spec-type draft-mtp --spec-draft-n-max $DRAFT_N -ctkd $CTK -ctvd $CTV"

# --- VRAM envelope (ESTIMATED from the 1-GPU measurements, MiB of 24480 per GPU) ---
# The estimate runs ~1-2 GB below what xpu-smi shows (see MEASURED above) and BUDGET leaves ~1.9 GB for that.
# token_embd stays in host RAM; output.weight lands on SYCL1. Sizes read from the GGUF (Q8_0 sizes if that fails).
read EMBD_MIB HEAD_MIB < <(python3 -c "import sys; sys.path.insert(0, '$HERE/gguf-py'); from gguf import GGUFReader
s = {t.name: t.n_bytes >> 20 for t in GGUFReader(sys.argv[1]).tensors}; print(s['token_embd.weight'], s['output.weight'])" \
  "$MODEL" 2>/dev/null)
[ -z "$HEAD_MIB" ] && { EMBD_MIB=1288; HEAD_MIB=1288; }
MODEL_MIB=$(( $(stat -c %s "$MODEL") / 1048576 ))
W_GPU=$(( (MODEL_MIB - EMBD_MIB) / 2 ))
W_LAYER=$(( (MODEL_MIB - EMBD_MIB - HEAD_MIB) / 64 ))   # 64 layers; every 4th (3, 7, ..., 63) is dense attention
# Non-weight overhead per GPU, from the 1-GPU startup measurements (BASE - model size) with no drafter:
# NP=1 q4_0 1650 / q8_0 1987; each extra slot +976 (q4_0) / +1314 (q8_0). Includes the 3 staging buffers
# (NP*CTX_PER_SEQ*BPT each), measured at 114688/slot; they scale with the context.
case $CTK in q4_0) OVH=$(( 1650 + (NP - 1) * 976 )) ;; q8_0) OVH=$(( 1987 + (NP - 1) * 1314 )) ;; esac
OVH=$(( OVH + 3 * NP * (CTX_PER_SEQ - 114688) * BPT / 1048576 ))
# MTP drafter, on SYCL0: measured +1822 (NP=1) / +2283 (NP=2) with the Q4_0 drafter (1602 MiB file), plus the file
# size difference, plus its own KV (1 layer, sized as f16: 4 KiB/token), which scales with the context. With the
# q4_0 drafter KV, MTP_EXTRA below corrects the total to the measured value.
MTP_MIB=0
if [ $SPEC = mtp ]; then
  MTP_MIB=$(( 1822 + (NP - 1) * 461 + $(stat -c %s "$MTP_MODEL") / 1048576 - 1602 ))
  MTP_MIB=$(( MTP_MIB + NP * (CTX_PER_SEQ - 114688) * 4096 / 1048576 ))
fi
# Measured: with the tuned settings (q4_0 drafter KV, oneDNN uncapped) SYCL0 starts ~1000 MiB above this estimate; the
# cause is not isolated. It is left out of MTP_MIB so the layer split stays the measured 27,37.
MTP_EXTRA=0
[ $SPEC = mtp ] && MTP_EXTRA=1000
GPU0=$(( W_GPU + OVH + MTP_MIB + MTP_EXTRA ))
GPU1=$(( W_GPU + OVH ))
BUDGET=22528
WORST=$(( GPU0 > GPU1 ? GPU0 : GPU1 ))
if [ $WORST -gt $BUDGET ] && [ $FORCE != 1 ]; then
  echo "refusing: NP=$NP SPEC=$SPEC KV=$CTK is estimated at ~$GPU0 / $GPU1 MiB per GPU, over the $BUDGET MiB budget (FORCE=1 to try)"; exit 1
fi

# Resident dense layers, spread evenly over the 16 (8 per GPU); each costs NP*CTX_PER_SEQ*BPT on its GPU. Once 5 fit
# on a GPU, all 8 do (its 3 staging buffers go away) -> all 16. Sized from the worse GPU, before balancing.
LAYER_MIB=$(( NP * CTX_PER_SEQ * BPT / 1048576 + 1 ))
if [ -z "$RESIDENT" ]; then
  PER_GPU=$(( (BUDGET - WORST) / LAYER_MIB ))
  [ $PER_GPU -lt 0 ] && PER_GPU=0
  RESIDENT=$(( 2 * PER_GPU ))
  [ $PER_GPU -ge 5 ] && RESIDENT=16
fi
[ $RESIDENT -gt 16 ] && RESIDENT=16
export LLAMA_KVOS_RESIDENT=$RESIDENT

# --- Layer split: move whole layers to even out VRAM ---
# Measured with no drafter at TS=1,1, SYCL1 runs ~700 MiB above SYCL0 (output head on SYCL1, offset by ~590 MiB of
# other buffers on SYCL0). The drafter adds MTP_MIB to SYCL0. An average layer costs its weights plus 1/4 of a resident
# dense layer's KV. Matches the measured best splits: NP=2 mtp -> 27,37; NP=2 none -> 33,31.
if [ -z "$TS" ]; then
  D=$(( MTP_MIB - 700 ))                              # SYCL0 minus SYCL1 at an even split
  PER=$(( W_LAYER + (RESIDENT == 16 ? LAYER_MIB / 4 : 0) ))
  if [ $D -ge 0 ]; then K=$(( (D + PER) / (2 * PER) )); else K=$(( -((-D + PER) / (2 * PER)) )); fi
  [ $K -gt 16 ] && K=16; [ $K -lt -16 ] && K=-16
  TS="$(( 32 - K )),$(( 32 + K ))"
else
  K=0   # hand-set TS: estimates below assume an even split
fi
GPU0=$(( GPU0 - K * PER )); GPU1=$(( GPU1 + K * PER + 700 ))   # for the printed estimate only

# Host prompt cache: one saved conversation = its dense KV (16 layers) + recurrent state (~150 MB), capped at 16 GiB.
# Host RAM also holds the pinned KV of any non-resident layers.
PER_CONV_MIB=$(( CTX_PER_SEQ * 16 * BPT / 1048576 + 150 ))
CRAM=$(( CONVS * PER_CONV_MIB ))
[ $CRAM -gt 16384 ] && CRAM=16384
[ $CRAM -lt 4096 ] && CRAM=4096
HOST_KV=$(( (16 - RESIDENT) * LAYER_MIB ))
AVAIL=$(( $(awk '/MemAvailable/ {print $2}' /proc/meminfo) / 1024 ))
if [ $(( HOST_KV + CRAM )) -gt $AVAIL ]; then
  echo "warning: host KV ${HOST_KV} MiB + prompt cache ${CRAM} MiB > ${AVAIL} MiB available RAM (lower CONVS, NP or CTX_PER_SEQ)"
fi

# Build checks. Copy queue: needs the event-record fix (commit 2eaa7744f); without it the copies race the attention.
[ "${IN_ORDER_COPIES:-0}" = 1 ] && export GGML_SCHED_PREFETCH_SYNC=1
if ! grep -q 'ext_oneapi_submit_barrier()));' "$HERE/ggml/src/ggml-sycl/ggml-sycl.cpp" 2>/dev/null || \
   [ "$(dirname "$BIN")/libggml-sycl.so" -ot "$HERE/ggml/src/ggml-sycl/ggml-sycl.cpp" ]; then
  echo "warning: $BIN may predate the copy-queue fix; forcing in-order copies"; export GGML_SCHED_PREFETCH_SYNC=1
fi
# Speculation needs the SYCL gated-delta-net replay (upstream e89795bf7); without it every recurrent layer runs on the CPU.
if [ $SPEC != none ] && { ! grep -q 'gdn_replay' "$HERE/ggml/src/ggml-sycl/gated_delta_net.cpp" 2>/dev/null || \
   [ "$(dirname "$BIN")/libggml-sycl.so" -ot "$HERE/ggml/src/ggml-sycl/gated_delta_net.cpp" ]; }; then
  echo "warning: $BIN may lack the SYCL GDN replay kernel: with SPEC=$SPEC the recurrent layers would run on the CPU (3x slower prefill)"
fi

# same SYCL settings as the 1-GPU launcher
export GGML_SYCL_ENABLE_GRAPH=${GGML_SYCL_ENABLE_GRAPH:-0}
export GGML_SYCL_XMX_MAX_COLS=160
export GGML_SYCL_HOST_PINNED_MEM_2G=1
export GGML_SYCL_FA_ONEDNN_MAX_KV=${ONEDNN_MAX_KV:-0}   # 0: oneDNN SDPA for prefill attention at any KV length, see TUNED

RES0=$(( (RESIDENT + 1) / 2 )); RES1=$(( RESIDENT / 2 ))
echo "qwen3.8 2gpu: NP=$NP ctx/slot=$CTX_PER_SEQ KV=$CTK/$CTV spec=$SPEC resident=$RESIDENT/16 ub=$UB b=$BATCH ts=$TS arrivals=$ARRIVALS host-kv=${HOST_KV}MiB cache-ram=${CRAM}MiB model=$(basename $MODEL)"
echo "  est. startup VRAM (runs ~1-2 GB low): SYCL0 ~$(( GPU0 + RES0 * LAYER_MIB - (RES0 >= 8 ? 3 * LAYER_MIB : 0) )) MiB, SYCL1 ~$(( GPU1 + RES1 * LAYER_MIB - (RES1 >= 8 ? 3 * LAYER_MIB : 0) )) MiB"
exec $BIN -m $MODEL --alias Qwen3.8-27B -sm layer -ts $TS -ngl 99 -fa on \
     --kv-offload-swa-only -ctk $CTK -ctv $CTV \
     -c $(( NP * CTX_PER_SEQ )) -np $NP -b $BATCH -ub $UB $CB -cram $CRAM $SPEC_ARGS \
     --jinja --temp 1.0 --top-p 0.95 --top-k 20 --host 0.0.0.0 --port $PORT
