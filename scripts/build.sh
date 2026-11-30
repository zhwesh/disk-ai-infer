#!/usr/bin/env bash
# 编译DeepSeek-V4.1-Flash-1017推理与验证程序。
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"

NVCC=${NVCC:-nvcc}
GXX=${GXX:-g++}
ARCH=${ARCH:-sm_89}
mkdir -p bin

build_nvcc() {
  local out=$1
  shift
  $NVCC -O3 -arch="$ARCH" -std=c++17 -I "$ROOT/src" -I "$ROOT/src/ops" \
    "$@" -o "$ROOT/bin/$out"
  echo "[build] $ROOT/bin/$out"
}

build_gxx() {
  local out=$1
  shift
  $GXX -std=c++17 -O2 -I "$ROOT/src" -I "$ROOT/src/ops" \
    "$@" -o "$ROOT/bin/$out"
  echo "[build] $ROOT/bin/$out"
}

CORE=(
  "$ROOT/src/core/gguf.cpp"
  "$ROOT/src/models/deepseek v4.1 flash/config.cpp"
  "$ROOT/src/models/deepseek v4.1 flash/embed.cpp"
  "$ROOT/src/models/deepseek v4.1 flash/linear.cpp"
  "$ROOT/src/models/deepseek v4.1 flash/layer.cpp"
  "$ROOT/src/models/deepseek v4.1 flash/gpu.cu"
  "$ROOT/src/models/deepseek v4.1 flash/attn.cu"
  "$ROOT/src/models/deepseek v4.1 flash/engram.cpp"
  "$ROOT/src/ops/iq_quant.cu"
)

RUNTIME=(
  "$ROOT/src/runtime/model.cpp"
  "$ROOT/src/runtime/sampler.cpp"
  "$ROOT/src/models/deepseek v4.1 flash/model.cpp"
  "$ROOT/src/models/deepseek v4.1 flash/template.cpp"
)

build_nvcc dsv41 \
  "$ROOT/src/app/main.cpp" \
  "${CORE[@]}" \
  "${RUNTIME[@]}" \
  "$ROOT/src/models/deepseek v4.1 flash/tokenizer.cpp"

build_nvcc dsv41-chat \
  "$ROOT/src/app/chat.cpp" \
  "${CORE[@]}" \
  "${RUNTIME[@]}" \
  "$ROOT/src/models/deepseek v4.1 flash/tokenizer.cpp" \
  -lreadline

build_gxx gguf-test \
  "$ROOT/src/core/gguf.cpp" \
  "$ROOT/tests/gguf_test.cpp"

build_nvcc dsv41-config-test \
  "$ROOT/src/core/gguf.cpp" \
  "$ROOT/src/models/deepseek v4.1 flash/config.cpp" \
  "$ROOT/tests/dsv41_config_test.cpp"

build_nvcc dsv41-tensor-test \
  "$ROOT/src/core/gguf.cpp" \
  "$ROOT/src/models/deepseek v4.1 flash/config.cpp" \
  "$ROOT/src/models/deepseek v4.1 flash/tensors.cpp" \
  "$ROOT/tests/dsv41_tensor_test.cpp"

build_gxx dump-tokenizer \
  "$ROOT/tools/dump_tokenizer.cpp" \
  "$ROOT/src/core/gguf.cpp"

build_gxx dsv41-tokenizer-test \
  "$ROOT/src/core/gguf.cpp" \
  "$ROOT/src/models/deepseek v4.1 flash/tokenizer.cpp" \
  "$ROOT/tests/dsv41_tokenizer_test.cpp"

build_nvcc dsv41-embed-test \
  "$ROOT/src/core/gguf.cpp" \
  "$ROOT/src/models/deepseek v4.1 flash/config.cpp" \
  "$ROOT/src/models/deepseek v4.1 flash/embed.cpp" \
  "$ROOT/src/ops/iq_quant.cu" \
  "$ROOT/tests/dsv41_embed_test.cu"

build_nvcc dsv41-output-bench \
  "$ROOT/src/core/gguf.cpp" \
  "$ROOT/src/models/deepseek v4.1 flash/config.cpp" \
  "$ROOT/src/models/deepseek v4.1 flash/linear.cpp" \
  "$ROOT/src/models/deepseek v4.1 flash/gpu.cu" \
  "$ROOT/src/models/deepseek v4.1 flash/attn.cu" \
  "$ROOT/src/ops/iq_quant.cu" \
  "$ROOT/tests/dsv41_output_bench.cpp"

build_nvcc dsv41-gpu-attn-test \
  "$ROOT/src/models/deepseek v4.1 flash/attn.cu" \
  "$ROOT/tests/dsv41_gpu_attn_test.cpp"

build_nvcc dsv41-qproj-test \
  "${CORE[@]}" \
  "$ROOT/tests/dsv41_qproj_test.cu"

build_nvcc dsv41-attn-test \
  "${CORE[@]}" \
  "$ROOT/tests/dsv41_attn_test.cu"

build_nvcc dsv41-layer-test \
  "${CORE[@]}" \
  "$ROOT/tests/dsv41_layer_test.cu"

build_nvcc dsv41-layer2-test \
  "${CORE[@]}" \
  "$ROOT/tests/dsv41_layer2_test.cpp"

build_nvcc dsv41-layers-test \
  "${CORE[@]}" \
  "$ROOT/tests/dsv41_layers_test.cpp"

build_nvcc dsv41-step-test \
  "${CORE[@]}" \
  "$ROOT/tests/dsv41_step_test.cpp"

build_nvcc dsv41-engram-test \
  "${CORE[@]}" \
  "$ROOT/tests/dsv41_engram_test.cu"

build_nvcc dsv41-forward-test \
  "${CORE[@]}" \
  "$ROOT/tests/dsv41_forward_test.cu"

build_nvcc dsv41-comp-test \
  "${CORE[@]}" \
  "$ROOT/tests/dsv41_comp_test.cpp"

build_nvcc dsv41-seq-test \
  "${CORE[@]}" \
  "$ROOT/tests/dsv41_seq_test.cpp"

build_nvcc dsv41-indexer-test \
  "${CORE[@]}" \
  "$ROOT/tests/dsv41_indexer_test.cpp"

LLAMA_CPP=${LLAMA_CPP:-/home/zws/program/ai infra/.toolchain/llama.cpp}
if [ -f "$LLAMA_CPP/build/bin/libggml-base.so" ]; then
  $NVCC -O3 -arch="$ARCH" -std=c++17 \
    -I "$ROOT/src" -I "$ROOT/src/ops" \
    -I "$LLAMA_CPP/ggml/include" -I "$LLAMA_CPP/ggml/src" \
    "$ROOT/tests/iq_test.cu" "$ROOT/src/ops/iq_quant.cu" "$ROOT/src/core/gguf.cpp" \
    -L "$LLAMA_CPP/build/bin" -lggml-base \
    -o "$ROOT/bin/iq-test"
  echo "[build] $ROOT/bin/iq-test (LD_LIBRARY_PATH=$LLAMA_CPP/build/bin)"
  $NVCC -O3 -arch="$ARCH" -std=c++17 \
    -I "$ROOT/src" -I "$ROOT/src/ops" \
    -I "$LLAMA_CPP/ggml/include" -I "$LLAMA_CPP/ggml/src" \
    "$ROOT/tests/iq_new_test.cu" "$ROOT/src/ops/iq_quant.cu" "$ROOT/src/core/gguf.cpp" \
    -L "$LLAMA_CPP/build/bin" -lggml-base \
    -o "$ROOT/bin/iq-new-test"
  echo "[build] $ROOT/bin/iq-new-test (LD_LIBRARY_PATH=$LLAMA_CPP/build/bin)"
else
  echo "[skip] $ROOT/bin/iq-test: llama.cpp libggml-base.so not found"
fi
