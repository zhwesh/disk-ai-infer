#!/usr/bin/env bash
# 读取 configs/chat.conf，按需编译并启动终端对话。
set -euo pipefail

ROOT=$(cd "$(dirname "$0")" && pwd)
BIN="$ROOT/bin/dsv41-chat"
CONFIG=${DSV41_CHAT_CONFIG:-"$ROOT/configs/chat.conf"}

usage() {
    cat <<'HELP'
用法: ./chat.sh

配置: configs/chat.conf
  CHAT_MAX_NEW       单轮最大生成token数
  CHAT_MAX_CONTEXT   上下文上限
  CHAT_MODE          plain、special 或 instruction
  CHAT_SYSTEM        system提示，留空表示不发送
  CHAT_TEMP          采样温度
  CHAT_TOP_P         top-p阈值
  GPU_MB 等          显存缓存容量，单位MB

命令:
  /help              显示对话内帮助
  /reset             清空上下文
  /exit              退出
HELP
}

case "${1:-}" in
    -h|--help)
        usage
        exit 0
        ;;
    "")
        ;;
    *)
        printf '该程序不接受命令行参数，请修改 %s。\n' "$CONFIG" >&2
        usage >&2
        exit 2
        ;;
esac

if [[ ! -r "$CONFIG" ]]; then
    printf '配置文件不可读: %s\n' "$CONFIG" >&2
    exit 1
fi
# shellcheck disable=SC1090
source "$CONFIG"

: "${CHAT_MAX_NEW:=64}"
: "${CHAT_MAX_CONTEXT:=4096}"
: "${CHAT_MODE:=special}"
: "${CHAT_SYSTEM:=}"
: "${CHAT_THINK:=0}"
: "${GPU_ENABLED:=1}"
: "${GPU_MB:=5120}"
: "${ATTN_MB:=3584}"
: "${TENSOR_MB:=1024}"
: "${OUTPUT_MB:=512}"
: "${ENGRAM_MB:=256}"
: "${CHAT_DEBUG:=0}"
: "${CHAT_TEMP:=0.0}"
: "${CHAT_TOP_P:=1.0}"
: "${CHAT_REP:=1.15}"
: "${CHAT_REP_WINDOW:=64}"

export DSV41_CHAT_MAX="$CHAT_MAX_NEW"
export DSV41_CHAT_CTX="$CHAT_MAX_CONTEXT"
export DSV41_CHAT_SYSTEM="$CHAT_SYSTEM"
export DSV41_CHAT_TEMP="$CHAT_TEMP"
export DSV41_CHAT_TOP_P="$CHAT_TOP_P"
export DSV41_CHAT_REP="$CHAT_REP"
export DSV41_CHAT_REP_WINDOW="$CHAT_REP_WINDOW"
export DSV41_GPU_MB="$GPU_MB"
export DSV41_ATTN_MB="$ATTN_MB"
export DSV41_TENSOR_MB="$TENSOR_MB"
export DSV41_OUTPUT_MB="$OUTPUT_MB"
export DSV41_ENGRAM_MB="$ENGRAM_MB"

case "$CHAT_MODE" in
    special)
        export DSV41_CHAT_SPECIAL=1
        unset DSV41_CHAT_PLAIN
        unset DSV41_CHAT_INSTRUCTION
        ;;
    instruction)
        export DSV41_CHAT_INSTRUCTION=1
        unset DSV41_CHAT_SPECIAL
        unset DSV41_CHAT_PLAIN
        ;;
    *)
        export DSV41_CHAT_PLAIN=1
        unset DSV41_CHAT_SPECIAL
        unset DSV41_CHAT_INSTRUCTION
        ;;
esac
export DSV41_CHAT_PRIMER="${CHAT_PRIMER:-}"
if [[ "$CHAT_THINK" == "1" ]]; then
    export DSV41_CHAT_THINK=1
else
    unset DSV41_CHAT_THINK
fi
if [[ "$GPU_ENABLED" == "1" ]]; then
    unset DSV41_CPU
else
    export DSV41_CPU=1
fi
if [[ "$CHAT_DEBUG" == "1" ]]; then
    export DSV41_CHAT_DEBUG=1
else
    unset DSV41_CHAT_DEBUG
fi

if [[ "$ENGRAM" != "-" && ! -r "$ENGRAM" ]]; then
    printf 'Engram文件不可读: %s\n' "$ENGRAM" >&2
    exit 1
fi
if [[ ! -r "$FIRST_SHARD" ]]; then
    printf '首分片不可读: %s\n' "$FIRST_SHARD" >&2
    exit 1
fi

NEED_BUILD=0
if [[ ! -x "$BIN" ]]; then
    NEED_BUILD=1
elif [[ -n "$(find "$ROOT/src" "$ROOT/scripts/build.sh" -type f -newer "$BIN" -print -quit)" ]]; then
    NEED_BUILD=1
fi

if (( NEED_BUILD )); then
    printf '检测到源码或构建脚本更新，开始编译。\n' >&2
    "$ROOT/scripts/build.sh"
fi

if [[ ! -x "$BIN" ]]; then
    printf '编译产物不存在: %s\n' "$BIN" >&2
    exit 1
fi

exec "$BIN" "$FIRST_SHARD" "$ENGRAM"
