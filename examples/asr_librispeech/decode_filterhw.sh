#!/bin/bash

# usage: bash decode.sh <model_path> <dataset_name> <encoder_name> <decode_type>

# --- 基础配置 ---
datasets=("swbd" "hkust_wo_st" "magicdata" "hkust_longseg" "magicdata_longseg")
encoder_names=("hubert" "whisper")

# --- GPU配置 ---
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-"0,1,2,3"}
NUM_WORKERS_PER_DEVICE=1

# --- 命令行参数输入 ---
MODEL_PATH=$1
DATASET_NAME=$2
ENCODER_NAME=$3
DECODE_TYPE=${4:-base}
USE_LORA=${5:-false}
LOAD_FILTERED_HOTWORDS=${6:-false}

# --- 参数检查 ---
if [ -z "$MODEL_PATH" ] || [ -z "$DATASET_NAME" ] || [ -z "$ENCODER_NAME" ]; then
    echo "Usage: $0 MODEL_PATH DATASET_NAME ENCODER_NAME [DECODE_TYPE] [USE_LORA] [LOAD_FILTERED_HOTWORDS]"
    exit 1
fi
if [[ ! " ${datasets[@]} " =~ " ${DATASET_NAME} " ]]; then
    echo "Error: ${DATASET_NAME} is not in the specified datasets: ${datasets[@]}"
    exit 1
fi
if [[ ! " ${encoder_names[@]} " =~ " ${ENCODER_NAME} " ]]; then
    echo "Error: ${ENCODER_NAME} is not in the specified encoders: ${encoder_names[@]}"
    exit 1
fi

# --- 路径配置 ---
TEST_SET="test"
MANIFEST_DIR="${PWD}/datasets/${DATASET_NAME}"
MANIFEST_PATH="${MANIFEST_DIR}/${TEST_SET}.jsonl"
# MANIFEST_PATH="${MANIFEST_DIR}/temp_${TEST_SET}.jsonl"
HOTWORDS_PATH="${MANIFEST_DIR}/hotwords_wo_freq.txt"

OUTPUT_DIR="${MODEL_PATH}/decode_${TEST_SET}"
mkdir -p "${OUTPUT_DIR}"
OUTPUT_PATH="${OUTPUT_DIR}/${TEST_SET}"
LOG_FILE="${OUTPUT_DIR}/decode.log"


# ==========================================================
#               >>>>> 核心修改部分 <<<<<
# ==========================================================

# 1. 使用数组构建命令，每个参数都是独立的元素
DECODE_CMD=(
    python scripts/decode/decode_filter_hotwords.py
    --manifest_path "$MANIFEST_PATH"
    --num_workers_per_device "$NUM_WORKERS_PER_DEVICE"
    --ckpt_path "$MODEL_PATH"
    --output_dir "$OUTPUT_PATH"
    --encoder_type "$ENCODER_NAME"
    --decode_type "$DECODE_TYPE"
    --dataset "$DATASET_NAME"
)

# --- 保留您用于检索解码的备注 (不做任何改动) ---
# DECODE_CMD="python scripts/decode/decode_retrieve.py \
#     --manifest_path ${MANIFEST_PATH} \
#     --num_workers_per_device ${NUM_WORKERS_PER_DEVICE} \
#     --ckpt_path ${MODEL_PATH} \
#     --output_dir ${OUTPUT_PATH} \
#     --encoder_type ${ENCODER_NAME} \
#     --decode_type ${DECODE_TYPE} \
#     --dataset ${DATASET_NAME} \
#     --use_retrieval \
#     --pooling_strategy max \
#     --top_k 10 \
# "
# --- 备注结束 ---


# --- 根据条件动态添加参数 ---
if [ "$LOAD_FILTERED_HOTWORDS" = "true" ]; then
    echo "Loading filtered hotwords from JSON"
    HOTWORDS_PATH="$MANIFEST_DIR/pyaug_filtered_hotwords.jsonl"
    # 新增: 正确地将 --load_filtered_hotwords 添加到命令数组中
    DECODE_CMD+=("--load_filtered_hotwords")
fi

if [ "$USE_LORA" = "true" ]; then
    DECODE_CMD+=("--lora")
fi

if [[ "$DECODE_TYPE" == "hotwords" || "$DECODE_TYPE" == "fusion" ]]; then
    DECODE_CMD+=("--hotwords_path" "$HOTWORDS_PATH")
    echo "decode type: ${DECODE_TYPE}, hotwords_path: ${HOTWORDS_PATH}"
fi


# 2. 使用 "${DECODE_CMD[@]}" 语法来正确地执行命令
echo "Running decode command: ${DECODE_CMD[@]}"
"${DECODE_CMD[@]}" 2>&1 | tee "${LOG_FILE}"

# ==========================================================

# --- 计算BWER ---
echo "Calculating bwer..."
DECODE_RESULT_PATH="${OUTPUT_PATH}_decode.txt"
GT_PATH="${MANIFEST_DIR}/test_gt"
BWER_HOTWORDS_PATH="${MANIFEST_DIR}/hotwords_wo_freq.txt"

# 检查解码结果文件是否存在
if [ ! -f "$DECODE_RESULT_PATH" ]; then
    echo "Error: Decode result file not found at $DECODE_RESULT_PATH"
    exit 1
fi

GT_PATH="${MANIFEST_DIR}/test_gt"
python local/cal_bwer.py \
    "$DECODE_RESULT_PATH" \
    "$BWER_HOTWORDS_PATH" \
    "$GT_PATH" | tee "${OUTPUT_DIR}/bwer.txt"