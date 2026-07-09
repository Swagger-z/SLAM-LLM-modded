#!/bin/bash

# usage: bash decode.sh <model_path> <dataset_name> <encoder_name> <decode_type>


# 基础配置
BASE_DIR="/data/zhengjie/research/SLAM-LLM"
datasets=("swbd" "hkust_wo_st" "magicdata" "librispeech")
encoder_names=("hubert" "whisper")

# GPU配置
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-"0,1,2,3"}
NUM_WORKERS_PER_DEVICE=1

# 命令行参数输入
MODEL_PATH=$1
DATASET_NAME=$2
ENCODER_NAME=$3
DECODE_TYPE=${4:-base}  # 默认为base
USE_LORA=${5:-false}    # 修改这里：默认为false


# 检查必要参数
if [ -z "$MODEL_PATH" ] || [ -z "$DATASET_NAME" ] || [ -z "$ENCODER_NAME" ]; then
    echo "Usage: $0 MODEL_PATH DATASET_NAME ENCODER_NAME [DECODE_TYPE] [USE_LORA]"
    exit 1
fi

# 检查DATASET_NAME是否在指定数据集中
if [[ ! " ${datasets[@]} " =~ " ${DATASET_NAME} " ]]; then
    echo "Error: ${DATASET_NAME} is not in the specified datasets: ${datasets[@]}"
    exit 1
fi

# 检查ENCODER_NAME是否在指定编码器中
if [[ ! " ${encoder_names[@]} " =~ " ${ENCODER_NAME} " ]]; then
    echo "Error: ${ENCODER_NAME} is not in the specified encoders: ${encoder_names[@]}"
    exit 1
fi

# 数据集和热词配置
TEST_SET="test"
MANIFEST_DIR="${PWD}/datasets/${DATASET_NAME}"
HOTWORDS_PATH="${MANIFEST_DIR}/hotwords_wo_freq.txt"
# MANIFEST_PATH="${MANIFEST_DIR}/${TEST_SET}.jsonl"
# MANIFEST_PATH="${MANIFEST_DIR}/temp.jsonl"
MANIFEST_PATH="/data/zhengjie/datasets/asr/HKUST/data/audio/test_addnoise/manifests/test_snr5.jsonl"

# 构建输出路径
OUTPUT_DIR="${MODEL_PATH}/decode_${TEST_SET}"
mkdir -p "${OUTPUT_DIR}"
OUTPUT_PATH="${OUTPUT_DIR}/${TEST_SET}"
LOG_FILE="${OUTPUT_DIR}/decode.log"

# 构建decode命令
DECODE_CMD="python scripts/decode/decode.py \
    --manifest_path ${MANIFEST_PATH} \
    --num_workers_per_device ${NUM_WORKERS_PER_DEVICE} \
    --ckpt_path ${MODEL_PATH} \
    --output_dir ${OUTPUT_PATH} \
    --encoder_type ${ENCODER_NAME} \
    --decode_type ${DECODE_TYPE} \
    --dataset ${DATASET_NAME}"

# 根据USE_LORA添加lora参数
if [ "$USE_LORA" = "true" ]; then
    DECODE_CMD="${DECODE_CMD} --lora"
fi

# 根据decode_type添加hotwords_path
if [ "$DECODE_TYPE" = "hotwords" ] || [ "$DECODE_TYPE" = "fusion" ]; then
    DECODE_CMD="${DECODE_CMD} --hotwords_path ${HOTWORDS_PATH}"
    echo "decode type: ${DECODE_TYPE}, hotwords_path: ${HOTWORDS_PATH}"
fi


# 执行解码
echo "Running decode command: ${DECODE_CMD}"
eval "${DECODE_CMD}" 2>&1 | tee "${LOG_FILE}"
