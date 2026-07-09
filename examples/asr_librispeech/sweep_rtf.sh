#!/bin/bash

# usage: bash sweep.sh <model_path> <dataset_name> <encoder_name> <decode_type> [use_lora] [sweep_mode]

# ---------------------- Configuration ----------------------
BASE_DIR="/data/zhengjie/research/SLAM-LLM"
datasets=("swbd" "hkust_wo_st" "magicdata" "librispeech")
encoder_names=("hubert" "whisper")

# GPU Configuration
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-"0,1,2,3"}
NUM_WORKERS_PER_DEVICE=1

# Command Line Arguments
MODEL_PATH=$1
DATASET_NAME=$2
ENCODER_NAME=$3
DECODE_TYPE=${4:-context} 
USE_LORA=${5:-false}
SWEEP_MODE=${6:-"context"} # [Modified] 'context' or 'hotwords'

# ---------------------- Sweep Parameters ----------------------
# 模式 1: Context Length Sweep (原有逻辑)
# CONTEXT_LENGTHS_LIST=(0 100 200 300 400 500)
# CONTEXT_LENGTHS_LIST=(0 100 200 300 400 500)
CONTEXT_LENGTHS_LIST=(0)

# 模式 2: Hotwords Number Sweep (新增逻辑)
HOTWORD_COUNTS_LIST=(100)

# ---------------------- Validation ----------------------
if [ -z "$MODEL_PATH" ] || [ -z "$DATASET_NAME" ] || [ -z "$ENCODER_NAME" ]; then
    echo "Usage: $0 MODEL_PATH DATASET_NAME ENCODER_NAME [DECODE_TYPE] [USE_LORA] [SWEEP_MODE]"
    echo "SWEEP_MODE: 'context' (default) or 'hotwords'"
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

# ---------------------- Setup Paths ----------------------
TEST_SET="test"
MANIFEST_DIR="${PWD}/datasets/${DATASET_NAME}"
# MANIFEST_PATH="${MANIFEST_DIR}/${TEST_SET}.jsonl"
MANIFEST_PATH="/data/zhengjie/datasets/asr/HKUST/data/audio/test_addnoise/manifests/test_snr10.jsonl"

# 定义基本的输出目录
if [ "$SWEEP_MODE" == "hotwords" ]; then
    SWEEP_ROOT_DIR="${MODEL_PATH}/sweep_hotwords_num_${TEST_SET}_snr10"
    ITER_ITEMS=("${HOTWORD_COUNTS_LIST[@]}")
    VARIABLE_NAME="Hotwords Num"
else
    SWEEP_ROOT_DIR="${MODEL_PATH}/sweep_context_length_${TEST_SET}_snr10"
    ITER_ITEMS=("${CONTEXT_LENGTHS_LIST[@]}")
    VARIABLE_NAME="Context Len"
fi

mkdir -p "${SWEEP_ROOT_DIR}"
SUMMARY_FILE="${SWEEP_ROOT_DIR}/rtf_summary.txt"

# Clear previous summary
echo "Sweep Summary (${SWEEP_MODE}) - $(date)" > "${SUMMARY_FILE}"
echo "Model: ${MODEL_PATH}" >> "${SUMMARY_FILE}"
echo "Dataset: ${DATASET_NAME}" >> "${SUMMARY_FILE}"
printf "%-15s | %-15s | %-15s | %-15s\n" "${VARIABLE_NAME}" "Audio Dur(s)" "Infer Time(s)" "RTF" >> "${SUMMARY_FILE}"
echo "---------------------------------------------------------------" >> "${SUMMARY_FILE}"

# ---------------------- Main Sweep Loop ----------------------
for ITEM in "${ITER_ITEMS[@]}"; do
    
    # --- 变量设置 ---
    LOAD_FILTERED_FLAG=""
    
    if [ "$SWEEP_MODE" == "hotwords" ]; then
        # Hotwords Mode
        HW_NUM=$ITEM
        CL=0 # [Fixed] Hotwords ablation 时固定 context length
        
        echo "========================================================"
        echo "Running sweep for Hotwords Num: ${HW_NUM} (Fixed CL=${CL})"
        echo "========================================================"
        
        CURRENT_OUTPUT_DIR="${SWEEP_ROOT_DIR}/hw_${HW_NUM}"
        
        # 动态构建 Hotwords Path
        # HOTWORDS_PATH="${MANIFEST_DIR}/filtered_manifests2/filtered_hotwords_wi_distractor${HW_NUM}.jsonl"
        HOTWORDS_PATH="${MANIFEST_DIR}/filtered_manifests_ch2.jsonl"
        
        # 强制开启 load_filtered_hotwords
        LOAD_FILTERED_FLAG="--load_filtered_hotwords"
        
        VAR_VAL=$HW_NUM

    else
        # Context Mode
        CL=$ITEM
        echo "========================================================"
        echo "Running sweep for Context Length: ${CL}"
        echo "========================================================"
        
        CURRENT_OUTPUT_DIR="${SWEEP_ROOT_DIR}/ctx_${CL}"
        
        # 默认 Hotwords Path
        HOTWORDS_PATH="${MANIFEST_DIR}/filtered_manifests_ch2.jsonl"
        
        # Context mode 默认不开启 filter load (或者按需添加逻辑)
        LOAD_FILTERED_FLAG="--load_filtered_hotwords"
        
        VAR_VAL=$CL
    fi

    mkdir -p "${CURRENT_OUTPUT_DIR}"
    OUTPUT_PATH="${CURRENT_OUTPUT_DIR}/${TEST_SET}"
    LOG_FILE="${CURRENT_OUTPUT_DIR}/decode.log"

    # Construct Command
    DECODE_CMD="python scripts/decode/decode_wi_rtf.py \
        --manifest_path ${MANIFEST_PATH} \
        --num_workers_per_device ${NUM_WORKERS_PER_DEVICE} \
        --ckpt_path ${MODEL_PATH} \
        --output_dir ${OUTPUT_PATH} \
        --encoder_type ${ENCODER_NAME} \
        --decode_type ${DECODE_TYPE} \
        --dataset ${DATASET_NAME} \
        --context_length ${CL}"

    # Add Optional Flags
    if [ "$USE_LORA" = "true" ]; then
        DECODE_CMD="${DECODE_CMD} --lora"
    fi

    if [ "$DECODE_TYPE" = "hotwords" ] || [ "$DECODE_TYPE" = "fusion" ]; then
        DECODE_CMD="${DECODE_CMD} --hotwords_path ${HOTWORDS_PATH}"
        
        # 添加 filtered hotwords flag (如果设置了)
        if [ -n "$LOAD_FILTERED_FLAG" ]; then
            DECODE_CMD="${DECODE_CMD} ${LOAD_FILTERED_FLAG}"
        fi
    fi

    # Run Decoding
    echo "Executing: ${DECODE_CMD}"
    eval "${DECODE_CMD}" 2>&1 | tee "${LOG_FILE}"

    # Extract RTF from log
    RTF_VAL=$(grep "Real-Time Factor (RTF):" "${LOG_FILE}" | awk '{print $4}')
    AUDIO_DUR=$(grep "Total Audio Duration:" "${LOG_FILE}" | awk '{print $4}')
    INFER_TIME=$(grep "Total Inference Time:" "${LOG_FILE}" | awk '{print $4}')

    if [ -z "$RTF_VAL" ]; then
        RTF_VAL="N/A"
    fi

    # Write to summary
    printf "%-15s | %-15s | %-15s | %-15s\n" "${VAR_VAL}" "${AUDIO_DUR}" "${INFER_TIME}" "${RTF_VAL}" >> "${SUMMARY_FILE}"
    
    echo "Finished sweep item ${VAR_VAL}. RTF: ${RTF_VAL}"
    echo ""
done

echo "========================================================"
echo "Sweep Completed (${SWEEP_MODE}). Summary:"
cat "${SUMMARY_FILE}"
echo "Summary saved to: ${SUMMARY_FILE}"
echo "========================================================"