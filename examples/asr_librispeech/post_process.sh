#!/bin/bash
set -e
set -u

echo "🚀 Starting ASR post-processing script..."

# --- 1. 配置路径 ---

# Python脚本的路径
PYTHON_SCRIPT="/data/zhengjie/research/SLAM-LLM/examples/asr_librispeech/local/optimized_atpc_process.py"

# 数据文件路径 (与Python脚本中的默认值保持一致)
MATRIX_PATH="/data/zhengjie/research/SLAM-LLM/examples/asr_librispeech/datasets/aishell/atpc/similarity_matrix.pt"
CHAR_LIST_PATH="/data/zhengjie/research/SLAM-LLM/examples/asr_librispeech/datasets/aishell/atpc/cha.pkl"
HOTWORDS_PATH="/data/zhengjie/research/SLAM-LLM/examples/asr_librispeech/datasets/aishell/hotwords_161.txt"

# 输入和输出文件路径
# 注意：这是原始ASR结果文件，需要你提供
INPUT_FILE="/data/zhengjie/research/SLAM-LLM/models/SLAM-CoT-ASR/Qwen2-7b-aishellner-linear-hubertlarge-finetune-stage3-lora-sequenceoutput-from-scratch-20250210/asr_epoch_4_step_2741/decode_test_rp1_beam4_wi_stopcriteria"

# 创建一个目录来存放输出结果
OUTPUT_DIR="/data/zhengjie/research/SLAM-LLM/models/SLAM-CoT-ASR/Qwen2-7b-aishellner-linear-hubertlarge-finetune-stage3-lora-sequenceoutput-from-scratch-20250210/asr_epoch_4_step_2741/atpc_processed_output"
mkdir -p "$OUTPUT_DIR"

OUTPUT_FILE_NER="${OUTPUT_DIR}/decode_test_processed_ner_mode.txt"
OUTPUT_FILE_GLOBAL="${OUTPUT_DIR}/decode_test_processed_global_mode.txt"


# --- 2. 检查Python脚本是否存在 ---
if [ ! -f "$PYTHON_SCRIPT" ]; then
    echo "❌ Error: Python script '$PYTHON_SCRIPT' not found. Make sure it's in the same directory."
    exit 1
fi

echo "✅ Paths configured. Starting processing..."
echo ""


# --- 3. 运行 NER 模式 ---
# echo "🔬 Running post-processing in NER mode..."

# python "$PYTHON_SCRIPT" \
#     --matrix_path "$MATRIX_PATH" \
#     --char_list_path "$CHAR_LIST_PATH" \
#     --hotwords_path "$HOTWORDS_PATH" \
#     --input_file "$INPUT_FILE" \
#     --output_file "$OUTPUT_FILE_NER" \
#     --mode "ner"

# echo "✅ NER mode complete. Output saved to: $OUTPUT_FILE_NER"
# echo ""


# --- 4. 运行 Global 模式 ---
echo "🌍 Running post-processing in Global mode..."
INIT_FILE="/data/zhengjie/research/SLAM-LLM/models/Qwen2-7b-aishell-linear-steplrwarmupkeep1e-4-hubertlarge-finetune-lora-20250114/asr_epoch_4_step_1372/decode_test_text_rp1_beam4_wi_stopcriteria"

python "$PYTHON_SCRIPT" \
    --matrix_path "$MATRIX_PATH" \
    --char_list_path "$CHAR_LIST_PATH" \
    --hotwords_path "$HOTWORDS_PATH" \
    --input_file "$INPUT_FILE" \
    --output_file "$OUTPUT_FILE_GLOBAL" \
    --mode "global"

echo "✅ Global mode complete. Output saved to: $OUTPUT_FILE_GLOBAL"
echo ""

# # --- 5. 完成 ---
# echo "🎉 All processing modes have been successfully completed."
# echo "You can now compare the results in the '$OUTPUT_DIR' directory."