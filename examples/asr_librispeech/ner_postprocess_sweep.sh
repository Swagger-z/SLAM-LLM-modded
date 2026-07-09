#!/bin/bash

# --- 脚本配置 ---
# 设置为 'true' 以在发生错误时退出脚本
set -e

# --- 路径配置 ---
# 基础模型和结果目录
BASE_MODEL_DIR="/data/zhengjie/research/SLAM-LLM/models/SLAM-CoT-ASR/Qwen2-7b-aishellner-linear-hubertlarge-finetune-stage3-lora-sequenceoutput-from-scratch-20250210/asr_epoch_4_step_2741"
# 基础数据集目录
BASE_DATA_DIR="/data/zhengjie/research/SLAM-LLM/examples/asr_librispeech/datasets/aishell"

# --- 输入文件 ---
# 原始的、未经后处理的解码结果
ORIGINAL_DECODING_FILE="${BASE_MODEL_DIR}/decode_test_rp1_beam4_wi_stopcriteria"
# 热词文件
HOTWORDS_FILE="${BASE_DATA_DIR}/hotwords.txt"
# 标准答案（Ground Truth）文件，用于计算最终指标
GROUND_TRUTH_FILE="${BASE_DATA_DIR}/test_gt"

# --- 超参数搜索范围 ---
# 定义要测试的拼音编辑距离阈值
THRESHOLDS=(0 1 2 3 4 5)
# 定义拼音匹配模式：带声调 vs 不带声调
TONE_OPTIONS=("with_tone" "no_tone")

# 检查原始文件是否存在
if [ ! -f "$ORIGINAL_DECODING_FILE" ]; then
    echo "错误: 原始解码文件不存在: $ORIGINAL_DECODING_FILE"
    exit 1
fi
if [ ! -f "$HOTWORDS_FILE" ]; then
    echo "错误: 热词文件不存在: $HOTWORDS_FILE"
    exit 1
fi

echo "============== 参数扫描开始 =============="
echo "将结果保存在日志文件: sweep_results.log"
# 创建或清空日志文件
> sweep_results.log

# --- 主循环 ---
# 外层循环遍历拼音模式
for tone_mode in "${TONE_OPTIONS[@]}"; do
    
    # 内层循环遍历编辑距离阈值
    for threshold in "${THRESHOLDS[@]}"; do
        
        # --- 设置当前循环的变量 ---
        if [ "$tone_mode" == "with_tone" ]; then
            tone_arg="--with-tone"
            tone_slug="tone" # 用于文件名
        else
            tone_arg=""
            tone_slug="notone" # 用于文件名
        fi

        echo ""
        echo "-----------------------------------------------------"
        echo ">>> 测试参数: 阈值=${threshold}, 拼音模式=${tone_mode}"
        
        # --- 生成动态文件名 ---
        # 1. ner_post_process.py 的输出文件名
        CORRECTED_FULL_FILE="${BASE_MODEL_DIR}/decode_corrected_thresh${threshold}_${tone_slug}"
        # 2. split_text_ner.py 的输出文件名 (cal_bwer.py 的输入)
        CORRECTED_TEXT_ONLY_FILE="${BASE_MODEL_DIR}/decode_text_only_thresh${threshold}_${tone_slug}"
        
        # --- 执行流程 ---
        # 步骤 1: 运行 ner_post_process.py 进行热词修正
        echo "[步骤 1/3] 运行热词后处理..."
        python local/ner_post_process.py \
            --input "$ORIGINAL_DECODING_FILE" \
            --hotwords "$HOTWORDS_FILE" \
            --output "$CORRECTED_FULL_FILE" \
            --threshold "$threshold" \
            $tone_arg

        # 步骤 2: 运行 split_text_ner.py 提取纯文本
        echo "[步骤 2/3] 提取ID和文本..."
        python local/split_text_ner.py \
            --input "$CORRECTED_FULL_FILE" \
            --output "$CORRECTED_TEXT_ONLY_FILE"

        # 步骤 3: 运行 cal_bwer.py 计算指标并捕获输出
        echo "[步骤 3/3] 计算 BWER 指标..."
        BWER_RESULT=$(python local/cal_bwer.py "$CORRECTED_TEXT_ONLY_FILE" "$HOTWORDS_FILE" "$GROUND_TRUTH_FILE")
        
        # --- 报告结果 ---
        RESULT_LINE="阈值=${threshold}, 拼音模式=${tone_mode} ==> BWER结果: ${BWER_RESULT}"
        echo ">>> 完成! ${RESULT_LINE}"
        
        # 将结果追加到日志文件
        echo "${RESULT_LINE}" >> sweep_results.log
        
    done
done

echo "-----------------------------------------------------"
echo ""
echo "============== 参数扫描完成 =============="
echo "所有组合的测试结果已汇总到 sweep_results.log 文件中。"
echo "最终结果摘要:"
cat sweep_results.log