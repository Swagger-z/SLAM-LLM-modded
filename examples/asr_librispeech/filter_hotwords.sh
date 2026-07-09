#!/bin/bash

SCRIPT_PATH="/data/zhengjie/research/SLAM-LLM/examples/asr_librispeech/scripts/decode/hotwords_filtering.py"

MANIFEST_PATH="/data/zhengjie/research/SLAM-LLM/examples/asr_librispeech/datasets/hkust_wo_st/test.jsonl"  # 测试集清单路径
CTC_RESULTS_PATH="/data/zhengjie/research/fairseq/examples/hubert/exp/finetune_hubert_hkust_wo_st/checkpoints/checkpoint_best.decode/test/greedy/blank_scale_0.0/hyp.text"  # CTC解码结果路径（必须提供）
HOTWORDS_PATH="/data/zhengjie/research/SLAM-LLM/examples/asr_librispeech/datasets/hkust_wo_st/hotwords_wo_freq.txt"  # 热词列表路径（必须提供）
COMMON_WORDS_PATH="/data/zhengjie/research/SLAM-LLM/examples/asr_librispeech/datasets/hkust_wo_st/common_words.txt"  # 常用词表路径（可选，如果不需要可注释掉）
OUTPUT_PATH="/data/zhengjie/research/SLAM-LLM/examples/asr_librispeech/datasets/hkust_wo_st/pyaug_filtered_hotwords.json"  # 输出路径

# 定义其他参数（根据需要调整）
WORD_NUM=10
THRESHOLD=0.8
FIRST=1
# PER_WORD_MODE="--per_word_mode"  # 如果不需要，可注释掉或移除
# DEBUG_UTT="some_utt_id"  # 如果需要调试特定utterance，可取消注释
# DIRECT_TEXT="your direct input text"  # 如果直接输入文本，可取消注释

# 构建命令
CMD="python3 $SCRIPT_PATH \
    --manifest_path $MANIFEST_PATH \
    --ctc_results_path $CTC_RESULTS_PATH \
    --hotwords_path $HOTWORDS_PATH \
    --common_words_path $COMMON_WORDS_PATH \
    --output_path $OUTPUT_PATH \
    --word_num $WORD_NUM \
    --threshold $THRESHOLD \
    --first $FIRST"

# 如果启用调试特定utterance，添加参数
# CMD="$CMD --debug_utt $DEBUG_UTT"

# 如果直接输入文本，添加参数（并可能移除manifest_path）
# CMD="$CMD --direct_text \"$DIRECT_TEXT\""

# 执行命令
echo "Running command: $CMD"
$CMD