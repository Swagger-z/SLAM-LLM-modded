#!/bin/bash


# usage
# # 不进行标准化
# # bash score.sh path/to/gt.txt path/to/pred.txt path/to/output_dir false
# # 进行标准化
# # bash score.sh path/to/gt.txt path/to/pred.txt path/to/output_dir true

# 固定 sclite 的路径
SCLITE_PATH="/data/zhengjie/research/SLAM-LLM/score/sctk-2.4.10/bin/sclite"

# 检查是否提供了所有必要的参数
if [ "$#" -lt 4 ]; then
    echo "Usage: $0 <path_to_gt_file> <path_to_pred_file> <output_directory> <score_type(wer/cer)> [normalize(true/false)]"
    exit 1
fi

GT_FILE="$1"
PRED_FILE="$2"
OUTPUT_DIR="$3"
SCORE_TYPE="$4"
# 设置默认值为 false
NORMALIZE="${5:-false}"

# 检查 sclite 是否存在且可执行
if [ ! -x "$SCLITE_PATH" ]; then
    echo "Error: sclite not found or not executable at $SCLITE_PATH"
    exit 1
fi

# 检查输入文件是否存在
if [ ! -f "$GT_FILE" ] || [ ! -f "$PRED_FILE" ]; then
    echo "Error: GT file or PRED file not found"
    exit 1
fi

# 创建输出目录（如果不存在）
mkdir -p "$OUTPUT_DIR"

# 如果需要normalize，先处理文件
if [ "$NORMALIZE" = "true" ]; then
    echo "Normalizing text files..."
    NORMALIZED_GT="$OUTPUT_DIR/normalized_gt.txt"
    NORMALIZED_PRED="$OUTPUT_DIR/normalized_pred.txt"
    
    # 运行 Python 脚本进行文本标准化
    python local/normalize.py \
        --gt-file "$GT_FILE" \
        --pred-file "$PRED_FILE" \
        --output-gt "$NORMALIZED_GT" \
        --output-pred "$NORMALIZED_PRED"
    
    if [ $? -ne 0 ]; then
        echo "Error: Text normalization failed"
        exit 1
    fi
    
    # 更新文件路径为标准化后的文件
    GT_FILE="$NORMALIZED_GT"
    PRED_FILE="$NORMALIZED_PRED"
    
    echo "Normalization completed"
fi

# 处理函数
# process_file() {
#     input_file="$1"
#     output_file="$2"
    
#     # 使用 sed 处理文本，确保 ID 格式正确
#     sed -E 's/^([^ ]+) (.+)$/\2 (\1)/' "$input_file" | \
#     sed 's/[[:space:]]*$//' > "$output_file"

#     # 输出处理后的文件的前几行作为调试信息
#     echo "First few lines of processed $input_file:"
#     head -n 5 "$output_file"
#     echo "Total lines in processed $input_file: $(wc -l < "$output_file")"
#     echo
# }
# 处理函数
process_file() {
    input_file="$1"
    output_file="$2"
    
    # 使用 awk 处理文本，确保即使文本为空也能保持正确格式
    awk '{
        id=$1;
        $1="";  # 移除第一个字段（ID）
        text=substr($0,2);  # 获取剩余文本，从第2个字符开始（跳过第一个空格）
        # 如果文本为空，只输出ID
        if (length(text) == 0) {
            printf "(%s)\n", id;
        } else {
            printf "%s (%s)\n", text, id;
        }
    }' "$input_file" > "$output_file"

    # 输出处理后的文件的前几行作为调试信息
    echo "First few lines of processed $input_file:"
    head -n 5 "$output_file"
    echo "Total lines in processed $input_file: $(wc -l < "$output_file")"
    echo
}

# 处理 gt 文件
process_file "$GT_FILE" "$OUTPUT_DIR/gt_final.txt"

# 处理 pred 文件
process_file "$PRED_FILE" "$OUTPUT_DIR/pred_final.txt"

# 根据评分类型选择不同的 sclite 参数
if [ "$SCORE_TYPE" = "wer" ]; then
    echo "Running sclite with WER..."
    # "$SCLITE_PATH" -r "$OUTPUT_DIR/gt_final.txt" -h "$OUTPUT_DIR/pred_final.txt" -i rm -o all -c NOASCII -O "$OUTPUT_DIR" -e utf-8
    "$SCLITE_PATH" -r "$OUTPUT_DIR/gt_final.txt" -h "$OUTPUT_DIR/pred_final.txt" -i rm -o all -O "$OUTPUT_DIR" -e utf-8
    echo "Scoring completed using WER. Output files are in $OUTPUT_DIR"
elif [ "$SCORE_TYPE" = "cer" ]; then
    echo "Running sclite with CER..."
    "$SCLITE_PATH" -r "$OUTPUT_DIR/gt_final.txt" -h "$OUTPUT_DIR/pred_final.txt" -i rm -o all -c DH -O "$OUTPUT_DIR" -e utf-8
    echo "Scoring completed using CER. Output files are in $OUTPUT_DIR"
else
    echo "Error: Invalid score type. Must be 'wer' or 'cer'"
    exit 1
fi
