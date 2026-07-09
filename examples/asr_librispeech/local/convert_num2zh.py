import re

def num_to_chinese(num_str):
    """将数字字符串转换为汉字"""
    num_dict = {
        '0': '零', '1': '一', '2': '二', '3': '三', '4': '四',
        '5': '五', '6': '六', '7': '七', '8': '八', '9': '九',
        '.': '点', '%': '百分之'
    }
    return ''.join(num_dict.get(c, c) for c in num_str)

def process_file(input_file, output_file):
    with open(input_file, 'r', encoding='utf-8') as f:
        lines = f.readlines()
    
    results = []
    for line in lines:
        if not line.strip():
            continue
            
        parts = line.strip().split('\t')
        if len(parts) == 2:  # uttid, 文本
            uttid, text = parts
            # 检查是否包含阿拉伯数字
            if any(c in '0123456789' for c in text):
                print(f"原始行: {line.strip()}")
                text = num_to_chinese(text)
                print(f"转换后: {uttid}\t{text}")
            #去除标点符号只保留中文和英文
            text = re.sub(r'[^\u4e00-\u9fa5a-zA-Z]', '', text)
            results.append(f"{uttid}\t{text}")
    
    with open(output_file, 'w', encoding='utf-8') as f:
        for line in results:
            f.write(line + '\n')
# 使用示例
import argparse
parser = argparse.ArgumentParser()
parser.add_argument('--input', type=str, default='conversation_output.txt')
parser.add_argument('--output', type=str, default='processed_output.txt')
args = parser.parse_args()

process_file(args.input, args.output)