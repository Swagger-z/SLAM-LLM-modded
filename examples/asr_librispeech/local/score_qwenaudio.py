import json
import os
import re
from tqdm import tqdm
import argparse
import editdistance as ed

# 扩充标点符号集
PUNCS = '!,.?;:，。！？；：、【】《》""''()（）'  # 添加中文标点
SPACES = '\u200b\u200c\u200d\u2060\ufeff\u00a0\u3000'  # 各种空格字符

def remove_sp(text, language):
    """移除特殊标记和标点符号
    
    Args:
        text: 输入文本
        language: 语言类型 (zh/en)
    """
    # 移除特殊标记
    text = re.sub(r"<\|.*?\|>", "", text)
    
    # 移除标点符号
    text = re.sub(f"[{PUNCS}]", "", text)
    
    # 移除所有类型的空格
    text = re.sub(f"[{SPACES}]", "", text)
    
    # 移除连续空格
    text = re.sub(r"\s+", " ", text)
    
    if language == "zh":
        # 中文去除所有空格
        text = re.sub(r"\s+", "", text)
    else:
        # 英文保留单词间的单个空格
        text = text.strip()
    
    return text


def extract_and_process_texts(json_file, output_dir, language="zh"):
    """提取并处理文本
    
    Args:
        json_file: 输入的json文件路径
        output_dir: 输出目录
        language: 语言类型
    """
    os.makedirs(output_dir, exist_ok=True)
    
    ref_file = os.path.join(output_dir, "ref.txt")
    hyp_file = os.path.join(output_dir, "hyp.txt")
    
    with open(json_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    # 按source分组处理
    results_dict = {}
    for item in data:
        source = item.get("source", "default")
        results_dict.setdefault(source, []).append(item)
    
    # 处理每个source的数据
    all_refs, all_hyps = [], []
    with open(ref_file, 'w', encoding='utf-8') as ref_f, \
         open(hyp_file, 'w', encoding='utf-8') as hyp_f:
        
        for source, items in results_dict.items():
            print(f"\nProcessing source: {source}")
            refs, hyps = [], []
            
            for i, item in enumerate(items):
                uttid = f"{source}_{i}"
                gt = remove_sp(item['gt'], language)
                response = remove_sp(item['response'], language)
                
                refs.append(gt)
                hyps.append(response)
                all_refs.append(gt)
                all_hyps.append(response)
                
                # 写入处理后的文本
                ref_f.write(f"{uttid} {gt}\n")
                hyp_f.write(f"{uttid} {response}\n")
    
    return ref_file, hyp_file

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--json-file', type=str, required=True,
                        help='输入的json文件路径')
    parser.add_argument('--output-dir', type=str, required=True,
                        help='输出目录')
    parser.add_argument('--score-type', type=str, choices=['wer', 'cer'], default='cer',
                        help='评分类型 (wer 或 cer)')
    parser.add_argument('--normalize', action='store_true',
                        help='是否进行文本标准化')
    parser.add_argument('--language', type=str, choices=['zh', 'en'], default='zh',
                        help='语言类型')
    args = parser.parse_args()

    # 提取并处理文本
    ref_file, hyp_file = extract_and_process_texts(
        args.json_file, 
        args.output_dir,
        args.language
    )
    
    # 调用score.sh进行评分
    score_script = "/data/zhengjie/research/SLAM-LLM/examples/asr_librispeech/score.sh"
    cmd = f"bash {score_script} {ref_file} {hyp_file} {args.output_dir} {args.score_type}"
    if args.normalize:
        cmd += " true"
    
    print(f"\nRunning command: {cmd}")
    os.system(cmd)

if __name__ == "__main__":
    main()