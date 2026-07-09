# ner_post_process.py

import re
import argparse
from pypinyin import pinyin, Style
from Levenshtein import distance as levenshtein_distance
import os

def read_lines_from_file(filepath: str) -> list:
    """从文件中读取所有行，并去除每行末尾的换行符。"""
    if not os.path.exists(filepath):
        print(f"错误：找不到文件 '{filepath}'。请确保文件存在于正确的位置。")
        return []
    with open(filepath, 'r', encoding='utf-8') as f:
        return [line.rstrip() for line in f.readlines()]

def get_pinyin_str(text: str, with_tone: bool) -> str:
    """将汉字字符串转换为拼音字符串。"""
    if with_tone:
        # 带声调的拼音，例如: 'hǎo' -> 'hao3'
        pinyin_list = pinyin(text, style=Style.TONE3, errors='ignore')
    else:
        # 无声调的拼音，例如: 'hǎo' -> 'hao'
        pinyin_list = pinyin(text, style=Style.NORMAL, errors='ignore')
    return "".join(item[0] for item in pinyin_list)

def find_best_hotword_match(entity_text: str, pinyin_hotwords: dict, entity_pinyin: str, threshold: int) -> str or None:
    """为一个实体寻找拼音编辑距离最近的热词。"""
    if not entity_text.strip():
        return None
        
    best_match = None
    min_distance = float('inf')

    for hotword_pinyin, original_hotword in pinyin_hotwords.items():
        dist = levenshtein_distance(entity_pinyin, hotword_pinyin)
        if dist <= threshold and dist < min_distance:
            min_distance = dist
            best_match = original_hotword
            
    if best_match and best_match != entity_text:
        return best_match
        
    return None

def post_process_with_hotwords(decoding_results: list, hotwords: list, pinyin_threshold: int, with_tone: bool):
    """
    【修正版】使用热词列表对解码结果进行后处理。
    """
    tone_str = "带声调" if with_tone else "无声调"
    print(f"开始热词后处理... 拼音风格: {tone_str}, 拼音编辑距离阈值: {pinyin_threshold}\n")

    pinyin_hotwords = {get_pinyin_str(word, with_tone): word for word in hotwords if word.strip()}
    entity_pattern = re.compile(r'(<[^>]+>)|(\[[^\]]+\])|(\([^)]+\))')
    
    corrected_results = []
    correction_count = 0

    for line in decoding_results:
        original_line = line
        corrected_line = line
        
        found_entities = entity_pattern.finditer(line)
        processed_corrections = set()

        for match in found_entities:
            entity_text = match.group(0)[1:-1]
            
            if entity_text in processed_corrections:
                continue

            entity_pinyin = get_pinyin_str(entity_text, with_tone)
            best_match_hotword = find_best_hotword_match(entity_text, pinyin_hotwords, entity_pinyin, pinyin_threshold)
            
            if best_match_hotword:
                corrected_line = corrected_line.replace(entity_text, best_match_hotword)
                processed_corrections.add(entity_text)
        
        if corrected_line != original_line:
            correction_count += 1
            # 可以在这里取消注释以查看每一个修正的细节
            # print(f"原始行: {original_line.strip()}")
            # print(f"修正后: {corrected_line.strip()}\n")
        
        corrected_results.append(corrected_line)
    
    print(f"共修正了 {correction_count} 行。")
    return corrected_results

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="使用热词对ASR解码结果进行后处理。")
    parser.add_argument("--input", required=True, help="原始解码结果文件路径。")
    parser.add_argument("--hotwords", required=True, help="热词文件路径。")
    parser.add_argument("--output", required=True, help="修正后的结果输出文件路径。")
    parser.add_argument("--threshold", type=float, default=1, help="拼音编辑距离的阈值。")
    parser.add_argument("--with-tone", action='store_true', help="如果设置此项，则使用带声调的拼音进行匹配。")
    
    args = parser.parse_args()

    decoding_results = read_lines_from_file(args.input)
    hotword_list = read_lines_from_file(args.hotwords)
    
    if decoding_results and hotword_list:
        final_results = post_process_with_hotwords(
            decoding_results, 
            hotword_list, 
            args.threshold,
            args.with_tone
        )

        try:
            with open(args.output, "w", encoding="utf-8") as f:
                for line in final_results:
                    f.write(line + "\n")
            print(f"处理完成，最终结果已成功保存到: {args.output}\n")
        except IOError as e:
            print(f"错误：无法写入文件 {args.output}。原因: {e}")