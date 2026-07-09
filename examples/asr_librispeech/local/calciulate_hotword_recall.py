# calculate_boundary_recall.py (v2 - 适配新格式)

import argparse
import re
import os
from typing import List, Tuple, Dict, Set

# 用于匹配 <...>, [...] 和 (...) 中的内容
HYP_ENTITY_PATTERN = re.compile(r'(<[^>]+>)|(\[[^\]]+\])|(\([^)]+\))')
# 新增：用于解析热词文件中的 (词) 或 [词] 或 <词>
HOTWORD_PATTERN = re.compile(r'[\[(<](.*?)[\])>]')

def read_hotwords_from_special_format(filepath: str) -> Set[str]:
    """从特殊格式的热词文件 `(词)` 或 `[词]` 中提取热词。"""
    if not os.path.exists(filepath):
        print(f"错误: 热词文件未找到 '{filepath}'")
        exit(1)
    
    hotwords = set()
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            match = HOTWORD_PATTERN.search(line)
            if match:
                hotwords.add(match.group(1))
    if not hotwords:
        print(f"警告: 未能从 '{filepath}' 中解析出任何热词。请检查格式是否为 (词) 或 [词]。")
    return hotwords

def generate_gt_structure_from_plain_text(
    gt_filepath: str, hotwords: Set[str]
) -> Dict[str, List[Tuple[str, int, int]]]:
    """
    从纯文本GT和热词列表动态生成带位置和长度的GT结构。
    """
    if not os.path.exists(gt_filepath):
        print(f"错误: GT文件未找到 '{gt_filepath}'")
        exit(1)

    gt_structured_data = {}
    with open(gt_filepath, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            
            parts = line.split(maxsplit=1)
            if len(parts) != 2:
                continue
            utt_id, text = parts

            found_entities = []
            # 遍历每一个热词，在当前句子文本中查找所有出现的位置
            for hotword in hotwords:
                start_index = 0
                while True:
                    # 从上一次找到的位置之后继续查找
                    pos = text.find(hotword, start_index)
                    if pos == -1:
                        break
                    # 找到了一个，记录下来
                    found_entities.append((hotword, pos, len(hotword)))
                    # 更新下一次查找的起始位置
                    start_index = pos + 1
            
            if found_entities:
                gt_structured_data[utt_id] = found_entities
                
    return gt_structured_data

def analyze_hyp_file(filepath: str) -> Dict[str, List[Tuple[str, int, int]]]:
    """
    解析带实体标签的Hypothesis文件。
    """
    if not os.path.exists(filepath):
        print(f"错误: Hypothesis文件未找到 '{filepath}'")
        exit(1)
        
    structured_data = {}
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line or '\t' not in line:
                continue
            
            line_id, content = line.split('\t', 1)
            
            # 移除实体标签，得到纯文本
            clean_text = HYP_ENTITY_PATTERN.sub(lambda m: m.group(0)[1:-1], content)
            
            entities_with_pos_len = []
            last_pos = 0
            for match in HYP_ENTITY_PATTERN.finditer(content):
                entity_text = match.group(0)[1:-1]
                try:
                    start_index = clean_text.index(entity_text, last_pos)
                    entities_with_pos_len.append((entity_text, start_index, len(entity_text)))
                    last_pos = start_index + len(entity_text)
                except ValueError:
                    print(f"警告: 在Hyp行 '{line_id}' 的纯文本中找不到实体 '{entity_text}'")
                    continue
            
            if entities_with_pos_len:
                structured_data[line_id] = entities_with_pos_len
                
    return structured_data

def main():
    parser = argparse.ArgumentParser(
        description="自动处理纯文本GT和特殊格式热词，计算热词边界检测的理论上界。",
        formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument('--gt', required=True, help="纯文本的标准答案(Ground Truth)文件路径。\n格式: ID 文本")
    parser.add_argument('--hyp', required=True, help="带实体标签的解码结果(Hypothesis)文件路径。\n格式: ID\tText:<...> Name Entity:<...>")
    parser.add_argument('--hotwords', required=True, help="特殊格式的热词列表文件路径。\n格式: (词) 或 [词]")
    
    args = parser.parse_args()

    # 1. 读取和解析文件
    print("--- 正在读取和解析文件 ---")
    hotword_set = read_hotwords_from_special_format(args.hotwords)
    # 动态生成GT结构
    gt_data = generate_gt_structure_from_plain_text(args.gt, hotword_set)
    # 解析带标签的Hyp文件
    hyp_data = analyze_hyp_file(args.hyp)

    print(f"从热词文件共解析出 {len(hotword_set)} 个唯一热词。")
    print(f"从纯文本GT中共找到 {len(gt_data)} 行含有热词。")
    print(f"从Hypothesis文件共解析出 {len(hyp_data)} 行含有实体。")
    print("-" * 20)

    total_gt_hotword_entities = 0
    correctly_located_entities = 0

    # 2. 遍历动态生成的GT结构
    for utt_id, gt_entities in gt_data.items():
        if utt_id not in hyp_data:
            continue

        hyp_entities_in_utt = hyp_data[utt_id]
        hyp_loc_len_set = {(start, length) for _, start, length in hyp_entities_in_utt}
        
        # GT中的所有热词实例都计入总数
        total_gt_hotword_entities += len(gt_entities)

        # 3. 比较位置和长度
        for _, gt_start, gt_len in gt_entities:
            if (gt_start, gt_len) in hyp_loc_len_set:
                correctly_located_entities += 1

    # 4. 计算并报告结果
    print("\n--- 理论上界计算结果 ---")
    print(f"标准答案(GT)中出现的的热词总实例数: {total_gt_hotword_entities}")
    print(f"解码结果(Hyp)中位置和长度均正确的实体数: {correctly_located_entities}")
    
    if total_gt_hotword_entities > 0:
        upper_bound_recall = (correctly_located_entities / total_gt_hotword_entities) * 100
    else:
        upper_bound_recall = 0

    print("\n-------------------------------------------------------------")
    print(f"热词边界检测理论上界 (Recall): {upper_bound_recall:.2f}%")
    print("-------------------------------------------------------------")
    print("\n该指标的含义是：")
    print("在所有真实的热词实体中，有多少比例的实体被模型在正确的位置用正确的长度'圈'了出来。")


if __name__ == '__main__':
    main()