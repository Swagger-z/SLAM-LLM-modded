import re
import os
from collections import defaultdict

def extract_named_entities(file_path):
    """
    从AISHELL-NER数据集文件中提取命名实体
    
    Args:
        file_path: 数据集文件路径
        
    Returns:
        entities_dict: 包含所有命名实体的字典，按类型分类
    """
    # 创建正则表达式模式
    org_pattern = re.compile(r'<([^>]+)>')     # 匹配组织实体
    person_pattern = re.compile(r'\[([^\]]+)\]')  # 匹配人名实体
    loc_pattern = re.compile(r'\(([^\)]+)\)')   # 匹配地点实体
    
    # 初始化存储实体的字典
    entities = {
        'ORG': set(),    # 组织实体
        'PER': set(),    # 人名实体
        'LOC': set()     # 地点实体
    }
    
    # 读取并处理文件
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
                
            # 分离ID和文本
            parts = line.split(' ', 1)
            if len(parts) < 2:
                continue
                
            utterance_id, text = parts
            
            # 提取组织实体
            for match in org_pattern.finditer(text):
                org = match.group(1)
                entities['ORG'].add(org)
            
            # 提取人名实体
            for match in person_pattern.finditer(text):
                person = match.group(1)
                entities['PER'].add(person)
            
            # 提取地点实体
            for match in loc_pattern.finditer(text):
                location = match.group(1)
                entities['LOC'].add(location)
    
    return entities

def save_entities_as_list(entities, output_file):
    """
    将提取的实体保存为纯文本文件，每行一个热词，去除重复项
    
    Args:
        entities: 提取的实体字典
        output_file: 输出文件路径
    """
    with open(output_file, 'w', encoding='utf-8') as f:
        # 合并所有类型的实体到一个集合，自动去重
        all_entities = set()
        for entity_type in entities:
            all_entities.update(entities[entity_type])
        
        # 按字母顺序排序实体
        all_entities = sorted(all_entities)
        
        # 每行写入一个实体
        for entity in all_entities:
            f.write(f"{entity}\n")

def print_statistics(entities):
    """打印实体统计信息"""
    print("命名实体统计:")
    print(f"组织实体(ORG): {len(entities['ORG'])}个")
    print(f"人名实体(PER): {len(entities['PER'])}个")
    print(f"地点实体(LOC): {len(entities['LOC'])}个")
    
    # 总不重复实体数
    all_entities = set()
    for entity_type in entities:
        all_entities.update(entities[entity_type])
    print(f"总实体数(去重): {len(all_entities)}个")
    
    # 示例
    print("\n各类实体示例:")
    for entity_type, entity_set in entities.items():
        if entity_set:
            entity_list = sorted(entity_set)
            print(f"{entity_type}: {', '.join(entity_list[:5])}" + ("..." if len(entity_set) > 5 else ""))

def main():
    # 文件路径
    file_path = "/data/zhengjie/research/SLAM-LLM/examples/asr_librispeech/datasets/AISHELL-NER/data/aishell_ner_transcript.test.txt"
    output_file = "/data/zhengjie/research/SLAM-LLM/examples/asr_librispeech/datasets/aishell/aishell_ner_hotwords.txt"
    
    # 确保输出目录存在
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    
    # 提取实体
    print(f"从 {file_path} 提取命名实体...")
    entities = extract_named_entities(file_path)
    
    # 保存到纯文本文件，每行一个热词，去除重复
    save_entities_as_list(entities, output_file)
    print(f"所有命名实体已保存到 {output_file}，已合并重复项")
    
    # 打印统计信息
    print_statistics(entities)

if __name__ == "__main__":
    main()