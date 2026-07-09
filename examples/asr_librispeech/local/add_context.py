import json
import os
import argparse
from collections import defaultdict

def truncate_context(context, max_length=150):
    if len(context) <= max_length:
        return context
    
    sentences = context.split(' ')
    truncated = []
    current_length = 0
    for sentence in reversed(sentences):
        if current_length + len(sentence) <= max_length:
            truncated.insert(0, sentence)
            current_length += len(sentence)
        else:
            break
    return ' '.join(truncated)

def parse_key(dataset, key):
    if dataset == "swbd":
        parts = key.split('_')
        id_part = parts[0].split('-')[0] + '-' + parts[0].split('-')[1]
        num = int(parts[0].split('-')[2])
        return id_part, num
    elif dataset == "librispeech":
        parts = key.split('_')
        id_part = parts[0].split('-')[0]
        num = int(parts[0].split('-')[0])
        return id_part, num
    else:
        raise ValueError(f"Unsupported dataset: {dataset}")


def is_valid_context(text):
    # 添加需要排除的内容
    excluded_contents = []
    return all(excluded not in text for excluded in excluded_contents)

def process_jsonl(dataset, input_file, output_file):
    print(f"Reading file: {input_file}")
    conversations = defaultdict(list)
    
    # 读取数据并按对话ID分组
    with open(input_file, 'r', encoding='utf-8') as f:
        for line in f:
            entry = json.loads(line)
            id_part, num = parse_key(dataset, entry['key'])
            conversations[id_part].append((num, entry))
    
    print(f"Number of conversations: {len(conversations)}")
    
    # 处理每个对话
    with open(output_file, 'w', encoding='utf-8') as f:
        for conv_id, entries in conversations.items():
            print(f"\nProcessing conversation: {conv_id}")
            
            # 按num排序
            sorted_entries = sorted(entries, key=lambda x: x[0])
            
            context = ""
            for i, (num, entry) in enumerate(sorted_entries):
                entry['context'] = context.strip()
                f.write(json.dumps(entry, ensure_ascii=False) + '\n')
                
                # 只有当内容有效时才添加到上下文
                if is_valid_context(entry['target']):
                    context = truncate_context(context + entry['target'] + ' ')

def main():
    parser = argparse.ArgumentParser(description="为JSONL文件添加上下文")
    parser.add_argument("dataset", type=str, default="swbd", help="数据集类型，swbd或librispeech")
    parser.add_argument("input_file", help="输入的JSONL文件路径")
    parser.add_argument("output_file", help="输出的JSONL文件路径")
    args = parser.parse_args()

    if not os.path.isfile(args.input_file):
        print(f"错误: {args.input_file} 不是一个有效的文件")
        return

    process_jsonl(args.dataset, args.input_file, args.output_file)
    print("文件处理完成")

if __name__ == "__main__":
    main()