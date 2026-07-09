import json
import os
import argparse
from collections import defaultdict

def truncate_context(context, max_chars=500, max_entries=5):
    entries = context.split('\n')
    truncated = []
    char_count = 0
    for entry in reversed(entries):
        if len(truncated) < max_entries and char_count + len(entry) <= max_chars:
            truncated.insert(0, entry)
            char_count += len(entry) + 1  # +1 for newline
        else:
            break
    return '\n'.join(truncated)

def parse_key(key):
    parts = key.split('_')
    id_spkr = parts[0].split('-')
    conv_id = '-'.join(id_spkr[:-1])
    spkr_id = id_spkr[-1]
    start_time = int(parts[1].split('-')[0])
    return conv_id, spkr_id, start_time

def is_valid_entry(entry):
    # 如果需要排除特定内容，可以在这里添加检查逻辑
    return True

def process_jsonl(input_file, output_file, max_chars, max_entries):
    print(f"Reading file: {input_file}")
    conversations = defaultdict(list)
    
    with open(input_file, 'r', encoding='utf-8') as f:
        for line in f:
            entry = json.loads(line)
            conv_id, spkr_id, start_time = parse_key(entry['key'])
            conversations[conv_id].append((start_time, spkr_id, entry))
    
    print(f"Number of conversations: {len(conversations)}")
    
    with open(output_file, 'w', encoding='utf-8') as f:
        for conv_id, entries in conversations.items():
            print(f"\nProcessing conversation: {conv_id}")
            
            sorted_entries = sorted(entries, key=lambda x: x[0])
            
            context = ""
            for i, (start_time, spkr_id, entry) in enumerate(sorted_entries):
                print(f"  Entry {i+1}/{len(sorted_entries)} (start_time: {start_time}, speaker: {spkr_id})")
                
                entry['context'] = context.strip()
                f.write(json.dumps(entry, ensure_ascii=False) + '\n')
                print(f"    Written entry: {json.dumps(entry, ensure_ascii=False)}")
                
                if is_valid_entry(entry):
                    new_content = f"[Speaker {spkr_id}]: {entry['target']}"
                    context = truncate_context(context + new_content + '\n', max_chars, max_entries)
                    print(f"    Updated context: {context}")
                else:
                    print(f"    Skipped adding to context: {entry['target']}")

def process_directory(input_dir, max_chars, max_entries):
    for filename in os.listdir(input_dir):
        if filename.endswith('.jsonl'):
            input_path = os.path.join(input_dir, filename)
            output_filename = f"{os.path.splitext(filename)[0]}_context.jsonl"
            output_path = os.path.join(input_dir, output_filename)
            process_jsonl(input_path, output_path, max_chars, max_entries)
            print(f"处理完成: {input_path} -> {output_path}")

def main():
    parser = argparse.ArgumentParser(description="处理目录中的JSONL文件并添加上下文")
    parser.add_argument("input_dir", help="包含JSONL文件的输入目录")
    parser.add_argument("--max_chars", type=int, default=500, help="上下文的最大字符数")
    parser.add_argument("--max_entries", type=int, default=5, help="上下文的最大条目数")
    args = parser.parse_args()

    if not os.path.isdir(args.input_dir):
        print(f"错误: {args.input_dir} 不是一个有效的目录")
        return

    process_directory(args.input_dir, args.max_chars, args.max_entries)
    print("所有文件处理完成")

if __name__ == "__main__":
    main()