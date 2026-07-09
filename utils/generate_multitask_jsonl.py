import json
import itertools
import argparse
from typing import List, Dict
import random

def load_json_data(json_files: List[str]) -> List[Dict]:
    all_json_data = []
    for file in json_files:
        with open(file, 'r', encoding='utf-8') as f:
            all_json_data.extend(json.load(f))
    return all_json_data

def load_jsonl_data(jsonl_file: str) -> List[Dict]:
    with open(jsonl_file, 'r', encoding='utf-8') as f:
        return [json.loads(line) for line in f]

def merge_data(json_data: List[Dict], jsonl_data: List[Dict], task_order: str) -> List[Dict]:
    merged_data = []
    json_cycle = itertools.cycle(json_data)
    
    for jsonl_item in jsonl_data:
        json_item = next(json_cycle)
        
        qa_pieces = [
            {"type": "text", "is_target": False, "text": f"<|im_start|>user\n{json_item['instruction']}\n{json_item['input']}<|im_end|>\n"},
            {"type": "text", "is_target": False, "text": "<|im_start|>assistant\n"},
            {"type": "text", "is_target": True, "text": f"{json_item['output']} <|im_end|>\n"}
        ]
        
        asr_pieces = [piece for piece in jsonl_item['pieces'] if piece['type'] != 'text' or not piece['text'].startswith('<|im_start|>system')]
        
        # Determine the order of tasks based on the task_order parameter
        if task_order == 'qa_first':
            new_pieces = [jsonl_item['pieces'][0]] + qa_pieces + asr_pieces
        elif task_order == 'asr_first':
            new_pieces = [jsonl_item['pieces'][0]] + asr_pieces + qa_pieces
        else:  # random
            if random.choice([True, False]):
                new_pieces = [jsonl_item['pieces'][0]] + qa_pieces + asr_pieces
            else:
                new_pieces = [jsonl_item['pieces'][0]] + asr_pieces + qa_pieces
        
        merged_item = {
            "key": jsonl_item['key'],
            "pieces": new_pieces
        }
        
        merged_data.append(merged_item)
    
    return merged_data

def save_merged_data(merged_data: List[Dict], output_file: str) -> None:
    with open(output_file, 'w', encoding='utf-8') as f:
        for item in merged_data:
            json.dump(item, f, ensure_ascii=False)
            f.write('\n')

def main():
    parser = argparse.ArgumentParser(description='Merge multiple JSON files with a JSONL file.')
    parser.add_argument('json_files', nargs='+', help='Input JSON files')
    parser.add_argument('jsonl_file', help='Input JSONL file')
    parser.add_argument('output_file', help='Output JSONL file')
    parser.add_argument('--task-order', choices=['qa_first', 'asr_first', 'random'], default='random',
                        help='Specify the order of tasks: qa_first, asr_first, or random (default)')
    parser.add_argument('--seed', type=int, default=None, help='Random seed for task order randomization')
    
    args = parser.parse_args()
    
    if args.seed is not None:
        random.seed(args.seed)
    
    json_data = load_json_data(args.json_files)
    jsonl_data = load_jsonl_data(args.jsonl_file)
    merged_data = merge_data(json_data, jsonl_data, args.task_order)
    save_merged_data(merged_data, args.output_file)
    
    print(f"Merged data saved to {args.output_file}")

if __name__ == "__main__":
    main()