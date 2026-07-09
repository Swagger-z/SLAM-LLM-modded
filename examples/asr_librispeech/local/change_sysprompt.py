import json

def modify_system_prompt(input_file, output_file):
    new_system_prompt = """You are a proficient speech recognition assistant. Your duty is to transform speech into accurate text following these guidelines: 1. Transcribe speech to text. 2. Output the transcription directly without any redundant or duplicate content. 3. Never repeat the conversation history text and only output the transcription of the current speech input.
    """
    
    with open(input_file, 'r', encoding='utf-8') as f_in, \
         open(output_file, 'w', encoding='utf-8') as f_out:
        
        for line in f_in:
            data = json.loads(line.strip())
            
            # 遍历并修改pieces中的system prompt
            for piece in data['pieces']:
                if piece['type'] == 'text' and '<|im_start|>system\n' in piece.get('text', ''):
                    piece['text'] = f"<|im_start|>system\n{new_system_prompt}<|im_end|>\n"
            
            # 写入修改后的数据
            f_out.write(json.dumps(data, ensure_ascii=False) + '\n')

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('input_file', help='输入的jsonl文件路径')
    parser.add_argument('output_file', help='输出的jsonl文件路径')
    args = parser.parse_args()

    modify_system_prompt(args.input_file, args.output_file)
    print("处理完成!")