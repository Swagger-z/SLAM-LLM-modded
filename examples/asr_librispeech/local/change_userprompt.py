import json

def modify_user_prompt(input_file, output_file):
    new_user_prompt = """You are a proficient speech recognition assistant. Your duty is to transform speech into accurate text following these guidelines: 1. Transcribe speech to text. 2. Output the transcription directly without any redundant or duplicate content. 3. Never repeat the conversation history text and only output the transcription of the current speech input.
    """
    
    with open(input_file, 'r', encoding='utf-8') as f_in, \
         open(output_file, 'w', encoding='utf-8') as f_out:
        
        for line in f_in:
            data = json.loads(line.strip())
            
            # 遍历并修改pieces中的user prompt
            for piece in data['pieces']:
                if piece['type'] == 'text' and '<|im_start|>user\n' in piece.get('text', ''):
                    # 找到user prompt的起始位置
                    start_index = piece['text'].find('<|im_start|>user\n') + len('<|im_start|>user\n')
                    piece['text'] = piece['text'][:start_index] + new_user_prompt + piece['text'][start_index:]
                    # end_index = piece['text'].find('\n', start_index)
                    # 替换user prompt
                    # piece['text'] = piece['text'][:start_index] + new_user_prompt + piece['text'][end_index:]
            
            # 写入修改后的数据
            f_out.write(json.dumps(data, ensure_ascii=False) + '\n')

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('input_file', help='输入的jsonl文件路径')
    parser.add_argument('output_file', help='输出的jsonl文件路径')
    args = parser.parse_args()

    modify_user_prompt(args.input_file, args.output_file)
    print("处理完成!")