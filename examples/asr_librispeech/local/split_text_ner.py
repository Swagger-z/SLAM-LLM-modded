# split_text_ner.py

import argparse

def process_decode_file(input_path, output_path):
    """从包含实体标签的解码文件中提取ID和文本。"""
    print(f"正在从 {input_path} 提取文本...")
    try:
        with open(input_path, 'r', encoding='utf-8') as fin, \
             open(output_path, 'w', encoding='utf-8') as fout:
            for line in fin:
                line = line.strip()
                if not line:
                    continue
                
                parts = line.split('\t')
                if len(parts) < 2:
                    continue
                
                utt_id = parts[0]
                text_part = parts[1]
                
                if 'Name Entity:' in text_part:
                    text_part = text_part.split('Name Entity:')[0]
                
                if text_part.startswith('Text:'):
                    text = text_part[len('Text:'):].strip()
                else:
                    text = text_part.strip()
                
                fout.write(f"{utt_id} {text}\n")
        print(f"文本提取完成，已保存至: {output_path}")
    except FileNotFoundError:
        print(f"错误: 输入文件 {input_path} 未找到。")
    except Exception as e:
        print(f"处理文件时发生错误: {e}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="从解码文件中分离出ID和文本。")
    parser.add_argument("--input", required=True, help="包含实体标签的完整解码文件。")
    parser.add_argument("--output", required=True, help="只包含ID和文本的输出文件。")
    
    args = parser.parse_args()
    
    process_decode_file(args.input, args.output)