import json
import sys
from pathlib import Path

def extract_key_target(input_file: Path, output_file: Path):
    """从jsonl文件中提取key和target"""
    
    with open(input_file, 'r', encoding='utf-8') as f_in, \
         open(output_file, 'w', encoding='utf-8') as f_out:
        for line in f_in:
            data = json.loads(line.strip())
            key = data['key']
            target = data['target']
            pinyin = data['pinyin']
            # 写入格式: key target
            # f_out.write(f"{key} {target}\n")
            f_out.write(f"{key} {pinyin}\n")
def main():
    if len(sys.argv) != 3:
        print("Usage: python extract_key_target.py <input_jsonl> <output_txt>")
        sys.exit(1)
    
    input_file = Path(sys.argv[1])
    output_file = Path(sys.argv[2])
    
    extract_key_target(input_file, output_file)
    print(f"提取完成！输出文件保存在: {output_file}")

if __name__ == "__main__":
    main()