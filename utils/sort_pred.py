import sys
import re
from collections import defaultdict
import os

def sort_dialogue_lines(file_path):
    print(f"Starting to process file: {file_path}")

    # 读取文件内容
    try:
        with open(file_path, 'r', encoding='utf-8') as file:
            lines = file.readlines()
        print(f"Successfully read {len(lines)} lines from the file.")
    except Exception as e:
        print(f"Error reading file: {e}")
        return

    # 使用正则表达式提取对话ID和标号
    pattern = r'(CTS-CN-F2F-\d+-\d+-\d+-\d+)_(\d+)_ASR'
    
    # 用字典存储每个对话ID的行
    dialogues = defaultdict(list)
    
    for line in lines:
        match = re.match(pattern, line)
        if match:
            dialogue_id, number = match.groups()
            dialogues[dialogue_id].append((int(number), line))
    
    print(f"Found {len(dialogues)} unique dialogue IDs.")

    # 对每个对话ID内的行按标号排序
    for dialogue_id in dialogues:
        dialogues[dialogue_id].sort(key=lambda x: x[0])

    # 按原始顺序生成排序后的行
    sorted_lines = []
    for dialogue_id in dict.fromkeys(dialogues):  # 保持原始对话ID顺序
        sorted_lines.extend([line for _, line in dialogues[dialogue_id]])
    
    print(f"Generated {len(sorted_lines)} sorted lines.")

    # 将排序后的内容写入临时文件
    temp_file_path = file_path + '.temp'
    try:
        with open(temp_file_path, 'w', encoding='utf-8') as temp_file:
            temp_file.writelines(sorted_lines)
        print(f"Successfully wrote sorted lines to temporary file: {temp_file_path}")
    except Exception as e:
        print(f"Error writing to temporary file: {e}")
        return

    # 检查临时文件是否成功创建并有内容
    if os.path.exists(temp_file_path) and os.path.getsize(temp_file_path) > 0:
        print(f"Temporary file exists and has content. Size: {os.path.getsize(temp_file_path)} bytes")
        # 替换原文件
        try:
            os.replace(temp_file_path, file_path)
            print(f"Successfully replaced original file with sorted content.")
        except Exception as e:
            print(f"Error replacing original file: {e}")
            return
    else:
        print("Error: Failed to create sorted file or file is empty. Original file remains unchanged.")
        if os.path.exists(temp_file_path):
            os.remove(temp_file_path)
            print("Removed empty temporary file.")

    print("Process completed.")

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python script.py <file_path>")
        sys.exit(1)

    file_path = sys.argv[1]
    sort_dialogue_lines(file_path)