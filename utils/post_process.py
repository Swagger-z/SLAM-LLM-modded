import re
import sys

def find_long_repeats(s, min_repeats=7, min_unit_length=2):
    # 使用正则表达式查找重复
    pattern = r'(.{' + str(min_unit_length) + r',}?)\1{' + str(min_repeats-1) + r',}'
    matches = list(re.finditer(pattern, s))
    
    if not matches:
        return s

    result = []
    last_end = 0
    for match in matches:
        result.append(s[last_end:match.start()])
        result.append(match.group(1))  # 只添加一次重复单元
        last_end = match.end()
    
    result.append(s[last_end:])
    return ''.join(result)

def process_line(line, min_length=100):
    # 检查行是否包含 ID
    match = re.match(r'(.*?)\s+\((.*?)\)$', line)
    if match:
        content, id = match.groups()
    else:
        parts = line.split('\t', 1)
        if len(parts) == 2:
            id, content = parts
        else:
            return line  # 如果无法解析，返回原始行

    # 只处理长度超过阈值的内容
    if len(content) > min_length:
        processed_content = find_long_repeats(content)
    else:
        processed_content = content

    # 根据原始格式返回处理后的行
    if match:
        return f"{processed_content} ({id})"
    else:
        return f"{id}\t{processed_content}"

def process_file(input_path, output_path, min_length=100):
    with open(input_path, 'r', encoding='utf-8') as input_file, \
         open(output_path, 'w', encoding='utf-8') as output_file:
        for line in input_file:
            processed_line = process_line(line.strip(), min_length)
            output_file.write(processed_line + '\n')

if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Usage: python script.py <input_file_path> <output_file_path>")
        sys.exit(1)

    input_path = sys.argv[1]
    output_path = sys.argv[2]

    process_file(input_path, output_path)
    print(f"Processing complete. Output written to {output_path}")
