import sys
import os

def process_file(input_file, output_file):
    with open(input_file, 'r', encoding='utf-8') as f:
        lines = f.readlines()

    processed_lines = []

    for i, line in enumerate(lines, 1):
        parts = line.strip().split(maxsplit=1)
        
        if len(parts) == 2:
            id_, text = parts
            if text:  # 如果有内容，则进行处理
                chars = list(text)
                spaced_text = ' '.join(char if char != ' ' else '' for char in chars).strip()
                processed_line = f"{id_} {spaced_text}\n"
                processed_lines.append(processed_line)
            else:  # 如果没有内容，填充一个空格
                processed_line = f"{id_} \n"
                processed_lines.append(processed_line)
        else:
            print(f"Skipping line {i}: '{line.strip()}' (length: {len(line.strip())}) - parts: {parts}")
            if parts:  # 如果至少有一部分
                processed_line = f"{parts[0]} \n"
                processed_lines.append(processed_line)
            else:  # 如果是空行
                print(f"Empty line found at line {i}")
                continue  # 跳过空行

    with open(output_file, 'w', encoding='utf-8') as f:
        f.writelines(processed_lines)

def main():
    if len(sys.argv) != 3 and len(sys.argv) != 2:
        print("Usage: python script.py <gt_file> <pred_file>")
        sys.exit(1)

    if len(sys.argv) == 2:
        pred_file = sys.argv[1]
        pred_output = os.path.splitext(pred_file)
        pred_output = f"{pred_output[0]}_blanked{pred_output[1]}"
        process_file(pred_file, pred_output)

        print(f"Processed file saved as {pred_output}")
    else:
        gt_file = sys.argv[1]
        pred_file = sys.argv[2]

        gt_output = os.path.splitext(gt_file)
        gt_output = f"{gt_output[0]}_blanked{gt_output[1]}"

        pred_output = os.path.splitext(pred_file)
        pred_output = f"{pred_output[0]}_blanked{pred_output[1]}"

        process_file(gt_file, gt_output)
        process_file(pred_file, pred_output)

        print(f"Processed files saved as {gt_output} and {pred_output}")

if __name__ == "__main__":
    main()
