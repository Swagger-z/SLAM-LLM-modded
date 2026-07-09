from whisper_normalizer.english import EnglishTextNormalizer
import argparse

def normalize_file(input_file, output_file):
    """
    读取输入文件，对文本进行标准化处理，并写入输出文件
    """
    english_normalizer = EnglishTextNormalizer()
    
    with open(input_file, 'r', encoding='utf-8') as f_in, \
         open(output_file, 'w', encoding='utf-8') as f_out:
        for line in f_in:
            # 分割ID和文本
            parts = line.strip().split(maxsplit=1)
            if len(parts) != 2:
                continue
                
            uttid, text = parts
            # 对文本进行标准化处理
            normalized_text = english_normalizer(text)
            # 写入新文件
            f_out.write(f"{uttid} {normalized_text}\n")

def main():
    parser = argparse.ArgumentParser(description='Normalize text files before scoring')
    parser.add_argument('--gt-file', required=True, help='Ground truth file path')
    parser.add_argument('--pred-file', required=True, help='Prediction file path')
    parser.add_argument('--output-gt', required=True, help='Output normalized ground truth file path')
    parser.add_argument('--output-pred', required=True, help='Output normalized prediction file path')
    
    args = parser.parse_args()
    
    # 处理两个文件
    normalize_file(args.gt_file, args.output_gt)
    normalize_file(args.pred_file, args.output_pred)
    
    print(f"Normalized files have been saved to {args.output_gt} and {args.output_pred}")

if __name__ == '__main__':
    main()