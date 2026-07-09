import os
import random
import argparse
import json

def parse_args():
    parser = argparse.ArgumentParser(description="Randomly sample subsets of a jsonl file with multiple seeds.")
    
    parser.add_argument("--input_file", type=str, required=True, 
                        help="Path to the full training set jsonl file (e.g., train.jsonl).")
    parser.add_argument("--output_dir", type=str, required=True, 
                        help="Directory to save the sampled files.")
    parser.add_argument("--ratio", type=float, default=0.1, 
                        help="Sampling ratio (e.g., 0.1 for 10%).")
    parser.add_argument("--seeds", type=int, nargs='+', default=[42, 123, 2024], 
                        help="List of random seeds to use.")
    
    return parser.parse_args()

def check_hotword_stats(lines, seed):
    """
    (Optional) Simple check to see how many lines might contain hotwords.
    This assumes your jsonl has a 'target' field.
    """
    # 这里只是一个粗略的统计，如果你有具体的热词列表，可以在这里加载并进行匹配
    # 这里仅统计总行数作为示例
    return len(lines)

def main():
    args = parse_args()
    
    print(f"Reading input file: {args.input_file}...")
    try:
        with open(args.input_file, 'r', encoding='utf-8') as f:
            lines = f.readlines()
    except FileNotFoundError:
        print(f"Error: File {args.input_file} not found.")
        return

    total_lines = len(lines)
    sample_size = int(total_lines * args.ratio)
    
    print(f"Total lines: {total_lines}")
    print(f"Target sample size ({args.ratio*100}%): {sample_size}")
    print(f"Seeds to process: {args.seeds}")
    print("-" * 50)

    if not os.path.exists(args.output_dir):
        os.makedirs(args.output_dir)

    base_name = os.path.basename(args.input_file)
    name_part, ext_part = os.path.splitext(base_name)

    for seed in args.seeds:
        print(f"Processing seed {seed}...")
        
        # 关键步骤：设置种子并随机采样
        random.seed(seed)
        sampled_lines = random.sample(lines, sample_size)
        
        # 构建输出文件名，例如: train_10pct_seed42.jsonl
        output_filename = f"{name_part}_{int(args.ratio*100)}pct_seed{seed}{ext_part}"
        output_path = os.path.join(args.output_dir, output_filename)
        
        with open(output_path, 'w', encoding='utf-8') as f_out:
            f_out.writelines(sampled_lines)
            
        print(f"  -> Saved to: {output_path}")
        print(f"  -> Lines: {len(sampled_lines)}")
        
        # 简单的完整性检查 (如果你担心文件写坏了)
        # Verify first line matches valid json
        try:
            json.loads(sampled_lines[0])
        except json.JSONDecodeError:
            print("  [Warning] Verification failed: Output might not be valid JSONL.")

    print("-" * 50)
    print("Done! You can now run training with these manifests.")

if __name__ == "__main__":
    main()