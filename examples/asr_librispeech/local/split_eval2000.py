#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import os

def split_decode_results(input_file, callhome_output=None, swbd_output=None):
    """
    将解码结果文件按照ID前缀分为callhome和swbd两个子文件
    
    参数:
        input_file: 输入的解码结果文件路径
        callhome_output: callhome输出文件路径，默认在input_file同级目录
        swbd_output: swbd输出文件路径，默认在input_file同级目录
    """
    # 如果没有指定输出路径，则使用默认路径（input_file同级目录）
    if callhome_output is None:
        input_dir = os.path.dirname(input_file)
        base_name = os.path.basename(input_file).split('.')[0]
        callhome_output = os.path.join(input_dir, f"{base_name}_callhome.txt")
    
    if swbd_output is None:
        input_dir = os.path.dirname(input_file)
        base_name = os.path.basename(input_file).split('.')[0]
        swbd_output = os.path.join(input_dir, f"{base_name}_swbd.txt")
    
    # 打开输入和输出文件
    with open(input_file, 'r', encoding='utf-8') as infile, \
         open(callhome_output, 'w', encoding='utf-8') as callhome_out, \
         open(swbd_output, 'w', encoding='utf-8') as swbd_out:
        
        # 遍历每一行
        for line in infile:
            # 去除前后空白获取首部ID
            line_stripped = line.strip()
            
            # 跳过空行
            if not line_stripped:
                continue
                
            # 检查ID前缀
            if line_stripped.startswith('en_'):
                callhome_out.write(line)
            elif line_stripped.startswith('sw_'):
                swbd_out.write(line)
    
    print(f"成功处理 {input_file}")
    print(f"callhome结果保存至: {callhome_output}")
    print(f"swbd结果保存至: {swbd_output}")

def main():
    parser = argparse.ArgumentParser(description="将解码结果分为callhome和swbd两个子文件")
    parser.add_argument("input_file", help="输入的解码结果文件路径")
    
    args = parser.parse_args()
    
    split_decode_results(args.input_file)

if __name__ == "__main__":
    main()