import json
import argparse
import re
import time
from multiprocessing import Pool, cpu_count, Manager
from pypinyin import pinyin, Style
import epitran
import os
import tqdm

def process_chunk(args):
    """处理数据块的工作函数"""
    chunk, language, word_cache, chunk_id = args
    
    # 初始化转换工具
    if language == 'en':
        epi = epitran.Epitran('eng-Latn')
    
    results = []
    for line in chunk:
        if not line.strip():
            results.append("\n")
            continue
            
        try:
            data = json.loads(line)
            text = data['target']
            
            if language == 'zh':
                # 中文处理
                pys = pinyin(text, style=Style.TONE)
                pronunciation = ' '.join([p[0] for p in pys])
                data['pinyin'] = pronunciation
            elif language == 'en':
                # 英文处理
                words = re.findall(r'\b[a-zA-Z]+\b', text)
                
                pys = []
                for word in words:
                    word_lower = word.lower()
                    # 检查共享缓存
                    if word_lower in word_cache:
                        ipa = word_cache[word_lower]
                    else:
                        # 生成IPA音标
                        ipa = epi.transliterate(word_lower)
                        # 更新共享缓存
                        word_cache[word_lower] = ipa
                    pys.append(ipa)
                
                pronunciation = ' '.join(pys)
                data['phoneme'] = pronunciation
                
            results.append(json.dumps(data, ensure_ascii=False) + '\n')
        except Exception as e:
            print(f"处理第{chunk_id}块数据时出错: {e}，行内容: {line[:50]}...")
            results.append(line)  # 出错时保留原行
    
    return results

def add_pronunciation_parallel(input_file, output_file, language='zh', num_processes=None):
    """
    使用并行处理为文本添加发音标注
    
    Args:
        input_file: 输入文件路径
        output_file: 输出文件路径
        language: 语言类型，'zh'表示中文，'en'表示英文
        num_processes: 并行进程数，默认为CPU核心数
    """
    start_time = time.time()
    
    # 确定进程数
    if num_processes is None:
        num_processes = max(1, cpu_count() - 1)  # 留一个核心给系统
    
    print(f"使用 {num_processes} 个进程并行处理...")
    
    # 读取所有行
    with open(input_file, 'r', encoding='utf-8') as f_in:
        lines = f_in.readlines()
    
    total_lines = len(lines)
    print(f"总计需处理 {total_lines} 行数据")
    
    # 创建共享的单词缓存
    manager = Manager()
    shared_word_cache = manager.dict()
    
    # 确定每个进程处理的行数
    chunk_size = max(1, total_lines // num_processes)
    chunks = [lines[i:i+chunk_size] for i in range(0, total_lines, chunk_size)]
    
    # 准备进程参数
    process_args = [(chunk, language, shared_word_cache, i) for i, chunk in enumerate(chunks)]
    
    # 使用进程池并行处理
    with Pool(processes=num_processes) as pool:
        # 使用tqdm显示进度条
        results = list(tqdm.tqdm(
            pool.imap(process_chunk, process_args),
            total=len(chunks),
            desc="处理进度"
        ))
    
    # 合并结果并写入
    with open(output_file, 'w', encoding='utf-8') as f_out:
        for chunk_result in results:
            for line in chunk_result:
                f_out.write(line)
    
    # 计算统计信息
    elapsed = time.time() - start_time
    cache_hits = len(shared_word_cache)
    
    print(f"处理完成！总耗时: {elapsed:.2f}秒")
    print(f"平均速度: {total_lines/elapsed:.2f}行/秒")
    print(f"缓存单词数: {cache_hits}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='并行处理为文本添加发音标注')
    parser.add_argument('--input_file', type=str, required=True, help='输入文件路径')
    parser.add_argument('--output_file', type=str, required=True, help='输出文件路径')
    parser.add_argument('--language', type=str, default='zh', choices=['zh', 'en'], 
                        help='语言类型: zh(中文) 或 en(英文)')
    parser.add_argument('--processes', type=int, default=None, 
                        help='并行进程数，默认为CPU核心数-1')
    
    args = parser.parse_args()
    
    add_pronunciation_parallel(args.input_file, args.output_file, 
                              args.language, args.processes)
    print(f"将{args.language}发音标注写入 {args.output_file} 成功")
