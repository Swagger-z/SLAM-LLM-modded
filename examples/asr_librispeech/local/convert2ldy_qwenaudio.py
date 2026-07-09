import json
import os
from tqdm import tqdm

def convert_format(input_jsonl, output_jsonl, source_name="hkust_test"):
    """将原始jsonl格式转换为magicdata格式
    
    Args:
        input_jsonl: 输入的jsonl文件路径
        output_jsonl: 输出的jsonl文件路径
        source_name: 数据源名称
    """
    
    # 确保输出目录存在
    os.makedirs(os.path.dirname(output_jsonl), exist_ok=True)
    
    with open(input_jsonl, 'r', encoding='utf-8') as fin, \
         open(output_jsonl, 'w', encoding='utf-8') as fout:
        
        for line in tqdm(fin):
            data = json.loads(line.strip())
            
            # 构建新的数据格式
            new_data = {
                "audio": data["source"],  # 音频路径
                "gt": data["target"],     # 转写文本
                "source": source_name     # 数据源标识
            }
            
            # 写入新格式
            fout.write(json.dumps(new_data, ensure_ascii=False) + '\n')

def main():
    # 设置路径
    input_jsonl = "/data/zhengjie/research/SLAM-LLM/examples/asr_magicdata/datasets/hkust_wo_st/hkust_test.jsonl"
    output_jsonl = "/data/zhengjie/research/SLAM-LLM/examples/asr_magicdata/datasets/hkust_wo_st/hkust_test_qwenaudio.jsonl"
    
    # 转换格式
    convert_format(input_jsonl, output_jsonl)
    
    # 打印示例
    with open(output_jsonl, 'r', encoding='utf-8') as f:
        print("转换后的格式示例:")
        print(f.readline().strip())

if __name__ == "__main__":
    main()