import json
import os

def merge_decode_pinyin(decode_file: str, input_file: str, output_file: str):
    """合并解码的拼音序列到jsonl文件
    
    Args:
        decode_file: 解码文件路径
        input_file: 输入文件路径
        output_file: 输出文件路径
    """
    # 读取解码文件中的拼音序列
    decode_pinyins = {}
    with open(decode_file, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            key, pinyin = line.split('\t')
            decode_pinyins[key] = pinyin

    # 读取原始jsonl并添加decode_pinyin
        
    with open(output_file, 'w', encoding='utf-8') as fout:
        with open(input_file, 'r', encoding='utf-8') as fin:
            for line in fin:
                data = json.loads(line.strip())
                key = data['key']
                if key in decode_pinyins:
                    data['decode_pinyin'] = decode_pinyins[key]
                else:
                    data['decode_pinyin'] = ''  # 如果没有对应的解码拼音则置空
                fout.write(json.dumps(data, ensure_ascii=False) + '\n')


# 输入文件路径
decode_file = "/data/zhengjie/research/SLAM-LLM/models/SLAM-CoT-ASR/Qwen2-7b-hkust-linear-steplrwarmupkeep1e-4-chinese-hubert-finetune-pinyinpredict-20241231/asr_epoch_3_step_1856/decode_test_pinyin_rp10_beam4_wi_stopcriteria"
# 输出文件路径 
input_file = "/data/zhengjie/research/SLAM-LLM/examples/asr_magicdata/datasets/hkust_wo_st/pinyin/hkust_test_pinyin.jsonl"
output_file = "/data/zhengjie/research/SLAM-LLM/examples/asr_magicdata/datasets/hkust_wo_st/pinyin/hkust_test_pinyin_wi_decode_pinyin.jsonl"
# 合并拼音序列
merge_decode_pinyin(decode_file, input_file, output_file)
