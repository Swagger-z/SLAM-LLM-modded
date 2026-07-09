import json

def load_jsonl_order(jsonl_path):
    with open(jsonl_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()
    # 提取每个条目的 'key' 作为顺序参考
    return [json.loads(line)['key'] for line in lines]

def process_and_sort_hyp_text(input_path, output_path, jsonl_order):
    # 读取解码结果并存储在字典中
    hyp_dict = {}
    with open(input_path, 'r', encoding='utf-8') as infile:
    #     for line in infile:
    #         parts = line.strip().split('\t')
    #         print(f"parts: {parts}")
    #         if len(parts) == 2:
    #             identifier, text = parts
    #             hyp_dict[identifier] = text
    #         elif len(parts) == 1:
    #             print(parts)
    #             identifier = parts[0]
    #             hyp_dict[identifier] = ''
        for line in infile:
            line = line.strip()
            if not line:
                continue
                
            parts = line.split('\t')
            if len(parts) != 2:
                continue
                
            uttid = parts[0]
            content = parts[1]
            
            # 分离拼音和文本
            if 'Pinyin:' in content and 'Text:' in content:
                pinyin = content.split('Text:')[0].replace('Pinyin:', '').strip()
                text = content.split('Text:')[1].strip()
                hyp_dict[uttid] = (pinyin, text)

            else:
                print(f"Warning: {line} is not in the expected format")

    # 按照 jsonl_order 中的顺序写入输出文件
    with open(output_path, 'w', encoding='utf-8') as outfile:
        for key in jsonl_order:
            if key in hyp_dict:
                pinyin, text = hyp_dict[key]
                outfile.write(f"{key}\t{pinyin}\t{text}\n")

def process_hybrid_hyp_text(input_path, output_path, jsonl_order):
    hyp_dict = {}
    with open(input_path, 'r', encoding='utf-8') as infile:
        for line in infile:
            line = line.strip()
            if not line:
                continue
                
            parts = line.split('\t')
            if len(parts) != 2:
                continue
                
            uttid = parts[0]
            content = parts[1].replace('Text with pinyin:', '').strip()
            print(f"content: {content}")
            
            # 分离拼音和汉字
            tokens = content.split()
            pinyin = []
            text = []
            
            # 每两个token一组，第一个是拼音，第二个是汉字
            for i in range(0, len(tokens), 2):
                if i + 1 >= len(tokens):
                    break
                pinyin.append(tokens[i])
                text.append(tokens[i + 1])
            
            hyp_dict[uttid] = (' '.join(pinyin),''.join(text))
    
    with open(output_path, 'w', encoding='utf-8') as outfile:
        for key in jsonl_order:
            if key in hyp_dict:
                pinyin, text = hyp_dict[key]
                outfile.write(f"{key}\t{pinyin}\t{text}\n")
            else:
                print(f"key {key} not found in hyp_dict")

# 文件路径
jsonl_path = '/data/zhengjie/research/SLAM-LLM/examples/asr_magicdata/datasets/hkust_wo_st/hkust_dev_wi_context.jsonl'
input_path = '/data/zhengjie/research/SLAM-LLM/models/SLAM-CoT-ASR/Qwen2-7b-hkust-linear-hubertlarge-finetune-stage3-lora-sequenceoutput-from-stage1-20250116/asr_epoch_2_step_2410/decode_dev_rp10_beam4_wi_stopcriteria'
output_path = '/data/zhengjie/research/SLAM-LLM/models/SLAM-CoT-ASR/Qwen2-7b-hkust-linear-hubertlarge-finetune-stage3-lora-sequenceoutput-from-stage1-20250116/asr_epoch_2_step_2410/decode_dev_rp10_beam4_wi_stopcriteria_sorted'

# 加载 JSONL 顺序
jsonl_order = load_jsonl_order(jsonl_path)

# 处理并排序解码结果
process_and_sort_hyp_text(input_path, output_path, jsonl_order)
# process_hybrid_hyp_text(input_path, output_path, jsonl_order)