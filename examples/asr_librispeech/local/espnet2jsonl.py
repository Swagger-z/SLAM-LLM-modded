def convert_to_jsonl(input_file, output_file):
    with open(input_file, 'r', encoding='utf-8') as f_in, \
         open(output_file, 'w', encoding='utf-8') as f_out:
        for line in f_in:
            # 跳过空行
            if not line.strip():
                continue
            
            # 解析每行
            parts = line.strip().split(' ', 2)  # 最多分3部分
            if len(parts) != 3:
                continue
                
            key, source, target = parts
            
            # 构建 json 对象
            json_obj = {
                "key": key,
                "source": source,
                "target": target
            }
            
            # 写入 jsonl 格式
            import json
            f_out.write(json.dumps(json_obj, ensure_ascii=False) + '\n')

subsets = ['train', 'dev', 'test']
for subset in subsets:
    input_file = f"/data/zhengjie/research/espnet_main/egs2/aishell/asr1/aishell_{subset}_slam"
    output_file = f"/data/zhengjie/research/SLAM-LLM/examples/asr_librispeech/datasets/aishell/aishell_{subset}.jsonl"
    convert_to_jsonl(input_file, output_file)
