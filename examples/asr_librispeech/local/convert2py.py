from pypinyin import pinyin, Style

def add_pinyin(input_file, output_file):
    with open(input_file, 'r', encoding='utf-8') as f_in, \
         open(output_file, 'w', encoding='utf-8') as f_out:
        lines = f_in.readlines()
        for line in lines:
            if not line.strip():  # 跳过空行
                f_out.write('\n')
                print('blank line')
                continue
                
            data = line.split('\t')
            # print(data)
            assert len(data) == 2                            
            id = data[0]
            text = data[1]
            # 获取带声调拼音
            pys = pinyin(text, style=Style.TONE)
            # 展平列表并用空格连接
            pinyin_seq = ' '.join([p[0] for p in pys])
            
            # 添加pinyin字段
            outline = id + ' ' + pinyin_seq
            f_out.write(outline)

input_file = f'/data/zhengjie/research/SLAM-LLM/models/SLAM-CoT-ASR/Qwen2-7b-aishell-linear-hubertlarge-finetune-stage3-lora-hybridoutput-from-stage1-20250116/asr_epoch_4_step_372/deepseek_0shot_test_postprocess_cot_onlyrefined_wonum.txt'
output_file = f'/data/zhengjie/research/SLAM-LLM/models/SLAM-CoT-ASR/Qwen2-7b-aishell-linear-hubertlarge-finetune-stage3-lora-hybridoutput-from-stage1-20250116/asr_epoch_4_step_372/deepseek_0shot_test_postprocess_cot_onlyrefined_wonum_pinyin.txt'
add_pinyin(input_file, output_file)
print(f"write pinyin jsonl into {output_file} successful")
