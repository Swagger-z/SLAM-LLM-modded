import json

def add_pinyin(input_file, output_wavscp, output_text):
    with open(input_file, 'r', encoding='utf-8') as f_in, \
         open(output_wavscp, 'w', encoding='utf-8') as f_out, \
         open(output_text, 'w', encoding='utf-8') as f_out2:
        for line in f_in:
            if not line.strip():  # 跳过空行
                f_out.write('\n')
                continue
                
            data = json.loads(line)
            key =  data['key']
            source = data['source']
            target = data['target']
            outline = key + ' ' + source + '\n'
            f_out.write(outline)
            outline2 = key + ' ' + target + '\n'
            f_out2.write(outline2)


input_file = "/data/zhengjie/research/SLAM-LLM/examples/asr_librispeech/datasets/librispeech/librispeech_test_other_slam_wo_context.jsonl"
output_wavscp = "/data/zhengjie/research/LLMASRs/FireRedASR/examples/wav/librispeech_testother.scp"
output_text = "/data/zhengjie/research/LLMASRs/FireRedASR/examples/wav/librispeech_testother_text"
add_pinyin(input_file, output_wavscp, output_text)