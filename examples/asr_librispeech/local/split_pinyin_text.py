import argparse

def split_asr_data(input_file, pinyin_output, text_output):
    with open(input_file, 'r', encoding='utf-8') as f, \
         open(pinyin_output, 'w', encoding='utf-8') as f_py, \
         open(text_output, 'w', encoding='utf-8') as f_txt:
        
        count = 0
        for line in f:
            parts = line.strip().split('\t')
            if len(parts) != 2:
                continue
                
            id_, content = parts
            
            # 分割拼音和文字
            py_txt = content.split('<|txt|>')
            if len(py_txt) != 2:
                print(f"line: {line} lack pinyin or text")
                count += 1
                continue
                
            pinyin, text = py_txt
            pinyin = pinyin.strip()
            text = text.strip()
            
            # 写入对应文件
            f_py.write(f"{id_}\t{pinyin}\n")
            f_txt.write(f"{id_}\t{text}\n")

        print(f"count: {count}")

def split_sequences(input_file, pinyin_out, text_out):
    with open(input_file, 'r', encoding='utf-8') as f,\
         open(pinyin_out, 'w', encoding='utf-8') as fp,\
         open(text_out, 'w', encoding='utf-8') as ft:
        
        for line in f:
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
                
                # 写入文件
                fp.write(f'{uttid} {pinyin}\n')
                ft.write(f'{uttid} {text}\n')


def split_hybrid_sequences(input_file, pinyin_out, text_out):
    with open(input_file, 'r', encoding='utf-8') as f,\
         open(pinyin_out, 'w', encoding='utf-8') as fp,\
         open(text_out, 'w', encoding='utf-8') as ft:
        
        for line in f:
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
            
            # 写入文件
            fp.write(f'{uttid} {" ".join(pinyin)}\n')
            ft.write(f'{uttid} {"".join(text)}\n')


def split_ner_sequences(input_file, pinyin_out, text_out):
    with open(input_file, 'r', encoding='utf-8') as f,\
         open(pinyin_out, 'w', encoding='utf-8') as fp,\
         open(text_out, 'w', encoding='utf-8') as ft:
        
        for line in f:
            line = line.strip()
            if not line:
                continue
                
            parts = line.split('\t')
            if len(parts) != 2:
                continue
                
            uttid = parts[0]
            content = parts[1]
            
            # 分离拼音和文本
            if 'Text:' in content and 'Name Entity:' in content:
                pinyin = content.split('Name Entity:')[0].replace('Text:', '').strip()
                text = content.split('Name Entity:')[1].strip()
                
                # 写入文件
                fp.write(f'{uttid} {pinyin}\n')
                ft.write(f'{uttid} {text}\n')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('input_file', type=str)
    parser.add_argument('pinyin_out', type=str)
    parser.add_argument('text_out', type=str)
    args = parser.parse_args()
    # split_ner_sequences(args.input_file, args.pinyin_out, args.text_out)
    split_sequences(args.input_file, args.pinyin_out, args.text_out)
    # split_hybrid_sequences(args.input_file, args.pinyin_out, args.text_out)

if __name__ == '__main__':
    main()


# 使用示例
# split_asr_data(
    # '/data/zhengjie/research/SLAM-LLM/models/SLAM-CoT-ASR/Qwen2-7b-hkust-linear-steplrwarmupkeep1e-4-chinese-hubert-finetune-pinyin-and-text-predict-20250101/asr_epoch_3_step_3092/decode_test_pinyin_and_text_rp10_beam4_wi_stopcriteria',
    # '/data/zhengjie/research/SLAM-LLM/models/SLAM-CoT-ASR/Qwen2-7b-hkust-linear-steplrwarmupkeep1e-4-chinese-hubert-finetune-pinyin-and-text-predict-20250101/asr_epoch_3_step_3092/decode_test_pinyin_rp10_beam4_wi_stopcriteria',
    # '/data/zhengjie/research/SLAM-LLM/models/SLAM-CoT-ASR/Qwen2-7b-hkust-linear-steplrwarmupkeep1e-4-chinese-hubert-finetune-pinyin-and-text-predict-20250101/asr_epoch_3_step_3092/decode_test_text_rp10_beam4_wi_stopcriteria'
# )
# split_asr_data(
#     '/data/zhengjie/research/SLAM-LLM/models/SLAM-CoT-ASR/Qwen2-7b-hkust-linear-steplrwarmupkeep1e-4-chinese-hubert-finetune-pinyin-and-text-predict-stage3-20250102/asr_epoch_2_step_46/decode_test_pinyin_text_rp10_beam4_wi_stopcriteria',
#     '/data/zhengjie/research/SLAM-LLM/models/SLAM-CoT-ASR/Qwen2-7b-hkust-linear-steplrwarmupkeep1e-4-chinese-hubert-finetune-pinyin-and-text-predict-stage3-20250102/asr_epoch_2_step_46/decode_test_pinyin_rp10_beam4_wi_stopcriteria',
#     '/data/zhengjie/research/SLAM-LLM/models/SLAM-CoT-ASR/Qwen2-7b-hkust-linear-steplrwarmupkeep1e-4-chinese-hubert-finetune-pinyin-and-text-predict-stage3-20250102/asr_epoch_2_step_46/decode_test_text_rp10_beam4_wi_stopcriteria'
# )

# split_asr_data(
#     '/data/zhengjie/research/SLAM-LLM/models/SLAM-CoT-ASR/Qwen2-7b-hkust-linear-steplrwarmupkeep1e-4-chinese-hubert-finetune-pinyin-and-text-predict-stage3-20250102/asr_epoch_3_step_3092/decode_test_pinyin_text_rp10_beam4_wi_stopcriteria',
#     '/data/zhengjie/research/SLAM-LLM/models/SLAM-CoT-ASR/Qwen2-7b-hkust-linear-steplrwarmupkeep1e-4-chinese-hubert-finetune-pinyin-and-text-predict-stage3-20250102/asr_epoch_3_step_3092/decode_test_pinyin_rp10_beam4_wi_stopcriteria',
#     '/data/zhengjie/research/SLAM-LLM/models/SLAM-CoT-ASR/Qwen2-7b-hkust-linear-steplrwarmupkeep1e-4-chinese-hubert-finetune-pinyin-and-text-predict-stage3-20250102/asr_epoch_3_step_3092/decode_test_text_rp10_beam4_wi_stopcriteria'
# )

# split_asr_data(
#     '/data/zhengjie/research/SLAM-LLM/models/SLAM-CoT-ASR/Qwen2-7b-hkust-linear-steplrwarmupkeep1e-4-chinese-hubert-finetune-pinyin-and-text-predict-stage3-20250102/asr_epoch_3_step_3092/decode_ramc_pinyin_and_text_rp10_beam4_wi_stopcriteria_processed',
#     '/data/zhengjie/research/SLAM-LLM/models/SLAM-CoT-ASR/Qwen2-7b-hkust-linear-steplrwarmupkeep1e-4-chinese-hubert-finetune-pinyin-and-text-predict-stage3-20250102/asr_epoch_3_step_3092/decode_ramc_pinyin_rp10_beam4_wi_stopcriteria_processed',
#     '/data/zhengjie/research/SLAM-LLM/models/SLAM-CoT-ASR/Qwen2-7b-hkust-linear-steplrwarmupkeep1e-4-chinese-hubert-finetune-pinyin-and-text-predict-stage3-20250102/asr_epoch_3_step_3092/decode_ramc_text_rp10_beam4_wi_stopcriteria_processed'
# )

# split_asr_data(
#     '/data/zhengjie/research/SLAM-LLM/models/SLAM-CoT-ASR/first_try/Qwen2-7b-hkust-linear-steplrwarmupkeep1e-4-chinese-hubert-finetune-pinyin-and-text-predict-20250101/asr_epoch_3_step_3092/decode_test_pinyin_and_text_rp10_beam4_wi_stopcriteria_wi_stage1decode_pinyin',
#     '/data/zhengjie/research/SLAM-LLM/models/SLAM-CoT-ASR/first_try/Qwen2-7b-hkust-linear-steplrwarmupkeep1e-4-chinese-hubert-finetune-pinyin-and-text-predict-20250101/asr_epoch_3_step_3092/decode_test_pinyin_rp10_beam4_wi_stopcriteria_wi_stage1decode_pinyin',
#     '/data/zhengjie/research/SLAM-LLM/models/SLAM-CoT-ASR/first_try/Qwen2-7b-hkust-linear-steplrwarmupkeep1e-4-chinese-hubert-finetune-pinyin-and-text-predict-20250101/asr_epoch_3_step_3092/decode_test_text_rp10_beam4_wi_stopcriteria_wi_stage1decode_pinyin'
# )

# split_asr_data(
#     '/data/zhengjie/research/SLAM-LLM/models/SLAM-CoT-ASR/2th_try_wi_fuzzpinyin/Qwen2-7b-hkust-linear-steplrwarmupkeep1e-4-chinese-hubert-finetune-fuzzpinyin-sub0.2-ins0.1-del0.1-and-text-predict-stage2-20250104/asr_epoch_3_step_3092/decode_test_pinyin_and_text_rp10_beam4_wi_stopcriteria_wi_stage1decode_pinyin',
#     '/data/zhengjie/research/SLAM-LLM/models/SLAM-CoT-ASR/2th_try_wi_fuzzpinyin/Qwen2-7b-hkust-linear-steplrwarmupkeep1e-4-chinese-hubert-finetune-fuzzpinyin-sub0.2-ins0.1-del0.1-and-text-predict-stage2-20250104/asr_epoch_3_step_3092/decode_test_pinyin_rp10_beam4_wi_stopcriteria_wi_stage1decode_pinyin',
#     '/data/zhengjie/research/SLAM-LLM/models/SLAM-CoT-ASR/2th_try_wi_fuzzpinyin/Qwen2-7b-hkust-linear-steplrwarmupkeep1e-4-chinese-hubert-finetune-fuzzpinyin-sub0.2-ins0.1-del0.1-and-text-predict-stage2-20250104/asr_epoch_3_step_3092/decode_test_text_rp10_beam4_wi_stopcriteria_wi_stage1decode_pinyin'
# )

# split_asr_data(
#     '/data/zhengjie/research/SLAM-LLM/models/SLAM-CoT-ASR/2th_try_wi_fuzzpinyin/Qwen2-7b-hkust-linear-steplrwarmupkeep1e-4-chinese-hubert-finetune-fuzzpinyin-and-text-predict-stage2-20250103/asr_epoch_3_step_3604/decode_test_pinyin_and_text_rp10_beam4_wi_stopcriteria_wi_stage1decode_pinyin',
#     '/data/zhengjie/research/SLAM-LLM/models/SLAM-CoT-ASR/2th_try_wi_fuzzpinyin/Qwen2-7b-hkust-linear-steplrwarmupkeep1e-4-chinese-hubert-finetune-fuzzpinyin-and-text-predict-stage2-20250103/asr_epoch_3_step_3604/decode_test_pinyin_rp10_beam4_wi_stopcriteria_wi_stage1decode_pinyin',
#     '/data/zhengjie/research/SLAM-LLM/models/SLAM-CoT-ASR/2th_try_wi_fuzzpinyin/Qwen2-7b-hkust-linear-steplrwarmupkeep1e-4-chinese-hubert-finetune-fuzzpinyin-and-text-predict-stage2-20250103/asr_epoch_3_step_3604/decode_test_text_rp10_beam4_wi_stopcriteria_wi_stage1decode_pinyin'
# )

# split_asr_data(
#     '/data/zhengjie/research/SLAM-LLM/models/SLAM-CoT-ASR/2th_try_wi_fuzzpinyin/Qwen2-7b-hkust-linear-steplrwarmupkeep1e-4-chinese-hubert-finetune-fuzzpinyin-sub0.3-ins0.15-del0.15-and-text-predict-stage2-20250105/asr_epoch_3_step_3092/decode_test_pinyin_and_text_rp10_beam4_wi_stopcriteria_wi_stage1decode_pinyin',
#     '/data/zhengjie/research/SLAM-LLM/models/SLAM-CoT-ASR/2th_try_wi_fuzzpinyin/Qwen2-7b-hkust-linear-steplrwarmupkeep1e-4-chinese-hubert-finetune-fuzzpinyin-sub0.3-ins0.15-del0.15-and-text-predict-stage2-20250105/asr_epoch_3_step_3092/decode_test_pinyin_rp10_beam4_wi_stopcriteria_wi_stage1decode_pinyin',
#     '/data/zhengjie/research/SLAM-LLM/models/SLAM-CoT-ASR/2th_try_wi_fuzzpinyin/Qwen2-7b-hkust-linear-steplrwarmupkeep1e-4-chinese-hubert-finetune-fuzzpinyin-sub0.3-ins0.15-del0.15-and-text-predict-stage2-20250105/asr_epoch_3_step_3092/decode_test_text_rp10_beam4_wi_stopcriteria_wi_stage1decode_pinyin'
# )

# split_asr_data(
#     '/data/zhengjie/research/SLAM-LLM/models/SLAM-CoT-ASR/Qwen2-7b-aishell-linear-steplrwarmupkeep1e-4-hubertlarge-finetune-pinyinandtext-predict-stage2-20250112/asr_epoch_3_step_248/decode_test_pinyin_and_text_rp10_beam4_wi_stopcriteria',
#     '/data/zhengjie/research/SLAM-LLM/models/SLAM-CoT-ASR/Qwen2-7b-aishell-linear-steplrwarmupkeep1e-4-hubertlarge-finetune-pinyinandtext-predict-stage2-20250112/asr_epoch_3_step_248/decode_test_pinyin_rp10_beam4_wi_stopcriteria',
#     '/data/zhengjie/research/SLAM-LLM/models/SLAM-CoT-ASR/Qwen2-7b-aishell-linear-steplrwarmupkeep1e-4-hubertlarge-finetune-pinyinandtext-predict-stage2-20250112/asr_epoch_3_step_248/decode_test_text_rp10_beam4_wi_stopcriteria'
# )