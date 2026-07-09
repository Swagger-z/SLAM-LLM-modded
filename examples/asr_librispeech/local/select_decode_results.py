def process_files(file1_path, file2_path, output_path):
    # 读取第一个文件的ID集合
    file1_ids = set()
    with open(file1_path, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                # 提取ID (CTS-CN-F2F-2019-11-15-XX_XXX)
                try:
                    id = line.split('_ASR')[0]
                    file1_ids.add(id)
                except:
                    continue

    # 根据ID过滤第二个文件的内容
    with open(file2_path, 'r', encoding='utf-8') as f, \
         open(output_path, 'w', encoding='utf-8') as out:
        for line in f:
            if line.strip():
                try:
                    id = line.split('_ASR')[0]
                    if id in file1_ids:
                        out.write(line)
                except:
                    continue

# 使用示例
file1 = "/data/zhengjie/research/SLAM-LLM/models/SLAM-CoT-ASR/Qwen2-7b-hkust-linear-steplrwarmupkeep1e-4-chinese-hubert-finetune-pinyin-and-text-predict-stage3-20250102/asr_epoch_3_step_3092/decode_ramc_text_rp10_beam4_wi_stopcriteria_processed"  # 包含要匹配的ID的文件
file2 = "/data/zhengjie/research/SLAM-LLM/models/Qwen2-7b-hkust-linear-steplrwarmupkeep1e-4-chinesehubert-finetune-wo-context-20241228/asr_epoch_4_step_1230/decode_ramc_rp10_beam4_wi_stopcriteria_evalpattern_processed" # 需要过滤的文件
output = "/data/zhengjie/research/SLAM-LLM/models/Qwen2-7b-hkust-linear-steplrwarmupkeep1e-4-chinesehubert-finetune-wo-context-20241228/asr_epoch_4_step_1230/decode_ramc_rp10_beam4_wi_stopcriteria_evalpattern_processed_selected" # 输出文件路径

process_files(file1, file2, output)