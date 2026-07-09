import re

def check_file_format(file_path):
    pattern = r'^CTS-CN-F2F-\d{4}-\d{2}-\d{2}-\d+_\d+_ASR\t.+$'
    id_set = set()
    problems = []

    with open(file_path, 'r', encoding='utf-8') as file:
        for line_number, line in enumerate(file, 1):
            line = line.strip()
            if not line:
                continue
            
            if not re.match(pattern, line):
                problems.append(f"行 {line_number}: 格式不正确 - {line}")
            else:
                id_part = line.split('\t')[0]
                if id_part in id_set:
                    problems.append(f"行 {line_number}: ID重复 - {id_part}")
                else:
                    id_set.add(id_part)

    return problems

# 使用示例
file_path = '/data/zhengjie/research/SLAM-LLM/models/Qwen2-7b-magicdata-linear-steplrwarmupkeep1e-4-whisperlarge-wi-context-wi-multitask-20241025/asr_epoch_3_step_3584/decode_testset_beam4_pred_qwen_pred_real_history'  # 请替换为实际的文件路径
results = check_file_format(file_path)

if results:
    print("发现以下问题:")
    for problem in results:
        print(problem)
else:
    print("文件格式正确,没有发现ID重复。")