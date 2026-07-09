# script.py
# 这个脚本从 word_freq 文件中读取词和频率，过滤频率 > 5 的词，并将它们写入 common_words.txt 文件中，每行一个词。

input_file = '/data/zhengjie/research/SLAM-LLM/examples/asr_librispeech/datasets/swbd/word_freq.txt'  # 输入文件名，根据需要修改
output_file = '/data/zhengjie/research/SLAM-LLM/examples/asr_librispeech/datasets/swbd/common_words.txt'  # 输出文件名

common_words = []

with open(input_file, 'r', encoding='utf-8') as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) == 2:
            word = parts[0]
            try:
                freq = int(parts[1])
                if freq > 5:
                    common_words.append(word)
            except ValueError:
                print(f"无效的频率值: {line}")

with open(output_file, 'w', encoding='utf-8') as f:
    for word in common_words:
        f.write(word + '\n')

print(f"已将 {len(common_words)} 个常见词写入 {output_file}")