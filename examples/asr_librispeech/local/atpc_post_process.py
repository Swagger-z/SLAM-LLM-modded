import re
import torch
import numpy as np
import pickle
from pypinyin import lazy_pinyin, Style



def find_closest_pronunciation(a, hotwords, full_matrix, ch_characters):
    char_index = {ch: i for i, ch in enumerate(ch_characters)}  # 建立字符索引映射

    # 过滤出字数与 a 相同的热词
    candidates = [word for word in hotwords if len(word) == len(a)]
    if not candidates:
        return None, None  # 如果没有相同长度的热词，返回 None

    def word_pronunciation_distance(word1, word2):
        """ 计算两个长度相同的词的发音距离 """
        distance = 0
        for ch1, ch2 in zip(word1, word2):
            if ch1 in char_index and ch2 in char_index:
                idx1, idx2 = char_index[ch1], char_index[ch2]
                distance += full_matrix[idx1, idx2]  # 查找字符间的发音距离
            else:
                distance += float('inf')  # 如果字符不在列表中，赋予极大值
        return distance

    # 计算 a 与所有候选热词的发音距离
    closest_word = min(candidates, key=lambda word: word_pronunciation_distance(a, word))
    return closest_word, word_pronunciation_distance(a, closest_word)

matrix_path = '/data/zhengjie/research/SLAM-LLM/examples/asr_librispeech/datasets/aishell/atpc/similarity_matrix.pt'
sim_matrix = torch.load(matrix_path)
matrix = sim_matrix.numpy()
print("load similarityMatrix")
results = {}

rows, cols = matrix.shape
full_matrix = matrix + np.triu(matrix, k=1).T
# 确保对角线元素保持不变
np.fill_diagonal(full_matrix, np.diag(matrix))
for i in range(rows):
    # 获取当前行的上三角元素
    sim_seq = full_matrix[i] / full_matrix[i][i]
    # print(sim_seq)
    sorted_indices = np.argsort(sim_seq)
    sorted_distances = sim_seq[sorted_indices]

    less_than_indices = sorted_indices[sorted_distances < 1.07]
    less_than_distances = sorted_distances[sorted_distances < 1.07]
    # 存储结果
    results[i] = (less_than_distances, less_than_indices)

with open('/data/zhengjie/research/SLAM-LLM/examples/asr_librispeech/datasets/aishell/atpc/cha.pkl', 'rb') as f:
    ch_characters = pickle.load(f)

sub_sequence = {}
for word, (values, indices) in results.items():
    word_ch = ch_characters[word]
    sorted_chs = [ch_characters[i] for i in indices]
    sub_sequence[word_ch] = (values, sorted_chs)

fcontext = open("/data/zhengjie/research/SLAM-LLM/examples/asr_librispeech/datasets/aishell/hotwords_161.txt", "r")
context_list = []
line = fcontext.readline()
while line:
    line = line.strip()
    line = ''.join([c for c in line])
    # line = line
    context_list.append(line)
    line = fcontext.readline()
fcontext.close()

ftext = open("/data/zhengjie/research/SLAM-LLM/models/Qwen2-7b-aishell-linear-steplrwarmupkeep1e-4-hubertlarge-finetune-lora-20250114/asr_epoch_4_step_1372/decode_test_text_rp1_beam4_wi_stopcriteria", "r", encoding="utf-8")
utt2text = {}
line = ftext.readline()
while line:
    utt = line.split()[0]
    line = line.replace('<unk>', '')
    line = line.replace("，", " ").replace("。", " ").replace("？", " ").replace("！", " ")
    # txt = line.strip().split()[1][5:]
    txt = line.strip().split()[1][:]
    txt = " ".join(txt)
    txt = re.sub(r'([\u4e00-\u9fa5])', r' \1 ', txt)
    txt = re.sub(r"[()<>\[\]]", "", txt)
    txt = re.sub(r'(?<=[a-zA-Z])(?=[\u4e00-\u9fa5])', ' ', txt)
    txt = txt.replace("  ", " ").replace("  ", " ")
    utt2text[utt] = txt.split()

    line = ftext.readline()
ftext.close()

fentity = open("/data/zhengjie/research/SLAM-LLM/models/SLAM-CoT-ASR/Qwen2-7b-aishellner-linear-hubertlarge-finetune-stage3-lora-sequenceoutput-from-scratch-20250210/asr_epoch_4_step_2741/decode_test_rp1_beam4_wi_stopcriteria", "r", encoding="utf-8")
utt2entity = {}
line = fentity.readline()
while line:
    utt = line.split()[0]
    line = line.replace('<unk>', '')
    line = line.replace("，", " ").replace("。", " ").replace("？", " ").replace("！", " ")
    txt = line.split('Name Entity:')[-1]
    txt = re.sub(r'([\u4e00-\u9fa5])', r' \1 ', txt)
    txt = re.sub(r"[()<>\[\]]", "", txt)
    txt = re.sub(r'(?<=[a-zA-Z])(?=[\u4e00-\u9fa5])', ' ', txt)
    txt = txt.strip().replace(" ", "")

    if len(txt) > 0:
        txt = txt.split(',')
        utt2entity[utt] = txt
    else:
        utt2entity[utt] = []

    line = fentity.readline()
fentity.close()

subfile = open("/data/zhengjie/research/SLAM-LLM/models/SLAM-CoT-ASR/Qwen2-7b-aishellner-linear-hubertlarge-finetune-stage3-lora-sequenceoutput-from-scratch-20250210/asr_epoch_4_step_2741/decode_test_text_rp1_beam4_wi_stopcriteria_atpc-postprocess-all-wine", "w", encoding="utf-8")
repalce_count = 0
same_count = 0
for key in utt2text.keys():
    content = utt2text[key]
    entity = utt2entity[key]
    sub_results = []
    for k in range(len(context_list)):
        context_len = len(context_list[k])
        if len(content) < context_len:
            continue
        for q in range(len(content) - context_len + 1):
            sim_score = 0
            content_str = ''.join(content[q:q+context_len])
            graph_str = ''.join(context_list[k])
            dismatchflag = False
            for ch_i in range(context_len):
                if content_str[ch_i] not in sub_sequence or graph_str[ch_i] not in sub_sequence:
                    dismatchflag = True
                    break
                distances, sorted_characters = sub_sequence[graph_str[ch_i]]
                if content_str[ch_i] in sorted_characters:
                    ch_index = sorted_characters.index(content_str[ch_i])
                    sim_score += distances[ch_index]
                else:
                    dismatchflag = True
                    break
            if dismatchflag == True:
                continue
            else:
                sub_results.append([graph_str, q, sim_score/context_len])
    sorted_sub_results = sorted(sub_results, key=lambda x: x[2], reverse=True)

    # print(f"Processing {key} with content {''.join(content)} and entity {entity}", flush=True)

    for replacement_str, start_pos, score in sorted_sub_results:
        if ''.join(content[start_pos:start_pos+len(replacement_str)]) in entity:
            original_str = ''.join(content[start_pos:start_pos+len(replacement_str)])
            if original_str == replacement_str:
                same_count += 1
            else:
                repalce_count += 1
                print(f"Replacing {''.join(content[start_pos:start_pos+len(replacement_str)])} with {replacement_str} in {key}", flush=True)
            content[start_pos:start_pos+len(replacement_str)] = replacement_str

        # original_str = ''.join(content[start_pos:start_pos+len(replacement_str)])
        # if original_str == replacement_str:
        #     same_count += 1
        # else:
        #     repalce_count += 1
        #     print(f"Replacing {''.join(content[start_pos:start_pos+len(replacement_str)])} with {replacement_str} in {key}", flush=True)
        # content[start_pos:start_pos+len(replacement_str)] = replacement_str


    content = ''.join(content)
    # if len(entity) > 0:
    #     for e in entity:
    #         closest_hotword, distance = find_closest_pronunciation(e, context_list, full_matrix, ch_characters)
    #         if closest_hotword is not None and (distance / len(closest_hotword)) < 0.25:
    #             content = content.replace(e, closest_hotword)
    #             if closest_hotword == e:
    #                 same_count += 1
    #             else:
    #                 repalce_count += 1
    #                 print(f"Replacing entity {e} with closest hotword {closest_hotword} in {key} with distance: {distance}", flush=True)
    #         if e == '张诗徽':
    #             print(closest_hotword, distance / len(closest_hotword))
    subfile.write(f'{key} {content}\n')
print(f"Total replacements made: {repalce_count}, same replacements: {same_count}", flush=True)