from collections import defaultdict
import re
import sys
args = sys.argv

lang = 'ch'
# lang = 'en'

fpre = open(sys.argv[1], "r")
fcontext = open(sys.argv[2], "r")
ftext = open(sys.argv[3], "r")

# 预测结果
# fpre = open("exp/aishell_u2pp_conformer_bert_exp/cgdb_test_attention_rescoring/text", "r")
# fpre = open("exp/matrix_less/matrix_attention_rescoring/text", "r")
# fpre = open("exp/aishell_u2pp_conformer_exp/test_attention_rescoring/text", "r")
# 热词列表
# fcontext = open("hotword.txt", "r")
# 抄本
# ftext = open("data/test/text", "r")
# ftext = open("/data/home/yangchengxu/cds/hotwords_testsets/speech_asr_aishell_hotwords_testsets/text", "r")
# ftext = open("text", "r")

def find_loc(b, a):
    start = 0
    indices = []
    # if len(a) > 0 and len(b) > 0:
        # print(f"Searching for: {a} in {b}")

    while start < len(b) - len(a) + 1:
        if b[start:start + len(a)] == a:
            indices.append(start)
            start += len(a) - 1
        start += 1
    return indices

def min_dist(A, B, A_mark, B_mark):
    dp = []
    trace = [] # 0:match 1:insert 2:delete 3:replace
    for i in range(len(A) + 1):
        dp.append(defaultdict(lambda: 1000000))
        trace.append(defaultdict(int))
    dp[0][0] = 0
    idx = 0
    for i in range(len(A) + 1):
        l = max(0, idx - 100)
        r = min(len(B) + 1, idx + 100)
        idx = 0
        minv = 1000000
        for j in range(l, r):
            if dp[i][j] < minv:
                minv = dp[i][j]
                idx = j
            if i < len(A) and j < len(B) and A[i] == B[j]:
                dp[i + 1][j + 1] = dp[i][j]
                trace[i + 1][j + 1] = 0
            if j < len(B) and dp[i][j + 1] > dp[i][j] + 1:
                dp[i][j + 1] = dp[i][j] + 1
                trace[i][j + 1] = 1
            if i < len(A) and dp[i + 1][j] > dp[i][j] + 1:
                dp[i + 1][j] = dp[i][j] + 1
                trace[i + 1][j] = 2
            if i < len(A) and j < len(B) and dp[i + 1][j + 1] > dp[i][j] + 1:
                dp[i + 1][j + 1] = dp[i][j] + 1
                trace[i + 1][j + 1] = 3
    
    resA, resB = [], []
    resA_mark, resB_mark = [], []
    nowi, nowj = len(A), len(B)
    while nowi > 0 or nowj > 0:
        if nowi >=0 and nowj >=0 and (trace[nowi][nowj] == 0 or trace[nowi][nowj] == 3):
            resA.append(A[nowi - 1])
            resA_mark.append(A_mark[nowi - 1])
            resB.append(B[nowj - 1])
            resB_mark.append(B_mark[nowj - 1])
            nowi -= 1
            nowj -= 1
        elif nowi <= 0 or trace[nowi][nowj] == 1:
            resA.append('$')
            resA_mark.append(-1)
            resB.append(B[nowj - 1])
            resB_mark.append(B_mark[nowj - 1])
            nowj -= 1
        else:
            resA.append(A[nowi - 1])
            resA_mark.append(A_mark[nowi - 1])
            resB.append('$')
            resB_mark.append(-1)
            nowi -= 1
    
    return resA[::-1], resB[::-1], resA_mark[::-1], resB_mark[::-1]

utt2text = {}
line = ftext.readline()
while line:
    utt = line.split()[0]
    line = line.replace('<unk>', '')
    line = line.replace("，", " ").replace("。", " ").replace("？", " ").replace("！", " ")
    utt2text[utt] = line.strip().split()[1:]
    txt = line.strip().split()[1:]
    txt = " ".join(txt)
    txt = re.sub(r'([\u4e00-\u9fa5])', r' \1 ', txt)
    txt = re.sub(r'(?<=[a-zA-Z])(?=[\u4e00-\u9fa5])', ' ', txt)
    txt = txt.replace("  ", " ").replace("  ", " ")
    utt2text[utt] = txt.split()

    line = ftext.readline()
ftext.close()

utt2context = {}
context_list = []
line = fcontext.readline()
while line:
    line = line.strip()
    if lang == 'en':
        line = line.strip()
    else:
        line = ' '.join([c for c in line])
    # line = line
    context_list.append(line)
    line = fcontext.readline()
for key in utt2text:
    utt2context[key] = context_list

context_fa = {}
context_fr = {}
context_co = {}
for i in context_list:
    context_fa[i] = 0
    context_fr[i] = 0
    context_co[i] = 0

context_tot = 0
context_cor = 0
context_pre = 0
B_tot, B_wro = 0, 0
U_tot, U_wro = 0, 0
lines = fpre.readlines()
for line in lines:
    utt = line.split()[0]
    line = line.replace('<context>', '').replace('</context>', '').replace('<unk>', '').replace('  ', ' ')
    if utt not in utt2context or utt not in utt2text:
        continue
    context = utt2context[utt]
    
    if lang == 'en':
        # 预处理文本
        if len(line) == 0:
            pred = []
        else:
            # 先分词
            pred = line.strip().split()[1:]  # 跳过utterance id
            
        # 调试信息
        # print("Before processing:")
        # print(f"pred: {pred}")
        # print(f"context_list: {context_list[:5]}")
        
        context_list = [x.strip() for x in context_list]
        
        # 调试信息
        # print("\nAfter processing:")
        # print(f"pred: {pred}")
        # print(f"context_list: {context_list[:5]}")
        
        # 不需要额外的re.sub处理，因为已经是分词后的列表了
    else:
        # 中文处理保持不变
        if len(line) == 0:
            pred = []
        else:
            pred = line.strip().split()[1:]
            pred = " ".join(pred)
            pred = re.sub(r'([\u4e00-\u9fa5])', r' \1 ', pred)
            pred = re.sub(r'(?<=[a-zA-Z])(?=[\u4e00-\u9fa5])', ' ', pred)
            pred = re.sub(r'([a-zA-Z])\s+([a-zA-Z])', r'\1\2', pred)
            pred = pred.replace('▁', ' ').replace("  ", " ")
            pred = pred.split()

    text = utt2text[utt]
    text_mark = [0] * len(text)
    pred_mark = [0] * len(pred)
    for i in context:
        if i == '':
            continue
        hotword = i.split(" ")
        text_loc = find_loc(text, hotword)
        pred_loc = find_loc(pred, hotword)
        for j in text_loc:
            text_mark[j:j+len(hotword)] = [1] * len(hotword)
        for j in pred_loc:
            pred_mark[j:j+len(hotword)] = [1] * len(hotword)
    for i in text_mark:
        if i == 1:
            B_tot += 1
        else:
            U_tot += 1

    text, pred, text_mark, pred_mark = min_dist(text, pred, text_mark, pred_mark) 

    for i in range(len(text)):
        if text_mark[i] == 1 or pred_mark[i] == 1:
            if text[i] != pred[i]:
                B_wro += 1
        else:
            if text[i] != pred[i]:
                U_wro += 1
    
    for i in context:
        if i == '':
            continue
        hotword = i.split(" ")
        text_loc = find_loc(text, hotword)
        pred_loc = find_loc(pred, hotword)
        context_tot += len(text_loc)
        context_pre += len(pred_loc)
        for j in text_loc:
            if j in pred_loc:
                context_cor += 1
                context_co[i] += 1
            if j not in pred_loc:
                context_fr[i] += 1
        for j in pred_loc:
            if j not in text_loc:
                context_fa[i] += 1


R = context_cor / (context_tot + 1e-8)
P = context_cor / (context_pre + 1e-8)
F1 = 2*P*R/(P+R + 1e-8)

U_tot += 1e-8
B_tot += 1e-8

print("U:", U_wro, U_tot)
print("B:", B_wro, B_tot)

print("R    P   F1  U-WER   B-WER   WER")
print(round(R * 100, 2), end='  ')
print(round(P * 100, 2), end='  ')
print(round(F1 * 100, 2), end='  ')

print(round(U_wro / U_tot * 100, 2), end='  ')
print(round(B_wro / B_tot * 100, 2), end='  ')
print(round((U_wro + B_wro) / (U_tot + B_tot) * 100, 2))

# 打印检查数据格式
print("Sample hotwords:")
with open(sys.argv[2], 'r') as f:
    print(f.readlines()[:5])

print("\nSample ground truth:")
with open(sys.argv[3], 'r') as f:
    print(f.readlines()[:5])

print("\nSample predictions:")
with open(sys.argv[1], 'r') as f:
    print(f.readlines()[:5])

fpre.close()
fcontext.close()
ftext.close()
