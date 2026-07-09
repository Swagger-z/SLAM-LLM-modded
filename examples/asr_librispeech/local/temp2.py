import re

def clean_word(word):
    """去除[]()<>等特殊符号"""
    return re.sub(r'[\[\]\(\)<>]', '', word.strip())

def read_and_clean(filepath):
    with open(filepath, 'r', encoding='utf-8') as f:
        lines = f.readlines()
    # 去除空行和特殊符号
    return [clean_word(line) for line in lines if clean_word(line)]

def check_duplicates(words):
    seen = set()
    duplicates = set()
    for w in words:
        if w in seen:
            duplicates.add(w)
        else:
            seen.add(w)
    return duplicates

if __name__ == "__main__":
    ner_path = r"/data/zhengjie/research/SLAM-LLM/examples/asr_librispeech/datasets/aishell/hotword_ner.txt"
    hotwords_path = r"/data/zhengjie/research/SLAM-LLM/examples/asr_librispeech/datasets/aishell/hotwords.txt"

    ner_words = read_and_clean(ner_path)
    hotwords = read_and_clean(hotwords_path)

    # 1. 检查hotword_ner.txt去除特殊符号后是否有重复
    duplicates = check_duplicates(ner_words)
    if duplicates:
        print("hotword_ner.txt 存在重复词：")
        for w in duplicates:
            print(w)
    else:
        print("hotword_ner.txt 无重复词。")

    # 2. 检查两个文件去除特殊符号后是否完全一致（顺序和内容）
    if ner_words == hotwords:
        print("两个文件去除特殊符号后完全一致（顺序和内容）")
    else:
        print("两个文件去除特殊符号后不一致！")
        # 可选：输出不同之处
        for i, (w1, w2) in enumerate(zip(ner_words, hotwords)):
            if w1 != w2:
                print(f"第{i+1}行不同: hotword_ner.txt='{w1}'  hotwords.txt='{w2}'")
        if len(ner_words) != len(hotwords):
            print(f"hotword_ner.txt 行数: {len(ner_words)}, hotwords.txt 行数: {len(hotwords)}")